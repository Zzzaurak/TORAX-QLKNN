"""Exploratory 80 s training. Use one uninterrupted rollout per training power per update.

All main tests predate this experiment. The test command requires a separate
19 MW lock. Never replace the primary weights or reselect their checkpoints.
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.archive import cross_check, reference
from multistep.checks import compile_info, same_branch
from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    write,
    writer,
)
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import EVAL_CAP, TEST, TIMES, TRAIN, VAL, require
from multistep.resources import monitor
from multistep.selection import validate_steps
from multistep.solver import diagnostics, reference_values

from .audit import decompose
from .catalog import check_validation, validation_reference
from .checks import shift
from .compare import radial
from .flux import loss_vector, training
from .network import load, save, validate
from .physics import Physics, session
from .schemes import SCHEMES
from .warm import FILES, code_hashes

DT = {"0": 0.03125, "2": 2.0}
FORECAST = {"horizon": DT, "resolved": SCHEMES["resolved"][0], "sharper": SCHEMES["sharper"][0]}
N = 60
CHECKS = tuple(range(0, N + 1, 5))
RATES = (4e-6, 5e-7)
CHANNELS = (1.0, 4.0, 1.0)
AUX = 0.1
SOURCE = (*FILES, "horizon", "checks", "catalog", "schemes")


def rate(n):
    require(1 <= n <= N, "Invalid optimizer step")
    return RATES[1] + (RATES[0] - RATES[1]) * (1 + math.cos(math.pi * (n - 1) / (N - 1))) / 2


def select(rows):
    require(
        [r["update"] for r in rows] == list(CHECKS) and all(r["power"] == VAL for r in rows),
        "Expected each prespecified validation checkpoint",
    )
    require(rows[0]["complete"], "The matched starting point failed")
    eligible = [
        r for r in rows if r["complete"] and r["end_s"] == 80 and r["score"] <= rows[0]["score"]
    ]
    require(eligible, "No feasible validation checkpoint")
    return min(eligible, key=lambda r: (r["metrics"]["te_keV"], r["score"], r["update"]))["update"]


def blocks(batch, width=4096):
    """Exact physical-time quadrature in blocks, including the last incomplete block."""
    n = len(batch.x)
    pad = (-n) % width

    def pack(z):
        a = np.pad(z, [(0, pad)] + [(0, 0)] * (z.ndim - 1), mode="edge")
        return a.reshape(-1, width, *z.shape[1:])

    masked = batch._replace(weight=batch.weight * ((n + pad) / n))
    grouped = jax.tree.map(pack, masked)
    if pad:
        grouped.weight[-1, -pad:] = 0.0
    np.testing.assert_allclose(grouped.weight.mean(), batch.weight.mean(), rtol=1.0e-12)
    return grouped


def full_local(net):
    """Average chunk gradients, avoiding a backprop tape over all 302,209 rows."""

    @jax.jit
    def evaluate(p, data):
        def one(g, b):
            fn = lambda x: jnp.mean(loss_vector(net, x, b))
            v, d = jax.value_and_grad(fn)(p)
            return jax.tree.map(jnp.add, g, d), v

        g, losses = jax.lax.scan(one, jax.tree.map(jnp.zeros_like, p), data)
        return losses.mean(), jax.tree.map(lambda x: x / len(losses), g)

    return evaluate


def loss(delta, scale, weight):
    fields = jnp.mean(jnp.sum(jnp.square(delta / scale) * weight[None, :, None], axis=1), axis=0)
    return jnp.dot(fields, jnp.array(CHANNELS)) / sum(CHANNELS), fields


def functions(sim):
    def objective(p, mw, initial, target):
        # No future reference enters _free. Retain the entire state graph across all 40 targets.
        ev = sim._free(p, mw, initial)
        v, fields = loss(ev[2] - target, sim.scale, sim.weight)
        return v, (ev, fields)

    return jax.jit(jax.value_and_grad(objective, has_aux=True)), jax.jit(objective)


def arguments(sim, mw):
    require(mw in TRAIN, "Training powers only")
    ref = sim.refs[mw]
    return (
        np.float64(mw),
        jax.device_put((ref["states"][0], ref["posts"][0])),
        jax.device_put(reference_values(ref)[1:]),
    )


def trajectory(grad, params, args):
    (v, (ev, channels)), g = jax.block_until_ready(grad(params, *args))
    steps, _ = diagnostics(ev, TIMES[1:], EVAL_CAP)
    validate_steps(steps, TIMES[1:], EVAL_CAP)
    require(
        all(s["ok"] for s in steps) and np.isfinite(v) and np.isfinite(channels).all(),
        "Rejected training trajectory",
    )
    require(
        all(a.dtype == np.float64 and np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(g)),
        "Invalid full-trajectory gradient",
    )
    return {
        "power": int(args[0]),
        "objective": float(v),
        "fields": np.asarray(channels).tolist(),
        "norm": float(optax.global_norm(g)),
        "steps": steps,
    }, g


def probe(grad, value, initial, cases):
    """Validate active directions on training powers. Skip changed numerical branches."""
    layer = "Dense_5"
    trials = []
    passed = {}
    for mw, args in cases.items():
        row, g = trajectory(grad, initial, args)
        d = np.asarray(g[layer]["kernel"])
        for group, columns in (("ITG", [0, 1, 6]), ("TEM", [2, 3, 4]), ("ETG", [5])):
            if group in passed:
                continue
            x, y = np.unravel_index(abs(d[:, columns]).argmax(), (d.shape[0], len(columns)))
            ij = int(x), columns[int(y)]
            ad = float(d[ij])
            if abs(ad) < 1e-11:
                continue
            hits = []
            for h in (1.0e-7, 3.0e-8, 1.0e-8, 3.0e-9, 1.0e-9, 1.0e-6):
                reasons = []
                vals = []
                for sign in (1, -1):
                    v, (ev, _) = value(shift(initial, layer, ij, sign * h), *args)
                    test, _ = diagnostics(ev, TIMES[1:], EVAL_CAP)
                    why = same_branch(row["steps"], test)
                    if why or not np.isfinite(v):
                        reasons.append(why or "nonfinite")
                    vals.append(float(v))
                fd = None if reasons else (vals[0] - vals[1]) / (2 * h)
                gap = None if reasons else abs(fd - ad) / max(abs(fd), abs(ad))
                trials.append(
                    {
                        "mw": mw,
                        "group": group,
                        "ij": ij,
                        "ad": ad,
                        "h": h,
                        "fd": fd,
                        "gap": gap,
                        "changed": reasons,
                    }
                )
                if gap is not None and gap < 0.05 and ad * fd > 0:
                    hits.append(gap)
                if len(hits) >= 2:
                    passed[group] = max(hits)
                    break
            print("PROBE", mw, group, hits, flush=True)
        if len(passed) == 3:
            break
    return {"directions": passed, "trials": trials, "passed": len(passed) == 3}


def origin(root):
    r = read(root / "resolved/selected.json")["guarded"]
    require(
        r["snapshot"] == read(root / "catalog.json")["entries"]["resolved.guarded"]["snapshot"]
        and r["arm"] == "best2"
        and r["update"] == 120,
        "Expect the selected two-step 7_11 fit",
    )
    return r


def validate_on_19(folder, sim, p, n, binding):
    meta, pred, y = sim.predict(p, sim.validation)
    file = folder / f"val_{n:03}.npz"
    save_arrays(file, prediction=pred, reference=y)
    snap = save(folder / f"params_{n:03}.npz", p, "mlp")
    write(
        file.with_suffix(".json"),
        dict(meta, update=n, binding=binding, snapshot=snap, profiles=sha(file)),
    )
    print("VALIDATION", n, meta["score"], meta["metrics"].get("te_keV"), flush=True)


def seal_choices(root, folder):
    cfg = read(folder / "design.json")
    require(
        cfg["source"] == code_hashes(SOURCE)
        and cfg["catalog"] == sha(root / "catalog.json")
        and cfg["initial"] == origin(root)
        and cfg["dt"] == DT
        and cfg["updates"] == N,
        "Full-trajectory configuration changed",
    )
    target = validation_reference()
    rows = [check_validation(folder, f"val_{n:03}", target) for n in CHECKS]
    binding = sha(folder / "design.json")
    require(
        all(v["binding"] == binding for v in rows)
        and rows[0]["snapshot"]["sha256"] == cfg["initial"]["snapshot"]["sha256"],
        "Bad validation provenance",
    )
    probe_record = read(folder / "checks.json")
    require(probe_record["passed"] and probe_record["binding"] == binding, "Missing derivative check")
    require(read(folder / "restart.json")["equal"], "Bad optimizer restart")
    choice = select(rows)
    for n in range(1, N + 1):
        rec = read(folder / f"step_{n:03}.json")
        require(
            rec["binding"] == binding
            and rec["step"] == n
            and rec["rate"] == rate(n)
            and [q["power"] for q in rec["rollouts"]] == list(TRAIN),
            "Bad training history",
        )
        for power in rec["rollouts"]:
            validate_steps(power["steps"], TIMES[1:], EVAL_CAP)
    items = [
        {
            "update": r["update"],
            "complete": r["complete"],
            "score": r["score"],
            **{k: r["metrics"].get(k) for k in ("te_keV", "ti_keV", "ne_1e19_m3")},
        }
        for r in rows
    ]
    table(folder / "validation.csv", items)
    keys = sorted({0, choice, N})
    selected = {
        str(r["update"]): {"snapshot": r["snapshot"], "metrics": r["metrics"]}
        for r in rows
        if r["update"] in keys and r["complete"]
    }
    record = {
        "design": binding,
        "choice": choice,
        "entries": selected,
        "checks": sha(folder / "checks.json"),
        "steps": {p.name: sha(p) for p in sorted(folder.glob("step_*.json"))},
        "validation": {f"val_{n:03}.json": sha(folder / f"val_{n:03}.json") for n in CHECKS},
        "summary": sha(folder / "validation.csv"),
    }
    seal(folder / "lock.json", record)
    return record


def fit(root, home, backend):
    folder = output(home / "fit")
    if (folder / "lock.json").exists():
        print("ALREADY SEALED", seal_choices(root, folder)["choice"])
        return
    train, _, _ = training(root / "data")
    r = origin(root)
    with session(folder, backend) as (o, net, env):
        config = {
            "source": code_hashes(SOURCE),
            "catalog": sha(root / "catalog.json"),
            "initial": r,
            "exploratory": True,
            "env": env,
            "dt": DT,
            "cap": EVAL_CAP,
            "updates": N,
            "train": TRAIN,
            "fine_rows": len(train.x),
            "checks": CHECKS,
            "channels": CHANNELS,
            "rates": RATES,
            "aux": AUX,
            "optimizer": "reset Adam, global norm clip 1, cosine decay, one update over three full powers",
        }
        seal(folder / "design.json", config)
        binding = sha(folder / "design.json")
        sim = Physics(o, net, DT)
        cases = {mw: arguments(sim, mw) for mw in TRAIN}
        grad, value = functions(sim)
        data = jax.device_put(blocks(train))
        local = full_local(net)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
        start = load(root / r["directory"], r["snapshot"])
        cursor = 0
        p, opt = start, tx.init(start)
        path = folder / "resume.pkl"
        if path.exists():
            with path.open("rb") as h:
                state = pickle.load(h)
            cursor = state["step"]
            p, opt = jax.device_put(state["pair"])
            require(
                state["binding"] == binding and int(opt[1].count) == cursor and 0 < cursor <= N,
                "Wrong restart state",
            )
            validate(p, "mlp")
        else:
            validate_on_19(folder, sim, p, 0, binding)
        receipt = folder / "checks.json"
        if not receipt.exists():
            print("COMPILING 40 INTERVALS", flush=True)
            mem = compile_info(grad, start, *cases[TRAIN[0]])
            print("COMPILED", mem, flush=True)
            proof = probe(grad, value, start, cases)
            write(receipt, dict(proof, binding=binding, compile=mem))
        require(
            read(receipt)["passed"] and read(receipt)["binding"] == binding,
            "Check all directional finite differences",
        )

        @jax.jit
        def update(p, opt, g1, g2, g3, g4, lr):
            g = jax.tree.map(lambda a, b, c, d: (a + b + c) / 3.0 + AUX * d, g1, g2, g3, g4)
            change, adam = tx.update(g, opt, p)
            return (jax.tree.map(lambda a, b: a - lr * b, p, change), adam), optax.global_norm(g)

        for n in range(cursor + 1, N + 1):
            timer = perf_counter()
            trials = [trajectory(grad, p, args) for args in cases.values()]
            rows, grads = zip(*trials, strict=True)
            flux, g4 = local(p, data)
            (p, opt), norm = jax.block_until_ready(update(p, opt, *grads, g4, np.float64(rate(n))))
            validate(p, "mlp")
            require(
                int(opt[1].count) == n and np.isfinite(norm) and np.isfinite(flux),
                "Invalid Adam update",
            )
            obj = np.mean([z["objective"] for z in rows])
            errors = [math.sqrt(z["fields"][1]) * float(sim.scale[1]) for z in rows]
            log = {
                "binding": binding,
                "step": n,
                "rate": rate(n),
                "flux": float(flux),
                "norm": float(norm),
                "train_te": errors,
                "trajectory": float(obj),
                "total": float(obj + AUX * float(flux)),
                "rollouts": rows,
                "seconds": perf_counter() - timer,
            }
            write(folder / f"step_{n:03}.json", log)
            print(
                "FULL STEP",
                n,
                "TRAIN RMSE BEFORE",
                float(np.mean(errors)),
                "NORM",
                float(norm),
                "TIME",
                round(log["seconds"], 2),
                flush=True,
            )
            if n in CHECKS:
                validate_on_19(folder, sim, p, n, binding)
            with writer(path) as h:
                pickle.dump(
                    {"step": n, "binding": binding, "pair": jax.device_get((p, opt))}, h, protocol=5
                )
            if n == 1:
                with path.open("rb") as h:
                    test = pickle.load(h)
                for a, b in zip(jax.tree.leaves((p, opt)), jax.tree.leaves(test["pair"]), strict=True):
                    np.testing.assert_array_equal(a, b)
                seal(folder / "restart.json", {"equal": True, "step": n, "binding": binding})
        print("HORIZON LOCKED", seal_choices(root, folder)["choice"], flush=True)


def evaluate(root, home, backend):
    folder = home / "fit"
    locked = seal_choices(root, folder)
    dest = output(home / "test")
    baseline = sha(root / "catalog.json")
    cfg = sha(folder / "lock.json")
    with session(dest, backend) as (o, net, env):
        seal(dest / "setup.json", {"lock": cfg, "baseline": baseline, "env": env, "dt": FORECAST})
        setup = sha(dest / "setup.json")
        weights = {n: load(folder, r["snapshot"]) for n, r in locked["entries"].items()}
        rows = []
        proofs = {}
        for scheme, dt in FORECAST.items():
            sim = Physics(o, net, dt)
            if scheme == "horizon":
                for key, params in weights.items():
                    v, _, _ = sim.predict(params, sim.validation)
                    for field, raw in locked["entries"][key]["metrics"].items():
                        np.testing.assert_allclose(v["metrics"][field], raw, rtol=1e-8, atol=1e-12)
                print("VALIDATIONS REPLAYED", len(weights), flush=True)
            for power in TEST:
                ref = sim.test_reference(power)
                grid, truth = reference(power)
                for key, params in weights.items():
                    uid = locked["entries"][key]["snapshot"]["sha256"]
                    path = dest / f"{scheme}_{key}_{power}.npz"
                    stamp = path.with_suffix(".json")
                    if not stamp.exists():
                        r, pred, y = sim.predict(params, ref)
                        np.testing.assert_array_equal(truth, y)
                        save_arrays(
                            path,
                            **grid,
                            fields=FIELDS,
                            scales=sim.scale,
                            power=power,
                            prediction=pred,
                            reference=truth,
                        )
                        write(
                            stamp,
                            dict(r, checkpoint=uid, setup=setup, scheme=scheme, profiles=sha(path)),
                        )
                    r = read(stamp)
                    require(
                        r["checkpoint"] == uid
                        and r["setup"] == setup
                        and r["profiles"] == sha(path)
                        and r["power"] == power
                        and r["scheme"] == scheme,
                        "Broken full-trajectory binding",
                    )
                    proofs[stamp.name] = sha(stamp)
                    item = {
                        "scheme": scheme,
                        "update": int(key),
                        "chosen": int(key) == locked["choice"],
                        "power": power,
                        "complete": r["complete"],
                        "end_s": r["end_s"],
                        "steps": sum(s["accepted"] for s in r["steps"]),
                    }
                    if r["complete"]:
                        validate_steps(r["steps"], TIMES[1:], EVAL_CAP)
                        case = Profiles.from_arrays(load_arrays(path))
                        np.testing.assert_array_equal(case.reference, truth)
                        cross_check(case)
                        for field, raw in case.score()[0].items():
                            np.testing.assert_allclose(raw, r["metrics"][field], rtol=1e-10, atol=1e-13)
                        item.update(**case.score()[0], **decompose(case)[0], **radial(case)[0])
                    rows.append(item)
                    print("HORIZON TEST", scheme, key, power, item.get("te_keV"), flush=True)
        cols = list(dict.fromkeys(k for r in rows for k in r))
        table(dest / "by_power.csv", [{k: r.get(k) for k in cols} for r in rows])
        require(
            cfg == sha(folder / "lock.json") and baseline == sha(root / "catalog.json"),
            "Changed selection",
        )
        seal(
            dest / "done.json",
            {
                "setup": setup,
                "files": proofs,
                "by_power": sha(dest / "by_power.csv"),
                "incomplete": sum(not r["complete"] for r in rows),
            },
        )
        print("HORIZON DONE", len(rows), flush=True)


def replay(model, folder):
    """Run the exported .qlknn via the original TORAX solver with the same start."""
    from .stock import make_step, solve

    require(model.suffix == ".qlknn" and jax.config.x64_enabled, "Use a trusted .qlknn and float64")
    seal(folder / "setup.json", {"model": sha(model), "dt": DT, "cap": EVAL_CAP})
    step = make_step(model, DT)
    rows = []
    for power in (VAL, *TEST):
        case, steps = solve(step, power, 2.0)
        values = case.score()[0]
        path = folder / f"profiles_{power}.npz"
        save_arrays(path, **case.arrays())
        write(path.with_suffix(".json"), {"profile": sha(path), "model": sha(model), "steps": steps})
        rows.append({"power": power, **values, "steps": sum(map(len, steps))})
        print("NATIVE", power, values["te_keV"], flush=True)
    table(folder / "by_power.csv", rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "test", "native"))
    cli.add_argument(
        "source", type=Path, help="Existing 7_11 run or a trusted .qlknn for native replay"
    )
    cli.add_argument("dest", type=Path, help="A separate output directory")
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = cli.parse_args()
    root = args.source.resolve()
    home = output(args.dest)
    require(not home.is_relative_to(root), "Use a separate study directory")
    with exclusive(home):
        if args.phase == "native":
            replay(root, home)
        else:
            with monitor(home, "horizon_" + args.phase, args.backend):
                (fit if args.phase == "fit" else evaluate)(root, home, args.backend)


if __name__ == "__main__":
    main()
