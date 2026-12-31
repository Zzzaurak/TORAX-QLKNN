"""Five paired schedules crossed with all policies. Only the training pool and 19 MW validation."""

from __future__ import annotations

import argparse
import pickle
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
    writer,
)
from multistep.protocol import CANDIDATES, TRAIN, VAL, require
from multistep.resources import monitor
from multistep.selection import validate_steps
from qlk711.network import initialize, save, validate
from qlk711.physics import session

from .balance import initial
from .design import (
    ALPHA,
    BUDGET,
    CAP,
    INITIAL,
    MIX,
    SAMPLERS,
    SEEDS,
    STRATEGIES,
    Arm,
    mask,
    plan,
    sample,
)
from .pilot import setup, sources
from .tasks import derivatives, update


def verify_pilot(src):
    summary = read(src / "summary.json")
    cfg = read(src / "setup.json")
    require(
        summary["setup"] == sha(src / "setup.json")
        and cfg["initial"] == INITIAL
        and cfg["source"] == sources(),
        "Incorrect warm sweep",
    )
    checks = read(src / "derivatives.json")
    require(
        summary["tests"] == sha(src / "derivatives.json")
        and all(v["derivatives"]["passed"] for v in checks.values()),
        "Missing derivative checks",
    )
    require(
        len(summary["files"]) == 117 and all(sha(src / k) == v for k, v in summary["files"].items()),
        "Bad origin data",
    )
    data = np.array([read(src / f"case_{i:03}.json")["loss"] for i in range(117)])
    np.testing.assert_array_equal(np.asarray(summary["means"]), data.mean(axis=0))
    np.testing.assert_array_equal(np.asarray(summary["priority"]), data.mean(axis=1).reshape(3, 39))
    return summary


def validation(sim, p, folder, arm, n, binding):
    snapshot = save(folder / f"params_{n:03}.npz", p, arm.variant)
    meta, y, truth = sim.predict(p, sim.validation)
    require(meta["power"] == VAL, "Use 19 MW only")
    if meta["complete"]:
        validate_steps(meta["steps"], list(range(2, 81, 2)), 128)
    dest = folder / f"val_{n:03}.npz"
    save_arrays(dest, prediction=y, reference=truth)
    record = dict(**meta, update=n, snapshot=snapshot, profiles=sha(dest), binding=binding)
    write(dest.with_suffix(".json"), record)
    print(
        "VAL",
        arm.label,
        n,
        meta["score"],
        meta["metrics"].get("te_keV"),
        meta["metrics"].get("ne_1e19_m3"),
        flush=True,
    )
    return record


def step(sim, arm, schedule, index, gate, base, state):
    p, opt, weights, priority = state
    mw, t0, prob = sample(arm.sampler, schedule, priority, index)
    tic = perf_counter()
    batch = sim.draw_batch(sim.train, schedule["point"][index])
    row, jac = derivatives(sim, p, mw, t0, batch, gate, verify=index == 0)
    p, opt, weights = update(
        sim, p, opt, jac, row, gate, arm.strategy, weights, base, schedule["order"][index]
    )
    require(int(opt[1].count) == weights["iteration"] == index + 1, "Adam state invalid")
    score = row["objective"]
    r, c = TRAIN.index(mw), t0 // 2
    old = priority[r, c]
    priority = priority.copy()
    priority[r, c] = score
    row.update(update=index + 1, probability=prob, prior=float(old), seconds=perf_counter() - tic)
    return (p, opt, weights, priority), row


def train_arm(sim, warm, folder, arm, schedule, pilot, binding, stop):
    t = perf_counter()
    dest = output(folder / arm.label)
    seal(dest / "config.json", dict(arm=asdict(arm), design=binding, variant=arm.variant))
    sig = sha(dest / "config.json")
    done = dest / "done.json"
    if done.exists():
        proof = read(done)
        require(
            proof["config"] == sig and proof["history"] == sha(dest / "history.json"), "Run changed"
        )
        return
    gate = mask(arm.strategy)
    base = np.asarray(pilot["means"])

    def store(state, hist, vals):
        with writer(dest / "state.pkl") as file:
            p, opt, weights, priority = state
            pickle.dump(
                dict(
                    config=sig,
                    state=(*jax.device_get((p, opt)), weights, priority),
                    history=hist,
                    values=vals,
                ),
                file,
                protocol=5,
            )

    def restore():
        with (dest / "state.pkl").open("rb") as f:
            data = pickle.load(f)
        require(data["config"] == sig, "Wrong optimizer state")
        p, opt, weights, priority = data["state"]
        hist, vals = data["history"], data["values"]
        n = len(hist)
        validate(p, arm.variant)
        require(
            n == int(opt[1].count) == weights["iteration"] and priority.shape == (3, 39),
            "Optimizer cursor",
        )
        require([z["update"] for z in vals] == [k for k in CANDIDATES if k <= n], "Validation history")
        return (*jax.device_put((p, opt)), weights, priority), hist, vals

    if (dest / "state.pkl").exists():
        state, hist, vals = restore()
        print("RESUME", arm.label, len(hist), flush=True)
    else:
        p = initialize(warm, arm.variant)
        state = p, sim.tx.init(p), initial(), np.array(pilot["priority"])
        hist = []
        vals = [validation(sim, p, dest, arm, 0, sig)]
        store(state, hist, vals)
    for i in range(len(hist), stop):
        state, row = step(sim, arm, schedule, i, gate, base, state)
        hist.append(row)
        n = i + 1
        if n in CANDIDATES:
            validate(state[0], arm.variant)
            vals.append(validation(sim, state[0], dest, arm, n, sig))
        if n % 10 == 0 or n in (1, stop):
            store(state, hist, vals)
            print(
                "STEP",
                arm.label,
                n,
                "origin",
                row["power"],
                row["start"],
                "objective",
                row["objective"],
                "dt",
                round(row["seconds"], 3),
                "elapsed",
                round(perf_counter() - t, 1),
                flush=True,
            )
        if n == 1:
            recovered, _, _ = restore()
            for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(recovered), strict=True):
                np.testing.assert_array_equal(a, b)
            if arm.seed == SEEDS[0] and arm.sampler == "A":
                # Both paths continue from the first real Adam update. The extra replay is diagnostic.
                first, u = step(sim, arm, schedule, 1, gate, base, state)
                second, v = step(sim, arm, schedule, 1, gate, base, recovered)
                for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True):
                    np.testing.assert_array_equal(a, b)
                require(u["steps"] == v["steps"], "Restart changed solver branch")
                seal(dest / "restart.json", {"config": sig, "optimizer": True, "solver": True})
    if stop != BUDGET:
        return
    require(
        len(hist) == 120 and len(vals) == len(CANDIDATES), "All validation attempts must be recorded"
    )
    if gate is not None:
        up = np.asarray(state[0]["up"]["kernel"])
        require(np.all(up[gate == 0] == 0), "Disconnected output changed")
    write(dest / "history.json", hist)
    seal(
        done,
        dict(
            config=sig,
            history=sha(dest / "history.json"),
            state=sha(dest / "state.pkl"),
            records={f"val_{n:03}.json": sha(dest / f"val_{n:03}.json") for n in CANDIDATES},
        ),
    )
    print("FIT DONE", arm.label, "wall", round(perf_counter() - t, 1), flush=True)


def run(args):
    root, home = args.root.resolve(), args.dest.resolve()
    folder = output(home / "train")
    pilot = verify_pilot(home / "pilot")
    saved = {}
    for seed in SEEDS:
        file = folder / f"schedule_{seed}.npz"
        sched = plan(seed)
        if not file.exists():
            save_arrays(file, **sched)
        stored = load_arrays(file)
        for k in sched:
            np.testing.assert_array_equal(sched[k], stored[k])
        if seed in SEEDS[:3]:
            previous = root / ("resolved" if seed == SEEDS[0] else "resolved_" + str(seed))
            data = load_arrays(previous / "schedule.npz")
            np.testing.assert_array_equal(data["starts"], sched["A"])
            np.testing.assert_array_equal(data["point"], sched["point"])
        saved[str(seed)] = sha(file)
    with session(folder, args.backend) as (o, net, env):
        sim, warm = setup(o, net, root)
        design = dict(
            initial=INITIAL,
            source=sources(),
            trainer=sha(Path(__file__)),
            seeds=SEEDS,
            samplers=SAMPLERS,
            policies=STRATEGIES,
            power=TRAIN,
            validation=VAL,
            cap=CAP,
            updates=BUDGET,
            candidates=CANDIDATES,
            optimizer="Adam",
            rate=1e-6,
            clip=1.0,
            aux=0.1,
            schedule=saved,
            pilot=sha(home / "pilot/summary.json"),
            env=env,
            alpha=ALPHA,
            mix=MIX,
        )
        seal(folder / "design.json", design)
        sig = sha(folder / "design.json")
        for seed in args.seed:
            sched = plan(seed)
            for strategy in args.strategy:
                for sampler in args.sampler:
                    arm = Arm(sampler, strategy, seed)
                    train_arm(sim, warm, folder, arm, sched, pilot, sig, args.stop)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    cli.add_argument("--sampler", choices=SAMPLERS, nargs="+", default=SAMPLERS)
    cli.add_argument("--strategy", choices=STRATEGIES, nargs="+", default=STRATEGIES)
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--stop", type=int, default=BUDGET)
    args = cli.parse_args()
    require(1 <= args.stop <= BUDGET, "Invalid stopping point")
    dest = output(args.dest / "train")
    with exclusive(dest), monitor(args.dest, "fit", args.backend):
        run(args)
