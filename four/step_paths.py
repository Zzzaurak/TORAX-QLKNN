"""Observe actual steps along fixed Adam proposals without changing the training trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha, write
from multistep.protocol import require
from multistep.selection import validate_steps

from . import adam_device
from .audit import design, history
from .design import BUDGET, CAP, SAMPLERS, SEEDS, Arm
from .project import change, project

ARMS = ("projected", "scaled")
CHANNELS = ("ti", "te", "ne")
GRID_EPS = 1.0e-10
LOSS_EPS = 1.0e-10
WEIGHT_EPS = 1.0e-7


def factors(row):
    before = np.asarray(row["before"])
    require(
        before.shape == (3,) and np.isfinite(before).all() and before.min() > 0,
        "Invalid loss",
    )
    changes = []
    for k in ("after_projection", "after_length"):
        d = np.asarray(row[k])
        require(
            d.shape == (3,) and np.isfinite(d).all() and d.min() >= 0,
            "Missing prior proposal",
        )
        changes.append(np.max(d / before - 1))
    return [
        2.0 ** (-i) for i in range(8 if changes[0] > 0.01 or changes[1] > 0.1 else 2)
    ]


def events(left, right):
    """Judge timing with a tolerance. Keep iteration-count changes separate."""
    require(len(left) == len(right) == 2, "Expected a two-segment trial")
    require(
        [s["goal"] for s in left] == [s["goal"] for s in right],
        "Different terminal times",
    )
    same = all(a["accepted"] == b["accepted"] for a, b in zip(left, right, strict=True))
    gap = (
        max(
            float(np.max(abs(np.subtract(a["dt"], b["dt"]))))
            for a, b in zip(left, right, strict=True)
        )
        if same
        else None
    )
    return {
        "steps_changed": not same,
        "time_changed": not same or gap > GRID_EPS,
        "dt_gap": gap,
        "inner_changed": any(
            a["inner"] != b["inner"] for a, b in zip(left, right, strict=True)
        ),
        "outer_changed": any(
            a["outer"] != b["outer"] for a, b in zip(left, right, strict=True)
        ),
        "sawtooth_changed": any(
            a["sawtooth"] != b["sawtooth"] for a, b in zip(left, right, strict=True)
        ),
    }


def source(base, sampler, seed):
    key = f"{sampler}-projected-{seed}"
    parent = adam_device.source(base, seed)
    arm = base / "train" / Arm(sampler, "mean", seed).label
    cfg = read(parent / key / "setup.json")
    require(
        cfg
        == {
            "original": sha(arm / "done.json"),
            "arm": key,
            "plan": sha(parent / "setup.json"),
            "length_from": None,
        },
        "Original projection record changed",
    )
    trial = parent / key
    done = read(trial / "done.json")
    snap = done["snapshot"]
    target = trial / snap["file"]
    require(
        sha(arm / "history.json") == read(arm / "done.json")["history"]
        and done["config"] == sha(trial / "setup.json")
        and done["history"] == sha(trial / "history.json")
        and sha(target) == snap["sha256"]
        and snap["variant"] == "mlp",
        "Unverified original control",
    )
    trace = read(trial / "history.json")
    teacher = read(arm / "history.json")
    require(len(teacher) == len(trace) == BUDGET, "Expected 120 updates")
    for i, (p, z) in enumerate(zip(teacher, trace, strict=True)):
        require(
            (z["step"], z["power"], z["start"]) == (i + 1, p["power"], p["start"]),
            "Unmatched training window",
        )
        factors(z)
    return (
        {
            "teacher": sha(arm / "done.json"),
            "original": sha(trial / "done.json"),
            "setup": cfg["plan"],
            "arm": key,
            "sampler": sampler,
            "seed": seed,
        },
        teacher,
        trace,
        target,
    )


def spec(base, seed):
    code = {
        k: sha(ROOT / "four" / (k + ".py"))
        for k in (
            "step_paths",
            "adam_control",
            "adam_device",
            "project",
            "tasks",
            "pilot",
            "audit",
            "design",
        )
    }
    return {
        "seed": seed,
        "design": sha(base / "train/design.json"),
        "cpu_order": adam_device.proof(base),
        "version": code,
        "protocol": sha(ROOT / "four/STEP_PATHS.zh-CN.md"),
        "caps": CAP,
        "training": "projected",
        "budget": BUDGET,
    }


def trial(sim, parameters, args, goals):
    from qlk711.rollout import unpack

    value, (evidence, vec) = sim.value(parameters, *args)
    steps, _ = unpack(evidence, goals, sim.cap)
    if (
        not all(s["ok"] for s in steps)
        or not np.isfinite(value)
        or not np.isfinite(vec).all()
    ):
        return {
            "complete": False,
            "reason": "nonfinite objective or solver failure",
            "segments_ok": [bool(s["ok"]) for s in steps],
        }
    validate_steps(steps, goals, sim.cap)
    return {"complete": True, "steps": steps, "loss": np.asarray(vec).tolist()}


def replay(sim, initial, adjust, partial, origin, sequence, folder):
    """Use only the full projected step to advance the optimizer."""
    from .adam_control import info
    from .tasks import PLAN, TWO, derivatives

    p = initial
    opt = sim.tx.init(p)
    rows = []
    start = perf_counter()
    for i, r in enumerate(origin):
        mw = r["power"]
        t = r["start"]
        batch = sim.draw_batch(sim.train, sequence["point"][i])
        record, (jac, g, gl) = derivatives(sim, p, mw, t, batch, verify=i == 0)
        proposal, opt, norm, *_ = sim.apply(p, opt, g, gl, np.float64(1.0e-6))
        gram = np.asarray(record["full"])
        b, length, _ = info(p, proposal, jac, gram)
        a, ratio = project(gram[:3, :3], b[:3], length)
        require(
            ratio > 1.0e-9 and np.isfinite(norm) and int(opt[1].count) == i + 1,
            "Invalid Adam proposal",
        )
        projected, scaled = adjust(
            p, proposal, jac, a, np.float64((ratio * length) / length)
        )
        dots, actual, cosine = info(p, projected, jac, gram)
        control, other, _ = info(p, scaled, jac, gram)
        require(min(cosine[:3]) >= -1.0e-8, "Projection failed")
        np.testing.assert_allclose(
            [actual, other], ratio * length, atol=2.0e-13, rtol=5.0e-9
        )
        entry = {
            "update": i + 1,
            "power": mw,
            "start": t,
            "length": actual,
            "scaled_length": other,
            "terms": a.tolist(),
            "steps": record["steps"],
            "before": record["loss"],
            "slopes": {
                "projected": (-dots[:3]).tolist(),
                "scaled": (-control[:3]).tolist(),
            },
            "points": [],
        }
        inputs = sim.arguments(mw, t, PLAN, TWO)
        for alpha in factors(r):
            for name, after in zip(ARMS, (projected, scaled), strict=True):
                params = after if alpha == 1 else partial(p, after, np.float64(alpha))
                obs = trial(sim, params, inputs, [t + 2, t + 4])
                entry["points"].append({"alpha": alpha, "candidate": name, **obs})
                if alpha == 1 and name == "projected" and not obs["complete"]:
                    write(folder / "failure.json", {"prior": rows, "failed": entry})
                    raise ArithmeticError(
                        "Replay cannot continue an unsuccessful trajectory"
                    )
        rows.append(entry)
        p = projected
        if i == 0 or (i + 1) % 20 == 0:
            print(
                "LINE",
                i + 1,
                mw,
                t,
                len(entry["points"]),
                round(perf_counter() - start, 1),
                flush=True,
            )
    return p, rows


def weights_check(path, model):
    x = load_arrays(path)
    y = {
        f"{layer}.{key}": np.asarray(v)
        for layer, items in model.items()
        for key, v in items.items()
    }
    require(x.keys() == y.keys(), "Incompatible snapshots")
    peak = 0.0
    for key in x:
        require(
            x[key].shape == y[key].shape and np.isfinite(y[key]).all(),
            "Invalid parameter",
        )
        peak = max(peak, float(np.max(abs(x[key] - y[key]))))
    return peak


def run(old, base, seed, samplers):
    import jax

    from qlk711.network import save
    from qlk711.physics import session

    from .pilot import setup

    pilot, digest, schedules = design(base)
    dest = output(base / "step_paths" / str(seed))
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        plan = spec(base, seed)
        require(
            plan["design"] == digest and env["backend"] == "cpu", "Unexpected control"
        )
        seal(dest / "setup.json", {"plan": plan, "env": env})
        sig = sha(dest / "setup.json")
        sim, warm = setup(o, net, old)
        seq = schedules[seed]
        adjust = change()

        @jax.jit
        def partial(p, after, alpha):
            return jax.tree.map(lambda x, y: x + alpha * (y - x), p, after)

        for sampler in samplers:
            meta, teacher, source_rows, target = source(base, sampler, seed)
            history(pilot, Arm(sampler, "mean", seed), seq, teacher)
            folder = output(dest / sampler)
            file = folder / "done.json"
            proof = {"setup": sig, "source": meta}
            if file.exists():
                old_record = read(file)
                require(
                    old_record["config"] == proof
                    and old_record["history"] == sha(folder / "trace.json")
                    and old_record["snapshot"]["sha256"] == sha(folder / "params.npz"),
                    "Changed replay",
                )
                continue
            print("REPLAY", meta["arm"], flush=True)
            p, trace = replay(sim, warm, adjust, partial, source_rows, seq, folder)
            gap = weights_check(target, p)
            snap = save(folder / "params.npz", p, "mlp")
            write(folder / "trace.json", trace)
            seal(
                file,
                {
                    "config": proof,
                    "history": sha(folder / "trace.json"),
                    "parameter_gap": gap,
                    "snapshot": snap,
                },
            )
            print("REPLAY END", meta["arm"], gap, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("--seed", required=True, type=int, choices=SEEDS)
    cli.add_argument("--sampler", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    args = cli.parse_args()
    require(len(set(args.sampler)) == len(args.sampler), "Repeated arm")
    run(args.old, args.base, args.seed, args.sampler)
