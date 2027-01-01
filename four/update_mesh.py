"""Re-create the actual parameters of selected Adam proposals, then change the time grids."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, output, read, seal, sha
from multistep.protocol import TRAIN, require

from . import step_paths
from .audit import design, history
from .design import BUDGET, SAMPLERS, SEEDS, Arm
from .project import change, project
from .shared_mesh import CANDIDATES, CAPS, run


def marked(row):
    prior = row["before"][1]
    return row["after_projection"][1] / prior - 1 > 0.01 or row["after_length"][1] / prior - 1 > 0.1


def sources(base, seed):
    root = base / "step_paths" / str(seed)
    spec = read(root / "setup.json")
    require(
        spec["env"]["backend"] == "cpu" and spec["plan"] == step_paths.spec(base, seed),
        "Unmatched line experiment",
    )
    work = {}
    digest = sha(root / "setup.json")
    evidence = {}
    for sampler in SAMPLERS:
        d = root / sampler
        origin, teacher, trace, _ = step_paths.source(base, sampler, seed)
        done = read(d / "done.json")
        require(
            done["config"] == {"setup": digest, "source": origin}
            and done["history"] == sha(d / "trace.json"),
            "Unbound training history",
        )
        evidence[sampler] = sha(d / "done.json")
        take = [v["step"] for v in trace if marked(v)]
        if take:
            work[sampler] = (take, teacher, trace, d)
    receipt = {
        "version": {
            k: sha(ROOT / f"four/{k}.py")
            for k in ("shared_mesh", "update_mesh", "joint_steps", "forecast", "step_paths")
        },
        "protocol": sha(ROOT / "four/UPDATE_MESH.zh-CN.md"),
        "seed": seed,
        "control": digest,
        "records": evidence,
        "selected": {k: v[0] for k, v in work.items()},
        "env": spec["env"],
    }
    return receipt, work


def experiment(sim, step, parameters, mw, start):
    from .forecast import as_state
    from .tasks import PLAN, TWO

    require(mw in TRAIN and start >= 2, "Unexpected restart")
    bank, _, indices, resets, wt, _ = sim.arguments(mw, start, PLAN, TWO)
    np.testing.assert_array_equal(wt[:2], [0.5, 0.5])
    require(
        wt[2:].sum() == 0 and list(resets[:2]) == [True, False] and indices[1] == indices[0] + 1,
        "Not an uninterrupted two-step window",
    )
    first = as_state(sim.structure.unflatten([a[indices[0]] for a in bank[0]]))
    require(first.t == start, "Wrong initial time")
    functions = [step(p, mw) for p in parameters]
    trials = {}
    for tag, cap in CAPS.items():
        groups = [[fn] for fn in functions] if tag == "independent" else [functions]
        trials[tag] = [run(first, batch, cap) for batch in groups]
    return trials


def reconstruct(sim, step, initial, adjust, sequence, data, root, signature):
    from qlk711.network import save

    from .adam_control import info
    from .tasks import derivatives

    take, _, trace, folder = data
    cpu = read(folder / "trace.json")
    require(len(cpu) == len(trace) == BUDGET, "Incomplete CPU replay")
    p = initial
    opt = sim.tx.init(p)
    history_rows = []
    for i, original in enumerate(trace[: max(take)]):
        r = cpu[i]
        mw, t = original["power"], original["start"]
        require((i + 1, mw, t) == (r["update"], r["power"], r["start"]), "Unpaired origin")
        batch = sim.draw_batch(sim.train, sequence["point"][i])
        rec, (jac, g, gl) = derivatives(sim, p, mw, t, batch, verify=i == 0)
        proposal, opt, norm, *_ = sim.apply(p, opt, g, gl, np.float64(1.0e-6))
        gram = np.asarray(rec["full"])
        b, length, _ = info(p, proposal, jac, gram)
        a, ratio = project(gram[:3, :3], b[:3], length)
        require(
            ratio > 1.0e-9 and np.isfinite(norm) and int(opt[1].count) == i + 1,
            "Bad update",
        )
        projected, scaled = adjust(p, proposal, jac, a, np.float64((ratio * length) / length))
        np.testing.assert_allclose(rec["loss"], r["before"], rtol=0, atol=step_paths.LOSS_EPS)
        np.testing.assert_allclose(a, r["terms"], atol=1.0e-9, rtol=1.0e-7)
        np.testing.assert_allclose(ratio * length, r["length"], atol=2.0e-13, rtol=5.0e-9)
        require(not step_paths.events(r["steps"], rec["steps"])["time_changed"], "Different CPU steps")
        item = {
            "update": i + 1,
            "power": mw,
            "start": t,
            "steps": rec["steps"],
            "before": rec["loss"],
            "terms": a.tolist(),
            "length": ratio * length,
        }
        if i + 1 in take:
            d = output(root / str(i + 1))
            params = (p, projected, scaled)
            weights = {
                key: save(d / (key + ".npz"), param, "mlp")
                for key, param in zip(CANDIDATES, params, strict=True)
            }
            fp = d / "outcome.json"
            meta = {"setup": signature, "origin": item, "weights": weights}
            if not fp.exists():
                trials = experiment(sim, step, params, mw, t)
                seal(fp, {"input": meta, "trials": trials})
            require(read(fp)["input"] == meta, "Changed trial")
            item["output"] = sha(fp)
            print("COMPARE", root.name, i + 1, mw, t, flush=True)
        history_rows.append(item)
        p = projected
    seal(root / "history.json", history_rows)
    seal(root / "done.json", {"setup": signature, "trace": sha(root / "history.json")})


def execute(old, base, seed):
    from qlk711.physics import session

    from .joint_steps import stepper
    from .pilot import setup

    spec, study = sources(base, seed)
    pilot, _, seqs = design(base)
    root = output(base / "update_mesh" / str(seed))
    with exclusive(root), session(root, "cpu") as (o, net, env):
        require(env == spec["env"], "Need the CPU replay environment")
        seal(root / "setup.json", spec)
        signature = sha(root / "setup.json")
        sim, warm = setup(o, net, old)
        step = stepper(sim)
        adjust = change()
        for a, data in study.items():
            history(pilot, Arm(a, "mean", seed), seqs[seed], data[1])
            folder = output(root / a)
            if (folder / "done.json").exists():
                require(
                    read(folder / "done.json")
                    == {"setup": signature, "trace": sha(folder / "history.json")},
                    "Invalid replay receipt",
                )
                continue
            print("RESTORE", seed, a, data[0], flush=True)
            reconstruct(sim, step, warm, adjust, seqs[seed], data, folder, signature)
        seal(
            root / "complete.json",
            {"setup": signature, "records": {a: sha(root / a / "done.json") for a in study}},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = cli.parse_args()
    execute(args.old, args.base.resolve(), args.seed)
