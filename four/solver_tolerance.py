"""Replay saved proposals across three Newton stopping tolerances without retraining."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.metrics import FIELDS
from multistep.protocol import TRAIN, require

from . import mesh_effects
from .freeze import dense_table
from .shared_mesh import CANDIDATES, checked, losses, run
from .step_paths import LOSS_EPS

ORDERS = (5, 6, 7)
PROBES = {
    (20261210, "E", 3),
    (20261311, "C", 1),
    (20261311, "D", 101),
    (20261311, "U", 13),
    (20261311, "A", 47),
    (20261614, "U", 88),
}
CHANNELS = ("ti", "te", "ne")
RULES = ("independent", "common")


def origin(row):
    return int(row["seed"]), row["sampler"], int(row["update"])


def steps(identity):
    return range(8) if identity in PROBES else range(1)


def load_study(base, mesh):
    recipe = read(mesh / "receipt.json")
    files = {mw: REF / f"{mw}MW/reference_2s.npz" for mw in TRAIN}
    cfg = EX / "checks/training_windows.json"
    require(
        recipe["code"] == sha(Path(mesh_effects.__file__))
        and recipe["tables"]["events"] == sha(mesh / "events.csv")
        and recipe["training"] == verify_inputs([cfg, *files.values()]),
        "Unverified mesh study",
    )
    table = {}
    with (mesh / "events.csv").open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["direction"] == "projected" and row["scheme"] == "independent":
                key = origin(row)
                require(
                    key not in table and row["recovered"] == row["complete"] == "True",
                    "Duplicate or failed origin",
                )
                table[key] = row
    stable = {
        k
        for k, v in table.items()
        if float(v["original_rise"]) > 0.01 and v["grid_change"] == "False"
    }
    require(
        len(table) == 53 and len(stable) == 4 and stable <= PROBES <= table.keys(),
        "Changed subset",
    )
    study = {}
    for seed, sampler, i in sorted(table):
        root = base / "update_mesh" / str(seed)
        path = root / sampler
        old = base / "step_paths" / str(seed) / sampler
        complete = read(root / "complete.json")
        require(
            recipe["input"][str(seed)] == sha(root / "complete.json")
            and sha(root / "setup.json") == complete["setup"]
            and complete["records"][sampler] == sha(path / "done.json")
            and read(path / "done.json")
            == {"setup": complete["setup"], "trace": sha(path / "history.json")}
            and read(root / "setup.json")["records"][sampler] == sha(old / "done.json")
            and read(old / "done.json")["history"] == sha(old / "trace.json"),
            "Different history",
        )
        before = read(path / "history.json")[i - 1]
        trace = read(old / "trace.json")[i - 1]
        slot = path / str(i)
        data = read(slot / "outcome.json")["input"]
        key = seed, sampler, i
        entry = table[key]
        require(
            sha(slot / "outcome.json") == before["output"]
            and data["setup"] == complete["setup"]
            and data["origin"] == {k: v for k, v in before.items() if k != "output"}
            and (int(entry["power"]), int(entry["start"]), i)
            == (before["power"], before["start"], before["update"])
            == (trace["power"], trace["start"], trace["update"]),
            "Unpaired proposal",
        )
        mesh_effects.check_weights(slot, data["weights"], before["length"])
        if key in PROBES - stable:
            last = next(
                r
                for r in trace["points"]
                if r["candidate"] == "projected" and r["alpha"] == 1 / 128
            )
            require(
                float(entry["original_rise"]) > 0.1
                and last["loss"][1] > 1.1 * trace["before"][1],
                "Missing small-step event",
            )
        study[key] = (slot, data, trace, float(entry["original_rise"]))
    weight, scale = (np.array(read(cfg)[k]) for k in ("weight", "scales"))
    target = {
        mw: np.stack([z[k] for k in FIELDS], axis=-1)
        for mw, file in files.items()
        for z in [load_arrays(file)]
    }
    return study, weight, scale, target


def binding(mesh, order):
    require(order in ORDERS, "Unplanned tolerance")
    files = [
        "four/solver_tolerance.py",
        "four/SOLVER_TOLERANCE.zh-CN.md",
        "four/shared_mesh.py",
        "four/joint_steps.py",
        "four/forecast.py",
        "qlk711/config.py",
        "qlk711/physics.py",
        "qlk711/network.py",
    ]
    return {
        "order": order,
        "tolerance": 10.0 ** (-order),
        "mesh": sha(mesh / "receipt.json"),
        "files": {k: sha(ROOT / k) for k in files},
    }


def tag(key, j):
    return "-".join(map(str, (*key, j))) + ".json"


def run_group(state, functions):
    return {
        "independent": [run(state, [f], 2.0) for f in functions],
        "common": [run(state, functions, 2.0)],
    }


def solve(base, mesh, dest, order):
    import jax
    import jax.numpy as jnp

    from qlk711.network import load
    from qlk711.physics import Physics, session

    from .forecast import as_state
    from .joint_steps import stepper

    study, _, _, _ = load_study(base, mesh)
    target = output(dest / f"e{order}")
    plan = binding(mesh, order)
    with exclusive(target), session(target, "cpu") as (o, net, env):
        sim = Physics(o, net, tol=plan["tolerance"])
        for t in [0.0, 12.0, 78.0]:
            solver = sim.base(t).solver
            np.testing.assert_allclose(
                [solver.residual_tol, solver.residual_coarse_tol],
                plan["tolerance"],
                rtol=1.0e-12,
                atol=0,
            )
        seal(target / "setup.json", {"design": plan, "env": env})
        sig = sha(target / "setup.json")
        step = stepper(sim)
        results = {}
        for key, (slot, data, _, _) in study.items():
            rec = data["origin"]
            mw = rec["power"]
            sol = sim.refs[mw]
            pair = tuple(sol[k][rec["start"] // 2] for k in ("states", "posts"))
            first = as_state(jax.tree.map(jnp.asarray, pair))
            require(first.t == rec["start"], "Wrong start")
            original = [load(slot, data["weights"][k]) for k in CANDIDATES]
            for j in steps(key):
                fp = target / tag(key, j)
                meta = {
                    "setup": sig,
                    "source": sha(slot / "outcome.json"),
                    "alpha": 2.0 ** (-j),
                }
                if not fp.exists():
                    params = original
                    if j:

                        def mix(x, y, alpha=meta["alpha"]):
                            return x + alpha * (y - x)

                        params = [
                            original[0],
                            *(jax.tree.map(mix, original[0], p) for p in original[1:]),
                        ]
                    trials = run_group(first, [step(p, mw) for p in params])
                    seal(fp, {"input": meta, "trials": trials})
                require(read(fp)["input"] == meta, "Different input")
                results[fp.name] = sha(fp)
            print("TOL", order, len(results), *key, flush=True)
        require(len(results) == 95, "Missing proposals")
        seal(target / "done.json", {"setup": sig, "results": results})


def evaluate(bundle, start, truth, weight, scale, rule):
    independent = rule == "independent"
    require(
        rule in RULES and len(bundle) == (3 if independent else 1), "Unexpected group"
    )
    trials = [checked(r, start, 1 if independent else 3, 2.0) for r in bundle]
    count = sum(len(t["calls"]) for r in bundle for t in r["trials"])
    reject = sum(t.get("accepted") is False for r in bundle for t in r["trials"])
    if any(x is None for x in trials):
        return (
            {
                "complete": False,
                "calls": count,
                "retries": reject,
                "reason": " / ".join(r["reason"] for r in bundle if not r["ok"]),
            },
            None,
            None,
        )
    z = np.concatenate([v[0] for v in trials], axis=1)
    actual = [t for x in trials for t in x[1].T]
    values = losses(z, truth, weight, scale)
    row = {"complete": True, "calls": count, "retries": reject}
    decisions = []
    for group in bundle:
        seen = np.array([t["calls"] for t in group["trials"] if t["accepted"]])
        decisions.extend(seen.transpose(1, 0, 2))
    for i, key in enumerate(CANDIDATES):
        row[key + "_count"] = len(actual[i])
        row[key + "_inner"] = int(decisions[i][:, 1].sum())
        row[key + "_outer"] = int(decisions[i][:, 2].sum())
        row[key + "_same_time"] = mesh_effects.agree(actual[i], actual[0])
        row[key + "_same_iterations"] = np.array_equal(
            decisions[i][:, 1:], decisions[0][:, 1:]
        )
        require(independent or row[key + "_same_time"], "Broken time match")
        for j, f in enumerate(CHANNELS):
            row[key + "_" + f] = float(values[i, j])
        if i:
            row[key + "_rise"] = float(values[i, 1] / values[0, 1] - 1)
            row[key + "_delta"] = float(values[i, 1] - values[0, 1])
    return row, values, actual


def original_check(trace, alpha, values, actual):
    chosen = [r for r in trace["points"] if r["alpha"] == alpha]
    require(
        [r["candidate"] for r in chosen] == list(CANDIDATES[1:])
        and all(r["complete"] for r in chosen),
        "Wrong CPU sequence",
    )
    before = np.array([trace["before"], *(r["loss"] for r in chosen)])
    dt = [trace["steps"], *(r["steps"] for r in chosen)]
    same = all(
        mesh_effects.agree(x, mesh_effects.times(trace["start"], y))
        for x, y in zip(actual, dt, strict=True)
    )
    gap = float(abs(values - before).max())
    return {
        "reproduced": same and gap <= LOSS_EPS,
        "grid_replay": same,
        "max_loss_gap": gap,
    }


def summary(base, mesh, dest):
    study, weight, scale, reference = load_study(base, mesh)
    records = []
    inputs = {}
    previous = None
    for order in ORDERS:
        loc = dest / f"e{order}"
        spec = read(loc / "setup.json")
        done = read(loc / "done.json")
        require(
            spec["design"] == binding(mesh, order)
            and sha(loc / "setup.json") == done["setup"]
            and spec["env"]["backend"] == "cpu"
            and (previous is None or previous == spec["env"]),
            "Solver or environment changed",
        )
        previous = spec["env"]
        inputs[loc.name] = sha(loc / "done.json")
        files = done["results"]
        require(
            set(files) == {tag(k, j) for k in study for j in steps(k)},
            "Incomplete replay",
        )
        for key, (slot, data, trace, tagged) in study.items():
            m = data["origin"]
            start = m["start"]
            mw = m["power"]
            truth = reference[mw][start // 2 + 1 : start // 2 + 3]
            for j in steps(key):
                alpha = 2.0 ** (-j)
                fp = loc / tag(key, j)
                result = read(fp)
                require(
                    sha(fp) == files[fp.name]
                    and result["input"]
                    == {
                        "setup": done["setup"],
                        "source": sha(slot / "outcome.json"),
                        "alpha": alpha,
                    }
                    and set(result["trials"]) == set(RULES),
                    "Changed results",
                )
                for rule in RULES:
                    row, v, actual = evaluate(
                        result["trials"][rule], start, truth, weight, scale, rule
                    )
                    if order == 5 and rule == "independent" and v is not None:
                        row.update(original_check(trace, alpha, v, actual))
                    records.append(
                        {
                            "seed": key[0],
                            "sampler": key[1],
                            "update": key[2],
                            "power": mw,
                            "start": start,
                            "original_rise": tagged,
                            "probe": key in PROBES,
                            "order": order,
                            "scheme": rule,
                            "alpha": alpha,
                            **row,
                        }
                    )
    require(len(records) == 570, "Missing rows")
    result = output(dest / "summary")
    with exclusive(result):
        dense_table(result / "outcomes.csv", records)
        seal(
            result / "receipt.json",
            {
                "code": sha(Path(__file__)),
                "mesh": sha(mesh / "receipt.json"),
                "inputs": inputs,
                "table": sha(result / "outcomes.csv"),
            },
        )
    print("replayed", sum(bool(r.get("reproduced")) for r in records), "of 95")
    for order in ORDERS:
        for rule in RULES:
            rows = [
                r
                for r in records
                if r["order"] == order
                and r["scheme"] == rule
                and r["alpha"] == 1
                and r["original_rise"] > 0.01
            ]
            require(len(rows) == 47, "Wrong conditional sample")
            valid = [r for r in rows if r["complete"]]
            print(
                "CHECK",
                order,
                rule,
                len(valid),
                sum(r["projected_rise"] > 0.01 for r in valid),
                sum(r["projected_rise"] > 0.1 for r in valid),
                sum(not r["projected_same_time"] for r in valid),
                sum(r["calls"] for r in valid),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "mesh", "dest"):
        parser.add_argument(k, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--order", choices=ORDERS, type=int)
    group.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    folder = output(args.dest)
    if args.summary:
        summary(args.base.resolve(), args.mesh.resolve(), folder)
    else:
        solve(args.base.resolve(), args.mesh.resolve(), folder, args.order)
