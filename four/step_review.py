"""Verify new CPU displacement probes against the saved training arms before tabulating them."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, seal, sha
from multistep.protocol import require
from multistep.selection import validate_steps

from .design import BUDGET, CAP, SAMPLERS, SEEDS
from .freeze import dense_table
from .step_paths import (
    ARMS,
    CHANNELS,
    LOSS_EPS,
    WEIGHT_EPS,
    events,
    factors,
    source,
    spec,
    weights_check,
)


def difference(x, y):
    x, y = map(np.asarray, (x, y))
    require(x.shape == y.shape == (3,) and np.isfinite(x + y).all(), "Invalid channels")
    return float(np.max(abs(x - y)))


def measure(row, original):
    step, power, t = original["step"], original["power"], original["start"]
    require(
        (row["update"], row["power"], row["start"]) == (step, power, t),
        "Changed window",
    )
    goals = [t + 2, t + 4]
    for info in (row, original):
        validate_steps(info["steps"], goals, CAP)
    diff = events(original["steps"], row["steps"])
    pre = np.asarray(row["before"])
    require(
        pre.shape == (3,) and pre.min() > 0 and row["length"] > 0,
        "Invalid starting point",
    )
    np.testing.assert_allclose(
        row["length"], row["scaled_length"], atol=2.0e-13, rtol=5.0e-9
    )
    eps = factors(original)
    points = row["points"]
    require(
        [(p["alpha"], p["candidate"]) for p in points] == list(product(eps, ARMS)),
        "Incomplete probe plan",
    )
    gaps = [difference(pre, original["before"])]
    outcome = {
        "update": step,
        "power": power,
        "start": t,
        "expanded": len(eps) > 2,
        "original_changed": diff["time_changed"],
        "length_gap": abs(row["length"] - original["length"]),
        "coefficient_gap": difference(row["terms"], original["terms"]),
    }
    results = []
    for r in points:
        candidate = r["candidate"]
        alpha = r["alpha"]
        slope = np.array(row["slopes"][candidate])
        require(slope.shape == (3,) and np.isfinite(slope).all(), "Invalid slope")
        record = {"method": candidate, "alpha": alpha, "complete": r["complete"]}
        if r["complete"]:
            validate_steps(r["steps"], goals, CAP)
            record.update(events(row["steps"], r["steps"]))
            value = np.array(r["loss"])
            require(
                value.shape == (3,) and np.isfinite(value).all() and value.min() >= 0,
                "Invalid loss",
            )
            record["calls"] = sum(s["accepted"] for s in r["steps"])
            record["inner"] = sum(sum(s["inner"]) for s in r["steps"])
            record["outer"] = sum(sum(s["outer"]) for s in r["steps"])
            for j, key in enumerate(CHANNELS):
                record[key + "_old"] = pre[j]
                record[key + "_change"] = value[j] / pre[j] - 1.0
                record[key + "_linear"] = alpha * slope[j] / pre[j]
                record[key + "_loss"] = value[j]
            if alpha == 1.0:
                other = original[
                    "after_projection" if candidate == "projected" else "after_length"
                ]
                gaps.append(difference(value, other))
        results.append(record)
    outcome.update(loss_gap=max(gaps), matched=len(gaps) == 3 and max(gaps) <= LOSS_EPS)
    return [{**outcome, **rec} for rec in results]


def summarize(rows):
    """Stratify observed losses before assigning any interpretation to step changes."""
    output = []
    for scale, name in product((1.0, 0.5), ARMS):
        trials = [r for r in rows if r["method"] == name and r["alpha"] == scale]
        for event in ("all", "gt1", "gt10", "predicted_up", "predicted_down"):
            ok = [r for r in trials if r["complete"]]
            if event.startswith("gt"):
                ok = [r for r in ok if r["te_change"] > int(event[2:]) / 100]
            if event == "predicted_up":
                ok = [r for r in ok if r["te_linear"] > 1e-10]
            if event == "predicted_down":
                ok = [r for r in ok if r["te_linear"] < -1e-10]
            record = {
                "method": name,
                "alpha": scale,
                "event": event,
                "trials": len(trials),
                "failed": sum(not r["complete"] for r in trials),
                "count": len(ok),
            }
            if ok:
                record.update(
                    grid=sum(r["time_changed"] for r in ok),
                    count_changed=sum(r["steps_changed"] for r in ok),
                    outer=sum(r["outer_changed"] for r in ok),
                    only_inner=sum(
                        r["inner_changed"]
                        and not r["time_changed"]
                        and not r["outer_changed"]
                        for r in ok
                    ),
                    stable=sum(
                        not r["time_changed"]
                        and not r["outer_changed"]
                        and not r["inner_changed"]
                        for r in ok
                    ),
                    recovered=sum(r["matched"] for r in ok),
                    max_increase=max(r["te_change"] for r in ok),
                    minimum=min(r["te_change"] for r in ok),
                )
            output.append(record)
    return output


def weights(path):
    values = {}
    for key, v in load_arrays(path).items():
        layer, name = key.split(".")
        values.setdefault(layer, {})[name] = v
    return values


def run(base, dest, seeds, samplers):
    products = {}
    runs = []
    rows = []
    for seed in seeds:
        job = base / "step_paths" / str(seed)
        plan = read(job / "setup.json")
        require(
            plan["env"]["backend"] == "cpu"
            and plan["env"]["x64"]
            and plan["plan"] == spec(base, seed),
            "Mismatched replay",
        )
        for a in samplers:
            origin, _, trace, target = source(base, a, seed)
            path = job / a
            done = read(path / "done.json")
            require(
                done["config"] == {"setup": sha(job / "setup.json"), "source": origin}
                and done["history"] == sha(path / "trace.json")
                and done["snapshot"]
                == {
                    "file": "params.npz",
                    "variant": "mlp",
                    "sha256": sha(path / "params.npz"),
                },
                "Missing replay files",
            )
            w = weights_check(target, weights(path / "params.npz"))
            require(w == done["parameter_gap"], "Stale parameter check")
            trials = read(path / "trace.json")
            require(len(trials) == len(trace) == BUDGET, "Bad replay length")
            block = [
                r
                for new, old in zip(trials, trace, strict=True)
                for r in measure(new, old)
            ]
            meta = {"sampler": a, "seed": seed}
            gap = max(q["loss_gap"] for q in block)
            matched = w <= WEIGHT_EPS and all(q["matched"] for q in block)
            rows.extend({**meta, "reproduced": matched, **r} for r in block)
            runs.append(
                {
                    **meta,
                    "reproduced": matched,
                    "parameter_gap": w,
                    "max_loss_gap": gap,
                    "max_length_gap": max(q["length_gap"] for q in block),
                    "max_term_gap": max(q["coefficient_gap"] for q in block),
                    "original_grid_changes": len(
                        {q["update"] for q in block if q["original_changed"]}
                    ),
                    "expanded": len({q["update"] for q in block if q["expanded"]}),
                    "trials": len(block),
                    "failed": sum(not q["complete"] for q in block),
                }
            )
            products[origin["arm"]] = sha(path / "done.json")
    tables = {"replay": runs, "paths": rows, "summary": summarize(rows)}
    if not all(r["reproduced"] for r in runs):
        tables["matched"] = summarize([r for r in rows if r["reproduced"]])
    for name, table in tables.items():
        dense_table(dest / (name + ".csv"), table)
    seal(
        dest / "receipt.json",
        {
            "code": sha(Path(__file__)),
            "inputs": products,
            "seeds": seeds,
            "samplers": samplers,
            "checks": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )
    print(
        "matched",
        sum(r["reproduced"] for r in runs),
        "of",
        len(runs),
        "trials",
        len(rows),
        "failures",
        sum(r["failed"] for r in runs),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--sampler", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    args = cli.parse_args()
    require(
        len(set(args.seed)) == len(args.seed)
        and len(set(args.sampler)) == len(args.sampler),
        "Repeated group",
    )
    run(args.base, output(args.dest), args.seed, args.sampler)
