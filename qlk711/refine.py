"""Separate joint-training continuation. Choose one 19 MW rule over three schedules.

Keep the first test and all its decisions unchanged. Train four fixed arms
from the validation-selected continuation. The independent test subcommand requires a sealed
list of choices. Results remain exploratory because the scenarios have been seen.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import numpy as np

from multistep.archive import cross_check, reference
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
)
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import CANDIDATES, SEED, TEST, TIMES, UPDATES, VAL, require
from multistep.resources import monitor
from multistep.selection import validate_steps

from . import anneal
from .audit import decompose
from .catalog import check_validation, validation_reference
from .checks import acceptance
from .fit import FIT_FILES, Run, inspect_arm
from .flux import training
from .longfit import RESOLVED
from .network import load, save
from .physics import Physics, session
from .protocol import method, schedule711
from .resolved import ExtendedArm
from .rollout import Simulator
from .study import SEEDS
from .warm import code_hashes

SCHEDULES = (SEED, *SEEDS)
FILES = (*anneal.FILES, *FIT_FILES, "resolved", "study", "refine")


def arms():
    def focused(key, k, lr):
        return ExtendedArm(
            key, method(f"multi{k}"), init="guarded", te_weight=4.0, lr=lr, start_bias=24
        )

    return [
        ExtendedArm("plain2", method("multi2"), init="guarded"),
        focused("focus2", 2, 3e-6),
        focused("focus8", 8, 3e-6),
        focused("fast8", 8, 1e-5),
    ]


def paired_choice(records, limit):
    """Require all three validation trajectories at the *same* training update."""
    rows = []
    for arm in arms():
        for i in CANDIDATES:
            group = [records[seed, arm.key, i] for seed in SCHEDULES]
            require(
                all(r["power"] == VAL and r["update"] == i for r in group), "Not a paired validation"
            )
            valid = all(r["complete"] and r["end_s"] == 80 for r in group)
            scores = [r["score"] for r in group]
            te = [r["metrics"].get("te_keV") for r in group]
            if valid:
                require(np.isfinite(scores).all() and np.isfinite(te).all(), "Invalid validation value")
            rows.append(
                {
                    "arm": arm.key,
                    "update": i,
                    "eligible": valid and max(scores) <= limit,
                    "te_mean": float(np.mean(te)) if valid else None,
                    "score": float(np.mean(scores)) if valid else None,
                    "worst": max(scores) if valid else None,
                    "te1": te[0],
                    "te2": te[1],
                    "te3": te[2],
                }
            )
    rank = lambda r: (r["te_mean"], r["score"], r["update"], r["arm"])
    best = {}
    for arm in arms():
        feasible = [r for r in rows if r["eligible"] and r["arm"] == arm.key]
        require(feasible, "No joint candidate for " + arm.key)
        best[arm.key] = min(feasible, key=rank)
    return rows, best, min(best.values(), key=rank)


def entry(folder, home, rec):
    require(rec["power"] == VAL and rec["complete"], "Use complete validation only")
    return {
        "directory": str(folder.relative_to(home)),
        "validation": rec["metrics"],
        "updates": rec.get("update", rec.get("updates")),
        "snapshot": rec["snapshot"],
    }


def fit(root, dest, backend):
    point = root / "extended/point"
    local = anneal.check(root, point)
    base = read(point / (local["chosen"] + ".json"))
    train, val, _ = training(root / "data")
    target = validation_reference()
    with session(dest, backend) as (o, net, env):
        initial = load(point, base["snapshot"])
        design = {
            "exploratory": True,
            "env": env,
            "catalog": sha(root / "catalog.json"),
            "source": code_hashes(FILES),
            "arms": [a.as_dict() for a in arms()],
            "orders": list(SCHEDULES),
            "dt": RESOLVED,
            "cap": 32,
            "init": base["snapshot"],
            "local": sha(point / "lock.json"),
            "limit": read(point / "paired_24_raw.json")["score"],
            "updates": UPDATES,
            "schedules": {
                str(s): sha(root / ("resolved" if s == SEED else f"resolved_{s}") / "schedule.npz")
                for s in SCHEDULES
            },
        }
        seal(dest / "design.json", design)
        binding = sha(dest / "design.json")
        sim = Simulator(o, net, train, val, 32, RESOLVED)
        results = {}
        validations = {}
        first = True
        for seed in SCHEDULES:
            arrays, rng = schedule711(len(train.x), seed)
            prev = load_arrays(
                root / ("resolved" if seed == SEED else f"resolved_{seed}") / "schedule.npz"
            )
            require(arrays.keys() == prev.keys(), "Changed schedule fields")
            for k in arrays:
                np.testing.assert_array_equal(arrays[k], prev[k])
            for arm in arms():
                work = output(dest / str(seed) / arm.key)
                key = f"{seed}.{arm.key}"
                # A separate binding per schedule prevents transplanting a valid resume into another seed.
                seal(work / "plan.json", {"design": binding, "seed": seed, "arm": arm.key})
                bound = sha(work / "plan.json")
                task = Run(work, sim, arm, initial, arrays, "refine", bound, rng)
                path = work / "check.json"
                if not path.exists() or not read(path).get("passed"):
                    acceptance(task, first, path)
                first = False
                task.train(UPDATES)
                inspect_arm(work, bound, arm, arrays, 32)
                for i in CANDIDATES:
                    v = check_validation(work, f"val_{i:03}", target)
                    if i == 0:
                        require(
                            v["snapshot"]["sha256"] == base["snapshot"]["sha256"],
                            "Starting weight changed",
                        )
                    validations[seed, arm.key, i] = v
                results[key] = sha(work / "result.json")
        rows, winners, winner = paired_choice(validations, design["limit"])
        table(dest / "selection.csv", rows)
        entries = {}
        home = dest.parent
        for label, key in {
            **local["winners"],
            "chosen": local["chosen"],
            "fine_end": "fine_192_ema",
            "paired_end": "paired_192_ema",
        }.items():
            entries["point." + label] = entry(point, home, read(point / (key + ".json")))
        for key, decision in winners.items():
            for seed in SCHEDULES:
                d = dest / str(seed) / key
                entries[f"{key}.{seed}"] = entry(d, home, validations[seed, key, decision["update"]])
        members = [entries[f"{winner['arm']}.{seed}"] for seed in SCHEDULES]
        weights = [load(home / q["directory"], q["snapshot"]) for q in members]
        averaged = jax.tree.map(lambda *args: sum(args) / len(args), *weights)
        snap = save(dest / "average.npz", averaged, "mlp")
        report, pred, y = sim.predict(averaged, sim.validation)
        save_arrays(dest / "average_val.npz", prediction=pred, reference=y)
        stamp = dict(
            **report, update=winner["update"], snapshot=snap, profiles=sha(dest / "average_val.npz")
        )
        write(dest / "average_val.json", stamp)
        check_validation(dest, "average_val", target)
        if stamp["complete"]:
            entries["average"] = entry(dest, home, stamp)
        seal(
            dest / "lock.json",
            {
                "design": binding,
                "results": results,
                "selection": sha(dest / "selection.csv"),
                "average": sha(dest / "average_val.json"),
                "entries": entries,
                "winner": winner,
                "winners": winners,
            },
        )
        print("REFINE LOCKED", winner, "WEIGHT MEAN", stamp["metrics"], flush=True)


def evaluate(root, dest, backend):
    home = root / "extended"
    src = home / "joint"
    fixed = read(src / "lock.json")
    cfg = read(src / "design.json")
    require(
        fixed["design"] == sha(src / "design.json")
        and cfg["catalog"] == sha(root / "catalog.json")
        and cfg["local"] == sha(home / "point/lock.json")
        and cfg["source"] == code_hashes(FILES)
        and fixed["selection"] == sha(src / "selection.csv")
        and fixed["average"] == sha(src / "average_val.json"),
        "Changed continuation settings or choices",
    )
    with session(dest, backend) as (o, net, env):
        sim = Physics(o, net, RESOLVED)
        seal(
            dest / "setup.json",
            {"env": env, "dt": RESOLVED, "lock": sha(src / "lock.json"), "catalog": cfg["catalog"]},
        )
        setup = sha(dest / "setup.json")
        weights = {}
        for name, record in fixed["entries"].items():
            snap = record["snapshot"]
            digest = snap["sha256"]
            p = load(home / record["directory"], snap)
            if digest not in weights:
                v, _, _ = sim.predict(p, sim.validation)
                require(v["complete"], "Incomplete validation replay")
                for k, value in record["validation"].items():
                    np.testing.assert_allclose(v["metrics"][k], value, rtol=1e-8, atol=1e-12)
                weights[digest] = p
        print("REPLAYED ALL VALIDATIONS", len(weights), flush=True)
        rows = []
        receipts = {}
        for mw in TEST:
            case = sim.test_reference(mw)
            grid, truth = reference(mw)
            for name, r in fixed["entries"].items():
                uid = r["snapshot"]["sha256"]
                file = dest / f"{uid}_{mw}.npz"
                meta = file.with_suffix(".json")
                if not meta.exists():
                    rec, pred, ref = sim.predict(weights[uid], case)
                    np.testing.assert_array_equal(truth, ref)
                    save_arrays(
                        file,
                        **grid,
                        power=mw,
                        reference=ref,
                        prediction=pred,
                        fields=FIELDS,
                        scales=np.asarray(sim.scale),
                    )
                    write(meta, dict(**rec, setup=setup, model=uid, path=sha(file)))
                item = read(meta)
                require(
                    item["setup"] == setup
                    and item["power"] == mw
                    and item["path"] == sha(file)
                    and item["model"] == uid,
                    "Changed extended result",
                )
                receipts[meta.name] = sha(meta)
                row = {
                    "name": name,
                    "power": mw,
                    "complete": item["complete"],
                    "end": item["end_s"],
                    "snapshot": uid,
                    "updates": r["updates"],
                    "val_te": r["validation"]["te_keV"],
                    "val_score": r["validation"]["score"],
                }
                if item["complete"]:
                    validate_steps(item["steps"], TIMES[1:], 128)
                    pr = Profiles.from_arrays(load_arrays(file))
                    np.testing.assert_array_equal(pr.reference, truth)
                    cross_check(pr)
                    row.update(**pr.score()[0], **decompose(pr)[0])
                rows.append(row)
                print("EXTENDED TEST", name, mw, row.get("te_keV"), flush=True)
        cols = list(dict.fromkeys(k for row in rows for k in row))
        table(dest / "by_power.csv", [{k: r.get(k) for k in cols} for r in rows])
        summary = []
        for name in fixed["entries"]:
            items = [r for r in rows if r["name"] == name]
            require([r["power"] for r in items] == list(TEST), "Missing extended power")
            valid = sum(r["complete"] for r in items)
            values = {
                k: np.mean([r[k] for r in items]) if valid == 3 else None
                for k in (
                    "score",
                    "te_keV",
                    "ti_keV",
                    "ne_1e19_m3",
                    "te_first",
                    "te_after_first",
                    "te_late",
                )
            }
            summary.append(
                dict(
                    name=name,
                    updates=items[0]["updates"],
                    complete=valid,
                    val_te=items[0]["val_te"],
                    val_score=items[0]["val_score"],
                    **values,
                )
            )
        table(dest / "summary.csv", summary)
        seal(
            dest / "done.json",
            {
                "setup": setup,
                "files": receipts,
                "full": sha(dest / "by_power.csv"),
                "scores": sha(dest / "summary.csv"),
                "incomplete": sum(not r["complete"] for r in rows),
                "exploratory": True,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("phase", choices=("fit", "test"))
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = cli.parse_args()
    root = args.root.resolve()
    dest = output(root / "extended" / ("joint" if args.phase == "fit" else "test"))
    with exclusive(dest), monitor(root, "extended_" + args.phase, args.backend):
        (fit if args.phase == "fit" else evaluate)(root, dest, args.backend)
