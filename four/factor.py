"""Generate blind external forecasts for all 210 final snapshots and compare them only after selection.

Per-seed catalogs can be assembled when training finishes. They read no test
profiles or scores. Reduction binds each result to the final validation lock.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import output, read, seal, sha, write
from multistep.protocol import VAL, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .evidence import comparison, rows
from .freeze import dense_table, read_lock, snapshot
from .physical_data import EXTERNAL
from .regime_score import run as score

NAMES = ("control", *EXTERNAL)
RULES = ("resolved", "short")
METRICS = ("score", "te_keV", "ne_1e19_m3", "ti_keV", "te_4_80", "ne_76_80", "ne_80", "dense_te")


def tag(a, b, s):
    return f"final{a}{b}{s}"


def build(base, seed, check=None):
    require(seed in SEEDS, "Unknown training order")
    directory = base / "factor" / str(seed)
    catalog = {}
    done = {}
    design = sha(base / "train/design.json")
    for a, b in product(SAMPLERS, STRATEGIES):
        arm = Arm(a, b, seed)
        src = base / "train" / arm.label
        cfg = read(src / "config.json")
        record = read(src / "done.json")
        name = f"val_{BUDGET:03}.json"
        v = read(src / name)
        snap = v["snapshot"]
        require(
            cfg["arm"] == asdict(arm)
            and cfg["design"] == design
            and cfg["variant"] == arm.variant
            and record["config"] == sha(src / "config.json") == v["binding"]
            and record["records"][name] == sha(src / name)
            and v["power"] == VAL
            and v["update"] == BUDGET
            and snap["variant"] == arm.variant
            and snap["sha256"] == sha(src / snap["file"]),
            "Invalid training snapshot",
        )
        if check is not None:
            require(
                snapshot(base, check, arm, BUDGET) == (src, snap),
                "Final lock does not match blind snapshot",
            )
        key = tag(a, b, seed)
        catalog[key] = dict(folder=os.path.relpath(src, directory), snapshot=snap)
        done[key] = sha(src / "done.json")
    require(len(catalog) == 42, "Incomplete cross")
    meta = dict(
        training=done, seed=seed, code=sha(Path(__file__)), design=design, cases=NAMES, rules=RULES
    )
    if check is None:
        output(directory)
        seal(directory / "catalog.json", catalog)
        seal(directory / "source.json", dict(**meta, catalog=sha(directory / "catalog.json")))
    else:
        require(read(directory / "catalog.json") == catalog, "Changed factorial catalog")
        stored = read(directory / "source.json")
        require(
            stored["catalog"] == sha(directory / "catalog.json")
            and stored["training"] == done
            and stored["code"] == meta["code"]
            and stored["design"] == design
            and stored["seed"] == seed
            and tuple(stored["cases"]) == NAMES
            and tuple(stored["rules"]) == RULES,
            "Unmatched blind manifest",
        )
        parts = [directory / k for k in ("regular", "boundary")]
        for folder, expected in zip(parts, (set(NAMES) - {"boundary"}, {"boundary"}), strict=True):
            plan = read(folder / "plan.json")
            require(
                set(plan["cases"]) == expected
                and set(plan["rules"]) == set(RULES)
                and plan["models"] == {k: v["snapshot"] for k, v in catalog.items()},
                "Changed factorial run",
            )
        return parts


def group_effects(records):
    data = {}
    valid = {}
    keys = {tag(a, b, s): (a, b, s) for a, b, s in product(SAMPLERS, STRATEGIES, SEEDS)}
    for v in records:
        if v["model"] == "power":
            continue
        spec = v["case"], int(v["grid"]), v["method"]
        key = (*spec, *keys[v["model"]])
        require(key not in data, "Duplicate forecast")
        data[key] = v
        valid[spec] = v["reliable"] == "True"
    require(len(data) == 4200, "Missing forecasts or labels")
    cells = []
    effects = []
    matched = []
    for spec in product(NAMES, (1, 2), RULES):
        name, level, rule = spec
        shared = dict(case=name, grid=level, method=rule, reliable=valid[spec])
        for a, b in product(SAMPLERS, STRATEGIES):
            group = [data[*spec, a, b, s] for s in SEEDS]
            successes = sum(r["complete"] == "True" for r in group)
            q = dict(**shared, sampler=a, strategy=b, successes=successes)
            if successes == 5:
                for m in METRICS:
                    vals = [float(v[m]) for v in group]
                    q[m] = np.mean(vals)
                    q[m + "_sd"] = np.std(vals, ddof=1)
            cells.append(q)

        def contrast(rows, mode, challenger, reference, pairs, control):
            for metric in METRICS:

                def means(seed, choices):
                    entries = [data[*spec, u, v, seed] for u, v in choices]
                    if not all(c["complete"] == "True" for c in entries):
                        return None
                    return np.mean([float(c[metric]) for c in entries])

                z = [(means(s, pairs), means(s, control)) for s in SEEDS]
                ok = all(x is not None and y is not None for x, y in z)
                record = dict(
                    **shared,
                    measure=metric,
                    effect=mode,
                    challenger=challenger,
                    reference=reference,
                    complete=ok,
                )
                if ok:
                    record.update(comparison(z))
                rows.append(record)

        for a in SAMPLERS:
            for b in STRATEGIES:
                contrast(matched, "fixed", a + "-" + b, "A-mean", [(a, b)], [("A", "mean")])
        for a in SAMPLERS[1:]:
            contrast(
                effects, "sampler", a, "A", [(a, b) for b in STRATEGIES], [("A", b) for b in STRATEGIES]
            )
        for b in STRATEGIES[1:]:
            contrast(
                effects,
                "strategy",
                b,
                "mean",
                [(a, b) for a in SAMPLERS],
                [(a, "mean") for a in SAMPLERS],
            )
    return cells, effects, matched


def summarize(base, dest):
    lock, binding = read_lock(base)
    folders = []
    for s in SEEDS:
        folders.extend(build(base, s, lock))
    score(base / "physical", folders, dest)
    meta = read(dest / "regime_checks.json")
    require(meta["forecasts"] == 2110, "Missing control or factorial runs")
    sets = group_effects(rows(dest / "regimes.csv"))
    receipts = {}
    for name, values in zip(("cells", "marginal", "matched"), sets, strict=True):
        csv = dest / (name + ".csv")
        dense_table(csv, values)
        receipts[name] = sha(csv)
    write(
        dest / "effects.json",
        dict(binding=binding, inputs=sha(dest / "regime_checks.json"), files=receipts),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    args = cli.add_mutually_exclusive_group(required=True)
    args.add_argument("--seed", type=int, choices=SEEDS)
    args.add_argument("--report", type=Path)
    spec = cli.parse_args()
    if spec.seed is not None:
        build(spec.base, spec.seed)
    else:
        summarize(spec.base, output(spec.report))
