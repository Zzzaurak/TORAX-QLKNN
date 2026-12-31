"""Check the complete training cross on matched physical prefixes and full paired cases."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, ROOT, exclusive, output, read, seal, sha
from multistep.protocol import require

from .design import SAMPLERS, SEEDS, STRATEGIES
from .evidence import comparison
from .factor import NAMES, RULES, build, tag
from .freeze import dense_table, read_lock
from .local_refine import discrepancy
from .portion import verified
from .portion_results import accuracy, weights
from .regime_score import cases


def summarize(cube, fields):
    """One scenario, horizon, mesh and controller. The unit of pairing is training order."""
    rows, contrasts = [], []
    expected = set(product(SAMPLERS, STRATEGIES, SEEDS))
    require(set(cube) == expected, "Incomplete factorial design")
    for a, b in product(SAMPLERS, STRATEGIES):
        values = [cube[a, b, s] for s in SEEDS]
        count = sum(v is not None for v in values)
        item = {"sampler": a, "strategy": b, "completed": count}
        if count == len(SEEDS):
            for k in fields:
                z = [v[k] for v in values]
                require(np.isfinite(z).all(), "Invalid physical forecast")
                item[k] = np.mean(z)
                item[k + "_sd"] = np.std(z, ddof=1)
        rows.append(item)

    def compare(level, x, y, keys, controls):
        def means(subset, field):
            by_seed = []
            for s in SEEDS:
                values = [cube[a, b, s] for a, b in subset]
                if any(v is None for v in values):
                    return None
                by_seed.append(np.mean([v[field] for v in values]))
            return by_seed

        for k in fields:
            new, old = means(keys, k), means(controls, k)
            ok = new is not None and old is not None
            r = {"effect": level, "candidate": x, "control": y, "metric": k, "complete": ok}
            if ok:
                r.update(comparison(list(zip(new, old, strict=True))))
            contrasts.append(r)

    for a, b in product(SAMPLERS, STRATEGIES):
        compare("fixed", a + "-" + b, "A-mean", [(a, b)], [("A", "mean")])
    for a in SAMPLERS[1:]:
        compare("sampler", a, "A", [(a, b) for b in STRATEGIES], [("A", b) for b in STRATEGIES])
    for b in STRATEGIES[1:]:
        compare("strategy", b, "mean", [(a, b) for a in SAMPLERS], [(a, "mean") for a in SAMPLERS])
    return rows, contrasts


def run(base, reference, dest, selected, end, cut):
    require(
        len(set(selected)) == len(selected) > 0 and set(selected) <= set(NAMES), "Unexpected cases"
    )
    require(
        len(set(cut)) == len(cut) > 0 and all(4 <= s <= end and s % 2 == 0 for s in cut),
        "Bad horizon",
    )
    lock, digest = read_lock(base)
    folders = [d for seed in SEEDS for d in build(base, seed, lock)]
    scales = np.array(read(EX / "checks/training_windows.json")["scales"])
    labels = {tag(a, b, s): (a, b, s) for a, b, s in product(SAMPLERS, STRATEGIES, SEEDS)}
    bank, inputs = {}, {}
    for d in folders:
        for h, z, binding in cases(d):
            name, m, rule = h["case"], h["model"], h["method"]
            key = name, rule, labels[m]
            require(
                key not in bank and inputs.setdefault(name, binding) == binding,
                "Duplicate or changed case",
            )
            bank[key] = None if z is None else z["internal_state"][z["targets"]]
    require(set(bank) == set(product(NAMES, RULES, labels.values())), "Missing held-out prediction")
    info, results, tables, effects = [], [], [], []
    for name in selected:
        refs = {}
        for level in (1, 2):
            v, meta = verified(reference, name, level, end)
            # The cold start is bound to the L2 setup. L1 has its own dt table and CPU count.
            if level == 2:
                require(meta["setup"] == inputs[name], "Inputs differ from physical reference")
            refs[level] = v
            info.append({"case": name, "level": level, "data": meta["profiles"]})
        c, f = refs[1], refs[2]
        np.testing.assert_allclose(c["t"], f["t"][::2], atol=1e-9, rtol=0)
        np.testing.assert_allclose(c["volume"], f["volume"][::2], rtol=1e-11)
        np.testing.assert_array_equal(c["rho"], f["rho"])
        np.testing.assert_allclose(c["y"][0], f["y"][0], rtol=1e-11, atol=1e-10)
        errors = discrepancy(c["y"], f["y"][::2], c["volume"])
        for stop in cut:
            peak = float(errors[c["t"] <= stop].max())
            n = stop // 2
            fields = ["ti", "te", "ne", "score", "te_after_2", "ne_end"]
            if stop == 80:
                fields.extend(("te_24", "ne_76_80"))
            for level, rule in product((1, 2), RULES):
                ref = refs[level]
                idx = ref["indices"][: n + 1]
                y = ref["y"][idx]
                w = weights(ref["rho"], ref["volume"][idx])
                cube = {}
                common = {
                    "case": name,
                    "end": stop,
                    "level": level,
                    "rule": rule,
                    "peak": peak,
                    "pass_all": peak < 0.01,
                }
                for k in labels.values():
                    series = bank[name, rule, k]
                    cube[k] = None
                    a, b, s = k
                    row = {
                        **common,
                        "sampler": a,
                        "strategy": b,
                        "seed": s,
                        "complete": series is not None,
                    }
                    if series is not None:
                        np.testing.assert_allclose(series[0], y[0], rtol=1e-11, atol=1e-10)
                        cube[k] = accuracy(series[: n + 1], y, w, scales)
                        row.update(cube[k])
                    results.append(row)
                cells, paired = summarize(cube, fields)
                tables.extend({**common, **r} for r in cells)
                effects.extend({**common, **r} for r in paired)
    files = {}
    for key, rows in (("scores", results), ("cells", tables), ("effects", effects)):
        p = dest / (key + ".csv")
        dense_table(p, rows)
        files[key] = sha(p)
        print(key, len(rows), flush=True)
    seal(
        dest / "proof.json",
        {
            "models": digest,
            "attempts": len(bank),
            "failures": sum(v is None for v in bank.values()),
            "forecasts": [sha(d / "complete.json") for d in folders],
            "labels": info,
            "end": end,
            "cuts": cut,
            "cases": selected,
            "files": files,
            "code": sha(Path(__file__)),
            "metrics": sha(ROOT / "four/portion_results.py"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "reference", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--cases", nargs="+", choices=NAMES, default=NAMES)
    cli.add_argument("--end", type=int, required=True)
    cli.add_argument("--cut", type=int, nargs="+", required=True)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        run(args.base, args.reference, args.dest, args.cases, args.end, args.cut)
