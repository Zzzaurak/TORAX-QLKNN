"""How changing the last scored density frame changes the fixed-budget comparisons."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import output, read, seal, sha
from multistep.protocol import TEST, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES
from .evidence import comparison, rows
from .freeze import dense_table

CUTS = (68, 74, 78, 80)


def endpoints(row):
    """Reconstruct each partial RMSE on one trajectory before any power averaging."""
    x = float(row["ne_1e19_m3"])
    a = float(row["ne_76_80"])
    b = float(row["ne_80"])
    c = float(row["ne_2_68"])
    require(min(x, a, b, c) >= 0 and np.isfinite([x, a, b, c]).all(), "Invalid density RMSE")
    u, v = 40 * x * x - 3 * a * a, 40 * x * x - b * b
    require(34 * c * c <= u + 1e-14 and u <= v + 1e-14, "Inconsistent density time bands")
    return {68: c, 74: np.sqrt(max(0, u) / 37), 78: np.sqrt(max(0, v) / 39), 80: x}


def run(src, dest):
    proof = read(src / "reference.json")
    require(
        all(
            sha(src / (f + ".csv")) == proof["tables"][f] for f in ("frames", "reference_per_seed")
        ),
        "Changed reference check",
    )
    book = {}
    for r in rows(src / "reference_per_seed.csv"):
        if int(r["update"]) != BUDGET:
            continue
        key = r["grid"], r["sampler"], r["strategy"], int(r["power"]), int(r["seed"])
        require(key not in book, "Duplicate power")
        book[key] = endpoints(r)
    grids = ("fine", "coarse")
    require(set(book) == set(product(grids, SAMPLERS, STRATEGIES, TEST, SEEDS)), "Missing runs")
    raw = {}
    for r in rows(src / "frames.csv"):
        if int(r["update"]) != BUDGET:
            continue
        key = ("fine", r["sampler"], r["strategy"], int(r["power"]), int(r["seed"]))
        t = int(r["t"])
        frame = raw.setdefault(key, {})
        require(t not in frame, "Duplicate output")
        frame[t] = float(r["ne"])
    require(set(raw) == {k for k in book if k[0] == "fine"}, "Missing frame table")
    for key, data in raw.items():
        require(set(data) == set(range(2, 81, 2)), "Incomplete series")
        for t in CUTS:
            val = np.mean([x * x for tau, x in data.items() if tau <= t]) ** 0.5
            np.testing.assert_allclose(val, book[key][t], rtol=1e-10, atol=1e-14)

    effects = []
    for grid, scope, t, a in product(grids, ("all", *TEST), CUTS, SAMPLERS[1:]):
        powers = TEST if scope == "all" else (scope,)
        for name in (*STRATEGIES, "average"):
            methods = STRATEGIES if name == "average" else (name,)

            means = {
                (sampler, seed): np.mean(
                    [book[grid, sampler, b, p, seed][t] for b in methods for p in powers]
                )
                for sampler in (a, "A")
                for seed in SEEDS
            }

            effects.append(
                dict(
                    grid=grid,
                    power=scope,
                    end=t,
                    sampler=a,
                    method=name,
                    **comparison([(means[a, s], means["A", s]) for s in SEEDS]),
                )
            )
    dense_table(dest / "density.csv", effects)
    counts = []
    for grid, scope, t in product(grids, ("all", *TEST), CUTS):
        subset = [
            v
            for v in effects
            if (v["grid"], v["power"], v["end"]) == (grid, scope, t) and v["method"] != "average"
        ]
        better = sum(v["difference"] < 0 for v in subset)
        counts.append(
            {
                "grid": grid,
                "power": scope,
                "end": t,
                "cells": len(subset),
                "better": better,
                "equal": sum(v["difference"] == 0 for v in subset),
            }
        )
        if scope == "all":
            print(grid, t, better, "of", len(subset))
    dense_table(dest / "counts.csv", counts)
    seal(
        dest / "audit.json",
        {
            "code": sha(Path(__file__)),
            "proof": sha(src / "reference.json"),
            "rows": sha(dest / "density.csv"),
            "totals": sha(dest / "counts.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.source, output(args.destination))
