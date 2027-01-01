"""Verify overlapping controls and compare the five switches at fixed training weights."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, seal, sha
from multistep.protocol import TEST, require

from .design import SEEDS, Arm
from .evidence import comparison
from .freeze import dense_table
from .short_effects import CELLS, training_cases
from .short_projection import POWERS
from .startup_later import CAPS, ROLES, collect
from .steps import score

CROSS = tuple((*k, later) for k, later in product(CELLS, CAPS))
METRICS = (
    "ti_keV",
    "te_keV",
    "ne_1e19_m3",
    "te_2",
    "te_4_80",
    "ne_80",
    "score",
    "dense_te",
    "initial_te",
    "dense_ne",
    "calls",
    "inner",
)


def control(base, key, startup, mw, z, reference):
    a, method, fit, seed = key
    home = "startup_fit" if method == "mean" else "short_projection"
    prior = f"{Arm(a, method, seed).label}-{fit}-{startup}"
    fp = base / home / "evaluation" / prior / f"{mw}.npz"
    require(sha(fp) == read(fp.with_suffix(".json"))["data"], "Original prediction changed")
    if not reference or z is None:
        return {"checked": False}
    x, y = z["internal_state"][z["targets"]], load_arrays(fp)["prediction"]
    require(x.shape == y.shape == (41, 25, 3) and np.min(y) > 0, "Invalid original profiles")
    delta = float(np.max(abs(x / y - 1)))
    return {
        "checked": True,
        "relative": delta,
        "max_te_keV": float(np.max(abs(x[..., 1] - y[..., 1]))),
        "calls_equal": reference["calls"] == len(z["calls"]),
        "flagged": delta > 1.0e-6 or reference["calls"] != len(z["calls"]),
    }


def groups(bank, powers):
    """Keep a partial power usable, but never dilute a missing comparison."""
    require(
        set(bank) == set(product(CROSS, SEEDS, powers)) and len(set(powers)) == len(powers),
        "Incomplete design",
    )
    means = []
    pairs = []
    for power in [*powers, *(["test"] if set(TEST) <= set(powers) else [])]:
        subset = TEST if power == "test" else (power,)
        cube = {}
        for key in CROSS:
            values = [bank[key, s, p] for s, p in product(SEEDS, subset)]
            total = len(values)
            valid = sum(r["complete"] for r in values)
            item = {"power": power, "setting": "-".join(key), "attempted": total, "completed": valid}
            if total == valid:
                for k in METRICS:
                    x = np.asarray([r[k] for r in values]).reshape(len(SEEDS), -1)
                    require(np.isfinite(x).all(), "Invalid observations")
                    cube[key, k] = x.mean(axis=1)
                    item[k] = x.mean()
            means.append(item)
        for key in CROSS:
            for j, (tag, target, baseline) in enumerate(
                (
                    ("sampling", "D", "A"),
                    ("projection", "pcgrad", "mean"),
                    ("training", "short", "resolved"),
                    ("startup", "short", "resolved"),
                    ("later", "one", "two"),
                )
            ):
                if key[j] != target:
                    continue
                peer = (*key[:j], baseline, *key[j + 1 :])
                for k in METRICS:
                    ok = (key, k) in cube and (peer, k) in cube
                    entry = {
                        "power": power,
                        "setting": "-".join(key),
                        "prior": "-".join(peer),
                        "factor": tag,
                        "metric": k,
                        "complete": ok,
                    }
                    if ok:
                        entry.update(comparison(np.stack([cube[key, k], cube[peer, k]], axis=1)))
                    pairs.append(entry)
    return means, pairs


def run(base, dest, powers):
    original, controls = training_cases(base, read(base / "short_projection/catalog.json"))
    rows = []
    gaps = []
    sources = {}
    bank = {}
    for p in powers:
        sources[str(p)] = sha(base / "startup_later" / str(p) / "complete.json")
        for key, start, paths, gap in collect(base, p):
            a, method, fit, s = key
            fields = {
                "power": p,
                "sampler": a,
                "method": method,
                "training": fit,
                "startup": start,
                "seed": s,
                "reused": key[:3] in ROLES,
            }
            entry = original[(a, method, fit, start), s, p]
            qc = control(base, key, start, p, paths["two"], entry)
            gaps.append({**fields, "prefix_gap": gap, **qc})
            for later, z in paths.items():
                item = {**fields, "later": later, "complete": z is not None}
                if z is not None:
                    v = score(p, z)
                    item.update({k: v[k] for k in METRICS})
                    if later == "two" and qc["checked"]:
                        item["te_shift"] = v["te_keV"] - entry["te"]
                bank[(a, method, fit, start, later), s, p] = item
                rows.append(item)
                if not item["complete"]:
                    print("FAILED", fields, later)
        print("EVALUATED", p, len(rows), flush=True)
    cells, pairs = groups(bank, powers)
    tables = {"scores": rows, "controls": gaps, "averages": cells, "effects": pairs}
    for name, values in tables.items():
        dense_table(dest / (name + ".csv"), values)
    seal(
        dest / "proof.json",
        {
            "code": sha(Path(__file__)),
            "sources": sources,
            "prior": controls,
            "failed": sum(not row["complete"] for row in rows),
            "flagged": sum(bool(r.get("flagged")) for r in gaps),
            "output": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )
    print(len(rows), "trajectories,", sum(r["reused"] for r in rows), "reused")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--powers", type=int, choices=POWERS, nargs="+", default=POWERS)
    args = cli.parse_args()
    run(args.base.resolve(), output(args.dest), args.powers)
