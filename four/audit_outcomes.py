"""Standalone NumPy check of the validation choice and the held-series profile scores.

Run from any directory with Python 3.10+ and NumPy. No pickle, solver or training code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

SAMPLERS = tuple("ABCDEU")
METHODS = ("mean", "pcgrad", "gradnorm", "uncertainty", "shared", "heads", "sparse")
SEEDS = tuple(20261210 + i * 101 for i in range(5))
STEPS = tuple(range(0, 121, 20))
TEST = (17, 21, 23)
METRICS = ("score", "ti_keV", "te_keV", "ne_1e19_m3")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def scores(delta, scales, weight):
    """Compute all four metrics, excluding time zero. Input uses native units."""
    check(
        delta.shape == (41, 25, 3) and np.isfinite(delta).all() and not np.any(delta[0]),
        "Invalid trajectory or initial state",
    )
    check(scales.shape == (3,) and np.all(scales > 0), "Wrong scales")
    check(weight.shape == (41, 25) and np.all(weight >= 0), "Invalid volume weights")
    np.testing.assert_allclose(weight.sum(axis=1), 1.0, atol=1e-13, rtol=0)
    m = np.einsum("trc,tr,trc->tc", delta[1:], weight[1:], delta[1:])
    score = (m / scales**2).mean()
    rms = np.sqrt(m.mean(axis=0)) / [1.0, 1.0, 1e19]
    return np.array([score, *rms])


def pick(values):
    """Use only validation rollouts. Apply the two constraints before minimizing the score."""
    check(set(values) == set(product(SAMPLERS, METHODS, STEPS, SEEDS)), "Validation grid mismatch")
    means = {
        key: np.stack([values[(*key, seed)] for seed in SEEDS]).mean(axis=0)
        for key in product(SAMPLERS, METHODS, STEPS)
    }
    base = ("A", "mean", 120)
    allowed = [k for k, v in means.items() if np.all(v[2:] <= means[base][2:])]
    primary = min(allowed, key=lambda k: (means[k][0], k[2], k[0], k[1]))
    return base, primary, len(allowed)


def updates(path):
    ledgers = defaultdict(list)
    pairs = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r["sampler"], r["strategy"], int(r["seed"]))
            ledger = ledgers[key]
            start, power = int(r["start"]), int(r["power"])
            check(
                int(r["update"]) == len(ledger) + 1
                and power in (18, 20, 22)
                and start in range(0, 78, 2),
                "Shifted or non-training window",
            )
            ledger.append((power, start))
            if key[1] in ("mean", "pcgrad"):
                pairs[key[1]].append([float(r[k]) for k in ("full_en", "post_en", "adam_te")])
    check(set(ledgers) == set(product(SAMPLERS, METHODS, SEEDS)), "Training grid mismatch")
    for (a, _, _), rows in ledgers.items():
        check(len(rows) == 120, "Wrong update budget")
        if a in ("A", "B"):
            high = 64 if a == "A" else 76
            check(set(rows) == set(product((18, 20, 22), range(0, high + 1, 2))), "Window coverage")
        if a == "D":
            targets = np.array([t + s for _, t in rows for s in (2, 4)])
            check(np.all(np.bincount((targets - 1) // 10, minlength=8) == 30), "Stratum counts")
    print("Updates", sum(map(len, ledgers.values())))
    for name, values in sorted(pairs.items()):
        v = np.asarray(values)
        check(v.shape == (3600, 3) and np.isfinite(v).all(), "Missing angle data")
        print(name, "negative Te/ne before, after and negative Te descent", (v < -1e-10).sum(0))


def audit(root):
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    check(m["format"] == 1, "Unrecognized version")
    for name, digest in m["files"].items():
        check(Path(name).name == name and name not in ("", ".", ".."), "Unsafe file name")
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, "Changed file " + name
        )
    updates(root / "updates.csv")
    with np.load(root / "geometry.npz", allow_pickle=False) as z:
        check(tuple(z["power"]) == (19, *TEST), "Changed powers")
        check(tuple(z["fields"]) == ("T_i_keV", "T_e_keV", "n_e_m3"), "Changed channels")
        np.testing.assert_array_equal(z["time_s"], np.arange(0, 82, 2))
        expected = z["reference"]
        volumes = z["volume_m3"]
        rho = z["rho"]
        scales = z["scales"]
    check(expected.shape == (4, 41, 25, 3) and np.all(expected > 0), "Incomplete reference")
    check(rho.shape == (4, 25) and np.all(np.diff(rho, axis=-1) > 0), "Wrong grid")
    check(volumes.shape == (4, 41, 25) and np.all(volumes > 0), "Invalid volume")
    region = (rho >= 0.25) & (rho < 0.9)
    check(np.all(region.sum(axis=-1) == 16), "Wrong score region")
    weight = volumes * region[:, None, :]
    weight /= weight.sum(axis=-1, keepdims=True)
    for stage in ("validation", "evaluation"):
        with np.load(root / (stage + ".npz"), allow_pickle=False) as z:
            y = z["prediction"]
        with (root / (stage + ".csv")).open(newline="", encoding="utf-8") as f:
            table = list(csv.DictReader(f))
        check(len(table) == len(y) and np.all(y > 0), "Bad number of records")
        points = {}
        for i, r in enumerate(table):
            p = int(r["power"])
            key = (r["sampler"], r["strategy"], int(r["update"]), int(r["seed"]))
            check(int(r["index"]) == i and p in (19, *TEST), "Bad profile order")
            if stage == "validation":
                check(p == 19, "Invalid validation power")
            else:
                key = (*key, p)
            check(key not in points, "Duplicate measurement")
            j = (19, *TEST).index(p)
            v = scores(y[i] - expected[j], scales, weight[j])
            np.testing.assert_allclose(v, [float(r[k]) for k in METRICS], rtol=1e-11, atol=1e-15)
            points[key] = v
        print(stage, len(points), "checked")
        if stage == "validation":
            base, primary, passed = pick(points)
            check(
                tuple(m["primary"]) == primary and tuple(m["reference"]) == base,
                "Changed selection",
            )
            print(passed, "eligible. Primary", *primary)
            continue
        keys = set(v[:3] for v in points)
        check(
            len(keys) == 55
            and set(points) == {(*k, s, p) for k, s, p in product(keys, SEEDS, (19, *TEST))},
            "Incomplete test grid",
        )
        check(
            all((a, b, 120) in keys for a, b in product(SAMPLERS, METHODS)), "Missing fixed budget"
        )

        def pooled(group):
            return np.array([[points[(*group, s, p)] for p in TEST] for s in SEEDS]).mean(axis=1)

        a, b = pooled(base), pooled(primary)
        print(*METRICS)
        print("reference", a.mean(0))
        print("primary  ", b.mean(0))
        print("change % ", 100 * (b.mean(0) / a.mean(0) - 1))
        print("wins of 5", np.sum(b < a, axis=0))
        return a, b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    audit(parser.parse_args().path)
