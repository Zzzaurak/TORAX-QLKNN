"""Verify the three finer 24–26 s tests using only NumPy and the control export."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_windows as a
else:
    import audit_windows as a

PAIRS = (("u256-10", "u512-10"), ("a244-10", "a488-10"), ("a244-30", "a488-30"))
LANDMARKS = [24.0, 25.0, 25.5, 26.0]


def parent(folder):
    a.need(folder.name == "control", "Expected control subdirectory")
    a.audit(folder.parent, "control")
    with np.load(folder / "arrays.npz", allow_pickle=False) as f:
        return dict(f)


def landmarks(t, y):
    idx = np.searchsorted(t, LANDMARKS)
    np.testing.assert_array_equal(t[idx], LANDMARKS)
    return y[idx]


def compute(prior, z, completed):
    vol = prior["volume"]
    w = a.weights(prior["rho"], vol)
    a.need(set(completed) == {k for _, k in PAIRS}, "Incomplete design")
    a.need(
        set(z) == {k + s for k, v in completed.items() if v for s in ("_t", "_y")},
        "Missing arrays",
    )
    a.need(
        all(t.dtype == np.float64 and np.isfinite(t).all() for t in z.values()),
        "Invalid samples",
    )
    points = {"a244": landmarks(prior["a244_t"], prior["a244_y"])}
    rows = []
    for before, after in PAIRS:
        n = int(before.split("-")[0][1:])
        t, x = a.path(prior, before, 24, n, before.startswith("u"))
        np.testing.assert_array_equal(x[0], prior["u64-10_y"][0])
        points[before] = landmarks(t, x)
        row = {"coarse": before, "fine": after, "complete": completed[after]}
        if completed[after]:
            s, y = a.path(z, after, 24, n * 2, after.startswith("u"))
            np.testing.assert_array_equal(t, s[::2])
            np.testing.assert_array_equal((t[1:] + t[:-1]) / 2, s[1::2])
            np.testing.assert_array_equal(x[0], y[0])
            points[after] = landmarks(s, y)
            diff = x - y[::2]

            def energy(v):
                return np.sum(vol[None, :, None] * v**2, axis=1)

            e = np.sqrt(energy(diff) / energy(y[::2]))
            peak = e.max()
            row.update(
                n=len(t),
                peak=peak,
                when=t[e.max(axis=1).argmax()],
                at_end=e[-1].max(),
                passed=bool(peak < 0.01),
            )
            for j, k in enumerate(a.FIELDS):
                row["peak_" + k] = e[:, j].max()
                row["end_" + k] = a.norm(diff[-1, :, j], w)
        else:
            for k in (
                "n",
                "peak",
                "when",
                "at_end",
                "passed",
                *(p + k for k in a.FIELDS for p in ("peak_", "end_")),
            ):
                row[k] = None
        rows.append(row)
    distances = []
    for left, right in combinations(points, 2):
        for t, d in zip(LANDMARKS, points[left] - points[right], strict=True):
            values = a.norm(d, w)
            distances.append(
                dict(
                    left=left,
                    right=right,
                    when=t,
                    **dict(zip(a.FIELDS, values, strict=True)),
                )
            )
    return {"checks": rows, "distance": distances}


def verify(folder, ref):
    meta = json.loads((folder / "manifest.json").read_text())
    a.need(
        meta["audit"] == a.digest(Path(__file__))
        and meta["control"] == a.digest(ref / "manifest.json"),
        "Different checks or reference",
    )
    a.need(
        set(meta["files"]) == {"trials.csv", "checks.csv", "distance.csv", "paths.npz"}
        and all(a.digest(folder / p) == v for p, v in meta["files"].items()),
        "Changed files",
    )
    prior = parent(ref)
    completed = {}
    for (_, key), trial in zip(PAIRS, a.records(folder, "trials"), strict=True):
        n = int(key.split("-")[0][1:])
        a.compare(trial, key=key, steps=n)
        completed[key] = a.truth(trial["complete"])
        if completed[key]:
            a.need(
                not trial["reason"]
                and int(trial["calls"]) == n + 1
                and 0 <= float(trial["first"]) <= 1.0e-4
                and 0 <= float(trial["residual"]) <= 1.0e-8,
                "Bad trajectory",
            )
        else:
            a.need(bool(trial["reason"]), "Unexplained failure")
    a.need(set(meta["receipts"]) == set(completed), "Changed receipt list")
    with np.load(folder / "paths.npz", allow_pickle=False) as f:
        tables = compute(prior, dict(f), completed)
    for k, rows in tables.items():
        for row, expect in zip(a.records(folder, k), rows, strict=True):
            a.need(list(row) == list(expect), "Changed columns")
            a.compare(row, **expect)
    print(
        "Extra control",
        sum(completed.values()),
        "complete,",
        len(tables["distance"]),
        "distances",
    )
    for r in tables["checks"]:
        print(r["fine"], r["peak"], r["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("control", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.control)
