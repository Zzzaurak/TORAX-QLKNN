"""Independently rebuild the six-model correction table from the released arrays."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .audit_offsets import (
        METHODS,
        NUMBERS,
        PHYSICAL,
        T,
        check_row,
        coefficient,
        load,
        need,
        rebuild,
    )
else:
    from audit_offsets import (
        METHODS,
        NUMBERS,
        PHYSICAL,
        T,
        check_row,
        coefficient,
        load,
        need,
        rebuild,
    )

GROUPS = tuple(k + v for k, v in product(("None", "Old", "Mix"), ("Old", "Mix")))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def at_times(t):
    need(t.ndim == 1 and np.all(np.diff(t) > 0) and len(t) >= 41, "Incomplete trajectory")
    indices = np.array([np.argmin(np.abs(t - i)) for i in T])
    np.testing.assert_allclose(t[indices], T, rtol=0.0, atol=1e-8)
    return indices


def expected(physical):
    want = set(product(NUMBERS, GROUPS, METHODS, (1, 2), (80,)))
    if physical:
        want.update(product(PHYSICAL, GROUPS, ("raw", "offset20"), (1, 2), (4, 80)))
    return want


def verify(folder):
    root = folder.resolve()
    parent = root.parent
    m = json.loads((root / "manifest.json").read_text())
    need(m["parent"] == digest(parent / "manifest.json"), "Changed parent")
    p = json.loads((parent / "manifest.json").read_text())
    need(type(p["physical"]) is bool and m["physical"] == p["physical"], "Wrong case set")
    need(set(m["fits"]) == set(GROUPS), "Missing calibration")
    for base, doc in ((parent, p), (root, m)):
        for name, sig in doc["files"].items():
            path = base / name
            need(
                path.resolve().is_relative_to(base)
                and not path.is_symlink()
                and digest(path) == sig,
                name,
            )
    files = {
        "scores.csv",
        "audit_offsets.py",
        "audit_calibration.py",
        "profile_offset.py",
        "README.md",
    }
    want = expected(m["physical"])
    with (root / "scores.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    need(m["rows"] == len(rows) == len(want), "Incomplete table")
    raw = {}
    with (parent / "scores.csv").open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if int(r["steps"]) == 128:
                key = r["case"], r["model"], int(r["level"]), int(r["end"])
                need(key not in raw, "Duplicate source")
                raw[key] = r
    anchors = {}
    for k in GROUPS:
        fn = f"anchors/{k}.npz"
        a = load(root, fn)
        files.add(fn)
        file = f"weights/{k}.qlknn"
        need(str(a["model"]) == p["files"][file], "Weight mismatch")
        np.testing.assert_array_equal(a["prediction"][:, 0], a["truth"][:, 0])
        anchors[k] = a, coefficient(a)
    peak = 0.0
    cache = {}
    for row in rows:
        c, k, method = [row[q] for q in ("case", "model", "method")]
        lv, stop = int(row["level"]), int(row["end"])
        key = c, k, method, lv, stop
        need(key in want, "Wrong or duplicate comparison")
        want.remove(key)
        a, b = anchors[k]
        if (c, k) not in cache:
            path = f"forecasts/{c}-{k}-128.npz"
            need(path in p["files"], "Missing native forecast")
            pred = load(parent, path)
            cache[c, k] = rebuild(a, pred["y"][at_times(pred["t"])], c, b)
        src = f"reference/{c}-{lv}.npz"
        if c in NUMBERS and lv == 1:
            files.add(src)
            r = load(root, src)
        else:
            need(src in p["files"], "Missing reference")
            r = load(parent, src)
        idx = at_times(r["t"])
        np.testing.assert_allclose(r["rho"], a["rho"], atol=1e-12, rtol=0)
        ref = {"t": T, "w": r["weight"][idx], "y": r["y"][idx]}
        y = cache[c, k][method]
        peak = max(peak, check_row(row, ref, y, stop))
        if c in PHYSICAL or lv == 2:
            source = raw[c, k, lv, stop]
            if method == "raw":
                for metric in ("ti", "te", "ne"):
                    np.testing.assert_allclose(
                        float(row[metric]), float(source[metric]), rtol=1e-10, atol=1e-12
                    )
            if c in PHYSICAL:
                need(
                    row["passed"] == source["passed"] == str(float(row["peak"]) < 0.01)
                    and row["peak"] == source["peak"],
                    "Changed grid flag",
                )
    need(not want and set(m["files"]) == files, "Incomplete coverage")
    print("Verified", len(rows), "calibration comparisons. Maximum absolute gap", peak)
    return peak


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
