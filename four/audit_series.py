"""Recompute profile errors for one trajectory at a time. Python 3.11+, NumPy only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

MODELS = ("reference0", "primary0", "avgA", "avgD")
SCENARIOS = (
    "control",
    "wave",
    "location",
    "width",
    "temperature",
    "density",
    "current",
    "boundary",
    "circular",
    "jprofile",
)
EXPANDED = tuple(
    f"{a}{b}{i}" for a, b, i in product(("None", "Old", "Mix"), ("Old", "Mix"), range(5))
)
POWERS = ("17", "19", "21", "23")
SECTIONS = ("native", "expanded", "physical")
FIELDS = ("ti", "te", "ne", "dense_te")


def need(test, message):
    if not test:
        raise ValueError(message)


def digest(fp):
    with fp.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expected(section):
    physics = section == "physical"
    cases = SCENARIOS if physics else POWERS
    names = EXPANDED if section == "expanded" else MODELS
    nominal = (16, 64, 128) if section == "expanded" else (64, 128, 256)
    return product(
        [section],
        cases,
        names,
        nominal,
        (1, 2) if physics else (2,),
        (4, 80) if physics else (80,),
    )


def indices(t, goals):
    require_order = len(t) > 1 and t.ndim == 1 and np.isfinite(t).all() and np.all(np.diff(t) > 0)
    need(require_order and t[0] == 0 and abs(t[-1] - 80.0) < 1.0e-8, "Invalid time axis")
    i = np.clip(np.searchsorted(t, goals), 1, len(t) - 1)
    p = np.where(np.abs(t[i] - goals) < np.abs(t[i - 1] - goals), i, i - 1)
    np.testing.assert_allclose(t[p], goals, rtol=0, atol=1.0e-8)
    return p


def errors(truth, pred, stop, internal):
    t, x, w, rho = [truth[k] for k in ("t", "y", "weight", "rho")]
    tt, y = pred["t"], pred["y"]
    for grid, q in [(t, x), (tt, y)]:
        need(
            q.shape == (len(grid), 16, 3) and np.isfinite(q).all() and q.min() > 0,
            "Invalid profiles",
        )
    need(w.shape == x.shape[:2] and np.min(w) > 0, "Invalid quadrature")
    need(
        rho.shape == (16,) and np.all(np.diff(rho) > 0) and 0.25 <= rho[0] and rho[-1] < 0.9,
        "Bad radial domain",
    )
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(x[0], y[0], rtol=1.0e-10, atol=1.0e-11)
    goals = np.arange(0, stop + 1, 2)
    a, b = indices(t, goals), indices(tt, goals)
    diff = x[a[1:]] - y[b[1:]]
    sq = np.sum(w[a[1:], :, None] * diff**2, axis=1)
    out = dict(zip(FIELDS[:3], np.sqrt(sq.mean(axis=0)).tolist(), strict=True))
    out["dense_te"] = None
    if internal:
        n = a[-1] + 1
        # Pre-integrate the volume-weighted Te squared error on the reference time mesh.
        estimate = np.stack([np.interp(t[:n], tt, col) for col in y[:, :, 1].T], axis=1)
        q = np.sum((estimate - x[:n, :, 1]) ** 2 * w[:n], axis=1)
        np.testing.assert_allclose(q[a[1:]], sq[:, 1], rtol=1e-8, atol=1e-12)
        out["dense_te"] = float(np.sqrt(np.dot(0.5 * (q[1:] + q[:-1]), np.diff(t[:n])) / stop))
    else:
        need(len(tt) == 41, "Only the archived two-second output is expected")
    return out


def verify(home, sections=SECTIONS):
    m = json.loads((home / "manifest.json").read_text(encoding="utf-8"))
    need(m["format"] == 1 and m["sections"] == list(sections), "Unexpected recording set")
    for name, value in m["files"].items():
        f = home / name
        need(
            f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(home.resolve()),
            "Invalid file",
        )
        need(digest(f) == value, f"Checksum error in {name}")
    with (home / "scores.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    required = {k for name in sections for k in expected(name)}
    need(len(records) == len(required), "Wrong number of scores")
    scores = defaultdict(list)
    max_gap = 0.0
    used = {"scores.csv", "audit_series.py", "README.md"}
    previous = None
    for r in records:
        study, case, model = (r[k] for k in ("study", "case", "model"))
        n, level, end = (int(r[k]) for k in ("steps", "level", "end"))
        key = study, case, model, n, level, end
        need(key in required, "Invalid or repeated score")
        required.remove(key)
        need(int(r["later"]) == (2 if n == 16 else 1), "Wrong post-startup cap")
        src = f"reference/{case}-{level}.npz"
        file = f"{study}/{case}-{model}-{n}.npz"
        need(r["prediction"] == file and r["reference"] == src, "Wrong input link")
        used.update((src, file))
        if src != previous:
            with np.load(home / src, allow_pickle=False) as data:
                truth = dict(data)
            previous = src
        with np.load(home / file, allow_pickle=False) as f:
            values = errors(truth, f, end, n != 16)
        for k in FIELDS:
            v = values[k]
            if v is None:
                need(not r[k], "Unexpected score for missing time grid")
            else:
                target = float(r[k])
                need(
                    np.isfinite(target) and abs(target - v) <= 2.0e-12 + 1.0e-9 * abs(v),
                    f"Mismatch {key} {k}",
                )
                max_gap = max(max_gap, abs(target - v))
        if case in ("17", "21", "23"):
            group = model[:-1] if study == "expanded" else model
            scores[study, group, n].append(values["te"])
    need(not required and set(m["files"]) == used, "Incomplete package")
    for key, group in sorted(scores.items()):
        need(len(group) == (15 if key[0] == "expanded" else 3), "Incomplete mean")
        print(*key, "mean Te", f"{np.mean(group):.8f}")
    print(
        "Verified",
        len(records),
        "scores,",
        len(used) - 3,
        "numeric files. Maximum discrepancy",
        max_gap,
    )
    return max_gap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    verify(args.directory)
