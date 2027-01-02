"""Diagnose a power correction's sign and size after evaluation. NumPy only.

Use with audit_later.py and audit_offsets.py beside this script. The diagnostic
uses evaluation labels and cannot be used as a prediction or to fit a coefficient.
"""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .audit_later import FIELDS, HELD, LIMITS, MODELS, verify
    from .audit_offsets import load, need, rebuild
else:
    from audit_later import FIELDS, HELD, LIMITS, MODELS, verify
    from audit_offsets import load, need, rebuild


def geometry(target, linear, corrected, weights):
    """Project deviations from the power line, in the profile score's inner product."""
    y, x = target - linear, corrected - linear
    need(y.shape == x.shape == weights.shape and x.ndim == 2, "Time and space axes required")
    need(np.isfinite([x, y, weights]).all() and np.min(weights) > 0, "Invalid geometry")
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1.0e-12, rtol=0)
    w = weights / len(weights)
    xx, yy, xy = ((w * t).sum() for t in (x * x, y * y, x * y))
    dist = np.sqrt(((x - y) ** 2 * w).sum())
    np.testing.assert_allclose(dist**2, xx + yy - 2 * xy, atol=1e-14, rtol=1.0e-12)
    scale = dist + np.sqrt(yy)
    delta = (x * x - 2 * x * y) * w / scale if scale else np.zeros_like(x)
    np.testing.assert_allclose(delta.sum(), dist - np.sqrt(yy), atol=1.0e-14, rtol=1.0e-12)
    if xx == 0:
        case = "unchanged"
    elif xy <= 0:
        case = "nonpositive"
    elif xx > 2 * xy:
        case = "overshoot"
    else:
        case = "improved" if xx < 2 * xy else "tie"
    return {
        "direction": case,
        "line": np.sqrt(yy),
        "corrected": dist,
        "change": dist - np.sqrt(yy),
        "length": np.sqrt(xx),
        "dot": xy,
        "cosine": xy / (np.sqrt(xx) * np.sqrt(yy)) if xx and yy else None,
        "zero_crossing": 2 * xy / xx if xx else None,
        "alignment": -2 * xy / scale if scale else 0.0,
        "amplitude": xx / scale if scale else 0.0,
    }, delta


def diagnosis(folder):
    verify(folder)
    profile = load(folder, "profiles.npz")
    with (folder / "coefficients.csv").open(newline="") as f:
        fit = {
            (r["model"], r["cap"]): np.array([float(r[k]) for k in FIELDS])
            for r in csv.DictReader(f)
        }
    rows = []
    time = []
    radius = []
    for name, cap, mw, j in product(MODELS, LIMITS, HELD, (1, 2)):
        a = {"truth": profile["train"], "prediction": profile[f"train_{name}_{cap}"]}
        raw = profile[f"raw_{name}_{cap}_{mw}"]
        variants = rebuild(a, raw, str(mw), fit[name, cap])
        w = profile[f"w_{mw}_{j}"][1:]
        y = profile[f"y_{mw}_{j}"][1:]
        for i, k in enumerate(FIELDS):
            info, parts = geometry(
                y[:, :, i], variants["linear"][1:, :, i], variants["shrink"][1:, :, i], w
            )
            key = {"model": name, "cap": cap, "power": mw, "level": j, "field": k}
            rows.append({**key, **info})
            time.extend(
                {**key, "t": 2 * n, "delta": q} for n, q in enumerate(parts.sum(axis=1), start=1)
            )
            radius.extend(
                {**key, "rho": r, "delta": q}
                for r, q in zip(profile["rho"], parts.sum(axis=0), strict=True)
            )
    return {"directions": rows, "time": time, "radial": radius}


def write(folder, dest):
    tables = diagnosis(folder)
    dest.mkdir(mode=0o700, exist_ok=False)
    for label, rows in tables.items():
        with (dest / (label + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(label, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("new_directory", type=Path)
    args = p.parse_args()
    write(args.archive, args.new_directory)
