"""Recreate all 1,120 scores and the validation decisions with NumPy only.

Run this script beside audit_offsets.py, passing results/later_calibration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .audit_offsets import METHODS, T, check_row, coefficient, load, need, rebuild
else:
    from audit_offsets import METHODS, T, check_row, coefficient, load, need, rebuild

MODELS = ("avgA", "NoneOld", "NoneMix", "OldOld", "OldMix", "MixOld", "MixMix")
LIMITS = {"two": 2.0, "one": 1.0, "half": 0.5, "quarter": 0.25}
HELD = (19, 17, 21, 23)
FIELDS = ("ti", "te", "ne")


def keyed(folder, name, keys, expected):
    with (folder / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    found = {tuple(r[k] for k in keys): r for r in rows}
    need(len(rows) == len(found) and set(found) == set(product(*expected)), name)
    return found


def verify(folder):
    manifest = json.loads((folder / "proof.json").read_text())
    expected = {
        "groups.csv",
        "coefficients.csv",
        "control.csv",
        "scores.csv",
        "profiles.npz",
        "contributions.csv",
    }
    need(
        expected == set(manifest["files"]) and set(manifest["models"]) == set(MODELS),
        "Missing files",
    )
    for k, h in manifest["files"].items():
        with (folder / k).open("rb") as f:
            need(hashlib.file_digest(f, "sha256").hexdigest() == h, k)
    z = load(folder, "profiles.npz")
    need(
        len(z) == 159
        and all(
            a.dtype == np.float64 and np.isfinite(a).all() and np.min(a) > 0
            for a in z.values()
        ),
        "Incomplete or invalid paths",
    )
    need(
        z["rho"].shape == (16,)
        and np.all(np.diff(z["rho"]) > 0)
        and 0.25 <= z["rho"][0]
        and z["rho"][-1] < 0.9,
        "Wrong grid",
    )
    keys = ("model", "cap", "method", "level")
    dimensions = (MODELS, LIMITS, METHODS, ("1", "2"))
    rows = keyed(
        folder, "scores", (*keys, "power"), (*dimensions, tuple(map(str, HELD)))
    )
    groups = keyed(folder, "groups", keys, dimensions)
    coeff = keyed(folder, "coefficients", keys[:2], dimensions[:2])
    parts = keyed(
        folder,
        "contributions",
        ("model", "power", "level", "field"),
        (MODELS, tuple(map(str, HELD)), ("1", "2"), FIELDS),
    )
    errors = []
    for k, cap in product(MODELS, LIMITS):
        rec = coeff[k, cap]
        a = {
            "truth": z["train"],
            "prediction": z[f"train_{k}_{cap}"],
            "weight": z["w"],
            "t": T,
            "powers": np.array([18, 20, 22]),
            "fraction": [float(rec[f]) for f in FIELDS],
        }
        need(
            rec["complete"] == "True"
            and a["prediction"].shape == a["truth"].shape == (3, 41, 16, 3),
            "Incomplete training",
        )
        np.testing.assert_array_equal(a["truth"][:, 0], a["prediction"][:, 0])
        beta = coefficient(a)
        for mw in HELD:
            raw = z[f"raw_{k}_{cap}_{mw}"]
            need(raw.shape == (41, 16, 3), "Missing states")
            pred = rebuild(a, raw, str(mw), beta)
            for j in ("1", "2"):
                ref = {"y": z[f"y_{mw}_{j}"], "t": T, "w": z[f"w_{mw}_{j}"]}
                need(
                    ref["y"].shape == raw.shape and ref["w"].shape == (41, 16),
                    "Mismatched reference",
                )
                np.testing.assert_allclose(raw[0], ref["y"][0], atol=1e-12, rtol=1e-10)
                for name, y in pred.items():
                    r = rows[k, cap, name, j, str(mw)]
                    need(
                        r["complete"] == "True" and r["positive"] == "True",
                        "Failed forecast",
                    )
                    errors.append(check_row(r, ref, y, 80))
    choices = {}
    for name in METHODS:
        _, wk, _, wc = min(
            (float(rows[k, c, name, "2", "19"]["te"]), k, -LIMITS[c], c)
            for k, c in product(MODELS, LIMITS)
        )
        choices[name] = (wk, wc)
    for idx, r in groups.items():
        k, cap, name, j = idx
        selected = (k, cap) == choices[name]
        need(
            r["selected"] == str(selected)
            and r["repeat_count"] == "3"
            and r["validation_ok"] == r["positive"] == "True",
            "Changed validation order or incomplete mean",
        )
        for f in FIELDS:
            expected = np.mean([float(rows[*idx, str(mw)][f]) for mw in HELD[1:]])
            np.testing.assert_allclose(float(r[f]), expected, rtol=1e-12, atol=1e-13)
        for mw in HELD:
            need(r[f"te_{mw}"] == rows[*idx, str(mw)]["te"], "Unmatched power")
    for (k, mw, j, f), r in parts.items():
        end, start = (float(rows[k, c, "shrink", j, mw][f]) for c in ("quarter", "one"))
        delta = sum(float(r[v]) for v in ("training", "prediction", "fraction"))
        np.testing.assert_allclose(
            [float(r["delta"]), delta], end - start, rtol=0, atol=1e-12
        )
    return {
        "scores": len(rows),
        "groups": len(groups),
        "max_gap": float(max(errors)),
        "chosen": choices,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(verify(parser.parse_args().directory))
