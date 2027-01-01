"""Verify the private model collection with NumPy alone. Never deserialize native files."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from qlk711.point import FEATURES, predict
else:
    from point import FEATURES, predict

ORDERS = tuple(20261210 + i * 101 for i in range(5))


def digest(fp):
    return hashlib.sha256(fp.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(row):
    key = row["key"]
    seed = int(row["order"])
    check(seed in ORDERS and int(row["update"]) == 120, "Invalid endpoint")
    i = ORDERS.index(seed)
    a, b = row["sampler"], row["method"]
    pre, kind = row["rewarm"], row["windows"]
    check(a in ("A", "B", "C", "D", "E", "U"), "Invalid sampler")
    stage = row["family"]
    if stage == "startup":
        check(a in ("A", "D") and b in ("mean", "pcgrad"), "Invalid short training arm")
        tag = a + b.title() + "Short" + str(i)
    elif stage == "transfer":
        check(
            a == "D" and b == "mean" and pre in ("none", "mix", "old") and kind in ("mix", "old"),
            "Invalid added data",
        )
        tag = pre.title() + kind.title() + str(i)
    else:
        check(stage == "displacement" and b in ("projected", "length"), "Invalid update")
        tag = f"{a}-{b}-{seed}"
    check(
        key == tag and (stage == "transfer" or (pre, kind) == ("none", "old")), "Mismatched label"
    )
    check(
        float(row["startup_s"]) == (1 / 32 if stage == "startup" else 1 / 8), "Invalid startup cap"
    )


def audit(root):
    end = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    required = {
        "plan.json",
        "index.csv",
        "example.npz",
        "example_flux.npz",
        "point.py",
        "model_check.py",
        "README.md",
        "LICENSE-fusion_surrogates",
    }
    check(set(end["files"]) == required, "Package contents changed")
    for name, stamp in end["files"].items():
        check(digest(root / name) == stamp, "Changed file " + name)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    check(plan["validation"] == 19 and tuple(plan["orders"]) == ORDERS, "Wrong split or seeds")
    with (root / "index.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len({r["key"] for r in rows}) == len(rows) == end["models"] == 110, "Incomplete index")
    check(
        Counter(r["family"] for r in rows) == {"startup": 20, "transfer": 30, "displacement": 60},
        "Layout",
    )
    with np.load(root / "example.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["features"], FEATURES)
        x = z["X"]
    with np.load(root / "example_flux.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["models"], [r["key"] for r in rows])
        expected = z["flux"]
    check(
        x.shape == (17, 10)
        and expected.shape == (len(rows), 17, 3)
        and np.isfinite(expected).all(),
        "Wrong example",
    )
    peak = 0.0
    for r, flux in zip(rows, expected, strict=True):
        validate(r)
        path = root / r["family"] / r["key"]
        check(digest(path.with_suffix(".qlknn")) == r["native_sha256"], "Changed native file")
        f = path.with_suffix(".npz")
        check(digest(f) == r["numpy_sha256"], "Changed NumPy file")
        with np.load(f, allow_pickle=False) as data:
            check(
                str(data["digest"]) == r["source_sha256"] and str(data["base"]) == plan["base"],
                "Different checkpoint",
            )
            _, got = predict(dict(data), x)
        check(np.isfinite(got).all(), "Nonfinite example")
        np.testing.assert_allclose(got, flux, rtol=1e-10, atol=1e-9)
        peak = max(peak, float(np.max(abs(got - flux))))
    print(len(rows), "models verified on", len(x), "rows. Maximum flux difference", peak)


if __name__ == "__main__":
    audit(Path(__file__).resolve().parent)
