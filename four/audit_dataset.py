"""Offline numeric checks for the ten-scenario QuaLiKiz 2.8.7 experiment archive.

Run as 'python audit_dataset.py' in the unpacked directory. Only NumPy is required.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PARTS = {
    "training": ("wave", "location", "width", "temperature", "density"),
    "control": ("control",),
    "held_out": ("current", "boundary", "circular", "jprofile"),
}
FEATURES = ("Ati", "Ate", "Ane", "Ani", "q", "smag", "x", "Ti_Te", "LogNuStar", "normni")
CHANNELS = ("efi_GB_main_ion", "efe_GB", "pfe_GB")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def arrays(fp):
    with np.load(fp, allow_pickle=False) as z:
        v = dict(z)
    for name, x in v.items():
        if np.issubdtype(x.dtype, np.number):
            check(np.isfinite(x).all(), f"Non-finite {name} in {fp.name}")
    check(tuple(v["features"]) == FEATURES and tuple(v["channels"]) == CHANNELS, "Column mismatch")
    return v


def trajectory(v, end):
    n = len(v["t"])
    points = end // 2 + 1
    check(v["y"].shape == (n, 25, 3) and v["volume"].shape == (n, 25), "Profile shape")
    check(
        np.all(v["volume"] > 0) and np.all(v["y"] > 0) and np.all(np.diff(v["t"]) > 0),
        "Physical state",
    )
    check(
        v["x"].shape == (points, 17, 10) and v["flux"].shape == (points, 17, 3),
        "Missing flux planes",
    )
    check(len(v["spectrum"]) == points and np.all(np.diff(v["spectrum"]) > 0), "Spectrum sequence")
    check(v["indices"][0] == 0 and v["indices"][-1] == n - 1, "Wrong endpoints")
    np.testing.assert_array_equal(v["t"][v["indices"]], np.arange(0, end + 1, 2))
    np.testing.assert_allclose(v["rho_face"][7:24], np.arange(7, 24) * 0.04, atol=1e-12, rtol=0)
    return n


def training(v, anchor):
    n = len(v["t"])
    check(v["x"].shape == (n, 17, 10) and v["y"].shape == (n, 17, 3), "Wrong training columns")
    np.testing.assert_array_equal(v["t"], anchor["t"])
    np.testing.assert_array_equal(v["anchors"], anchor["indices"])
    np.testing.assert_array_equal(v["spectrum"][v["anchors"]], anchor["spectrum"])
    np.testing.assert_array_equal(v["y"][v["anchors"]], anchor["flux"])
    np.testing.assert_allclose(v["x"][v["anchors"]], anchor["x"], rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(v["rho"], anchor["rho_face"][7:24])
    dt = np.diff(v["t"])
    w = np.r_[dt[0], dt[:-1] + dt[1:], dt[-1]] / (2 * dt.sum())
    np.testing.assert_allclose(v["weight"], w, rtol=1e-12, atol=1e-16)
    return n * 17


def grid(a, b):
    np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1e-9)
    np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1e-11)
    x, y, v = a["y"], b["y"][::2], a["volume"][:, :, None]
    return np.sqrt((v * (x - y) ** 2).sum(axis=1) / (v * y**2).sum(axis=1))


def intervals(name, a, b):
    values = grid(a, b)
    rows = []
    for lo, hi in zip(a["indices"][:-1], a["indices"][1:], strict=True):
        part = values[lo : hi + 1]
        r, c = np.unravel_index(part.argmax(), part.shape)
        rows.append(
            {
                "case": name,
                "from_s": int(a["t"][lo]),
                "to_s": int(a["t"][hi]),
                "peak": float(part.max()),
                "worst_time_s": float(a["t"][lo + r]),
                "channel": ("ti", "te", "ne")[c],
                "pass_interval": bool(part.max() < 0.01),
                "pass_to_here": bool(values[: hi + 1].max() < 0.01),
            }
        )
    return rows


def inspect(root, end, with_training):
    rows = []
    records = 0
    for group, case_names in PARTS.items():
        for name in case_names:
            anchors = []
            for level in (1, 2):
                src = root / group / f"{name}-L{level}.npz"
                v = arrays(src)
                n = trajectory(v, end)
                if end == 80:
                    check(n == 1 + 1991 * level, "Incorrect number of physical time nodes")
                if with_training and group == "training":
                    records += training(arrays(root / group / "flux" / src.name), v)
                anchors.append(v)
            rows.extend(intervals(name, *anchors))
    if with_training:
        check(records == 507875, "Unexpected number of flux pairs")
    return rows, records


def verify(root):
    stamp = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    names = {str(p.relative_to(root)) for p in root.rglob("*.npz")}
    check(names == set(stamp["npz"]), "Numeric archive contents changed")
    for name, digest in stamp["npz"].items():
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, "Checksum mismatch")
    rows, n = inspect(root, stamp["end"], stamp["training"])
    with (root / "quality.csv").open(encoding="utf-8") as f:
        saved = list(csv.DictReader(f))
    for actual, written in zip(rows, saved, strict=True):
        for k, x in actual.items():
            if isinstance(x, float):
                np.testing.assert_allclose(x, float(written[k]), rtol=1e-11, atol=1e-15)
            else:
                check(str(x) == written[k], "Quality classification changed")
    check(n == stamp["rows"], "Training row count")
    print(f"Verified {len(names)} numeric files and {n:,} pointwise training rows.")
    for t in sorted({4, 18, stamp["end"]}):
        if t <= stamp["end"]:
            count = sum(v["to_s"] == t and v["pass_to_here"] for v in rows)
            print(f"Through {t}s: {count}/10 below 1% at every common node.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
