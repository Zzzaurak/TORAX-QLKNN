"""Rebuild all held-power and physics profiles without the TORAX or JAX packages."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

METHODS = ("raw", "linear", "residual", "offset20", "shrink")
PHYSICAL = (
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
KEYS = ("reference0", "primary0", "avgA", "avgD")
NUMBERS = ("19", "17", "21", "23")
T = np.arange(0, 81, 2)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(home, label):
    with np.load(home / label, allow_pickle=False) as b:
        return dict(b)


def coefficient(a):
    """At equal spacing the three prediction residuals are multiples of one vector."""
    np.testing.assert_array_equal(a["t"], T)
    np.testing.assert_array_equal(a["powers"], [18, 20, 22])
    w = a["weight"][1:, :, None]
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1.0e-12)
    x, y = [np.diff(a[k], n=2, axis=0)[0, 1:] for k in ("prediction", "truth")]
    num = np.einsum("ijl,ijl,ij->l", x, y, w[..., 0])
    den = np.einsum("ijl,ijl,ij->l", x, x, w[..., 0])
    b = np.array(
        [
            min(1, max(0, s / v)) if 2.25 * v > 1.0e-20 else 0.0
            for s, v in zip(num, den, strict=True)
        ]
    )
    np.testing.assert_allclose(b, a["fraction"], atol=1.0e-12, rtol=1.0e-11)
    return b


def rebuild(a, raw, case, beta):
    truth, model = a["truth"], a["prediction"]
    offset = truth - model
    out = {"raw": raw.copy(), "offset20": raw + offset[1]}
    if case in NUMBERS:
        # Independently spell out all four interpolation and extrapolation weights.
        c = {
            "17": (1.5, -0.5, 0.0),
            "19": (0.5, 0.5, 0.0),
            "21": (0.0, 0.5, 0.5),
            "23": (0.0, -0.5, 1.5),
        }
        line = np.tensordot(c[case], truth, axes=1)
        full = raw + np.tensordot(c[case], offset, axes=1)
        out.update(linear=line, residual=full, shrink=(1 - beta) * line + beta * full)
    for y in out.values():
        y[0] = raw[0]
    return out


def check_row(row, ref, y, stop):
    n = stop // 2 + 1
    y = y[1:n]
    w = ref["w"][1:n]
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1.0e-12)
    np.testing.assert_array_equal(ref["t"][:n], T[:n])
    e = np.einsum("ij,ijk->ik", w, (y - ref["y"][1:n]) ** 2)
    expected = dict(zip(("ti", "te", "ne"), np.sqrt(e.mean(axis=0)), strict=True))
    expected.update(te_2=np.sqrt(e[0, 1]), te_end=np.sqrt(e[-1, 1]), minimum=y.min())
    need(row["positive"] == str(bool(y.min() > 0)), "Changed positivity tag")
    if stop == 80:
        expected.update(
            te_to78=np.sqrt(e[:39, 1].mean()),
            ne_to78=np.sqrt(e[:39, 2].mean()),
            te_no_first=np.sqrt(e[1:, 1].mean()),
            te_no_events=np.sqrt(np.delete(e[:, 1], [0, 9, 10]).mean()),
        )
    diff = np.array([float(row[k]) - v for k, v in expected.items()])
    np.testing.assert_allclose(diff, 0.0, rtol=0, atol=2.0e-12)
    return abs(diff).max()


def required(rows):
    base = set(product(NUMBERS, KEYS, METHODS, (1, 2), (80,)))
    if rows == 160:
        return base
    need(rows in (320, 480), "Wrong score count")
    cuts = (4,) if rows == 320 else (4, 80)
    return base | set(product(PHYSICAL, KEYS, ("raw", "offset20"), (1, 2), cuts))


def verify(root):
    home = root.resolve()
    doc = json.loads((home / "manifest.json").read_text())
    need(doc["steps"] == 128, "Different startup")
    for k, h in doc["files"].items():
        p = home / k
        need(p.resolve().is_relative_to(home) and not p.is_symlink(), "Invalid path")
        with p.open("rb") as f:
            need(hashlib.file_digest(f, "sha256").hexdigest() == h, k)
    used = {"profile_offset.py", "audit_offsets.py", "README.md", "scores.csv", "device.csv"}
    with (home / "device.csv").open(newline="", encoding="utf8") as f:
        gaps = list(csv.DictReader(f))
    need(
        len(gaps) == 16 and {(r["power"], r["model"]) for r in gaps} == set(product(NUMBERS, KEYS)),
        "Missing devices",
    )
    with (home / "scores.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == doc["rows"], "Missing scores")
    want = required(len(rows))
    data = {}
    for k in KEYS:
        name = f"anchors/{k}.npz"
        a = load(home, name)
        used.add(name)
        data[k] = (a, coefficient(a))
    agg = defaultdict(list)
    peak = 0.0
    for r in rows:
        c, k, tag = (r[x] for x in ("case", "model", "method"))
        j, n = int(r["level"]), int(r["end"])
        key = (c, k, tag, j, n)
        need(key in want, "Unexpected record")
        want.remove(key)
        a, b = data[k]
        source, profile = f"reference/{c}-{j}.npz", f"predictions/{c}-{k}.npz"
        used.update([source, profile])
        ref, raw = load(home, source), load(home, profile)
        np.testing.assert_array_equal(raw["t"], T)
        np.testing.assert_allclose(ref["rho"], a["rho"], atol=1.0e-12)
        predicted = rebuild(a, raw["y"], c, b)
        peak = max(peak, check_row(r, ref, predicted[tag], n))
        if c not in NUMBERS:
            need(r["passed"] == str(float(r["peak"]) < 0.01), "Wrong grid label")
        if c in ("17", "21", "23") and j == 2:
            agg[k, tag].append(float(r["te"]))
    need(not want and set(doc["files"]) == used, "Incomplete audit")
    for k in KEYS:
        print("Test Te", k, {tag: float(np.mean(agg[k, tag])) for tag in METHODS})
    print("Checked", len(rows), "scores. Maximum absolute difference", peak)
    return peak


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
