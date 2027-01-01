"""Verify six averaged networks and their forecasts without loading JAX or TORAX."""

from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from qlk711.point import predict

    from .audit_series import SCENARIOS, digest, errors, indices, need
else:
    from audit_series import SCENARIOS, digest, errors, indices, need
    from weights.point import predict


GROUPS = tuple(x + y for x, y in product(("None", "Old", "Mix"), ("Old", "Mix")))
POWERS = ("19", "17", "21", "23")
METRICS = ("ti", "te", "ne")


def compare_members(y, ref):
    """Compute per-member scores and score the averaged profile separately."""
    need(
        y.shape == (5, 41, 16, 3) and np.isfinite(y).all() and np.min(y) > 0,
        "Five matched profiles required",
    )
    q = indices(ref["t"], np.arange(0, 81, 2))
    truth = ref["y"][q]
    np.testing.assert_allclose(
        y[:, 0], np.broadcast_to(truth[0], y[:, 0].shape), rtol=1.0e-11, atol=1.0e-12
    )
    w = ref["weight"][q[1:], :, None]
    member = np.sqrt(np.mean(np.sum(w * (y[:, 1:] - truth[1:]) ** 2, axis=2), axis=1))
    ensemble = np.sqrt(np.mean(np.sum(w * (y.mean(axis=0)[1:] - truth[1:]) ** 2, axis=1), axis=0))
    return member, ensemble


def expected(include_cases):
    keys = set(product(GROUPS, POWERS, (64, 128, 256), (2,), (80,)))
    if include_cases:
        keys.update(product(GROUPS, SCENARIOS, (128,), (1, 2), (4, 80)))
    return keys


def check_models(base):
    info = json.loads((base / "models.json").read_text())
    sample = load(base / "example.npz")
    need(
        set(info["models"]) == set(GROUPS) and info["example"] == digest(base / "example.npz"),
        "Model index",
    )
    for k, v in info["models"].items():
        need(len(v["inputs"]) == 5 and v["points"] > 0, "Invalid lineage")
        for ext, t in [(".qlknn", "native"), (".npz", "numpy")]:
            need(digest(base / (k + ext)) == v[t], "Changed model")
        a = load(base / (k + ".npz"))
        need(str(a["digest"]) == v["snapshot"]["sha256"], "Training checkpoint mismatch")
        _, result = predict(a, sample["X"])
        np.testing.assert_allclose(result, sample[k], rtol=1.0e-10, atol=1.0e-9)
    return info


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def verify(home):
    root = home.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    for k, h in manifest["files"].items():
        f = root / k
        need(f.resolve().is_relative_to(root) and not f.is_symlink() and digest(f) == h, k)
    check_models(root / "weights")
    want = expected(manifest["physical"])
    with (root / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) == len(want), "Wrong table size")
    vals = {}
    used = {
        "audit_transfer.py",
        "audit_series.py",
        "README.md",
        "scores.csv",
        "weights/models.json",
        "weights/example.npz",
        "weights/point.py",
        "weights/LICENSE-fusion_surrogates",
    }
    used.update("weights/" + k + e for k, e in product(GROUPS, (".qlknn", ".npz")))
    high = 0.0
    for r in rows:
        key, c = r["model"], r["case"]
        n, j, m = [int(r[a]) for a in ("steps", "level", "end")]
        q = (key, c, n, j, m)
        need(q in want, "Duplicate or wrong record")
        want.remove(q)
        files = (f"reference/{c}-{j}.npz", f"forecasts/{c}-{key}-{n}.npz")
        used.update(files)
        data, z = (load(root / s) for s in files)
        v = errors(data, z, m, True)
        if c in POWERS and n in (64, 128):
            path = f"members/{c}-{key}-{n}.npz"
            used.add(path)
            raw = load(root / path)
            np.testing.assert_array_equal(raw["seed"], 20261210 + 101 * np.arange(5))
            member, average = compare_members(raw["y"], data)
            for i, name in enumerate(METRICS):
                v["individual_" + name] = member[:, i].mean()
                v["profile_" + name] = average[i]
        if c not in POWERS:
            need(r["passed"] == str(float(r["peak"]) < 0.01), "Inconsistent resolution check")
        for field, a in v.items():
            gap = abs(float(r[field]) - a)
            need(gap < 1.0e-11, "Changed score")
            high = max(high, gap)
        vals[q] = v
    need(used == set(manifest["files"]) and not want, "Incomplete file set")
    for k in GROUPS:
        outcome = {
            n: float(np.mean([vals[k, p, n, 2, 80]["te"] for p in POWERS[1:]]))
            for n in (64, 128, 256)
        }
        print(k, "mean Te", outcome)
    print("Verified six point models,", len(rows), "scores. Maximum absolute discrepancy", high)
    return high


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
