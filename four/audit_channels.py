"""Recompute channel replacement profiles and differences with NumPy only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

POWERS = (19, 17, 21, 23)
STEPS = (64, 128, 256)
CELLS = ("NN", "NF", "FN", "FF")
CHANGES = (("NN", "NF"), ("NN", "FN"), ("FN", "FF"), ("NF", "FF"))
FIELDS = ("ti", "te", "ne")
SCOPES = ("archive", "endpoint", "full", "early", "late")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quadrature(scope, t, weights):
    """Return weights normalised separately on each time window."""
    check(scope in SCOPES and np.all(weights > 0), "Unknown window or cell")
    np.testing.assert_allclose(weights.sum(), 1, atol=1.0e-12, rtol=0)
    keep = np.zeros(len(t))
    if scope in ("archive", "endpoint"):
        keep[-1] = 1
    else:
        a, b = {"full": (78.0, 80.0), "early": (78.0, 79.0), "late": (79.0, 80.0)}[scope]
        inside = (t[:-1] >= a) & (t[1:] <= b)
        dt = np.diff(t) * inside / (2 * (b - a))
        keep[:-1] += dt
        keep[1:] += dt
    np.testing.assert_allclose(keep.sum(), 1.0, rtol=0, atol=1.0e-13)
    return keep[:, None] * weights[None, :]


def difference(a, b, target, w):
    """Split the signed Te RMSE difference exactly using the midpoint identity."""
    check(
        a.shape == b.shape == target.shape == (*w.shape, 3)
        and w.ndim == 2
        and np.all(np.isfinite([a, b, target]))
        and min(a.min(), b.min(), target.min()) > 0
        and np.all(w >= 0),
        "Invalid channel profiles",
    )
    np.testing.assert_allclose(w.sum(), 1.0, atol=1.0e-12, rtol=0)
    ta, na = a[..., 1], a[..., 2]
    tb, nb = b[..., 1], b[..., 2]
    y = target[..., 1]
    left, right = [float(np.sqrt((w * (v - y) ** 2).sum())) for v in (ta, tb)]
    pressure = 2 * (nb * tb - na * ta) / (na + nb)
    density = -(ta + tb) * (nb - na) / (na + nb)
    np.testing.assert_allclose(pressure + density, tb - ta, rtol=1.0e-11, atol=3.0e-14)
    factor = w * ((ta - y) + (tb - y)) / (right + left) if right + left else np.zeros_like(w)
    parts = np.stack([pressure * factor, density * factor])
    expected = np.sum(parts, axis=(1, 2))
    np.testing.assert_allclose(expected.sum(), right - left, atol=2.0e-13, rtol=1.0e-10)
    align = float(np.sum(w * (tb - ta) * (nb - na)))
    scale = float(np.sqrt(np.sum(w * (tb - ta) ** 2) * np.sum(w * (nb - na) ** 2)))
    result = {
        "before": left,
        "after": right,
        "change": right - left,
        "product": expected[0],
        "density": expected[1],
        "cosine": align / scale if scale else None,
    }
    return result, parts.sum(axis=1)


def case_tables(z, mw, rows):
    rho = z["rho"]
    mask = (rho >= 0.25) & (rho < 0.90)
    volume = z["volume"]
    check(
        rho.shape == volume.shape == (25,)
        and mask.sum() == 16
        and np.all(np.diff(rho) > 0)
        and np.min(volume) > 0,
        "Wrong physical domain",
    )
    w = volume[mask] / volume[mask].sum()
    start, stop = z["start"], z["target"]
    check(
        start.shape == stop.shape == (25, 3) and min(start.min(), stop.min()) > 0,
        "Missing reference",
    )
    paths = {}
    maxima = []
    for n in STEPS:
        t = z[f"t_{n}"]
        np.testing.assert_array_equal(t, np.linspace(78.0, 80.0, n + 1))
        for cell in CELLS:
            x = z[f"{cell}_{n}"]
            check(x.shape == (n + 1, 25, 3) and x.min() > 0, "Incomplete path")
            np.testing.assert_array_equal(x[0], start)
            paths[n, cell] = x[:, mask]
            if n > 64:
                previous = z[f"{cell}_{n // 2}"]
                finer = x[::2]
                gap = np.sqrt(
                    np.einsum("j,ijk->ik", volume, (previous - finer) ** 2)
                    / np.einsum("j,ijk->ik", volume, finer**2)
                )
                maxima.append(float(gap.max()))
                rows["grids"].append(
                    {
                        "power": mw,
                        "upper": n,
                        "key": cell,
                        "peak": maxima[-1],
                        "passed": maxima[-1] < 0.01,
                    }
                )
    for n, scope in product(STEPS, SCOPES):
        head = {"power": mw, "steps": n, "window": scope, "sensitive": max(maxima) >= 0.01}
        goal = paths[n, "FF"]
        if scope == "archive":
            goal = np.broadcast_to(stop[mask], goal.shape)
        weight = quadrature(scope, z[f"t_{n}"], w)
        scores = {}
        for cell in CELLS:
            gap = paths[n, cell] - goal
            values = np.sqrt(np.einsum("ij,ijk->k", weight, gap**2))
            scores[cell] = values
            rows["metrics"].append(
                {**head, "key": cell, **dict(zip(FIELDS, values, strict=True))}
            )
        for first, second in CHANGES:
            change, radial = difference(paths[n, first], paths[n, second], goal, weight)
            key = {**head, "old": first, "new": second}
            np.testing.assert_allclose(
                [change["before"], change["after"]],
                [scores[first][1], scores[second][1]],
                rtol=1.0e-11,
                atol=2.0e-13,
            )
            rows["terms"].append({**key, **change})
            for i, r in enumerate(rho[mask]):
                rows["radial"].append(
                    {
                        **key,
                        "rho": r,
                        "product": radial[0, i],
                        "density": radial[1, i],
                        "change": radial[:, i].sum(),
                    }
                )


def compute(path):
    expected = {
        "rho",
        "volume",
        "start",
        "target",
        *(f"t_{n}" for n in STEPS),
        *(f"{cell}_{n}" for cell, n in product(CELLS, STEPS)),
    }
    rows = {k: [] for k in ("grids", "metrics", "terms", "radial")}
    for mw in POWERS:
        with np.load(path / f"{mw}.npz", allow_pickle=False) as source:
            z = dict(source)
        check(
            set(z) == expected
            and all(x.dtype == np.float64 and np.isfinite(x).all() for x in z.values()),
            "Unexpected input arrays",
        )
        case_tables(z, mw, rows)
    check([len(t) for t in rows.values()] == [32, 240, 240, 3840], "Missing channel scores")
    return rows


def verify(path):
    manifest = json.loads((path / "manifest.json").read_text())
    check(manifest["audit"] == digest(Path(__file__)), "Changed audit code")
    check(
        set(manifest["paths"]) == {f"{mw}.npz" for mw in POWERS}
        and all(digest(path / k) == v for k, v in manifest["paths"].items()),
        "Changed inputs",
    )
    rows = compute(path)
    check(set(rows) == set(manifest["tables"]), "Missing tables")
    for name, expected in rows.items():
        f = path / (name + ".csv")
        check(digest(f) == manifest["tables"][name], "Table changed")
        with f.open(newline="", encoding="utf-8") as stream:
            for row, stored in zip(expected, csv.DictReader(stream), strict=True):
                check(row.keys() == stored.keys(), "Header mismatch")
                for k, v in row.items():
                    if v is None or isinstance(v, (int, str, bool)):
                        check(stored[k] == ("" if v is None else str(v)), "Wrong metadata")
                    else:
                        check(
                            math.isclose(float(stored[k]), v, rel_tol=1e-10, abs_tol=1e-12),
                            "Inconsistent " + name,
                        )
    print("Checked 48 channel paths, 32 mesh comparisons and 240 decompositions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
