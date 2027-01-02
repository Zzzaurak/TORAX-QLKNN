"""Offline check of three nested meshes for the two sensitive heat-source cases."""

from __future__ import annotations

import argparse
import csv
import math
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_location as base
else:
    import audit_location as base

CASES = ("current", "boundary")
LEVELS = (1, 2, 4)
PAIRS = (("OldOld", "MixOld"), ("avgA", "avgD"))
EXTRA = {"t4", "y4", "volume4", "flux4", "raw4"}


def norm(v, w):
    return np.sqrt(np.sum(v * v * w[..., None], axis=(0, 1)))


def margin(a, b, target, w):
    """Distance to the bisector, measured in the same time-volume norm as the score."""
    sep = norm(a - b, w)
    aerr = norm(a - target, w)
    berr = norm(b - target, w)
    require = base.need
    require(np.all(sep > 0), "Indistinguishable model predictions")
    distance = (aerr**2 - berr**2) / (2 * sep)
    np.testing.assert_allclose(
        norm(a - (target + distance * (a - b) / sep), w),
        norm(b - (target + distance * (a - b) / sep), w),
        atol=1.0e-13,
        rtol=1.0e-10,
    )
    return aerr, berr, distance


def validate(q):
    require = base.need
    old = {k: v for k, v in q.items() if k not in EXTRA}
    prior = base.validate(old, {"failed": []}, False)
    require(not prior["passed"] and set(q) == set(old) | EXTRA, "Wrong selection")
    t, y, vol, flux, raw = (q[k + "4"] for k in ("t", "y", "volume", "flux", "raw"))
    require(
        all(np.isfinite(q[k]).all() for k in EXTRA)
        and t.shape == (925,)
        and y.shape == (925, 25, 3)
        and vol.shape == (925, 25)
        and raw.shape == (925, 17, 12)
        and flux.shape == (925, 17, 3)
        and np.all(y > 0)
        and np.all(vol > 0),
        "Invalid added physics",
    )
    np.testing.assert_array_equal(base.times(t), [764, 924])
    np.testing.assert_allclose(
        raw[:, :, [7, 8, 9]], 0.5 * (y[:, 6:23] + y[:, 7:24]), rtol=1.0e-9, atol=1.0e-10
    )
    np.testing.assert_allclose(y[0], q["y2"][0], rtol=1.0e-11, atol=1.0e-12)
    np.testing.assert_allclose(t[::2], q["t2"], rtol=0, atol=1.0e-11)
    np.testing.assert_allclose(
        t[1::2], (q["t2"][1:] + q["t2"][:-1]) / 2, rtol=0, atol=1.0e-11
    )
    np.testing.assert_allclose(vol[::2], q["volume2"], rtol=1.0e-11, atol=1.0e-12)


def mesh(q, case, i, j):
    t = q["t" + str(i)]
    factor = j // i
    np.testing.assert_allclose(t, q["t" + str(j)][::factor], rtol=0, atol=1.0e-10)
    x = q["y" + str(i)]
    y = q["y" + str(j)][::factor]
    v = q["volume" + str(i)][:, :, None]
    rel = np.sqrt((v * (x - y) ** 2).sum(axis=1) / (v * y**2).sum(axis=1))
    a, b = np.unravel_index(rel.argmax(), rel.shape)
    ref, w = base.sample(q, j)
    gap = norm(base.sample(q, i)[0] - ref, w / 2)
    out = {
        "case": case,
        "coarse": i,
        "fine": j,
        "common": len(t),
        "peak": rel[a, b],
        "passed": bool(rel[a, b] < 0.01),
        "field": base.FIELDS[b],
        "time": t[a],
    }
    for k, f in enumerate(base.FIELDS):
        out["peak_" + f] = rel[:, k].max()
        out["rmse_" + f] = gap[k]
    return out


def compute(z):
    base.need(set(z) == set(CASES), "Missing case")
    quality = []
    profiles = []
    rankings = []
    for case, q in z.items():
        validate(q)
        for i, j in combinations(LEVELS, 2):
            quality.append(mesh(q, case, i, j))
        preds = {k: base.prediction(q, i) for i, k in enumerate(base.MODELS)}
        for level in LEVELS:
            fields = {"case": case, "level": level}
            t, x, vol = base.target(q, level)
            y, w = base.sample(q, level)
            w = w / 2
            wt = vol * base.integrate(t)[:, None]
            for i, k in enumerate(base.MODELS):
                err = norm(preds[k] - y, w)
                dense = norm(base.prediction(q, i, t) - x, wt)
                row = {**fields, "model": k}
                for n, f in enumerate(base.FIELDS):
                    row[f] = err[n]
                    row["dense_" + f] = dense[n]
                profiles.append(row)
            if level == 1:
                continue
            alternative = base.sample(q, level // 2)[0]
            span = norm(y - alternative, w)
            for ma, mb in PAIRS:
                ea, eb, signed = margin(preds[ma], preds[mb], y, w)
                prev = norm(preds[ma] - alternative, w) - norm(
                    preds[mb] - alternative, w
                )
                for n, f in enumerate(base.FIELDS):
                    change = ea[n] - eb[n]
                    rankings.append(
                        {
                            **fields,
                            "first": ma,
                            "second": mb,
                            "field": f,
                            "gain": change,
                            "previous": prev[n],
                            "opposite": bool(prev[n] * change < 0),
                            "distance": abs(signed[n]),
                            "grid": span[n],
                            "robust": bool(abs(signed[n]) > span[n]),
                        }
                    )
    return {"quality": quality, "profiles": profiles, "rankings": rankings}


def check_original(arrays, bundle, record):
    base.need(
        record["bundle"] == base.digest(bundle / "manifest.json"), "New source archive"
    )
    index = base.read(bundle / "manifest.json")
    base.need(
        index["inputs"] == base.digest(bundle / "inputs.json"), "Different inputs"
    )
    old = base.read(bundle / "inputs.json")
    base.need(
        tuple(old["names"]) == base.MODELS and old["weights"] == record["models"],
        "New models",
    )
    for case, q in arrays.items():
        snapshot = old["cases"]["displaced-" + case]
        fp = bundle / ("displaced-" + case + ".npz")
        meta = record["runs"][case]
        base.need(
            snapshot["file"] == base.digest(fp) == meta["parent_file"]
            and snapshot["2"]["primary"] == meta["parent_run"],
            "Unbound parent",
        )
        with np.load(fp, allow_pickle=False) as src:
            base.need(set(src) == set(q) - EXTRA, "Original fields missing")
            for k in src:
                np.testing.assert_array_equal(q[k], src[k])


def verify(folder, bundle=None):
    meta = base.read(folder / "manifest.json")
    base.need(
        meta["audit"] == base.digest(Path(__file__))
        and meta["library"] == base.digest(Path(base.__file__)),
        "Verifier changed",
    )
    base.need(
        set(meta["runs"]) == set(CASES) and set(meta["models"]) == set(base.MODELS),
        "Wrong design",
    )
    z = {}
    for k in CASES:
        f = folder / (k + ".npz")
        base.need(
            base.digest(f) == meta["runs"][k]["data"], "Changed numerical evidence"
        )
        with np.load(f, allow_pickle=False) as data:
            z[k] = dict(data)
    if bundle is not None:
        check_original(z, bundle, meta)
    tables = compute(z)
    base.need(set(tables) == set(meta["tables"]), "Wrong table list")
    for name, records in tables.items():
        fp = folder / (name + ".csv")
        base.need(base.digest(fp) == meta["tables"][name], "Changed table")
        with fp.open(encoding="utf-8", newline="") as src:
            for prior, actual in zip(csv.DictReader(src), records, strict=True):
                base.need(prior.keys() == actual.keys(), "Wrong columns")
                for k, v in actual.items():
                    if isinstance(v, (str, bool, int)):
                        base.need(str(v) == prior[k], "Wrong " + k)
                    else:
                        base.need(
                            math.isclose(
                                float(prior[k]),
                                float(v),
                                rel_tol=1.0e-9,
                                abs_tol=1.0e-12,
                            ),
                            "Changed " + k,
                        )
        print(name, len(records))
    print("Checked L1, L2 and L4 physical paths plus 36 frozen predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    verify(args.folder, args.bundle)
