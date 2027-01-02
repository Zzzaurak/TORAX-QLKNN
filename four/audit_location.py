"""Portable NumPy-only audit of the four-second displaced heat-source tests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

BACKGROUNDS = ("wave", "width", "current", "boundary", "jprofile", "circular")
PLACES = ("standard", "displaced")
SHAPE = ("jprofile", "circular")
MODELS = (
    "reference0",
    "primary0",
    "avgA",
    "avgD",
    *(a + b for a, b in product(("None", "Old", "Mix"), ("Old", "Mix"))),
    *(
        "-".join(k)
        for k in product(("original", "deployed"), ("old", "mix"), ("mean", "pcgrad"))
    ),
)
LEVELS = (1, 2)
FIELDS = ("ti", "te", "ne")
SAMPLES = (2.0, 4.0)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sets(pilot):
    if pilot:
        return product(["standard"], SHAPE)
    return product(PLACES, ("control", *BACKGROUNDS))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write_table(fp, rows):
    with fp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def active(rho):
    keep = (rho >= 0.25) & (rho < 0.90)
    need(rho.shape == (25,) and np.all(np.diff(rho) > 0.0) and keep.sum() == 16, "Wrong cells")
    return keep


def times(t):
    need(
        t.ndim == 1 and np.isfinite(t).all() and np.all(np.diff(t) > 0) and t[0] == 0.0,
        "Invalid clock",
    )
    z = np.abs(t[:, None] - SAMPLES).argmin(axis=0)
    need(np.allclose(t[z], SAMPLES, rtol=0.0, atol=1.0e-9), "Missing sample time")
    need(z[1] == len(t) - 1, "Unexpected forecast horizon")
    return z


def weight(x):
    need(
        x.ndim == 2 and x.shape[1] == 16 and np.isfinite(x).all() and x.min() > 0,
        "Invalid volumes",
    )
    return x / x.sum(axis=1, keepdims=True)


def integrate(t):
    h = np.diff(t)
    need(len(h) > 0 and h.min() > 0 and t[0] == 0.0 and t[-1] == 4.0, "Integration grid")
    return (np.r_[0.0, h] + np.r_[h, 0.0]) / 8


def interpolate(target, t, y):
    j = np.clip(np.searchsorted(t, target), 1, len(t) - 1)
    alpha = np.clip((target - t[j - 1]) / (t[j] - t[j - 1]), 0.0, 1.0)
    return y[j - 1] + alpha[:, None, None] * (y[j] - y[j - 1])


def measure(estimate, truth, alternate, w):
    """Dot products are evaluated after including the quadrature weights."""
    need(
        estimate.shape == truth.shape == alternate.shape == w.shape
        and np.all(np.isfinite([estimate, truth, alternate, w]))
        and np.min(w) >= 0
        and abs(w.sum() - 1) < 1e-10,
        "Incompatible measurements",
    )
    dot = lambda a, b: float(np.sum(w * a * b))
    length = lambda a: math.sqrt(dot(a, a))
    signal = length(truth)
    prediction = length(estimate)
    difference = length(estimate - truth)
    grid = length(truth - alternate)
    result = {
        "signal": signal,
        "prediction": prediction,
        "error": difference,
        "grid": grid,
        "dot": dot(estimate, truth),
        "relative": None,
        "gain": None,
        "cosine": None,
        "orthogonal": None,
        "along": None,
        "to_zero_gain": None,
        "to_equal_error": None,
    }
    if signal > 1.0e-12:
        gain = result["dot"] / signal**2
        transverse = length(estimate - gain * truth)
        along = (gain - 1) * signal
        need(
            math.isclose(
                along**2 + transverse**2, difference**2, rel_tol=1.0e-10, abs_tol=1.0e-14
            ),
            "Projection error",
        )
        result.update(
            relative=difference / signal, gain=gain, orthogonal=transverse, along=along
        )
        if prediction > 1.0e-12:
            result.update(
                cosine=result["dot"] / (prediction * signal),
                to_zero_gain=abs(result["dot"]) / prediction,
                to_equal_error=abs(difference**2 - signal**2) / (2 * prediction),
            )
    return result


def validate(q, info, geometry):
    mask = active(q["rho"])
    required = {"rho"}
    for j in LEVELS:
        for k in ("t", "y", "volume", "flux", "raw"):
            name = k + str(j)
            required.add(name)
            need(np.isfinite(q[name]).all(), "Non-finite reference data")
        t, y, vol, flux, raw = [q[k + str(j)] for k in ("t", "y", "volume", "flux", "raw")]
        ix = times(t)
        n = len(t)
        need(
            n == 231 * j + 1
            and ix[0] == 191 * j
            and y.shape == (n, 25, 3)
            and y.min() > 0
            and vol.shape == (n, 25)
            and vol.min() > 0
            and flux.shape == (n, 17, 3)
            and raw.shape == (n, 17, 12),
            "Invalid physical path",
        )
        np.testing.assert_allclose(
            raw[:, :, [7, 8, 9]], 0.5 * (y[:, 6:23] + y[:, 7:24]), atol=1.0e-10, rtol=1.0e-9
        )
    np.testing.assert_allclose(q["t1"], q["t2"][::2], rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(q["volume1"], q["volume2"][::2], rtol=1e-11)
    np.testing.assert_allclose(q["y1"][0], q["y2"][0], rtol=1e-11)
    vol = q["volume1"][:, :, None]
    delta = q["y1"] - q["y2"][::2]
    grid = np.sqrt(np.sum(vol * delta**2, axis=1) / np.sum(vol * q["y2"][::2] ** 2, axis=1))
    missing = []
    for i in range(len(MODELS)):
        for j in [0, 1, 2] if geometry else [0]:
            key = f"s{j}_{i}" if j else "i" + str(i)
            if key not in q:
                missing.append(key)
                continue
            required.add(key)
            stamp = "t" + str(j) if j else "clock" + str(i)
            required.add(stamp)
            t, y = q[stamp], q[key]
            times(t)
            need(
                y.shape == (len(t), 16, 3) and np.isfinite(y).all() and y.min() > 0,
                "Wrong prediction",
            )
            np.testing.assert_allclose(y[0], q["y2"][0, mask], rtol=1e-10, atol=1.0e-11)
            if not j:
                need(
                    np.all(np.diff(t) <= np.where(t[:-1] < 2 - 1.0e-10, 1 / 64, 1) + 1.0e-9),
                    "Wrong cap",
                )
    need(
        set(missing) == set(info["failed"]) and set(q) == required,
        "Missing values or extra content",
    )
    r, c = np.unravel_index(grid.argmax(), grid.shape)
    return {
        "peak": float(grid.max()),
        "when": q["t1"][r],
        "field": FIELDS[c],
        "passed": bool(grid.max() < 0.01),
        "failed": len(missing),
    }


def target(q, j):
    m = active(q["rho"])
    t = q["t" + str(j)]
    return t, q["y" + str(j)][:, m], weight(q["volume" + str(j)][:, m])


def sample(q, j):
    t, y, w = target(q, j)
    k = times(t)
    return y[k], w[k]


def prediction(q, i, t=None, stable=0):
    key = f"s{stable}_{i}" if stable else "i" + str(i)
    if key not in q:
        return None
    clock = q["t" + str(stable) if stable else "clock" + str(i)]
    if t is None:
        return q[key][times(clock)]
    if stable:
        np.testing.assert_allclose(clock, t, atol=1.0e-10, rtol=0.0)
        return q[key]
    return interpolate(t, clock, q[key])


def geometry(inputs, place, status):
    a, b = [inputs[place, c] for c in ("circular", "jprofile")]
    for j in LEVELS:
        t, u, w = target(a, j)
        tb, v, _ = target(b, j)
        np.testing.assert_array_equal(t, tb)
        signal = u - v
        tc, r, _ = target(a, 3 - j)
        td, s, _ = target(b, 3 - j)
        np.testing.assert_array_equal(tc, td)
        other = interpolate(t, tc, r - s)
        last = times(t)
        quadratures = {
            "first": (last[:1], np.ones(1)),
            "last": (last[1:], np.ones(1)),
            "frames": (last, np.full(2, 0.5)),
            "integral": (slice(None), integrate(t)),
        }
        for method, level in (("implicit", 0), ("sbdf", j)):
            for i, name in enumerate(MODELS):
                x, y = prediction(a, i, t, level), prediction(b, i, t, level)
                if x is None or y is None:
                    continue
                f = x - y
                head = {"location": place, "level": j, "method": method, "model": name}
                for window, (ix, tau) in quadratures.items():
                    weights = w[ix] * tau[:, None]
                    for h, key in enumerate(FIELDS):
                        stats = measure(f[ix, :, h], signal[ix, :, h], other[ix, :, h], weights)
                        status["geometry"].append(
                            dict(
                                **head,
                                field=key,
                                window=window,
                                **stats,
                                circular_rmse=math.sqrt(
                                    np.sum(weights * (x[ix, :, h] - u[ix, :, h]) ** 2)
                                ),
                                original_rmse=math.sqrt(
                                    np.sum(weights * (y[ix, :, h] - v[ix, :, h]) ** 2)
                                ),
                            )
                        )
                rho = a["rho"][active(a["rho"])]
                for k in last:
                    for n, pos in enumerate(rho):
                        ref, pred = signal[k, n, 1], f[k, n, 1]
                        cell = w[k, n]
                        status["cells"].append(
                            dict(
                                **head,
                                time=t[k],
                                rho=pos,
                                weight=cell,
                                truth=ref,
                                estimate=pred,
                                dot=pred * ref * cell,
                                error2=cell * (pred - ref) ** 2,
                            )
                        )
                norm = np.sqrt(np.sum(w * signal[:, :, 1] ** 2, axis=1))
                error = np.sqrt(np.sum(w * (signal[:, :, 1] - f[:, :, 1]) ** 2, axis=1))
                dots = np.sum(w * signal[:, :, 1] * f[:, :, 1], axis=1)
                for time, q, e, z in zip(t, norm, error, dots, strict=True):
                    status["time"].append(
                        dict(
                            **head,
                            time=time,
                            signal=q,
                            error=e,
                            dot=z,
                            relative=e / q if q > 1.0e-12 else None,
                            gain=z / q**2 if q > 1.0e-12 else None,
                        )
                    )


def profiles(inputs, quality, results):
    left = inputs["displaced", "control"]
    offset = sample(left, 2)[0]
    for case, j in product(BACKGROUNDS, LEVELS):
        z = inputs["displaced", case]
        t, u, all_w = target(z, j)
        ix = times(t)
        truth, w = u[ix], all_w[ix] / 2
        dense_w = integrate(t)[:, None] * all_w
        head = {
            "case": case,
            "level": j,
            "passed": quality["displaced", case]["passed"],
            "held": case not in ("wave", "width"),
        }

        def save(name, kind, y, raw=None, cfg=head, truth=truth, w=w, dense=dense_w, ref=u):
            record = dict(**cfg, model=name, kind=kind, positive=bool(np.min(y) > 0.0))
            for h, k in enumerate(FIELDS):
                record[k] = math.sqrt(np.sum(w * (truth[:, :, h] - y[:, :, h]) ** 2))
                record["dense_" + k] = (
                    math.sqrt(np.sum(dense * (ref[:, :, h] - raw[:, :, h]) ** 2))
                    if raw is not None
                    else None
                )
            results.append(record)

        save("location", "static", offset)
        for i, name in enumerate(MODELS):
            y = prediction(z, i)
            if y is None:
                continue
            save(name, "raw", y, prediction(z, i, t))
            q = prediction(left, i)
            if q is not None:
                save(name, "corrected", y + offset - q)


def interaction(inputs, c, b, accessor):
    group = [inputs[a, k] for k in (c, b) for a in ("displaced", "standard")]
    fields = [accessor(d) for d in group]
    if any(x is None for x in fields):
        return None
    return (fields[0] - fields[1]) - (fields[2] - fields[3])


def interactions(inputs, quality, results):
    pairs = [(case, "control") for case in BACKGROUNDS] + [
        ("current", "boundary"),
        ("circular", "jprofile"),
    ]
    for c, b in pairs:
        good = all(quality[place, k]["passed"] for place, k in product(PLACES, [c, b]))
        signals = {j: interaction(inputs, c, b, lambda q, j=j: sample(q, j)[0]) for j in LEVELS}
        for i, name in enumerate(MODELS):
            f = interaction(inputs, c, b, lambda q, i=i: prediction(q, i))
            if f is None:
                continue
            for j in LEVELS:
                w = sample(inputs["displaced", c], j)[1] / 2
                for h, field in enumerate(FIELDS):
                    v = measure(f[:, :, h], signals[j][:, :, h], signals[3 - j][:, :, h], w)
                    results.append(
                        dict(
                            case=c,
                            baseline=b,
                            level=j,
                            passed=good,
                            model=name,
                            field=field,
                            **v,
                        )
                    )


def compute(folder, plan):
    pilot = plan["pilot"]
    need(
        tuple(plan["names"]) == MODELS and set(plan["weights"]) == set(MODELS),
        "Model bank changed",
    )
    inputs = {}
    quality = {}
    expected = {a + "-" + c for a, c in sets(pilot)}
    need(set(plan["cases"]) == expected, "Incomplete coverage")
    for place, case in sets(pilot):
        key = place + "-" + case
        src = folder / (key + ".npz")
        record = plan["cases"][key]
        need(
            src.is_file() and not src.is_symlink() and digest(src) == record["file"],
            "Changed " + key,
        )
        with np.load(src, allow_pickle=False) as data:
            q = dict(data)
        if inputs:
            np.testing.assert_allclose(
                q["rho"], next(iter(inputs.values()))["rho"], rtol=0, atol=1.0e-12
            )
        inputs[place, case] = q
        quality[place, case] = validate(q, record, case in SHAPE)
    rows = {
        "quality": [
            dict(location=place, case=case, **r) for (place, case), r in quality.items()
        ],
        "geometry": [],
        "time": [],
        "cells": [],
    }
    for place in PLACES[:1] if pilot else PLACES:
        geometry(inputs, place, rows)
    if not pilot:
        rows.update(profiles=[], interactions=[])
        profiles(inputs, quality, rows["profiles"])
        interactions(inputs, quality, rows["interactions"])
    if all(r["failed"] == 0 for r in quality.values()):
        n = 1 if pilot else 2
        need(
            len(rows["geometry"]) == n * 2 * 2 * 18 * 4 * 3
            and len(rows["cells"]) == n * 2 * 2 * 18 * 32
            and len(rows["time"]) == n * 2 * 18 * (232 + 463),
            "Missing geometry trial",
        )
        if not pilot:
            need(
                len(rows["profiles"]) == 6 * 2 * 37
                and len(rows["interactions"]) == 8 * 18 * 2 * 3,
                "Missing displacement effects",
            )
    return rows


def verify(folder):
    index = read(folder / "manifest.json")
    need(index["inputs"] == digest(folder / "inputs.json"), "Unbound recordings")
    plan = read(folder / "inputs.json")
    need(plan["audit"] == digest(folder / "audit_location.py"), "Verifier changed")
    tables = compute(folder, plan)
    need(tables.keys() == index["tables"].keys(), "Missing tables")
    for name, records in tables.items():
        fp = folder / (name + ".csv")
        need(digest(fp) == index["tables"][name], "Unbound summary")
        with fp.open(newline="", encoding="utf8") as source:
            for stored, row in zip(csv.DictReader(source), records, strict=True):
                need(stored.keys() == row.keys(), "Different columns")
                for key, x in row.items():
                    v = stored[key]
                    if x is None or isinstance(x, (str, bool, int)):
                        need(v == ("" if x is None else str(x)), "Wrong metadata")
                    else:
                        need(
                            math.isclose(float(v), float(x), rel_tol=2.0e-9, abs_tol=1.0e-11),
                            "Different " + name + " " + key,
                        )
        print(name, len(records), flush=True)
    print(
        "Verified",
        len(plan["cases"]),
        "conditions. Failed forecasts",
        sum(row["failed"] for row in tables["quality"]),
    )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
