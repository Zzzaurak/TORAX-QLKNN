"""Replay both heating ramps and the masked response scores with Python and NumPy alone."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

CASES = ("control", "current")
DRIVES = {"up": 24, "down": 16}
LEVELS = (4, 8)
FIELDS = ("ti", "te", "ne")
CAPS = (1.0, 0.125, 0.03125)
NAMES = (
    "avgA",
    "avgD",
    *(a + b for a, b in product(("None", "Old", "Mix"), ("Old", "Mix"))),
    *(
        "-".join(k)
        for k in product(("original", "deployed"), ("old", "mix"), ("mean", "pcgrad"))
    ),
)
FILES = {"scores.csv", "grids.csv", "control.npz", "current.npz"}


def need(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(path, f):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {f(r): r for r in rows}
    need(len(out) == len(rows), "Duplicate rows")
    return out


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-9, equal_nan=False)


def numeric(path):
    with np.load(path, allow_pickle=False) as arrays:
        need(len(set(arrays.files)) == len(arrays.files), "Duplicate arrays")
        z = dict(arrays)
    need(
        all(a.dtype == np.float64 and np.isfinite(a).all() for a in z.values()),
        "Invalid numbers",
    )
    return z


def spatial(v, w):
    return np.linalg.norm(v * np.sqrt(w)[:, None], axis=0)


def mesh_values(coarse, fine, volume, weight):
    need(
        coarse.shape == (129, 25, 3) and fine.shape == (257, 25, 3),
        "Expected 128 and 256 advances",
    )
    np.testing.assert_array_equal(coarse[0], fine[0])
    delta = coarse - fine[::2]
    norm = np.sqrt(volume)[None, :, None]
    rel = np.linalg.norm(norm * delta, axis=1) / np.linalg.norm(
        norm * fine[::2], axis=1
    )
    worst = rel.max(axis=1)
    last = spatial(delta[-1], weight)
    values = {
        "peak": worst.max(),
        "when": 22 + int(worst.argmax()) / 64,
        "at_end": worst[-1],
        "n": len(worst),
    }
    for i, k in enumerate(FIELDS):
        values["peak_" + k] = rel[:, i].max()
        values["end_" + k] = last[i]
    return values


def compare_grids(row, branch, volume, w):
    values = mesh_values(branch[4], branch[8], volume, w)
    for k, v in values.items():
        close(float(row[k]), v)
    passed = bool(values["peak"] < 0.01)
    need(row["passed"] == str(passed), "Wrong grid status")
    return passed


def neural(path, y, cap, target):
    n = len(path)
    need(
        path.shape == (n, 6) and n > 0 and y.shape == (n, 25, 3) and y.min() > 0,
        "Neural path shape",
    )
    a, b, h, inner, outer, crash = path.T
    need((b > a).all() and (b - a <= h + 1e-8).all(), "Exceeded a step bound")
    np.testing.assert_allclose([a[0], b[-1]], [22, 24], rtol=0, atol=1e-8)
    np.testing.assert_allclose(a[1:], b[:-1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(h, np.minimum(cap, 24 - a), rtol=0, atol=1e-9)
    for v in (inner, outer, crash):
        need((v >= 0).all() and np.array_equal(v, np.floor(v)), "Non-integer counts")
    need((crash <= 1).all(), "Sawtooth flag")
    np.testing.assert_array_equal(y[-1], target)
    return np.array([n, int(inner.sum())])


def metrics(model, reference, w):
    x, y = reference
    r = x - y
    signal = spatial(r, w)
    calc = {"signal": signal}
    if model is None:
        return calc
    a, b = model
    hot, cold = a - x, b - y
    p = a - b
    gain = np.zeros(3)
    for j in range(3):
        if signal[j] > 0:
            xj, yj = np.sqrt(w) * r[:, j], np.sqrt(w) * p[:, j]
            gain[j] = np.dot(xj, yj) / np.dot(xj, xj)
    calc.update(
        high=spatial(hot, w),
        low=spatial(cold, w),
        gain=gain,
        rms=np.sqrt(w @ ((hot**2 + cold**2) / 2)),
        common=spatial((hot + cold) / 2, w),
        response=spatial(p - r, w),
        observed=w @ r,
        predicted=w @ p,
        other=spatial(p - r * gain, w),
    )
    close(calc["rms"] ** 2, calc["common"] ** 2 + calc["response"] ** 2 / 4)
    close(calc["response"] ** 2, ((gain - 1) * signal) ** 2 + calc["other"] ** 2)
    return calc


def check_rows(rows, model, reference, work, w, passed):
    gap = spatial(
        (reference[4][0] - reference[4][1]) - (reference[8][0] - reference[8][1]), w
    )
    ok = model is not None
    for level in LEVELS:
        values = metrics(model, reference[level], w)
        for j, k in enumerate(FIELDS):
            r = rows[level, k]
            need(
                r["complete"] == str(ok) and r["mesh_pass"] == str(passed),
                "Wrong completion flag",
            )
            close(float(r["mesh_response"]), gap[j])
            for key, v in values.items():
                close(float(r[key]), v[j])
            norm = values["signal"][j]
            ratios = {"mesh_over_signal": gap[j]}
            if ok:
                np.testing.assert_array_equal([int(r["calls"]), int(r["inner"])], work)
                ratios["response_over_signal"] = values["response"][j]
            else:
                need(
                    not any(
                        r.get(a)
                        for a in (
                            "response",
                            "common",
                            "rms",
                            "calls",
                            "inner",
                            "gain",
                            "observed",
                            "predicted",
                            "other",
                            "high",
                            "low",
                            "response_over_signal",
                        )
                    ),
                    "Score for a failed pair",
                )
            for key, num in ratios.items():
                if norm:
                    close(float(r[key]), num / norm)
                else:
                    need(not r[key], "Ratio to a zero response")


def inspect_case(case, end, paths, grids, scores):
    rho, w, start = end.pop("rho"), end.pop("weight"), end.pop("start")
    volume = paths.pop("volume")
    need(
        rho.shape == w.shape == volume.shape == (25,)
        and np.all(np.diff(rho) > 0)
        and np.min(volume) > 0
        and start.shape == (25, 3)
        and start.min() > 0,
        "Geometry or initial condition",
    )
    expected = volume * ((rho >= 0.25) & (rho < 0.90))
    need(
        (expected > 0).sum() == 16 and np.array_equal(w > 0, expected > 0),
        "Wrong volume mask",
    )
    close(w, expected / expected.sum())
    status = []
    refs = {lv: [] for lv in LEVELS}
    for drive, power in DRIVES.items():
        series = {}
        t, p = paths.pop("power_" + drive).T
        np.testing.assert_array_equal(t, [0, 21, 22, 22.5, 23, 23.5, 24, 25])
        close(p, 1e6 * np.interp(t, [22, 24], [20, power]))
        for lv in LEVELS:
            key = f"L{lv}_{drive}"
            np.testing.assert_array_equal(
                paths.pop(key + "_t"), np.linspace(22, 24, 32 * lv + 1)
            )
            y = paths.pop(key)
            need(y.min() > 0, "Nonpositive reference")
            np.testing.assert_array_equal(y[0], start)
            np.testing.assert_array_equal(y[-1], end.pop(key))
            refs[lv].append(y[-1])
            series[lv] = y
        status.append(compare_grids(grids[case, drive], series, volume, w))
    count = 0
    for k, (i, cap) in product(NAMES, enumerate(CAPS)):
        pair = []
        work = np.zeros(2, dtype=int)
        for drive in DRIVES:
            key = f"{k}_c{i}_{drive}"
            if key not in end:
                continue
            y = end.pop(key)
            work += neural(paths.pop(key + "_records"), paths.pop(key), cap, y)
            pair.append(y)
            count += 1
        rows = {(l, f): scores[case, k, cap, l, f] for l, f in product(LEVELS, FIELDS)}
        check_rows(rows, pair if len(pair) == 2 else None, refs, work, w, all(status))
    need(not end and not paths, "Unlisted response profiles")
    return count


def verify(directory):
    meta = json.loads((directory / "archive.json").read_text(encoding="utf-8"))
    proof = json.loads((directory / "proof.json").read_text(encoding="utf-8"))
    expected = {f"{c}-paths.npz" for c in CASES}
    need(
        set(proof["files"]) == FILES
        and set(proof["models"]) == set(NAMES)
        and set(meta["paths"]) == expected
        and meta["proof"] == digest(directory / "proof.json")
        and meta["audit"] == digest(directory / "audit_response.py"),
        "Unexpected archive design",
    )
    for name, checksum in {**proof["files"], **meta["paths"]}.items():
        need(digest(directory / name) == checksum, "Different data " + name)
    grids = index(directory / "grids.csv", lambda r: (r["case"], r["drive"]))
    scores = index(
        directory / "scores.csv",
        lambda r: (r["case"], r["model"], float(r["cap"]), int(r["level"]), r["field"]),
    )
    need(
        set(grids) == set(product(CASES, DRIVES))
        and set(scores) == set(product(CASES, NAMES, CAPS, LEVELS, FIELDS)),
        "Incomplete comparisons",
    )
    count = sum(
        inspect_case(
            c,
            numeric(directory / (c + ".npz")),
            numeric(directory / (c + "-paths.npz")),
            grids,
            scores,
        )
        for c in CASES
    )
    need(count == meta["complete"], "Different neural path count")
    print(
        f"Verified 8 reference runs, {count}/192 neural runs, 4 mesh checks and {len(scores)} score rows."
    )
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    verify(parser.parse_args().directory)
