"""Read the separate single-file transfer supplement for the local explorer."""

from __future__ import annotations

import csv
from itertools import product

import numpy as np

from multistep.files import read, sha
from multistep.protocol import TEST, require

from . import audit_calibration, audit_transfer
from .audit_transfer import GROUPS, POWERS
from .profile_offset import read_anchor
from .view_native import NEW

COUNTS = (64, 128, 256)


def case_key(case, level, end):
    return case if case in POWERS else f"{case}/{level}/{end}"


def cases(rows, physical, native):
    want = audit_transfer.expected(physical)
    bank = {}
    for row in rows:
        case = row["case"]
        n, j, t = [int(row[key]) for key in ("steps", "level", "end")]
        k = row["model"]
        q = (k, case, n, j, t)
        require(q in want, "Duplicate or unexpected transfer record")
        want.remove(q)
        pos = case_key(case, j, t)
        if case not in POWERS:
            prior = native["cases"][pos]
            require(
                str(prior["passed"]) == row["passed"]
                and abs(prior["peak"] - float(row["peak"])) < 1.0e-12,
                "Different grids",
            )
        v = [float(row[f]) for f in NEW]
        require(np.isfinite(v).all() and min(v) >= 0 and min(v[-2:]) > 0, "Invalid transfer scores")
        bank[pos, k, n] = v
    require(not want, "Missing transfer results")
    for k, n in product(GROUPS, COUNTS):
        bank["test", k, n] = np.mean([bank[str(m), k, n] for m in TEST], axis=0).tolist()
    return {
        key: [bank.get((key, k, n)) for k, n in product(GROUPS, COUNTS)]
        for key in sorted({t[0] for t in bank})
    }


def calibrations(rows):
    want = audit_calibration.expected(len(rows) == 720)
    bank = {}
    for r in rows:
        model, method, case = r["model"], r["method"], r["case"]
        j, t = int(r["level"]), int(r["end"])
        key = case, model, method, j, t
        require(key in want and r["positive"] in ("True", "False"), "Invalid calibration key")
        want.remove(key)
        values = [float(r[k]) for k in ("te", "ti", "ne")]
        require(np.isfinite(values).all() and min(values) >= 0, "Invalid corrected score")
        bank[key] = values if r["positive"] == "True" else None
    require(not want, "Missing calibration row")
    result = {}
    for c, j, t in sorted({(i[0], i[3], i[4]) for i in bank}):
        methods = audit_calibration.METHODS if c in POWERS else ("raw", "offset20")
        result[f"{c}/{j}/{t}"] = [{m: bank[c, k, m, j, t] for m in methods} for k in GROUPS]
    for j in (1, 2):
        averages = []
        for k in GROUPS:
            means = {}
            for method in audit_calibration.METHODS:
                z = [bank[str(v), k, method, j, 80] for v in TEST]
                means[method] = None if None in z else np.mean(z, axis=0).tolist()
            averages.append(means)
        result[f"test/{j}/80"] = averages
    return result


def contents(base, archive, native):
    if archive is None:
        return None
    require(native, "Compare against the original native files")
    audit_transfer.verify(archive)
    extra = archive / "calibration"
    audit_calibration.verify(extra)
    spec = read(archive / "manifest.json")
    source = base / "transfer_average"
    require(
        sha(source / "plan.json") == spec["sources"]["plan"]
        and sha(source / "weights/models.json") == sha(archive / "weights/models.json"),
        "Another transfer run",
    )
    with (archive / "scores.csv").open() as f:
        raw = cases(csv.DictReader(f), spec["physical"], native)
    with (extra / "scores.csv").open() as f:
        reduced = calibrations(list(csv.DictReader(f)))
    beta = []
    for k in GROUPS:
        a = extra / "anchors" / (k + ".npz")
        require(sha(a) == sha(source / "calibration" / k / "anchors.npz"), "Wrong coefficients")
        beta.append(read_anchor(a)["fraction"][[1, 0, 2]].tolist())
    return {
        "models": GROUPS,
        "values": raw,
        "calibrated": reduced,
        "fraction": beta,
        "receipt": sha(extra / "manifest.json"),
    }
