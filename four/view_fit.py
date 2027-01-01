"""Compact tables for the matched training and independent heating-response views."""

from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, read, sha
from multistep.metrics import UNITS
from multistep.protocol import TEST, require

from . import audit_fit, response_scores
from .audit_series import POWERS, SCENARIOS
from .audit_transfer import GROUPS
from .power_response import CAPS, CASES, DOC, LEVELS, result

METRICS = ("te", "dense_te", "ti", "ne", "calls", "inner")


def average(rows):
    if None in rows:
        return None
    return np.mean(np.array(rows), axis=0).tolist()


def forecasts(rows, physical):
    pending = set(audit_fit.expected(physical))
    bank = {}
    flags = {}
    for r in rows:
        case, name, kind = r["case"], r["model"], r["kind"]
        j, t = int(r["level"]), int(r["end"])
        key = (case, kind, name, j, t)
        require(key in pending, "Duplicate or unexpected profile")
        pending.remove(key)
        item = None
        if r["complete"] == "True":
            item = [float(r[k]) for k in METRICS]
            require(
                np.isfinite(item).all() and min(item) >= 0, "Invalid profile scores"
            )
        else:
            require(r["complete"] == "False", "Invalid completion flag")
        bank[key] = item
        if case in SCENARIOS:
            peak = float(r["mesh_peak"])
            stamp = case + "/" + str(t)
            require(
                0 <= peak < np.inf
                and (peak < 0.01) == (r["mesh_pass"] == "True")
                and flags.setdefault(stamp, peak) == peak,
                "Grid status mismatch",
            )
    require(not pending, "Missing paired score")
    data = {}
    for j in (1, 2):
        for c in (*POWERS, "test", *(SCENARIOS if physical else ())):
            p = [str(k) for k in TEST] if c == "test" else [c]
            for t in (4, 80) if c in SCENARIOS else (80,):

                def stats(key, kind, keys=p, level=j, stop=t):
                    return average([bank[v, kind, key, level, stop] for v in keys])

                entries = []
                for k in audit_fit.CELLS:
                    item = {"mean": stats(k, "mean")}
                    if c not in SCENARIOS:
                        m = [stats(f"{k}-{s}", "member") for s in audit_fit.ORDERS]
                        item.update(
                            native=stats(k, "native"), individual=average(m), members=m
                        )
                    entries.append(item)
                data[f"{c}/{j}/{t}"] = entries
    return {
        "labels": list(audit_fit.CELLS),
        "values": data,
        "peaks": flags,
        "orders": list(audit_fit.ORDERS),
    }


def training(archive):
    if not archive:
        return None
    audit_fit.verify(archive)
    data = forecasts(
        audit_fit.rows(archive / "scores.csv"),
        read(archive / "scores.json")["physical"],
    )
    data["receipt"] = sha(archive / "manifest.json")
    return data


def forced(base, archive, path):
    if not path:
        return None
    require(archive is not None, "Use the corresponding matched model archive")
    proof = read(path / "proof.json")
    require(
        proof["code"] == sha(Path(response_scores.__file__))
        and proof["protocol"] == sha(DOC)
        and set(proof["files"])
        == {"scores.csv", "grids.csv", "control.npz", "current.npz"}
        and all(sha(path / k) == v for k, v in proof["files"].items()),
        "Unverified response",
    )
    expected = {
        k: item["snapshot"]["sha256"]
        for k, item in read(base / "pooled_cases/catalog.json").items()
    }
    for p in (base / "transfer_average/weights", archive / "weights"):
        expected.update(
            {
                k: m["snapshot"]["sha256"]
                for k, m in read(p / "models.json")["models"].items()
            }
        )
    names = ("avgA", "avgD", *GROUPS, *audit_fit.CELLS)
    require(
        set(names) == set(expected) and proof["models"] == expected,
        "Incomparable response models",
    )
    fields = ("ti", "te", "ne")
    rows = audit_fit.rows(path / "scores.csv")
    grids = audit_fit.rows(path / "grids.csv")
    seen = {
        (r["case"], r["model"], float(r["cap"]), int(r["level"]), r["field"]): r
        for r in rows
    }
    require(
        len(seen) == len(rows) == 576
        and set(seen) == set(product(CASES, names, CAPS, LEVELS, fields))
        and len(grids) == 4
        and {(x["case"], x["drive"]) for x in grids}
        == set(product(CASES, ("up", "down"))),
        "Incomplete response design",
    )
    data = {}
    for c in CASES:
        z = load_arrays(path / (c + ".npz"))
        w = z["weight"]
        raw = {
            lv: {s: z[f"L{lv}_{s}"] * UNITS for s in ("up", "down")} for lv in LEVELS
        }
        peaks = [float(g["peak"]) for g in grids if g["case"] == c]
        diffs = [(r["up"] - r["down"]) / UNITS for r in raw.values()]
        gap = np.sqrt(w @ (diffs[1] - diffs[0]) ** 2)
        record = {
            "rho": z["rho"].tolist(),
            "peak": max(peaks),
            "ref": [x.tolist() for x in diffs],
            "gap": gap.tolist(),
            "models": {},
        }
        for name in names:
            answers = []
            for i, cap in enumerate(CAPS):
                prefix = f"{name}_c{i}_"
                one = [seen[c, name, cap, lv, f] for lv, f in product(LEVELS, fields)]
                ok = all(prefix + d in z for d in ("up", "down"))
                require(
                    all(
                        (r["complete"] == "True") == ok
                        and (r["mesh_pass"] == "True") == (max(peaks) < 0.01)
                        for r in one
                    ),
                    "Missing response endpoint",
                )
                if not ok:
                    answers.append(None)
                    continue
                model = {s: z[prefix + s] * UNITS for s in ("up", "down")}
                values = {lv: result(model, raw[lv], w) for lv in LEVELS}
                for lv, j in product(LEVELS, range(3)):
                    r = seen[c, name, cap, lv, fields[j]]
                    for k in ("signal", "rms", "common", "response", "high", "low"):
                        np.testing.assert_allclose(
                            float(r[k]), values[lv][k][j], rtol=1e-9, atol=1e-11
                        )
                    np.testing.assert_allclose(
                        float(r["mesh_response"]), gap[j], atol=1e-11
                    )
                answers.append(
                    {
                        "delta": (z[prefix + "up"] - z[prefix + "down"]).tolist(),
                        "scores": [
                            {k: v.tolist() for k, v in values[lv].items()}
                            for lv in LEVELS
                        ],
                    }
                )
            record["models"][name] = answers
        data[c] = record
    return {"cases": data, "models": list(names), "receipt": sha(path / "proof.json")}
