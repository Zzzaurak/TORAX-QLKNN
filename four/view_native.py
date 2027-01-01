"""Verified single-file scores for the offline explorer. No transport runs or model loading."""

from __future__ import annotations

from itertools import product

import numpy as np

from multistep.files import load_arrays, read, sha
from multistep.protocol import TEST, require

from .design import SEEDS
from .native_profile import POWERS, STEPS, inputs
from .physical_data import ALL
from .startup_shape import check
from .steps import score

FILES = {
    "reference0": "reference-20261210",
    "primary0": "primary",
    "avgA": "reference-average",
    "avgD": "primary-average",
}
COUNTS = tuple(STEPS)
OLD = ("te_keV", "dense_te", "ti_keV", "ne_1e19_m3", "calls", "inner")
NEW = ("te", "dense_te", "ti", "ne", "calls", "inner")


def measurements(row, fields):
    if not row["complete"]:
        return None
    values = [float(row[k]) for k in fields]
    require(
        np.isfinite(values).all() and min(values) >= 0 and min(values[-2:]) > 0,
        "Invalid score or cost",
    )
    return values


def pack(items):
    expected = set(product(FILES, COUNTS, POWERS))
    require(set(items) == expected, "Missing power/model/step combination")
    out = {str(p): [items[k, n, p] for k, n in product(FILES, COUNTS)] for p in POWERS}
    out["test"] = []
    for k, n in product(FILES, COUNTS):
        values = [items[k, n, p] for p in TEST]
        out["test"].append(None if None in values else np.mean(values, axis=0).tolist())
    return out


def new_cases(rows, costs):
    work = {}
    for r in costs:
        k = (r["case"], r["model"], r["steps"])
        require(k not in work, "Repeated forecast cost")
        work[k] = r
    require(set(work) == set(product(ALL, FILES, COUNTS)), "Incomplete physical costs")
    groups = {}
    for r in rows:
        end = r["end"]
        if end == 18:
            continue
        case = r["case"]
        level = r["level"]
        require(case in ALL and end in (4, 80) and level in (1, 2), "Unknown physical record")
        v = work[case, r["model"], r["steps"]]
        require(
            v["complete"] == r["complete"]
            and type(r["passed"]) is bool
            and r["passed"] == (r["peak"] < 0.01),
            "Inconsistent grid or completion",
        )
        key = f"{case}/{int(level)}/{int(end)}"
        group = groups.setdefault(key, dict(peak=r["peak"], passed=r["passed"], values={}))
        k = r["model"], r["steps"]
        require(
            k not in group["values"] and group["peak"] == r["peak"],
            "Repeated model or unmatched grid",
        )
        group["values"][k] = measurements({**r, "calls": v.get("calls"), "inner": v.get("inner")}, NEW)
    periods = [4, 80] if any(q.endswith("/80") for q in groups) else [4]
    require(
        set(groups) == {f"{c}/{level}/{t}" for c, level, t in product(ALL, (1, 2), periods)},
        "Partial physical panel",
    )
    for obj in groups.values():
        require(set(obj["values"]) == set(product(FILES, COUNTS)), "Missing matched forecasts")
        obj["values"] = [obj["values"][k] for k in product(FILES, COUNTS)]
    return groups


def read_export(base, key):
    first = base / "native_check/weights"
    pooled = base / "average_check/weights"
    doc = read(first / "manifest.json")
    avg = read(pooled / "verified.json")
    role = "reference" if key in ("reference0", "avgA") else "primary"
    refs = doc["roles"][role]["orders"]
    identity = refs[str(SEEDS[0])]
    expected = doc["artifacts"][identity]["native_sha"]
    native = first / (FILES[key] + ".qlknn")
    if key.startswith("avg"):
        data = avg["models"][role]
        require(
            avg["selection"] == sha(base / "selection/lock.json")
            and data["inputs"] == [refs[str(s)] for s in SEEDS],
            "Weight averaging history changed",
        )
        expected = data["native"]
        native = pooled / (FILES[key] + ".qlknn")
        identity = data["snapshot"]["sha256"]
    require(sha(native) == expected, "Original export hash mismatch")
    return native, identity


def contents(base, folder, table):
    results = {}
    refs = {}
    models = {}
    for key, stem in FILES.items():
        path, models[key] = read_export(base, key)
        config, _ = inputs(path, POWERS, list(COUNTS))
        src = base / "native_profile" / stem
        spec = read(src / "setup.json")
        env = spec.pop("env")
        record = read(src / "done.json")
        require(
            spec == config
            and env["x64"]
            and record["setup"] == sha(src / "setup.json")
            and record["scores"] == sha(src / "scores.csv")
            and len(record["files"]) == len(POWERS) * len(COUNTS),
            "Unmatched native forecast",
        )
        refs[stem] = sha(src / "done.json")
        for row in table(src / "scores.csv"):
            mw, n = int(row["power"]), int(row["nominal"])
            p = src / f"{mw}_{n}.json"
            v = read(p)
            require(
                record["files"][p.name] == sha(p)
                and v["power"] == mw
                and v["nominal"] == n
                and v["complete"] == row["complete"]
                and v["setup"] == record["setup"]
                and (key, n, mw) not in results,
                "Duplicate or changed score",
            )
            if v["complete"]:
                f = p.with_suffix(".npz")
                require(sha(f) == v["data"] == row["data"], "Changed prediction array")
                z = load_arrays(f)
                check(z, STEPS[n])
                stats = score(mw, z)
                np.testing.assert_allclose(
                    [stats[k] for k in OLD], [row[k] for k in OLD], rtol=1.0e-11, atol=1.0e-14
                )
            results[key, n, mw] = measurements(row, OLD)
    physical = {}
    if folder:
        doc = read(folder / "proof.json")
        require(
            set(doc["sources"]) == set(ALL)
            and all(sha(folder / (k + ".csv")) == v for k, v in doc["files"].items()),
            "Changed regime summaries",
        )
        for case in ALL:
            root = base / "profile_matched" / case
            require(
                doc["sources"][case]["cases"] == {"profile_matched": sha(root / "complete.json")}
                and read(root / "complete.json")["plan"] == sha(root / "plan.json")
                and {k: v["sha256"] for k, v in read(root / "plan.json")["models"].items()} == models,
                "Physical model mismatch",
            )
        physical = new_cases(table(folder / "scores.csv"), table(folder / "costs.csv"))
        refs["physical"] = sha(folder / "proof.json")
    return dict(files=list(FILES.values()), powers=pack(results), cases=physical, receipts=refs)
