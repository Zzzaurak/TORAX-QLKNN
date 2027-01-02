"""Validate matched train/forecast clocks and score training-power corrections."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.metrics import UNITS
from multistep.protocol import TIMES, TRAIN, VAL, require

from . import later_calibration as job
from . import single_clock
from .audit_offsets import METHODS, check_row, coefficient, rebuild
from .calibration_step_scores import components, decompose
from .freeze import dense_table
from .native_profile import POWERS
from .offset_scores import metrics
from .power_anchors import CONFIG, truth
from .profile_offset import fraction, variants
from .single_clock import LATER
from .single_clock_scores import MODELS

FIELDS = ("ti", "te", "ne")
LEVELS = (1, 2)


def summarize(rows):
    """Select on 19 MW only. A missing test can invalidate a mean, never change the choice."""
    by_key = {
        (r["model"], r["cap"], r["method"], r["power"], r["level"]): r for r in rows
    }
    need = set(product(MODELS, LATER, METHODS, POWERS, LEVELS))
    require(len(rows) == len(need) and set(by_key) == need, "Missing or repeated score")
    winners = {}
    for method in METHODS:
        candidates = []
        for model, cap in product(MODELS, LATER):
            val = by_key[model, cap, method, VAL, 2]
            if val["complete"]:
                require(
                    np.isfinite(val["te"]) and val["te"] >= 0,
                    "Invalid selection metric",
                )
                candidates.append((val["te"], model, -LATER[cap], cap))
        if candidates:
            _, name, _, tag = min(candidates)
            winners[method] = (name, tag)
    groups = []
    for model, cap, method, level in product(MODELS, LATER, METHODS, LEVELS):
        trial = [by_key[model, cap, method, mw, level] for mw in POWERS]
        row = {
            "model": model,
            "cap": cap,
            "method": method,
            "level": level,
            "selected": winners.get(method) == (model, cap),
            "validation_ok": trial[0]["complete"],
            "repeat_count": sum(r["complete"] for r in trial[1:]),
        }
        for r in trial:
            if r["complete"]:
                row[f"te_{r['power']}"] = r["te"]
        if row["repeat_count"] == 3:
            row.update({k: float(np.mean([r[k] for r in trial[1:]])) for k in FIELDS})
            row["positive"] = all(r["positive"] for r in trial[1:])
        groups.append(row)
    return groups


def previous(path):
    expected = set(product(MODELS, POWERS, METHODS, LEVELS))
    result = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["case"].isdigit() and r["model"] in MODELS:
                key = (r["model"], int(r["case"]), r["method"], int(r["level"]))
                require(
                    int(r["end"]) == 80 and key not in result, "Wrong prior comparison"
                )
                result[key] = r
    require(set(result) == expected, "Missing one-second controls")
    return result


def inputs(home, weights, model, keep):
    if model == "avgA":
        file = weights / "reference-average.qlknn"
        expected = read(weights / "verified.json")["models"]["reference"]["native"]
    else:
        file = home / "transfer_average/weights" / (model + ".qlknn")
        expected = read(file.parent / "models.json")["models"][model]["native"]
    require(sha(file) == expected, "Wrong model file")
    train = home / "later_calibration" / model
    predictions, env = job.inspect(train, file, model)
    control = home / "transfer_gpu" / model
    src = home / "single_clock" / model
    spec, _ = single_clock.plan(file, control, env)
    proof = read(src / "done.json")
    require(
        spec == read(src / "setup.json")
        and proof["setup"] == sha(src / "setup.json")
        and proof["scores"] == sha(src / "scores.csv")
        and len(proof["files"]) == 32,
        "Different forecast, backend or solver",
    )
    for mw in POWERS:
        before, bind = single_clock.reference(control, mw, 128)
        for cap in LATER:
            path, row = single_clock.trajectory(
                src, proof["setup"], mw, 128, cap, before, bind
            )
            require(sha(path) == proof["files"][path.name], "Unbound path")
            y = None
            if row["complete"]:
                z = before if cap == "one" else load_arrays(path.with_suffix(".npz"))
                job.check(z, LATER[cap])
                y = z["internal_state"][z["targets"]][:, keep] / UNITS
            predictions[mw, cap] = y
    binding = {
        "weight": expected,
        "training": sha(train / "done.json"),
        "forecasts": sha(src / "done.json"),
    }
    return predictions, env, binding


def fit(target, weight, rho, prediction):
    x = {
        "t": TIMES,
        "powers": np.array(TRAIN),
        "rho": rho,
        "weight": weight,
        "truth": target,
        "prediction": prediction,
        "fraction": fraction(target, prediction, weight),
    }
    coefficient(x)
    return x


def corrections(anchor, raw, mw):
    require(mw in POWERS, "Only evaluation powers")
    result = variants(anchor["truth"], anchor["prediction"], anchor["weight"], raw, mw)
    other = rebuild(anchor, raw, str(mw), coefficient(anchor))
    require(set(result) == set(other) == set(METHODS), "Different treatment")
    for k in METHODS:
        np.testing.assert_allclose(result[k], other[k], atol=1e-12, rtol=1e-12)
    return result


def score(model, paths, common, refs, prior, archive):
    rows, terms, params, paired = [], [], [], []
    target, w, rho = common
    solved = {}
    for cap in LATER:
        a = None
        if all(paths[mw, cap] is not None for mw in TRAIN):
            fitted = np.stack([paths[mw, cap] for mw in TRAIN])
            a = fit(target, w, rho, fitted)
            archive[f"train_{model}_{cap}"] = fitted
        params.append(
            {
                "model": model,
                "cap": cap,
                "complete": a is not None,
                **(
                    dict(zip(FIELDS, a["fraction"], strict=True))
                    if a is not None
                    else {}
                ),
            }
        )
        for mw in POWERS:
            raw = paths[mw, cap]
            pred = {}
            if raw is not None:
                archive[f"raw_{model}_{cap}_{mw}"] = raw
                np.testing.assert_allclose(
                    raw[0], refs[mw, 2][0][0], atol=1e-12, rtol=1e-10
                )
                pred["raw"] = raw
                if a is not None:
                    pred = corrections(a, raw, mw)
                    solved[mw, cap] = (components(raw, a, mw), pred["shrink"])
            for method, j in product(METHODS, LEVELS):
                row = {
                    "model": model,
                    "power": mw,
                    "cap": cap,
                    "method": method,
                    "level": j,
                    "complete": method in pred,
                }
                if method in pred:
                    y = pred[method]
                    ref, weight, _, _ = refs[mw, j]
                    evidence = {"t": TIMES, "w": weight, "y": ref}
                    vals = metrics(y, ref, weight, 80)
                    check_row({k: str(v) for k, v in vals.items()}, evidence, y, 80)
                    row.update(vals)
                    if cap == "one":
                        old = prior[model, mw, method, j]
                        gaps = {
                            k: abs(v - float(old[k]))
                            for k, v in vals.items()
                            if k != "positive"
                        }
                        require(
                            old["positive"] == str(vals["positive"]),
                            "Positivity changed",
                        )
                        paired.append(
                            {
                                **{
                                    f: row[f]
                                    for f in ("model", "power", "method", "level")
                                },
                                **gaps,
                            }
                        )
                rows.append(row)
    for mw, j in product(POWERS, LEVELS):
        if (mw, "one") not in solved or (mw, "quarter") not in solved:
            continue
        (u, y0), (v, y1) = (solved[mw, k] for k in ("one", "quarter"))
        ref, weight, _, _ = refs[mw, j]
        changes = decompose(u, v, y0, y1, ref, weight)
        for i, field in enumerate(FIELDS):
            terms.append(
                {
                    "model": model,
                    "power": mw,
                    "level": j,
                    "field": field,
                    "prediction": changes[0, i],
                    "training": changes[1, i],
                    "fraction": changes[2, i],
                    "delta": changes[:, i].sum(),
                }
            )
    return rows, terms, params, paired


def run(home, weights, old, dest):
    prior = previous(old)
    keep = np.array(read(CONFIG)["weight"]) > 0
    require(keep.shape == (25,) and keep.sum() == 16, "Wrong domain")
    tr = [truth(mw) for mw in TRAIN]
    target = np.stack([t[0] for t in tr])
    _, w, rho, _ = tr[0]
    for _, weight, r, _ in tr:
        np.testing.assert_allclose(weight, w, atol=1e-12, rtol=1e-11)
        np.testing.assert_array_equal(r, rho)
    archive = {"train": target, "w": w, "rho": rho}
    refs = {}
    for mw, j in product(POWERS, LEVELS):
        refs[mw, j] = truth(mw, coarse=j == 1)
        y, weight, r, _ = refs[mw, j]
        np.testing.assert_allclose(r, rho, atol=1e-12, rtol=0)
        archive[f"y_{mw}_{j}"] = y
        archive[f"w_{mw}_{j}"] = weight
    tables = {"scores": [], "contributions": [], "coefficients": [], "control": []}
    records = {}
    environment = None
    for model in MODELS:
        paths, env, records[model] = inputs(home, weights, model, keep)
        if environment is None:
            environment = env
        require(env == environment, "Unmatched environment")
        values = score(model, paths, (target, w, rho), refs, prior, archive)
        for rows, items in zip(tables.values(), values, strict=True):
            rows.extend(items)
        print(
            "CHECK",
            model,
            len(values[0]),
            sum(r["complete"] for r in values[0]),
            flush=True,
        )
    tables["groups"] = summarize(tables["scores"])
    for r in tables["groups"]:
        if r["selected"] and r["level"] == 2:
            print("VAL", r)
    if tables["control"]:
        gap = max(
            v
            for row in tables["control"]
            for k, v in row.items()
            if k not in ("model", "power", "method", "level")
        )
        print("PAIRED", len(tables["control"]), gap)
    files = {}
    for k, rows in tables.items():
        if rows:
            f = dest / (k + ".csv")
            dense_table(f, rows)
            files[f.name] = sha(f)
    fp = dest / "profiles.npz"
    save_arrays(fp, **archive)
    files[fp.name] = sha(fp)
    seal(
        dest / "proof.json",
        {
            "files": files,
            "models": records,
            "env": environment,
            "prior": sha(old),
            "protocol": sha(job.DOC),
            "code": {
                k: sha(ROOT / "four" / (k + ".py"))
                for k in (
                    "later_scores",
                    "calibration_step_scores",
                    "offset_scores",
                    "audit_offsets",
                    "profile_offset",
                )
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "weights", "old", "dest"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    with exclusive(output(a.dest)):
        run(a.home.resolve(), a.weights.resolve(), a.old.resolve(), a.dest)
