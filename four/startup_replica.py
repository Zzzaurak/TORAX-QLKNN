"""Repeat the mean-weight startup fits on CPU and compare both evaluation grids."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, TIMES, VAL, require
from multistep.selection import validate_steps

from .cpu_order import matched_environment
from .design import BUDGET, SEEDS, Arm
from .freeze import dense_table, read_lock, snapshot
from .metrics import detail, original
from .short_projection import DT, SAMPLERS


def audit_run(folder, lock, arm):
    work = folder / arm.label
    done = read(work / "done.json")
    snap = done["snapshot"]
    require(
        lock["arms"][arm.label] == sha(work / "done.json")
        and done["id"] == sha(work / "arm.json")
        and read(work / "arm.json")["plan"] == lock["setup"]
        and done["history"] == sha(work / "history.json")
        and done["validation"] == sha(work / "validation.npz")
        and snap["sha256"] == sha(work / snap["file"])
        and done["power"] == VAL,
        "Changed continuation",
    )
    hist = read(work / "history.json")
    require(len(hist) == BUDGET, "Incomplete trajectory fit")
    return snap, load_arrays(work / snap["file"]), hist


def run_pair(left, right):
    (_, a, h), (_, b, t) = left, right
    require(a.keys() == b.keys(), "Parameter keys")
    schedule = lambda u: [(v["update"], v["start"], v["power"]) for v in u]
    require(schedule(h) == schedule(t), "Unmatched startup window")
    return {
        "parameter_gap": max(float(np.max(abs(a[k] - b[k]))) for k in a),
        "loss_gap": float(
            np.max(abs(np.array([v["loss"] for v in h]) - np.array([v["loss"] for v in t])))
        ),
        "steps_changed": sum(
            any(u["accepted"] != v["accepted"] for u, v in zip(l["steps"], r["steps"], strict=True))
            for l, r in zip(h, t, strict=True)
        ),
    }


def trajectory(root, setup, arm, fit, infer, mw, model):
    folder = root / "evaluation" / f"{arm.label}-{fit}-{infer}"
    file = folder / f"{mw}.json"
    rec = read(file)
    require(
        read(folder / "run.json") == {"setup": setup, "snapshot": model}
        and rec["binding"] == sha(folder / "run.json")
        and rec["power"] == mw
        and rec["data"] == sha(file.with_suffix(".npz")),
        "Forecast mismatch",
    )
    if not rec["complete"]:
        return None
    validate_steps(rec["steps"], TIMES[1:], 128)
    require(max(rec["steps"][0]["dt"]) <= DT[infer]["0"] + 1.0e-10, "Startup cap changed")
    z = load_arrays(file.with_suffix(".npz"))
    result = detail(original(mw, z["prediction"], z["reference"]))
    np.testing.assert_allclose(result["score"], rec["score"], rtol=1e-10)
    return z["prediction"], result


def compare(base, dest):
    main, digest = read_lock(base)
    roots = [base / k for k in ("startup_fit", "startup_cpu")]
    plans = [read(p / "setup.json") for p in roots]
    controls = [read(p / "lock.json") for p in roots]
    evals = [read(p / "evaluation/setup.json") for p in roots]
    checked = [read(p / "evaluation/done.json") for p in roots]
    matched_environment(*(p["env"] for p in plans))
    matched_environment(*(p["env"] for p in evals))
    require(
        {k: v for k, v in plans[0].items() if k != "env"}
        == {k: v for k, v in plans[1].items() if k != "env"},
        "Unmatched training hyperparameters",
    )
    for root, p, c, e, v in zip(roots, plans, controls, evals, checked, strict=True):
        require(
            p["selection"] == digest
            and p["control"] == DT
            and p["extra"] == sha(ROOT / "four/startup_fit.py")
            and c["setup"] == sha(root / "setup.json")
            and e["source"] == sha(root / "lock.json")
            and v["setup"] == sha(root / "evaluation/setup.json")
            and v["powers"] == sha(root / "evaluation/powers.csv"),
            "Different run",
        )
    fits = []
    predictions = []
    for a, s in product(SAMPLERS, SEEDS):
        arm = Arm(a, "mean", s)
        repeated = [audit_run(d, c, arm) for d, c in zip(roots, controls, strict=True)]
        fits.append({"sampler": a, "seed": s, **run_pair(*repeated)})
        baseline = snapshot(base, main, arm, BUDGET)[1]
        for fit, infer, mw in product(DT, DT, (VAL, *TEST)):
            x, y = [
                trajectory(
                    d, q["setup"], arm, fit, infer, mw, src[0] if fit == "short" else baseline
                )
                for d, q, src in zip(roots, checked, repeated, strict=True)
            ]
            row = {
                "sampler": a,
                "seed": s,
                "training": fit,
                "inference": infer,
                "power": mw,
                "gpu_ok": x is not None,
                "cpu_ok": y is not None,
            }
            if x and y:
                row["relative"] = float(np.max(abs(x[0] / y[0] - 1)))
                for metric in ("te_keV", "ti_keV", "ne_1e19_m3", "score"):
                    row["cpu_" + metric] = y[1][metric]
                    row["gpu_" + metric] = x[1][metric]
            predictions.append(row)
    require(len(fits) == 10 and len(predictions) == 160, "Incomplete repeat")
    for key, rec in zip(("gpu_ok", "cpu_ok"), checked, strict=True):
        require(sum(not p[key] for p in predictions) == rec["failures"], "Failure count mismatch")
    dense_table(dest / "fits.csv", fits)
    dense_table(dest / "eval.csv", predictions)
    seal(
        dest / "receipt.json",
        {
            "results": [sha(p / "evaluation/done.json") for p in roots],
            "models": sha(dest / "fits.csv"),
            "paths": sha(dest / "eval.csv"),
            "code": sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("stage", choices=("train", "test", "compare"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-new", type=int)
    args = parser.parse_args()
    if args.stage == "compare":
        require(args.report is not None, "Use --report")
        compare(args.base, output(args.report))
    else:
        from multistep.resources import monitor

        from . import startup_fit

        folder = output(args.base / "startup_cpu")
        with exclusive(folder), monitor(args.base, "startup_cpu_" + args.stage, "cpu"):
            if args.stage == "train":
                startup_fit.train(args.old, args.base, folder, "cpu", args.max_new)
            else:
                startup_fit.assess(args.base, folder, "cpu")
