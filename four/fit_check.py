"""Verify every training cursor, solver trace and reported gradient before forecast evaluation."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import require

from . import audit, fit_design
from .design import BUDGET, SEEDS
from .freeze import dense_table
from .rewarm import verify_pair
from .transfer_test import check_trajectory


def steps(a, b):
    """Keep exact equality separate from binary64 differences in accepted step sizes."""
    require(len(a) == len(b) == 2, "Missing segment")
    branch = True
    gap = 0.0
    for left, right in zip(a, b, strict=True):
        require(left.keys() == right.keys() and "dt" in left, "Invalid trace layout")
        if any(left[k] != right[k] for k in left if k != "dt") or len(
            left["dt"]
        ) != len(right["dt"]):
            branch = False
        else:
            err = np.max(np.abs(np.asarray(left["dt"]) - right["dt"]))
            require(np.isfinite(err), "Nonfinite interval")
            gap = max(gap, float(err))
    return a == b, branch, gap if branch else None


def trace_checks(rows, ref, strict):
    paths = [steps(a["steps"], b["steps"]) for a, b in zip(rows, ref, strict=True)]
    exact = sum(r[0] for r in paths)
    branch = sum(r[1] for r in paths)
    max_dt = max((x[2] for x in paths if x[1]), default=None)
    bound = max(strict[k] for k in ("parameter", "loss", "norm"))
    require(
        len(paths) == BUDGET
        and exact == strict["same_steps"]
        and (exact == BUDGET and bound < 1.0e-7) == strict["passed"],
        "Strict replay flag",
    )
    return {
        "exact": exact,
        "branches": branch,
        "dt_error": max_dt,
        "weights": strict["parameter"],
        "task_loss": strict["loss"],
        "norm": strict["norm"],
        "strict": strict["passed"],
        "numeric": branch == BUDGET and max_dt <= 1.0e-12 and bound < 1.0e-7,
    }


def inspect(folder, archive, cell, seed, env, design):
    info = read(folder / "done.json")
    expected, metrics = fit_design.evidence(
        folder, archive, cell, seed, env, design, info["snapshots"]
    )
    require(expected == info, "Training evidence changed")
    weights = load_arrays(archive / "rewarm" / cell[1] / f"s{seed}.npz")
    require(
        sum(v.size for v in weights.values()) == 73823, "Unexpected number of weights"
    )
    for item in info["snapshots"]:
        current = load_arrays(folder / item["file"])
        require(
            current.keys() == weights.keys()
            and all(
                v.shape == weights[k].shape
                and v.dtype == np.float64
                and np.isfinite(v).all()
                for k, v in current.items()
            ),
            "Invalid checkpoint content",
        )
    rows = read(folder / "history.json")
    control = info["replay"]
    if control is not None:
        old, _ = check_trajectory(archive, cell[1], "old", seed)
        control = trace_checks(rows, read(old / "history.json"), control)
    for m, r in zip(metrics, rows, strict=True):
        m["sync_s"] = r["synchronized"]
        require(np.isfinite(m["sync_s"]) and m["sync_s"] > 0, "Incomplete timing")
    return info["snapshots"][-1], metrics, control


def audit_arm(folder, archive, cell, seed, env, design):
    name = fit_design.label(cell, seed)
    stamp = folder / "done.json"
    snap, metrics, control = inspect(folder, archive, cell, seed, env, design)
    fields = {
        "model": name,
        "training": cell[0],
        "pre": cell[1],
        "method": cell[2],
        "seed": seed,
    }
    times = [m["sync_s"] for m in metrics]
    result = {
        **fields,
        "accepted": sum(m["accepted"] for m in metrics),
        "inner": sum(m["inner"] for m in metrics),
        "seconds": sum(times),
        "first": times[0],
        "median_later": float(np.median(times[1:])),
        "origin_zero": sum(m["start"] == 0 for m in metrics),
    }
    receipt = {"snapshot": snap, "done": sha(stamp)}
    return (
        result,
        [{**fields, **m} for m in metrics],
        ({**fields, **control} if control else None),
        receipt,
    )


def run(base, archive, study, dest):
    design = audit.design(base)
    for seed in SEEDS:
        verify_pair(archive, seed)
    plans = {}
    runs = []
    updates = []
    controls = []
    env = None
    for cell, seed in product(fit_design.CELLS, SEEDS):
        key = fit_design.label(cell, seed)
        folder = study / "training" / key
        if env is None:
            env = read(folder / "config.json")["env"]
            require(
                env["x64"]
                and env["isolated"]
                and env["versions"]
                == read(base / "train/design.json")["env"]["versions"],
                "Wrong environment",
            )
        result, metrics, ref, record = audit_arm(
            folder, archive, cell, seed, env, design
        )
        plans[key] = record
        runs.append(result)
        updates.extend(metrics)
        if ref:
            controls.append(ref)
            print(
                "CONTROL",
                key,
                ref["strict"],
                ref["numeric"],
                ref["dt_error"],
                ref["weights"],
                flush=True,
            )
    require(
        len(runs) == 40 and len(updates) == 4800 and len(controls) == 10,
        "Missing paired arm",
    )
    names = {"training": runs, "updates": updates, "controls": controls}
    files = {}
    for k, rows in names.items():
        fp = dest / (k + ".csv")
        dense_table(fp, rows)
        files[fp.name] = sha(fp)
    seal(
        dest / "audit.json",
        {
            "env": env,
            "code": sha(Path(__file__)),
            "files": files,
            "design": design[1],
            "models": plans,
            "protocol": sha(ROOT / "four/MATCHED_FIT.zh-CN.md"),
        },
    )
    print(
        "CHECKED",
        len(plans),
        len(updates),
        sum(c["strict"] for c in controls),
        sum(c["numeric"] for c in controls),
    )


def catalog(study):
    path = study / "verified"
    info = read(path / "audit.json")
    require(
        info["code"] == sha(Path(__file__))
        and info["protocol"] == sha(ROOT / "four/MATCHED_FIT.zh-CN.md")
        and set(info["files"]) == {"training.csv", "updates.csv", "controls.csv"}
        and all(sha(path / k) == v for k, v in info["files"].items()),
        "Unverified training",
    )
    models = {}
    for cell, seed in product(fit_design.CELLS, SEEDS):
        key = fit_design.label(cell, seed)
        parent = study / "training" / key
        v = info["models"][key]
        done = read(parent / "done.json")
        s = v["snapshot"]
        require(
            sha(parent / "done.json") == v["done"]
            and done["snapshots"][-1] == s
            and s["file"] == "p120.npz"
            and sha(parent / s["file"]) == s["sha256"],
            "Changed model",
        )
        models[key] = (parent, s)
    require(models.keys() == info["models"].keys(), "Unexpected model")
    return models, sha(path / "audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "study"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    out = output(args.study / "verified")
    with exclusive(out):
        run(args.base.resolve(), args.archive.resolve(), args.study.resolve(), out)
        catalog(args.study.resolve())
