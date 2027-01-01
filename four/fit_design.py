"""Fixed full factorial for the paired secondary analysis of transfer and time stepping."""

from itertools import product

import numpy as np

from multistep.files import ROOT, load_arrays, read, sha
from multistep.protocol import TRAIN, require
from multistep.selection import validate_steps

from . import fit_history
from .design import BUDGET, CAP, SEEDS, Arm
from .transfer_test import check_trajectory

LEVELS = {
    "original": ({"0": 1 / 8, "2": 2.0}, CAP),
    "deployed": ({"0": 1 / 64, "2": 1.0}, 160),
}
PRE = ("old", "mix")
METHODS = ("mean", "pcgrad")
CELLS = tuple(product(LEVELS, PRE, METHODS))
CHECKS = tuple(range(20, BUDGET + 1, 20))


def label(cell, seed=None):
    require(cell in CELLS, "Unknown combination")
    value = "-".join(cell)
    if seed is not None:
        require(seed in SEEDS, "Unknown order")
        value += "-" + str(seed)
    return value


def verify_steps(row, training):
    times, cap = LEVELS[training]
    origin = row["start"]
    require(row["power"] in TRAIN and origin in range(0, 78, 2), "Unexpected origin")
    records = row["steps"]
    validate_steps(records, [origin + 2, origin + 4], cap)
    for r in records:
        bound = times["0" if r["goal"] == 2 else "2"]
        require(max(r["dt"]) <= bound + 1.0e-10, "Wrong integration interval")
    return sum(r["accepted"] for r in records)


def configuration(binding, archive, cell, seed, env):
    name = label(cell, seed)
    training, pre, method = cell
    dt, cap = LEVELS[training]
    src = archive / "rewarm" / pre
    stamp = src / f"s{seed}.json"
    data = read(stamp)
    key = sha(src / f"s{seed}.npz")
    require(
        data["snapshot"]["sha256"] == key and data["setup"] == sha(src / "setup.json"),
        "Changed start",
    )
    return {
        "name": name,
        "design": binding,
        "training": training,
        "pre": pre,
        "method": method,
        "seed": seed,
        "steps": dt,
        "cap": cap,
        "sampler": "D",
        "budget": BUDGET,
        "variant": "mlp",
        "init": key,
        "warm": sha(stamp),
        "env": env,
        "code": {
            k: sha(ROOT / "four" / (k + ".py"))
            for k in (
                "fit_design",
                "fit_history",
                "matched_fit",
                "two_interval",
                "audit",
                "transfer",
                "rewarm",
                "expansion",
            )
        },
    }


def replay(archive, cell, seed, rows, folder, final):
    training, pre, method = cell
    if (training, method) != ("original", "mean"):
        return None
    path, item = check_trajectory(archive, pre, "old", seed)
    ref = read(path / "history.json")
    ok = 0
    losses = []
    grad = []
    for r, s in zip(rows, ref, strict=True):
        require(
            (r["power"], r["start"], r["update"])
            == (s["power_slot"], s["t0"], s["step"]),
            "Replay order",
        )
        ok += int(r["steps"] == s["steps"])
        losses.append(float(np.max(abs(np.array(r["loss"]) - s["loss"]))))
        grad.append(abs(r["norm"] - s["gradient"]))
    a = load_arrays(folder / final["file"])
    b = load_arrays(path / item["snapshot"]["file"])
    require(set(a) == set(b), "Replay parameter structure")
    gap = max(float(np.max(abs(a[k] - b[k]))) for k in a)
    return {
        "archive": sha(path / "done.json"),
        "same_steps": ok,
        "loss": max(losses),
        "norm": max(grad),
        "parameter": gap,
        "passed": ok == BUDGET and max(gap, max(losses), max(grad)) < 1.0e-7,
    }


def evidence(folder, archive, cell, seed, env, design, saved):
    pilot, binding, schedules = design
    cfg = configuration(binding, archive, cell, seed, env)
    require(read(folder / "config.json") == cfg, "Wrong paired training")
    require(len(saved) == len(CHECKS), "Missing intermediate snapshots")
    for n, snap in zip(CHECKS, saved, strict=True):
        file = f"p{n:03}.npz"
        require(
            snap == {"file": file, "variant": "mlp", "sha256": sha(folder / file)},
            "Snapshot binding",
        )
    rows = read(folder / "history.json")
    metrics = fit_history.history(
        pilot, Arm("D", cell[2], seed), schedules[seed], rows, cap=cfg["cap"]
    )
    accepted = sum(verify_steps(r, cell[0]) for r in rows)
    proof = {
        "config": sha(folder / "config.json"),
        "snapshots": saved,
        "accepted": accepted,
        "history": sha(folder / "history.json"),
        "replay": replay(archive, cell, seed, rows, folder, saved[-1]),
    }
    return proof, metrics
