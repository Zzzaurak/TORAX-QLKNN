"""Restart the whole fifth paired displacement order on CPU under a separate ledger."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
    writer,
)
from multistep.protocol import VAL, require

from .cpu_order import matched_environment
from .design import SAMPLERS, SEEDS, Arm

LAST = SEEDS[-1]
KINDS = ("projected", "length")


def labels(seeds):
    return [f"{a}-{b}-{s}" for a in SAMPLERS for b in KINDS for s in seeds]


def source(base, seed):
    require(seed in SEEDS, "Unknown displacement order")
    if seed == LAST and (base / "adam_cpu/receipt.json").exists():
        return base / "adam_cpu/post_adam"
    return base / "post_adam"


def validate(gpu, cpu):
    matched_environment(gpu["env"], cpu["env"])

    def protocol(plan):
        return {k: v for k, v in plan.items() if k != "env"}

    require(protocol(gpu) == protocol(cpu), "Control or optimizer changed")


def plan(base):
    parent = base / "post_adam"
    finished = {k.parent.name: sha(k) for k in parent.glob("*/done.json")}
    require(
        set(labels(SEEDS[:-1])) <= finished.keys() <= set(labels(SEEDS)),
        "The first four original orders are required",
    )
    manifest = read(parent / "setup.json")
    require(
        manifest["env"]["backend"] == "gpu"
        and manifest["env"]["x64"]
        and manifest["measured"] == sha(base / "train/design.json")
        and manifest["extra"]["adam_control"] == sha(ROOT / "four/adam_control.py"),
        "Different pilot or training program",
    )
    return {
        "selection": "entire last order",
        "seed": LAST,
        "gpu": sha(parent / "setup.json"),
        "finished": finished,
        "program": sha(Path(__file__)),
        "rule": sha(ROOT / "four/ADAM_DEVICE.zh-CN.md"),
    }


def copy_plan(base, dest):
    """Stage only frozen schedules and audit inputs, never parameters or optimizer state."""
    files = list((base / "pilot").glob("*.json"))
    files.append(base / "train/design.json")
    files.extend((base / "train").glob("schedule_*.npz"))
    for a in SAMPLERS:
        root = base / "train" / Arm(a, "mean", LAST).label
        files.extend(root / f for f in ("history.json", "config.json", "done.json"))
    for fp in files:
        target = dest / fp.relative_to(base)
        if not target.is_file():
            with writer(target) as f:
                f.write(fp.read_bytes())
        require(sha(target) == sha(fp), "Replica plan differs from original")


def checked(folder, label):
    p = folder / label
    rec = read(p / "done.json")
    snap = rec["snapshot"]
    require(
        rec["config"] == sha(p / "setup.json")
        and read(p / "setup.json")["plan"] == sha(folder / "setup.json")
        and rec["history"] == sha(p / "history.json")
        and rec["profiles"] == sha(p / "val.npz")
        and rec["power"] == VAL
        and snap["sha256"] == sha(p / snap["file"]),
        "Changed overlap",
    )
    return load_arrays(p / snap["file"]), load_arrays(p / "val.npz"), read(p / "history.json")


def compare(gpu, cpu, key):
    x, a, h = checked(gpu, key)
    y, b, j = checked(cpu, key)
    require(
        x.keys() == y.keys()
        and [(v["step"], v["start"], v["power"]) for v in h]
        == [(v["step"], v["start"], v["power"]) for v in j],
        "Unpaired final controls",
    )
    np.testing.assert_array_equal(a["reference"], b["reference"])
    before, after = a["prediction"], b["prediction"]
    both = (
        before.shape == after.shape == (41, 25, 3)
        and np.isfinite(before).all()
        and np.isfinite(after).all()
    )
    return {
        "parameters": max(float(np.max(abs(x[k] - y[k]))) for k in x),
        "validation_gap": float(np.max(abs(before / after - 1))) if both else None,
        "loss_gap": max(
            float(np.max(abs(np.subtract(u["before"], v["before"]))))
            for u, v in zip(h, j, strict=True)
        ),
        "step_changes": sum(u["steps"] != v["steps"] for u, v in zip(h, j, strict=True)),
        "gpu": sha(gpu / key / "done.json"),
        "cpu": sha(cpu / key / "done.json"),
    }


def receipt(base):
    root = base / "adam_cpu"
    original = base / "post_adam"
    alternate = root / "post_adam"
    prior = plan(base)
    require(read(root / "plan.json") == prior, "Device plan changed")
    validate(*[read(f / "setup.json") for f in (original, alternate)])
    records = {k.parent.name: sha(k) for k in alternate.glob("*/done.json")}
    require(set(records) == set(labels([LAST])), "Need the entire final order")
    mirrors = {k: compare(original, alternate, k) for k in records if k in prior["finished"]}
    return {
        "choice": sha(root / "plan.json"),
        "cpu": sha(alternate / "setup.json"),
        "controls": records,
        "overlap": mirrors,
    }


def proof(base):
    root = base / "adam_cpu"
    if not (root / "plan.json").exists():
        require(not (root / "receipt.json").exists(), "Unexpected CPU ledger")
        return None
    saved = read(root / "receipt.json")
    require(saved == receipt(base), "CPU verification changed")
    return {"seed": LAST, "plan": saved["cpu"], "record": sha(root / "receipt.json")}


def run(old, base):
    from multistep.resources import monitor

    from .adam_control import run as train
    from .audit import design

    root = output(base / "adam_cpu")
    with exclusive(root), monitor(root, "adam_cpu", "cpu"):
        seal(root / "plan.json", plan(base))
        copy_plan(base, root)
        design(root)
        train(
            argparse.Namespace(
                old=old, base=root, part=None, seed=(LAST,), sampler=SAMPLERS, backend="cpu"
            )
        )
        out = receipt(base)
        seal(root / "receipt.json", out)
        print("Complete CPU pairs", len(out["controls"]), "overlap", out["overlap"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    run(args.old.resolve(), args.base.resolve())
