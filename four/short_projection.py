"""Match PCGrad and task averaging under both startup caps without changing model selection."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, output, read, seal, sha
from multistep.protocol import CANDIDATES, TEST, TIMES, VAL, require
from multistep.selection import validate_steps

from .audit import design
from .balance import surgery
from .design import BUDGET, INITIAL, SEEDS, Arm, plan
from .evaluate import predict
from .freeze import dense_table, read_lock, snapshot
from .metrics import detail

SAMPLERS = ("A", "D")
METHODS = ("mean", "pcgrad")
CAP = 96
DT = {"resolved": {"0": 1 / 8, "2": 2.0}, "short": {"0": 1 / 32, "2": 2.0}}
POWERS = (VAL, *TEST)


def label(a, method, training, seed):
    return a + method.title() + training.title() + str(SEEDS.index(seed))


def prior(base):
    lock, digest = read_lock(base)
    src = base / "startup_fit"
    first = read(src / "setup.json")
    controls = read(src / "lock.json")
    require(
        controls["setup"] == sha(src / "setup.json")
        and first["selection"] == digest
        and first["extra"] == sha(ROOT / "four/startup_fit.py")
        and first["start"] == INITIAL
        and first["control"] == DT
        and first["cap"] == CAP
        and set(controls["arms"]) == {Arm(a, "mean", s).label for a, s in product(SAMPLERS, SEEDS)},
        "Unmatched short-start controls",
    )
    return (
        lock,
        controls,
        dict(
            choice=digest,
            means=sha(src / "lock.json"),
            code=sha(Path(__file__)),
            protocol=sha(ROOT / "four/SHORT_PROJECTION.zh-CN.md"),
            cap=CAP,
            dt=DT,
        ),
    )


def check_steps(rows, arm, matched):
    schedule = plan(arm.seed)
    require(
        len(rows) == len(matched) == BUDGET
        and arm.strategy == "pcgrad"
        and arm.sampler in SAMPLERS,
        "Unpaired PCGrad runs",
    )
    for i, (r, teacher) in enumerate(zip(rows, matched, strict=True)):
        mw, t = map(int, schedule[arm.sampler][i])
        require(
            (r["update"], r["power"], r["start"])
            == (teacher["update"], teacher["power"], teacher["start"])
            == (i + 1, mw, t),
            "Different window",
        )
        validate_steps(r["steps"], [t + 2, t + 4], CAP)
        if t == 0:
            require(
                max(r["steps"][0]["dt"]) <= 1 / 32 + 1e-10 and r["steps"][0]["accepted"] >= 64,
                "Training startup cap",
            )
        g = np.asarray(r["full"])[:3, :3]
        require(g.shape == (3, 3) and np.isfinite(g).all(), "Invalid Gram matrix")
        q = surgery(g, schedule["order"][i])
        np.testing.assert_allclose(q, r["transform"], rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(q.mean(axis=0), r["coef"], rtol=1e-10, atol=1e-13)


def projected(base, dest, arm, *, check_state=False):
    root = dest / "train" / arm.label
    cfg = read(root / "config.json")
    done = read(root / "done.json")
    require(
        cfg == dict(arm=asdict(arm), design=sha(dest / "setup.json"), variant=arm.variant)
        and done["config"] == sha(root / "config.json")
        and done["history"] == sha(root / "history.json"),
        "Projection training binding",
    )
    if check_state:
        require(done["state"] == sha(root / "state.pkl"), "Restart state changed")
    original = base / "train" / arm.label
    require(
        sha(original / "history.json") == read(original / "done.json")["history"], "Changed control"
    )
    check_steps(read(root / "history.json"), arm, read(original / "history.json"))
    for n in CANDIDATES:
        fp = root / f"val_{n:03}.json"
        rec = read(fp)
        require(
            sha(fp) == done["records"][fp.name]
            and rec["binding"] == done["config"]
            and rec["power"] == VAL
            and rec["update"] == n
            and rec["profiles"] == sha(fp.with_suffix(".npz")),
            "Wrong validation log",
        )
    snap = rec["snapshot"]
    require(
        snap["file"] == f"params_{BUDGET:03}.npz" and sha(root / snap["file"]) == snap["sha256"],
        "Wrong terminal snapshot",
    )
    return root, snap


def train(args, dest):
    from qlk711.flux import training
    from qlk711.physics import session
    from qlk711.rollout import Simulator

    from .pilot import inputs
    from .train import train_arm

    pilot, digest, schedules = design(args.base)
    _, _, source = prior(args.base)
    data, val, _ = training(args.old / "data")
    with session(dest, args.backend) as (o, net, env):
        seal(dest / "setup.json", dict(source=source, design=digest, env=env))
        sim = Simulator(o, net, data, val, CAP, DT["short"])
        warm = inputs(args.old)
        for s, a in product(args.seed, args.sampler):
            arm = Arm(a, "pcgrad", s)
            train_arm(
                sim,
                warm,
                dest / "train",
                arm,
                schedules[s],
                pilot,
                sha(dest / "setup.json"),
                BUDGET,
            )
            projected(args.base, dest, arm, check_state=True)


def catalogue(base, dest):
    lock, controls, source = prior(base)
    settings = read(dest / "setup.json")
    require(
        settings["source"] == source and settings["design"] == lock["design"],
        "Training setup changed",
    )
    values = {}
    evidence = {}
    for a, method, s in product(SAMPLERS, METHODS, SEEDS):
        arm = Arm(a, method, s)
        regular = snapshot(base, lock, arm, BUDGET)
        if method == "mean":
            root = base / "startup_fit" / arm.label
            rec = read(root / "done.json")
            snap = rec["snapshot"]
            require(
                controls["arms"][arm.label] == sha(root / "done.json")
                and rec["history"] == sha(root / "history.json")
                and snap["file"] == "params.npz"
                and sha(root / snap["file"]) == snap["sha256"],
                "Changed short-start control",
            )
            altered = root, snap
        else:
            altered = projected(base, dest, arm)
        for fit, (path, spec) in zip(DT, (regular, altered), strict=True):
            key = label(a, method, fit, s)
            evidence[key] = sha(path / "done.json")
            values[key] = dict(folder=os.path.relpath(path, dest), snapshot=spec)
    require(len(values) == 40, "Incomplete catalogue")
    return values, dict(setup=sha(dest / "setup.json"), records=evidence)


def assess(base, dest, backend):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    cat, proof = catalogue(base, dest)
    seal(dest / "catalog.json", cat)
    seal(dest / "lock.json", dict(**proof, catalog=sha(dest / "catalog.json")))
    out = output(dest / "evaluation")
    records = []
    with session(out, backend) as (o, net, env):
        seal(out / "setup.json", dict(source=sha(dest / "lock.json"), env=env))
        for inference, cap in DT.items():
            sim = Physics(o, net, cap)
            refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
            for a, s, fit in product(SAMPLERS, SEEDS, DT):
                arm = Arm(a, "pcgrad", s)
                item = cat[label(a, "pcgrad", fit, s)]
                params = load(dest / item["folder"], item["snapshot"])
                folder = output(out / f"{arm.label}-{fit}-{inference}")
                seal(
                    folder / "run.json",
                    dict(setup=sha(out / "setup.json"), snapshot=item["snapshot"]),
                )
                for mw, ref in refs.items():
                    rec, pred = predict(
                        sim, params, ref, folder / str(mw), sha(folder / "run.json")
                    )
                    records.append(
                        dict(sampler=a, seed=s, training=fit, inference=inference, **rec)
                    )
                    if pred is not None:
                        validate_steps(read(folder / f"{mw}.json")["steps"], TIMES[1:], 128)
                        np.testing.assert_allclose(detail(pred)["te_keV"], rec["te_keV"])
                print("PROJECT TEST", arm.label, fit, inference, len(records), flush=True)
    dense_table(out / "powers.csv", records)
    seal(
        out / "done.json",
        dict(
            setup=sha(out / "setup.json"),
            powers=sha(out / "powers.csv"),
            failures=sum(not r["complete"] for r in records),
        ),
    )


if __name__ == "__main__":
    from multistep.resources import monitor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--sampler", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    args.base = args.base.resolve()
    dest = output(args.base / "short_projection")
    with exclusive(dest), monitor(args.base, "short_projection_" + args.stage, args.backend):
        if args.stage == "train":
            train(args, dest)
        else:
            assess(args.base, dest, args.backend)
