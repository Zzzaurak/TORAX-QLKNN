"""Supplementary factorial: change the training startup cap and the inference cap separately."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import exclusive, output, read, save_arrays, seal, sha, write
from multistep.protocol import TEST, TIMES, VAL, require
from multistep.resources import monitor
from multistep.selection import validate_steps
from qlk711.flux import training
from qlk711.network import load, save
from qlk711.physics import Physics, session
from qlk711.rollout import Simulator, unpack
from qlk711.schemes import SCHEMES

from .design import BUDGET, INITIAL, SEEDS, Arm, plan
from .evaluate import batch, predict
from .freeze import dense_table, read_lock, snapshot
from .metrics import detail, pooled
from .pilot import inputs, sources
from .tasks import PLAN, TWO

SAMPLING = ("A", "D")
DT = {"resolved": SCHEMES["resolved"][0], "short": {"0": 1 / 32, "2": 2.0}}
CAP = 96


def fit(base, sim, initial, lock, arm, directory):
    start = perf_counter()
    path = output(directory / arm.label)
    sequence = plan(arm.seed)
    source, _ = snapshot(base, lock, arm, BUDGET)
    seal(
        path / "arm.json",
        dict(arm=arm.label, plan=sha(directory / "setup.json"), control=sha(source / "history.json")),
    )
    digest = sha(path / "arm.json")
    if (path / "done.json").exists():
        v = read(path / "done.json")
        require(v["id"] == digest and v["history"] == sha(path / "history.json"), "Startup fit changed")
        load(path, v["snapshot"])
        return
    p = initial
    opt = sim.tx.init(p)
    cases = []
    before = read(source / "history.json")
    for i in range(BUDGET):
        mw, t = map(int, sequence[arm.sampler][i])
        require((mw, t) == (before[i]["power"], before[i]["start"]), "Changed training window")
        batch = sim.draw_batch(sim.train, sequence["point"][i])
        (value, (record, mse)), g = sim.gradient(p, *sim.arguments(mw, t, PLAN, TWO))
        (aux, _), local = sim.aux(p, batch, np.float64(0.1))
        p, opt, norm, *_ = sim.apply(p, opt, g, local, np.float64(1e-6))
        goals = [t + 2, t + 4]
        stats, _ = unpack(record, goals, CAP)
        validate_steps(stats, goals, CAP)
        if t == 0:
            require(
                max(stats[0]["dt"]) <= 1 / 32 + 1e-10 and stats[0]["accepted"] >= 64,
                "Wrong warm-up duration",
            )
        require(
            np.isfinite(value) and np.isfinite(norm) and int(opt[1].count) == i + 1, "Invalid update"
        )
        cases.append(
            dict(
                update=i + 1,
                start=t,
                power=mw,
                loss=np.asarray(mse).tolist(),
                norm=float(norm),
                auxiliary=float(aux),
                steps=stats,
            )
        )
        if i == 0 or (i + 1) % 30 == 0:
            print("STARTUP", arm.label, i + 1, round(perf_counter() - start, 1), flush=True)
    delta = perf_counter() - start
    snap = save(path / "params.npz", p, "mlp")
    meta, pred, target = sim.predict(p, sim.validation)
    if meta["complete"]:
        validate_steps(meta["steps"], TIMES[1:], 128)
    write(path / "history.json", cases)
    save_arrays(path / "validation.npz", prediction=pred, reference=target)
    seal(
        path / "done.json",
        dict(
            id=digest,
            **meta,
            training_seconds=delta,
            history=sha(path / "history.json"),
            validation=sha(path / "validation.npz"),
            snapshot=snap,
        ),
    )


def train(old, base, dest, backend, max_new=None):
    lock, key = read_lock(base)
    data, val, _ = training(old / "data")
    with session(dest, backend) as (o, net, env):
        cfg = dict(
            selection=key,
            source=sources(),
            extra=sha(Path(__file__)),
            env=env,
            control=DT,
            schedule=SAMPLING,
            seeds=SEEDS,
            updates=BUDGET,
            rate=1e-6,
            cap=CAP,
            start=INITIAL,
        )
        seal(dest / "setup.json", cfg)
        sim = Simulator(o, net, data, val, CAP, DT["short"])
        p = inputs(old)
        arms = [Arm(a, "mean", seed) for a in SAMPLING for seed in SEEDS]
        tags, final = batch([arm.label for arm in arms], dest, "done.json", max_new)
        for arm in arms:
            if arm.label in tags:
                fit(base, sim, p, lock, arm, dest)
        if not final:
            print("Batch committed. Resume with the same arguments.", flush=True)
            return
        seal(
            dest / "lock.json",
            dict(
                setup=sha(dest / "setup.json"),
                arms={
                    f"{a}-mean-{s}": sha(dest / f"{a}-mean-{s}" / "done.json")
                    for a in SAMPLING
                    for s in SEEDS
                },
            ),
        )


def assess(base, dest, backend):
    lock, key = read_lock(base)
    record = read(dest / "lock.json")
    require(
        read(dest / "setup.json")["selection"] == key
        and record["setup"] == sha(dest / "setup.json")
        and all(v == sha(dest / k / "done.json") for k, v in record["arms"].items()),
        "Startup binding",
    )
    out = output(dest / "evaluation")
    records = []
    summary = []
    with session(out, backend) as (o, net, env):
        seal(out / "setup.json", dict(source=sha(dest / "lock.json"), env=env))
        for test, duration in DT.items():
            sim = Physics(o, net, duration)
            refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
            for a in SAMPLING:
                for seed in SEEDS:
                    arm = Arm(a, "mean", seed)
                    new = dest / arm.label
                    for variant, value in (
                        ("resolved", snapshot(base, lock, arm, BUDGET)),
                        ("short", (new, read(new / "done.json")["snapshot"])),
                    ):
                        path, snap = value
                        p = load(path, snap)
                        folder = output(out / f"{arm.label}-{variant}-{test}")
                        seal(folder / "run.json", dict(setup=sha(out / "setup.json"), snapshot=snap))
                        fields = dict(sampler=a, seed=seed, training=variant, inference=test)
                        results = []
                        for mw, r in refs.items():
                            val, pr = predict(sim, p, r, folder / str(mw), sha(folder / "run.json"))
                            records.append(dict(**fields, **val))
                            if mw != VAL and pr is not None:
                                results.append(detail(pr))
                        result = dict(**fields, complete=len(results) == len(TEST))
                        if result["complete"]:
                            result.update(pooled(results))
                        summary.append(result)
                        print("STARTUP TEST", fields, result.get("te_keV"), flush=True)
    dense_table(out / "powers.csv", records)
    dense_table(out / "seeds.csv", summary)
    seal(
        out / "done.json",
        dict(
            setup=sha(out / "setup.json"),
            powers=sha(out / "powers.csv"),
            seeds=sha(out / "seeds.csv"),
            failures=sum(not r["complete"] for r in records),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("stage", choices=("train", "test"))
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--max-new", type=int, help="Limit new training runs in this allocation")
    args = cli.parse_args()
    folder = output(args.base / "startup_fit")
    with exclusive(folder), monitor(args.base, "startup_" + args.stage, args.backend):
        if args.stage == "train":
            train(args.old, args.base, folder, args.backend, args.max_new)
        else:
            assess(args.base, folder, args.backend)
