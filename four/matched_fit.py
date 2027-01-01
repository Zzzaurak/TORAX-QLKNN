"""Replay or retrain the eight predefined combinations of pretraining, gradient and step caps."""

from __future__ import annotations

import argparse
import gc
import os
from itertools import product
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from multistep.files import exclusive, output, read, seal, sha, write
from multistep.protocol import TRAIN, require
from qlk711.flux import training
from qlk711.network import save
from qlk711.physics import session
from qlk711.rollout import Simulator

from . import audit, fit_design, train
from .balance import initial
from .design import BUDGET, SEEDS, Arm
from .rewarm import verify_pair
from .transfer import start
from .two_interval import specialize


def prepare(root, o, net, mode):
    batch, valid, _ = training(root / "data")
    dt, cap = fit_design.LEVELS[mode]
    sim = Simulator(o, net, batch, valid, cap, dict(dt))
    specialize(sim)
    return sim


def fit(sim, design, archive, parent, cell, seed, env):
    pilot, binding, schedules = design
    _, pre, method = cell
    name = fit_design.label(cell, seed)
    folder = output(parent / name)
    cfg = fit_design.configuration(binding, archive, cell, seed, env)
    seal(folder / "config.json", cfg)
    done = folder / "done.json"
    if done.exists():
        saved = read(done)["snapshots"]
    else:
        arm = Arm("D", method, seed)
        params, sig = start(archive, pre, seed, None)
        require(sig == cfg["init"] and arm.variant == "mlp", "Wrong warm weights")
        state = params, sim.tx.init(params), initial(), np.array(pilot["priority"])
        del params
        scales = np.array(pilot["means"])
        sched = schedules[seed]
        jax.block_until_ready((state[0], state[1], sim.train))
        gc.collect()
        saved = []
        hist = []
        clock = perf_counter()
        print("BEGIN", name, flush=True)
        # No untrusted optimizer pickle on resume. Recompute incomplete arms and
        # require all saved parameter arrays to be identical before continuing.
        for i in range(BUDGET):
            tick = perf_counter()
            state, row = train.step(sim, arm, sched, i, None, scales, state)
            jax.block_until_ready((state[0], state[1]))
            row["synchronized"] = perf_counter() - tick
            steps = fit_design.verify_steps(row, cell[0])
            hist.append(row)
            n = i + 1
            if n in fit_design.CHECKS:
                saved.append(save(folder / f"p{n:03}.npz", state[0], "mlp"))
            if n == 1 or n % 10 == 0 or row["start"] == 0:
                write(folder / "history.json", hist)
                print(
                    "UPDATE",
                    name,
                    n,
                    row["power"],
                    row["start"],
                    steps,
                    round(row["synchronized"], 3),
                    round(perf_counter() - clock, 2),
                    flush=True,
                )
    proof, _ = fit_design.evidence(folder, archive, cell, seed, env, design, saved)
    seal(done, proof)
    print("MATCHED", name, proof["accepted"], proof["replay"], flush=True)


def run(root, base, archive, parent, args):
    design = audit.design(base)
    train.verify_pilot(base / "pilot")
    metadata = read(base / "train/design.json")
    for seed in args.seed:
        verify_pair(archive, seed)
    for pre in fit_design.PRE:
        cfg = read(archive / "rewarm" / pre / "setup.json")
        require(
            cfg["source"] == metadata["source"]
            and all(
                cfg["training"]["original"][f"data_{mw}"]
                == sha(root / "data" / f"fine_{mw}.npz")
                for mw in TRAIN
            ),
            "Auxiliary pool changed",
        )
    with session(parent, args.backend) as (o, net, env):
        require(env["versions"] == metadata["env"]["versions"], "Version mismatch")
        env["flags"] = os.environ.get("XLA_FLAGS", "")
        sim = prepare(root, o, net, args.training)
        for seed, pre, method in product(args.seed, args.pre, args.method):
            fit(sim, design, archive, parent, (args.training, pre, method), seed, env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "archive", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--training", choices=tuple(fit_design.LEVELS), required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, nargs="+", required=True)
    cli.add_argument("--pre", choices=fit_design.PRE, nargs="+", default=fit_design.PRE)
    cli.add_argument(
        "--method", choices=fit_design.METHODS, nargs="+", default=fit_design.METHODS
    )
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    a = cli.parse_args()
    dest = output(a.dest / "training")
    with exclusive(dest):
        run(a.root.resolve(), a.base.resolve(), a.archive.resolve(), dest, a)
