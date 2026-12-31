"""Train-only warm sweep of every 2-step origin. Shared once across all policies and seeds."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, output, read, seal, sha, write
from multistep.protocol import require
from multistep.resources import monitor
from qlk711.checks import local_check, probe
from qlk711.flux import training
from qlk711.network import initialize, load
from qlk711.physics import session
from qlk711.rollout import Simulator
from qlk711.schemes import SCHEMES
from qlk711.warm import code_hashes

from .design import CAP, INITIAL, SEEDS, WINDOWS, mask, plan
from .tasks import TWO, derivatives


def inputs(root):
    source = root / "longfit"
    name = "paired_q1_e24"
    item = read(source / (name + ".json"))["snapshot"]
    require(item["sha256"] == INITIAL and item["variant"] == "mlp", "Wrong 24 epoch warm start")
    return load(source, item)


def sources():
    names = ["four/" + k + ".py" for k in ("pilot", "balance", "design", "tasks")]
    names += ["multistep/" + k + ".py" for k in ("selection", "checks", "runtime", "solver")]
    basis = code_hashes(
        (
            "config",
            "network",
            "warm",
            "flux",
            "dataset",
            "protocol",
            "rollout",
            "physics",
            "checks",
            "schemes",
        )
    )
    return {**basis, **{n: sha(ROOT / n) for n in names}}


def setup(o, net, root):
    train, val, _ = training(root / "data")
    sim = Simulator(o, net, train, val, CAP, SCHEMES["resolved"][0])
    return sim, inputs(root)


def execute(root, dest, backend):
    with session(dest, backend) as (o, net, env):
        sim, p = setup(o, net, root)
        cfg = dict(
            env=env,
            source=sources(),
            initial=INITIAL,
            cap=sim.cap,
            dt=SCHEMES["resolved"][0],
            starts=WINDOWS.tolist(),
            local=0.1,
        )
        seal(dest / "setup.json", cfg)
        s = plan(SEEDS[0])
        batch = sim.draw_batch(sim.train, s["point"][0])
        tests = {}
        for variant in ("mlp", "residual"):
            t = perf_counter()
            init = initialize(p, variant)
            print("Checking", variant, flush=True)
            result = probe(sim, init, TWO)
            local = local_check(sim, init, batch)
            require(result["passed"], "Finite differences failed")
            tests[variant] = dict(derivatives=result, local=local)
            print("CHECK", variant, result["verified"], round(perf_counter() - t, 2), flush=True)
            if variant == "residual":
                trial, _ = derivatives(sim, init, 18, 22, batch, mask("heads"), True)
                tests[variant]["ti_reconstruction_gap"] = trial["ti_reconstruction_gap"]
        write(dest / "derivatives.json", tests)
        items = []
        for j, (power, start) in enumerate(WINDOWS):
            stamp = dest / f"case_{j:03}.json"
            if not stamp.exists():
                batch = sim.draw_batch(sim.train, s["point"][j])
                t = perf_counter()
                record, _ = derivatives(sim, p, int(power), int(start), batch, verify=True)
                write(stamp, dict(record, seconds=perf_counter() - t, setup=sha(dest / "setup.json")))
            r = read(stamp)
            require(
                (r["power"], r["start"]) == (int(power), int(start))
                and r["setup"] == sha(dest / "setup.json"),
                "Bad training origin",
            )
            items.append(r)
            if j % 10 == 0:
                print("WARM", j, r["loss"], r["seconds"], flush=True)
        base = np.array([r["loss"] for r in items])
        proof = dict(
            setup=sha(dest / "setup.json"),
            tests=sha(dest / "derivatives.json"),
            files={f.name: sha(f) for f in sorted(dest.glob("case_*.json"))},
            means=base.mean(0).tolist(),
            priority=base.mean(1).reshape(3, 39).tolist(),
        )
        write(dest / "summary.json", proof)
        print("WARM DONE", len(items), base.mean(0))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest), monitor(dest, "pilot", args.backend):
        execute(args.root.resolve(), dest, args.backend)
