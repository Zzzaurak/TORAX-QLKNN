"""Re-evaluate the locked candidate and its paired reference under the four integration controls."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, VAL

from .design import SEEDS, Arm
from .forecast import as_state, simulate
from .freeze import dense_table, read_lock, snapshot
from .integrators import SCHEMES
from .metrics import pooled
from .steps import score

RULES = ("resolved", "short", "speed4", "double3")


def stepper(sim):
    import jax

    @jax.jit
    def next_pair(p, pair, mw, cap):
        provider = sim.joint.power_provider(sim.base, p, mw)
        s, post = sim.step(*pair, max_dt=cap, runtime_params_overrides=provider)
        bad = sim.joint.step_function.has_any_step_error(
            s, post, provider.numerics.T_min_eV, bool(provider.time_step_calculator.allow_backtracking)
        )
        return s, post, bad

    def follow(p, mw):
        def advance(old, cap):
            s, post, bad = next_pair(p, old.pair, np.float64(mw), cap)
            if bool(bad) or int(s.solver_numeric_outputs.solver_error_state) != 0:
                raise ArithmeticError(f"Solver failed at {old.t} with cap {cap}")
            return as_state((s, post))

        return advance

    return follow


def run(base, dest, backend):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    from .evaluate import row_key

    lock, binding = read_lock(base)
    attempts, summary, proof = [], [], {}
    with session(dest, backend) as (o, net, env):
        sim = Physics(o, net)
        step = stepper(sim)
        roles = ("reference", "primary")
        models = [(role, seed, *lock["choices"][role]) for role in roles for seed in SEEDS]
        seal(
            dest / "setup.json",
            dict(
                lock=binding,
                models=models,
                rules={k: asdict(SCHEMES[k]) for k in RULES},
                env=env,
                files={
                    f: sha(ROOT / "four" / (f + ".py"))
                    for f in ("joint_steps", "forecast", "integrators", "steps")
                },
            ),
        )
        signature = sha(dest / "setup.json")
        refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
        for role, seed, a, b, n in models:
            src, snap = snapshot(base, lock, Arm(a, b, seed), n)
            p = load(src, snap)
            grouped = {s: [] for s in RULES}
            for mw, r in refs.items():
                init = as_state((r["states"][0], r["posts"][0]))
                advance = step(p, mw)
                advance(init, np.float64(0.125))
                for rule in RULES:
                    head = dict(role=role, seed=seed, sampler=a, strategy=b, update=n, scheme=rule)
                    label, proof_hash = simulate(
                        dest,
                        str(mw),
                        role + str(seed),
                        rule,
                        init,
                        advance,
                        np.asarray(sim.weight),
                        np.asarray(sim.scale),
                        signature,
                    )
                    proof[label] = proof_hash
                    v = read(dest / (label + ".json"))
                    item = dict(**head, power=mw, complete=v["complete"], reason=v.get("error"))
                    if v["complete"]:
                        z = load_arrays(dest / (label + ".npz"))
                        d = score(mw, z)
                        item.update(**d, seconds=v["seconds"])
                        if rule == "resolved":
                            fp = base / "evaluation" / row_key(a, b, n, seed) / f"{mw}.npz"
                            y = load_arrays(fp)["prediction"]
                            yhat = z["internal_state"][z["targets"]]
                            if y.shape == yhat.shape:
                                item.update(replay_delta=float(np.max(abs(yhat / y - 1.0))))
                        if mw in TEST:
                            grouped[rule].append(d)
                    attempts.append(item)
            for rule, items in grouped.items():
                record = dict(
                    role=role,
                    sampler=a,
                    strategy=b,
                    update=n,
                    seed=seed,
                    scheme=rule,
                    complete=len(items) == len(TEST),
                )
                if record["complete"]:
                    record.update(pooled(items))
                summary.append(record)
    means = []
    for role in roles:
        for rule in RULES:
            data = [r for r in summary if r["role"] == role and r["scheme"] == rule and r["complete"]]
            valid = len(data) == len(SEEDS)
            header = dict(role=role, scheme=rule, complete=valid, orders=len(data))
            if valid:
                fields = {"role", "sampler", "strategy", "update", "seed", "scheme", "complete"}
                header.update(pooled([{k: v for k, v in r.items() if k not in fields} for r in data]))
            means.append(header)
    for prefix, rows in [("per_power", attempts), ("per_seed", summary), ("comparison", means)]:
        dense_table(dest / (prefix + ".csv"), rows)
    seal(
        dest / "complete.json",
        dict(
            setup=signature,
            records=proof,
            failed=sum(not v["complete"] for v in attempts),
            tables={k: sha(dest / (k + ".csv")) for k in ("per_seed", "per_power", "comparison")},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = cli.parse_args()
    dest = output(args.base / "joint_steps")
    with exclusive(dest):
        run(args.base, dest, args.backend)
