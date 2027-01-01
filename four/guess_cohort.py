"""Hold every saved Adam proposal fixed and test linear Newton initialization."""

from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, output, read, seal, sha, write
from multistep.protocol import require
from multistep.selection import validate_steps

from . import step_paths
from .audit import design, history
from .design import BUDGET, CAP, SAMPLERS, SEEDS, Arm
from .project import change, project
from .shared_mesh import CANDIDATES

DOC = ROOT / "four/GUESS_COHORT.zh-CN.md"


def modes(sim):
    """Only the separate forward evaluation uses the linear starting vector."""
    import jax
    from torax._src.fvm.enums import InitialGuessMode

    from qlk711.config import configuration
    from qlk711.schemes import SCHEMES

    dt, eps = SCHEMES["resolved"]
    baseline = configuration(dt, eps)
    alt = copy(sim)
    solver = baseline.solver.model_copy(
        update={"initial_guess_mode": InitialGuessMode.LINEAR}
    )
    alt.step = sim.joint.experimental.make_step_fn(
        baseline.model_copy(update={"solver": solver})
    )
    alt.base = alt.step.runtime_params_provider
    for branch, expected in ((sim, "x_old"), (alt, "linear")):
        for t in (0.0, 1.0, 2.0, 34.0, 78.0):
            cfg = branch.base(t)
            require(
                cfg.solver.initial_guess_mode == expected
                and cfg.solver.n_fixed_point_iterations == 5,
                "Newton setup changed",
            )
            np.testing.assert_allclose(
                [
                    cfg.solver.residual_tol,
                    cfg.solver.residual_coarse_tol,
                    cfg.time_step_calculator.dt,
                ],
                [1e-5, 1e-5, 0.125 if t < 2 else 2.0],
                rtol=1e-12,
                atol=0,
            )
    alt.value = jax.jit(alt.objective)
    return alt


def preparation(base, seed):
    d = base / "step_paths" / str(seed)
    sig = sha(d / "setup.json")
    setup = read(d / "setup.json")
    require(
        setup["plan"] == step_paths.spec(base, seed)
        and setup["env"]["backend"] == "cpu",
        "Expected the fixed original CPU replays",
    )
    roots = {}
    study = {}
    for s in SAMPLERS:
        src = d / s
        record = read(src / "done.json")
        key, teacher, reference, _ = step_paths.source(base, s, seed)
        snap = src / "params.npz"
        require(
            record["config"] == {"setup": sig, "source": key}
            and record["history"] == sha(src / "trace.json")
            and record["snapshot"]["sha256"] == sha(snap)
            and record["parameter_gap"] <= step_paths.WEIGHT_EPS,
            "Unverified CPU path",
        )
        roots[s] = sha(src / "done.json")
        rows = read(src / "trace.json")
        require(len(rows) == len(teacher) == BUDGET, "Incomplete history")
        for i, (r, orig) in enumerate(zip(rows, reference, strict=True)):
            require(
                (r["update"], r["power"], r["start"])
                == (i + 1, orig["power"], orig["start"]),
                "Unmatched window",
            )
            points = r["points"][:2]
            require(
                [(p["candidate"], p["alpha"], p["complete"]) for p in points]
                == [(k, 1.0, True) for k in CANDIDATES[1:]],
                "Missing controls",
            )
            old = np.array(
                [orig["before"], orig["after_projection"], orig["after_length"]]
            )
            delta = np.abs(old - np.array([r["before"], *(p["loss"] for p in points)]))
            require(
                np.isfinite(delta).all() and delta.max() <= step_paths.LOSS_EPS,
                "Failed original replay",
            )
        study[s] = (teacher, rows, snap)
    cfg = {
        "seed": seed,
        "setup": sig,
        "archive": roots,
        "env": setup["env"],
        "protocol": sha(DOC),
        "sources": {
            k: sha(ROOT / (k + ".py"))
            for k in (
                "four/guess_cohort",
                "four/step_paths",
                "four/tasks",
                "four/project",
                "four/pilot",
                "qlk711/config",
                "qlk711/rollout",
                "qlk711/physics",
                "multistep/solver",
            )
        },
    }
    return cfg, study


def check(observation, t):
    if not observation["complete"]:
        require(bool(observation["reason"]), "A failed trial needs a reason")
        return
    validate_steps(observation["steps"], [t + 2, t + 4], CAP)
    value = np.asarray(observation["loss"])
    require(
        value.shape == (3,) and np.isfinite(value).all() and value.min() >= 0,
        "Invalid loss",
    )
    for j, segment in enumerate(observation["steps"]):
        upper = 0.125 if t == 0 and j == 0 else 2.0
        require(max(segment["dt"]) <= upper + 1e-10, "Time cap changed")


def train(sim, alt, initial, adjust, seq, prior, sampler):
    from .adam_control import info
    from .tasks import PLAN, TWO, derivatives

    params = initial
    opt = sim.tx.init(params)
    log = []
    tick = perf_counter()
    for i, item in enumerate(prior):
        mw, t = item["power"], item["start"]
        batch = sim.draw_batch(sim.train, seq["point"][i])
        row, (jac, g, gl) = derivatives(sim, params, mw, t, batch, verify=i == 0)
        prop, opt, norm, *_ = sim.apply(params, opt, g, gl, np.float64(1.0e-6))
        gram = np.asarray(row["full"])
        b, length, _ = info(params, prop, jac, gram)
        a, ratio = project(gram[:3, :3], b[:3], length)
        require(
            ratio > 1.0e-9
            and int(opt[1].count) == item["update"] == i + 1
            and np.isfinite(norm),
            "Invalid update",
        )
        projected, scaled = adjust(
            params, prop, jac, a, np.float64((ratio * length) / length)
        )
        np.testing.assert_allclose(
            item["before"], row["loss"], rtol=0, atol=step_paths.LOSS_EPS
        )
        np.testing.assert_allclose(item["terms"], a, rtol=1e-7, atol=1.0e-9)
        np.testing.assert_allclose(
            item["length"], ratio * length, rtol=5e-9, atol=2e-13
        )
        require(
            not step_paths.events(item["steps"], row["steps"])["time_changed"],
            "Changed reconstruction path",
        )
        args = sim.arguments(mw, t, PLAN, TWO)
        evaluation = {}
        for k, p in zip(CANDIDATES, (params, projected, scaled), strict=True):
            observation = step_paths.trial(alt, p, args, [t + 2, t + 4])
            check(observation, t)
            evaluation[k] = observation
        log.append(
            {
                "update": i + 1,
                "power": mw,
                "start": t,
                "replay_gap": float(
                    np.max(abs(np.subtract(item["before"], row["loss"])))
                ),
                "linear": evaluation,
            }
        )
        params = projected
        if i == 0 or (i + 1) % 20 == 0:
            print(
                "COHORT",
                sampler,
                i + 1,
                mw,
                t,
                round(perf_counter() - tick, 2),
                flush=True,
            )
    return params, log


def verify(folder, sig, sampler, prior):
    path = folder / (sampler + ".json")
    record = read(path)
    require(
        record["setup"] == sig
        and record["sampler"] == sampler
        and record["final_gap"] <= step_paths.WEIGHT_EPS
        and len(record["windows"]) == BUDGET,
        "Changed results",
    )
    for r, q in zip(record["windows"], prior, strict=True):
        require(
            all(r[k] == q[k] for k in ("update", "power", "start"))
            and 0 <= r["replay_gap"] <= step_paths.LOSS_EPS
            and set(r["linear"]) == set(CANDIDATES),
            "Changed window",
        )
        for observation in r["linear"].values():
            check(observation, r["start"])
    return record, sha(path)


def run(old, base, dest, seed, samplers):
    from qlk711.physics import session

    from .pilot import setup

    plan, study = preparation(base, seed)
    pilot, _, seqs = design(base)
    loc = output(dest / str(seed))
    with exclusive(loc), session(loc, "cpu") as (o, net, env):
        require(env == plan["env"], "Match the original replay environment")
        seal(loc / "setup.json", plan)
        sig = sha(loc / "setup.json")
        sim, warm = setup(o, net, old)
        alt = modes(sim)
        adjust = change()
        for name in samplers:
            teacher, prior, snapshot = study[name]
            history(pilot, Arm(name, "mean", seed), seqs[seed], teacher)
            path = loc / (name + ".json")
            if not path.exists():
                p, trace = train(sim, alt, warm, adjust, seqs[seed], prior, name)
                gap = step_paths.weights_check(snapshot, p)
                require(gap <= step_paths.WEIGHT_EPS, "Different terminal parameters")
                write(
                    path,
                    {"sampler": name, "setup": sig, "windows": trace, "final_gap": gap},
                )
            _, signature = verify(loc, sig, name, prior)
            print("VERIFIED", name, signature, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for q in ("old", "base", "dest"):
        parser.add_argument(q, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--sampler", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    args = parser.parse_args()
    require(len(args.sampler) == len(set(args.sampler)), "Repeated group")
    run(args.old, args.base.resolve(), output(args.dest), args.seed, args.sampler)
