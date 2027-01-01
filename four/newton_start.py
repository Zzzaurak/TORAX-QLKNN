"""Check Newton starting guesses on matched parameter probes and free predictions."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, output, read, save_arrays, seal, sha
from multistep.protocol import require

from . import solver_tolerance as tol
from .forecast import as_state
from .integrators import Scheme, controller, work
from .joint_steps import stepper
from .native_profile import POWERS
from .pooled_grid import pooled
from .transfer_average import GROUPS, verified

DOC = ROOT / "four/NEWTON_START.zh-CN.md"
MODES = ("x_old", "linear")
RULES = {"original": Scheme("fixed", 0.125), "deployed": Scheme("fixed", 1 / 64, 1.0)}
KEYS = ("avgA", "avgD", *GROUPS)


def configure(sim, mode, tolerance):
    from torax._src.fvm.enums import InitialGuessMode

    from qlk711.config import configuration

    require(mode in MODES and tolerance in (1e-5, 1e-7), "Unknown guess or tolerance")
    if mode == "linear":
        tc = configuration(2.0, tolerance)
        require(
            tc.solver.initial_guess_mode == InitialGuessMode.X_OLD,
            "Unexpected initial guess",
        )
        solver = tc.solver.model_copy(
            update={"initial_guess_mode": InitialGuessMode.LINEAR}
        )
        conf = tc.model_copy(update={"solver": solver})
        sim.step = sim.joint.experimental.make_step_fn(conf)
        sim.base = sim.step.runtime_params_provider
    for t in (0.0, 12.0, 78.0):
        cfg = sim.base(t).solver
        require(
            cfg.initial_guess_mode == mode and cfg.n_fixed_point_iterations == 5,
            "Unmatched runtime initial guess",
        )
        np.testing.assert_allclose(
            [cfg.residual_tol, cfg.residual_coarse_tol], tolerance, rtol=1e-12, atol=0
        )


def catalog(base):
    sources = {**pooled(base), **verified(base)}
    require(set(sources) == set(KEYS), "Unplanned models")
    return {k: sources[k] for k in KEYS}


def design(mode, tolerance):
    require(mode in MODES, "Unknown Newton start")
    return {
        "mode": mode,
        "tolerance": tolerance,
        "protocol": sha(DOC),
        "code": {
            name: sha(ROOT / (name + ".py"))
            for name in (
                "four/newton_start",
                "four/solver_tolerance",
                "four/forecast",
                "four/joint_steps",
                "four/integrators",
                "four/shared_mesh",
                "four/scenario",
                "four/pooled_grid",
                "four/transfer_average",
                "qlk711/config",
                "qlk711/physics",
            )
        },
    }


def window_plan(mesh):
    return {**design("linear", 1e-7), "source": tol.binding(mesh, 7)}


def rollout_plan(mode, sources):
    return {
        **design(mode, 1e-5),
        "models": {k: entry for k, (_, entry) in sources.items()},
        "powers": list(POWERS),
        "caps": {k: asdict(v) for k, v in RULES.items()},
    }


def name(key, mw, rule):
    return key + "-" + str(mw) + "-" + rule + ".json"


def forecast(mode, base, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.physics import Physics, session

    from .scenario import load_catalog

    sources = catalog(base)
    loc = output(dest / mode)
    with exclusive(loc), session(loc, "cpu") as (o, net, env):
        sim = Physics(o, net)
        configure(sim, mode, 1e-5)
        seal(loc / "setup.json", {"design": rollout_plan(mode, sources), "env": env})
        sig = sha(loc / "setup.json")
        params = load_catalog(net, sources)
        advance = stepper(sim)
        proofs = {}
        for mw in POWERS:
            ref = sim.validation if mw == 19 else sim.test_reference(mw)
            initial = as_state(
                jax.tree.map(jnp.asarray, (ref["states"][0], ref["posts"][0]))
            )
            require(initial.t == 0, "Missing initial state")
            for key, (rule, scheme) in product(KEYS, RULES.items()):
                fp = loc / name(key, mw, rule)
                data = fp.with_suffix(".npz")
                meta = {"setup": sig, "power": mw, "network": key, "rule": rule}
                if not fp.exists():
                    try:
                        z = controller(
                            initial,
                            advance(params[key], mw),
                            scheme,
                            np.asarray(sim.weight),
                            np.asarray(sim.scale),
                        )
                    except (ArithmeticError, ValueError) as exc:
                        seal(fp, {**meta, "complete": False, "error": str(exc)})
                    else:
                        save_arrays(data, **z)
                        seal(
                            fp,
                            {
                                **meta,
                                "complete": True,
                                "cost": work(z),
                                "data": sha(data),
                            },
                        )
                rec = read(fp)
                require(
                    all(rec[k] == v for k, v in meta.items())
                    and (not rec["complete"] or sha(data) == rec["data"]),
                    "Changed forecast",
                )
                proofs[fp.name] = sha(fp)
                print(
                    "PRED",
                    mode,
                    fp.stem,
                    rec["complete"],
                    rec.get("error", ""),
                    flush=True,
                )
        require(len(proofs) == 64, "Incomplete sweep")
        seal(loc / "done.json", {"setup": sig, "records": proofs})


def probes(base, mesh, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.network import load
    from qlk711.physics import Physics, session

    study, _, _, _ = tol.load_study(base, mesh)
    loc = output(dest / "training")
    with exclusive(loc), session(loc, "cpu") as (o, net, env):
        sim = Physics(o, net, tol=1.0e-7)
        configure(sim, "linear", 1.0e-7)
        seal(loc / "setup.json", {"design": window_plan(mesh), "env": env})
        sig = sha(loc / "setup.json")
        step = stepper(sim)
        files = {}
        for key, (slot, data, _, _) in study.items():
            origin = data["origin"]
            mw = origin["power"]
            ref = sim.refs[mw]
            pair = tuple(ref[k][origin["start"] // 2] for k in ("states", "posts"))
            first = as_state(jax.tree.map(jnp.asarray, pair))
            require(first.t == origin["start"], "Different initial state")
            before, *after = [load(slot, data["weights"][k]) for k in tol.CANDIDATES]
            for j in tol.steps(key):
                fp = loc / tol.tag(key, j)
                alpha = 2.0 ** (-j)
                meta = {
                    "setup": sig,
                    "source": sha(slot / "outcome.json"),
                    "alpha": alpha,
                }
                if not fp.exists():

                    def mix(x, y, a=alpha):
                        return x + a * (y - x)

                    params = [
                        before,
                        *(jax.tree.map(mix, before, v) if j else v for v in after),
                    ]
                    trials = tol.run_group(first, [step(p, mw) for p in params])
                    seal(fp, {"input": meta, "trials": trials})
                require(read(fp)["input"] == meta, "Wrong saved update")
                files[fp.name] = sha(fp)
            print("WINDOWS", len(files), *key, flush=True)
        require(len(files) == 95, "Missing probes")
        seal(loc / "done.json", {"setup": sig, "results": files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--mode", choices=MODES)
    selector.add_argument("--probes", type=Path, metavar="MESH")
    args = parser.parse_args()
    if args.probes:
        probes(args.base.resolve(), args.probes.resolve(), output(args.dest))
    else:
        forecast(args.mode, args.base.resolve(), output(args.dest))
