"""Blind 80 s forecasts for entire regimes. No target files from t>0 s are read here."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.protocol import require

from .integrators import SCHEMES, State, controller, work
from .regimes import CASES
from .scenario import archived, load_catalog, prepare, profiles, selected


def one_step(joint):
    import jax

    @jax.jit
    def one(step, params, pair, cap):
        provider = joint.tq.provider_with_params(step.runtime_params_provider, params)
        s, p = step(*pair, max_dt=cap, runtime_params_overrides=provider)
        bad = joint.step_function.has_any_step_error(
            s, p, provider.numerics.T_min_eV, bool(provider.time_step_calculator.allow_backtracking)
        )
        return s, p, bad

    return one


def as_state(pair):
    s = pair[0]
    z = s.solver_numeric_outputs
    return State(
        pair, float(s.t), profiles(s), int(z.inner_solver_iterations), int(z.outer_solver_iterations)
    )


def adapter(fn, step, params):
    def advance(old, cap):
        s, p, bad = fn(step, params, old.pair, cap)
        if bool(bad) or int(s.solver_numeric_outputs.solver_error_state) != 0:
            raise ArithmeticError(f"Solver error at t={old.t:.9g}, requested cap={cap:.9g}")
        return as_state((s, p))

    return advance


def file_label(case, key, rule):
    return case + "_" + key + "_" + rule


def simulate(dest, case, key, name, init, advance, weight, scale, binding):
    label = file_label(case, key, name)
    stamp = dest / (label + ".json")
    data = dest / (label + ".npz")
    if not stamp.exists():
        cfg = dict(case=case, key=key, scheme=name, binding=binding)
        t = perf_counter()
        try:
            raw = controller(init, advance, SCHEMES[name], weight, scale)
        except (ValueError, ArithmeticError) as err:
            write(stamp, dict(**cfg, complete=False, error=str(err), seconds=perf_counter() - t))
        else:
            record = dict(**cfg, complete=True, seconds=perf_counter() - t, **work(raw))
            save_arrays(data, **raw)
            write(stamp, dict(**record, data=sha(data)))
    item = read(stamp)
    require(item["binding"] == binding, "Stale forecast")
    if item["complete"]:
        require(item["data"] == sha(data), "Changed blind trajectory")
    print(
        "BLIND", label, item.get("calls"), round(item["seconds"], 2), item.get("error", ""), flush=True
    )
    return label, sha(stamp)


def catalog_for(args):
    if args.old is not None:
        catalog = archived(args.old)
    elif args.new is not None:
        catalog = selected(args.new, args.roles)
    else:
        catalog = {}
        for k, v in read(args.catalog).items():
            require(k.isalnum(), "Model tag must be alphanumeric")
            catalog[k] = ((args.catalog.parent / v["folder"]).resolve(), v["snapshot"])
    if args.keys:
        catalog = {k: catalog[k] for k in args.keys}
    require(catalog, "Empty model list")
    return catalog


def setup(catalog, cases, rules, env, dest, names=("forecast", "scenario", "regimes", "integrators")):
    spec = {k: snap for k, (root, snap) in catalog.items()}
    sources = {k: sha(ROOT / "four" / (k + ".py")) for k in names}
    seal(dest / "plan.json", dict(models=spec, cases=cases, rules=rules, env=env, sources=sources))
    return sha(dest / "plan.json")


def run(args):
    from qlk711.physics import session

    catalog = catalog_for(args)
    dest = output(args.dest)
    with exclusive(dest), session(dest, args.backend) as (o, net, env):
        params = load_catalog(net, catalog)
        fn = one_step(o.j)
        sig = setup(
            catalog, args.cases, {name: asdict(SCHEMES[name]) for name in args.rules}, env, dest
        )
        cfg = read(EX / "checks/training_windows.json")
        scale = np.array(cfg["scales"])
        proofs = {}
        cases = {}
        for case in args.cases:
            step, pair, info = prepare(case, args.reference / (case + "-2"))
            initial = as_state(pair)
            geo = pair[0].geometry
            w = np.diff(geo.volume_face) * ((geo.rho_norm >= 0.25) & (geo.rho_norm < 0.9))
            weight = np.asarray(w / w.sum())
            seal(
                dest / (case + ".json"),
                dict(plan=sig, weight=weight.tolist(), scale=scale.tolist(), **info),
            )
            cases[case] = sha(dest / (case + ".json"))
            for key, p in params.items():
                advance = adapter(fn, step, p)
                for name in args.rules:
                    label, proof = simulate(
                        dest, case, key, name, initial, advance, weight, scale, cases[case]
                    )
                    proofs[label] = proof
        seal(dest / "complete.json", dict(plan=sig, cases=cases, files=proofs))


def arguments(cli):
    cli.add_argument("reference", type=Path, help="Root containing the case-2 setup and t=0 block")
    cli.add_argument("dest", type=Path)
    methods = cli.add_mutually_exclusive_group(required=True)
    methods.add_argument("--old", type=Path)
    methods.add_argument("--new", type=Path)
    methods.add_argument("--catalog", type=Path)
    cli.add_argument("--roles", nargs="+", default=["primary", "reference"])
    cli.add_argument("--keys", nargs="+")
    cli.add_argument("--cases", nargs="+", choices=CASES, default=CASES)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="cpu")
    cli.add_argument(
        "--rules", nargs="+", choices=SCHEMES, default=("resolved", "short", "speed4", "double3")
    )
    run(cli.parse_args())
