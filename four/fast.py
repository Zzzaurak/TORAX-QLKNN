"""Compile full fixed-cap regime forecasts to avoid Python transfers between solver steps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from time import perf_counter

import numpy as np

from multistep.files import EX, exclusive, output, read, save_arrays, seal, sha, write
from multistep.protocol import TIMES, require

from .forecast import arguments, catalog_for, file_label, setup
from .integrators import SCHEMES, TOL, work
from .scenario import load_catalog, prepare, profiles

CAPACITY = 768
RULES = ("resolved", "short", "sharper", "fine")


def compile_path(joint):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles as device_profiles

    @jax.jit
    def solve(step, p, initial, first, later):
        provider = joint.tq.provider_with_params(step.runtime_params_provider, p)

        def active(x):
            _, j, i, failed, *_ = x
            return (j < 40) & (i < CAPACITY) & (~failed)

        def body(x):
            pair, j, i, _, states, stamps, output = x
            t = pair[0].t
            goal = 2.0 * (j + 1.0)
            cap = jnp.minimum(goal - t, jnp.where(t < 2 - TOL, first, later))
            nxt, post = step(*pair, max_dt=cap, runtime_params_overrides=provider)
            r = nxt.solver_numeric_outputs
            values = device_profiles(nxt)
            bad = (r.solver_error_state != 0) | joint.step_function.has_any_step_error(
                nxt,
                post,
                provider.numerics.T_min_eV,
                bool(provider.time_step_calculator.allow_backtracking),
            )
            bad = (
                bad
                | (~jnp.isfinite(values).all())
                | (values.min() <= 0)
                | (nxt.t <= t)
                | (nxt.t > goal + TOL)
            )
            call = jnp.stack((t, nxt.t, cap, r.inner_solver_iterations, r.outer_solver_iterations, 0.0))
            hit = nxt.t >= goal - TOL
            output = output.at[j + 1].set(i + 1)
            return (
                (nxt, post),
                j + hit.astype(jnp.int32),
                i + 1,
                bad,
                states.at[i].set(values),
                stamps.at[i].set(call),
                output,
            )

        start = (
            initial,
            jnp.int32(0),
            jnp.int32(0),
            jnp.bool_(False),
            jnp.zeros((CAPACITY, 25, 3)),
            jnp.zeros((CAPACITY, 6)),
            jnp.zeros(41, dtype=jnp.int32),
        )
        _, *result = jax.lax.while_loop(active, body, start)
        return tuple(result)

    return solve


def expand(first, answer, weight, scale):
    j, n, bad, states, records, indices = answer
    n = int(n)
    if int(j) != 40 or bool(bad):
        raise ArithmeticError(f"Incomplete forecast after {n} calls at output {int(j)}")
    y = np.concatenate((first[None], np.asarray(states)[:n]))
    calls = np.asarray(records)[:n]
    grid = np.r_[0.0, calls[:, 1]]
    goals = np.asarray(indices, dtype=np.int64)
    np.testing.assert_allclose(grid[goals], TIMES, atol=TOL, rtol=0)
    require(np.all(np.diff(grid) <= calls[:, 2] + TOL), "Step exceeded cap")
    err = np.sqrt(np.sum(weight[None, :, None] * (np.diff(y, axis=0) / scale) ** 2, axis=1))
    attempts = np.column_stack((grid[:-1], calls[:, 2], np.diff(grid), err, np.ones((n, 3))))
    return dict(internal_t=grid, internal_state=y, targets=goals, calls=calls, attempts=attempts)


def execute(folder, name, case, policy, run, inputs, initial, weight, scale, sig):
    import jax

    rule = SCHEMES[policy]
    tag = file_label(case, name, policy)
    path = folder / (tag + ".json")
    fp = folder / (tag + ".npz")
    if not path.exists():
        info = dict(binding=sig, key=name, case=case, scheme=policy)
        start = perf_counter()
        prediction = jax.device_get(run(*inputs, np.float64(rule.start), np.float64(rule.cap)))
        elapsed = perf_counter() - start
        try:
            z = expand(initial, prediction, weight, scale)
        except ArithmeticError as exc:
            write(path, dict(**info, seconds=elapsed, complete=False, error=str(exc)))
        else:
            save_arrays(fp, **z)
            write(path, dict(**info, complete=True, seconds=elapsed, data=sha(fp), **work(z)))
    r = read(path)
    require(r["binding"] == sig and (not r["complete"] or r["data"] == sha(fp)), "Stale forecast")
    print("FAST", tag, round(r["seconds"], 4), r.get("calls"), r.get("error", ""), flush=True)
    return tag, sha(path)


def run(args):
    from qlk711.physics import session

    catalog = catalog_for(args)
    dest = output(args.dest)
    with exclusive(dest), session(dest, args.backend) as (o, net, env):
        params = load_catalog(net, catalog)
        fn = compile_path(o.j)
        sig = setup(
            catalog,
            args.cases,
            {k: asdict(SCHEMES[k]) for k in args.rules},
            env,
            dest,
            ("fast", "forecast", "scenario", "regimes", "integrators"),
        )
        files = {}
        cases = {}
        scale = np.array(read(EX / "checks/training_windows.json")["scales"])
        for case in args.cases:
            step, pair, meta = prepare(case, args.reference / (case + "-2"))
            geo = pair[0].geometry
            rho = np.asarray(geo.rho_norm)
            w = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.9))
            w = w / w.sum()
            seal(
                dest / (case + ".json"), dict(plan=sig, weight=w.tolist(), scale=scale.tolist(), **meta)
            )
            cases[case] = sha(dest / (case + ".json"))
            for key, p in params.items():
                for rule in args.rules:
                    tag, proof = execute(
                        dest,
                        key,
                        case,
                        rule,
                        fn,
                        (step, p, pair),
                        profiles(pair[0]),
                        w,
                        scale,
                        cases[case],
                    )
                    files[tag] = proof
        seal(dest / "complete.json", dict(plan=sig, cases=cases, files=files))


if __name__ == "__main__":
    from .boundary import patch

    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--boundary", action="store_true")
    cli.add_argument("--rules", choices=RULES, nargs="+", default=("resolved", "short"))
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = cli.parse_args()
    if args.boundary:
        args.cases = ["boundary"]
        with patch():
            run(args)
    else:
        run(args)
