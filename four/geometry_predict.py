"""Forecast a fixed case for all transfer members, their four means and the unmodified source."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import require

from . import geometry_fit as fit
from . import heat_location, scenario
from .features import trusted_pair
from .local_refine import early
from .native_profile import POWERS

CASES = ("restart", "displaced", *(f"p{mw}" for mw in POWERS))
EPS = 1.0e-8
MAX_CALLS = 768


def parameters(case):
    require(case in CASES, "Invalid case")
    if case == "restart":
        return 22.0, 24.0, 1.0 / 32, 1.0 / 32
    if case == "displaced":
        return 0.0, 4.0, 1 / 64, 1.0
    return 0.0, 80.0, 1 / 64, 0.25


def start(runs, case, joint):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration

    if case.startswith("p"):
        mw = int(case[1:])
        fp = REF / f"{mw}MW/torax_states_2s.pkl"
        verify_inputs([fp])
        with fp.open("rb") as f:
            v = pickle.load(f)
        require(
            v["verified"] and v["complete"] and v["power_MW"] == mw, "Invalid release"
        )
        step = joint.experimental.make_step_fn(configuration())
        step.runtime_params_provider(0.0)
        initial = (v["states"][0], v["posts"][0])
        binding = sha(fp)
    elif case == "restart":
        src = runs / "revised/circular-2"
        step, _, _ = scenario.prepare("circular", src)
        history = early(src, 22)
        q = history["anchors"][22]
        initial = trusted_pair(
            src / "blocks",
            {"index": q["index"], "name": q["state_file"], "sha256": q["state"]},
        )
        np.testing.assert_array_equal(scenario.profiles(initial[0]), history["y"][-1])
        binding = q["state"]
    else:
        require(case == "displaced", "Unknown physical setting")
        src = runs / "heat-location/physical/circular-2"
        heat_location.check_setup(src, "circular", 2)
        with heat_location.configured(scenario):
            step, initial, info = scenario.prepare("circular", src)
        binding = info["initial"]
    require(float(initial[0].t) == parameters(case)[0], "Wrong starting time")
    return step, jax.tree.map(jnp.asarray, initial), binding


def solver(joint, case):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles

    _, end, first, later = parameters(case)

    @jax.jit
    def execute(step, params, initial):
        provider = step.runtime_params_provider
        if case.startswith("p"):
            provider = joint.power_provider(
                provider, params, jnp.float64(int(case[1:]))
            )
        else:
            provider = joint.tq.provider_with_params(provider, params)
        revert = bool(provider.time_step_calculator.allow_backtracking)

        def advance(carry):
            pair, i, _, y, rec = carry
            t = pair[0].t
            next_stop = 2.0 * (jnp.floor((t + EPS) / 2.0) + 1.0)
            limit = jnp.minimum(jnp.where(t < 2.0 - EPS, first, later), next_stop - t)
            s, post = step(*pair, max_dt=limit, runtime_params_overrides=provider)
            stats = s.solver_numeric_outputs
            now = profiles(s)
            failed = joint.step_function.has_any_step_error(
                s, post, provider.numerics.T_min_eV, revert
            )
            failed = (
                failed
                | (stats.solver_error_state != 0)
                | (s.t <= t)
                | (s.t > t + limit + EPS)
                | (~jnp.isfinite(now).all())
                | (now.min() <= 0.0)
            )
            record = jnp.stack(
                [
                    t,
                    s.t,
                    limit,
                    stats.inner_solver_iterations,
                    stats.outer_solver_iterations,
                ]
            )
            return (s, post), i + 1, failed, y.at[i].set(now), rec.at[i].set(record)

        def active(carry):
            pair, i, failed, _, _ = carry
            return (pair[0].t < end - EPS) & (i < MAX_CALLS) & (~failed)

        init = (
            initial,
            jnp.int32(0),
            jnp.bool_(False),
            jnp.zeros((MAX_CALLS, 25, 3)),
            jnp.zeros((MAX_CALLS, 5)),
        )
        return jax.lax.while_loop(active, advance, init)[1:]

    return execute


def check(case, start_profile, values, calls):
    first, end, cap, next_cap = parameters(case)
    n = len(calls)
    require(
        0 < n <= MAX_CALLS
        and start_profile.shape == (25, 3)
        and values.shape == (n, 25, 3)
        and calls.shape == (n, 5)
        and np.isfinite(values).all()
        and np.isfinite(calls).all()
        and min(start_profile.min(), values.min()) > 0,
        "Invalid predicted states",
    )
    t = np.r_[first, calls[:, 1]]
    np.testing.assert_allclose(calls[:, 0], t[:-1], atol=EPS, rtol=0)
    expected = 2.0 * (np.floor((t[:-1] + EPS) / 2.0) + 1.0) - t[:-1]
    np.testing.assert_allclose(
        calls[:, 2],
        np.minimum(expected, np.where(t[:-1] < 2 - EPS, cap, next_cap)),
        atol=EPS,
        rtol=0,
    )
    require(
        (np.diff(t) > 0).all() and (np.diff(t) <= calls[:, 2] + EPS).all(),
        "Invalid steps",
    )
    targets = np.arange(first, end + 1.0, 2.0)
    ix = np.searchsorted(t, targets - EPS)
    require(
        ix[-1] == n and np.max(np.abs(t[ix] - targets)) <= EPS, "Missed target time"
    )
    y = np.concatenate([start_profile[None], values], axis=0)
    return y[ix]


def run(old, runs, root, case, backend):
    import jax

    from qlk711.physics import session

    models = fit.catalogue(old, runs, root)
    folder = output(root / "predict" / case)
    with exclusive(folder), session(folder, backend) as (o, net, env):
        step, pair, source = start(runs, case, o.j)
        initial = scenario.profiles(pair[0])
        solve = solver(o.j, case)
        seal(
            folder / "setup.json",
            {
                "case": case,
                "program": sha(Path(__file__)),
                "settings": parameters(case),
                "env": env,
                "initial": source,
                "models": sha(root / "fit/lock.json"),
            },
        )
        sig = sha(folder / "setup.json")
        complete = {}
        for label, p in scenario.load_catalog(net, models).items():
            trial = folder / (label + ".json")
            file = folder / (label + ".npz")
            if not trial.exists():
                n, failed, y, calls = jax.device_get(solve(step, p, pair))
                n = int(n)
                ok = bool(
                    n
                    and not failed
                    and abs(calls[n - 1, 1] - parameters(case)[1]) <= EPS
                )
                if ok:
                    check(case, initial, y[:n], calls[:n])
                save_arrays(file, initial=initial, y=y[:n], calls=calls[:n])
                seal(
                    trial,
                    {
                        "setup": sig,
                        "label": label,
                        "complete": ok,
                        "steps": n,
                        "data": sha(file),
                    },
                )
            r = read(trial)
            require(
                r["setup"] == sig and r["label"] == label and r["data"] == sha(file),
                "Mismatched per-member forecast",
            )
            if r["complete"]:
                z = load_arrays(file)
                np.testing.assert_array_equal(z["initial"], initial)
                check(case, initial, z["y"], z["calls"])
            complete[label] = sha(trial)
            print("EVAL", case, label, r["steps"], r["complete"], flush=True)
        seal(folder / "done.json", {"setup": sig, "trials": complete})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "runs", "root"):
        cli.add_argument(field, type=Path)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    run(**vars(cli.parse_args()))
