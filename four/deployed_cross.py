"""Cross every fixed-budget checkpoint with the two deployment step limits."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from multistep.files import (
    EX,
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import TEST, TIMES, VAL, require

from . import fast, scenario
from . import geometry_predict as g
from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .freeze import read_lock, snapshot

POLICIES = {"quarter": 0.25, "half": 0.5}
EARLY = 1 / 64
POWERS = (VAL, *TEST)
DOC = ROOT / "four/DEPLOYED_CROSS.zh-CN.md"


def configuration(base, mw, order, backend):
    require(mw in POWERS and order in range(5), "Wrong block")
    require(
        backend == "cpu" or (backend == "gpu" and mw in (19, 23) and order == 0),
        "Invalid device block",
    )
    lock, digest = read_lock(base)
    models = {}
    for a, b in product(SAMPLERS, STRATEGIES):
        arm = Arm(a, b, SEEDS[order])
        _, m = snapshot(base, lock, arm, BUDGET)
        require(
            m["variant"] == arm.variant and m["file"] == "params_120.npz",
            "Wrong terminal model",
        )
        models[arm.label] = m
    initial = REF / f"{mw}MW/torax_states_2s.pkl"
    stats = EX / "checks/training_windows.json"
    verify_inputs([initial, stats])
    return {
        "code": sha(Path(__file__)),
        "design": sha(DOC),
        "engine": sha(Path(fast.__file__)),
        "start": sha(Path(g.__file__)),
        "source": sha(initial),
        "scale": sha(stats),
        "selection": digest,
        "order": order,
        "power": mw,
        "models": models,
        "policies": POLICIES,
        "early": EARLY,
        "update": BUDGET,
        "backend": backend,
    }


def solver(joint):
    # Reuse the compiled trajectory loop. Only the power override differs from
    # the general physical-scenario solver. Pass the power as a dynamic scalar.
    def provider(base, params):
        model, mw = params
        return joint.power_provider(base, model, mw)

    adapter = SimpleNamespace(
        tq=SimpleNamespace(provider_with_params=provider),
        step_function=joint.step_function,
    )
    return fast.compile_path(adapter)


def validate(grid, states, targets, calls, late):
    n = len(calls)
    require(
        0 < n <= fast.CAPACITY
        and calls.shape == (n, 6)
        and targets.shape == (41,)
        and grid.shape == (n + 1,)
        and states.shape == (n + 1, 25, 3)
        and np.issubdtype(targets.dtype, np.integer)
        and np.all(np.diff(targets) > 0)
        and targets[0] == 0
        and targets[-1] == n
        and late in POLICIES.values(),
        "Invalid dimensions or cap",
    )
    require(
        all(
            np.isfinite(x).all() and x.dtype == np.float64
            for x in (grid, states, calls)
        )
        and np.all(states > 0)
        and np.all(np.diff(grid) > 0),
        "Invalid solution",
    )
    np.testing.assert_allclose(grid[targets], TIMES, atol=fast.TOL, rtol=0)
    np.testing.assert_array_equal(grid[:-1], calls[:, 0])
    np.testing.assert_array_equal(grid[1:], calls[:, 1])
    goal = 2 * (1 + np.floor((grid[:-1] + fast.TOL) / 2))
    cap = np.minimum(goal - grid[:-1], np.where(grid[:-1] < 2 - fast.TOL, EARLY, late))
    np.testing.assert_allclose(calls[:, 2], cap, atol=fast.TOL, rtol=0)
    require(
        np.all(np.diff(grid) <= cap + fast.TOL)
        and np.all(calls[:, 3:5] >= 0)
        and np.array_equal(calls[:, 3:], np.rint(calls[:, 3:]))
        and np.all(calls[:, 5] == 0),
        "Clock or cost changed",
    )
    return states[targets]


def trial(dest, sig, name, policy, run=None):
    key = name + "_" + policy
    path = dest / (key + ".json")
    fp = path.with_suffix(".npz")
    head = {"setup": sig, "member": name, "policy": policy}
    if not path.exists():
        require(run is not None, "Missing trial")
        t = perf_counter()
        try:
            payload = run(POLICIES[policy])
        except ArithmeticError as e:
            seal(
                path,
                {
                    **head,
                    "complete": False,
                    "reason": str(e),
                    "seconds": perf_counter() - t,
                },
            )
        else:
            elapsed = perf_counter() - t
            save_arrays(fp, **{k: v for k, v in payload.items() if k != "attempts"})
            seal(path, {**head, "complete": True, "data": sha(fp), "seconds": elapsed})
    r = read(path)
    require(
        all(r[k] == v for k, v in head.items()) and r["seconds"] > 0, "Stale forecast"
    )
    if not r["complete"]:
        require(bool(r["reason"]) and not fp.exists(), "Missing failure")
        return None, r, path
    require(sha(fp) == r["data"], "Corrupt stored path")
    z = load_arrays(fp)
    validate(
        z["internal_t"], z["internal_state"], z["targets"], z["calls"], POLICIES[policy]
    )
    return z, r, path


def prefix(prev, z):
    s = [int(x["targets"][1]) + 1 for x in (prev, z)]
    require(s[0] == s[1], "Initial step count changed")
    for field in ("internal_t", "internal_state"):
        np.testing.assert_array_equal(prev[field][: s[0]], z[field][: s[0]])
    np.testing.assert_array_equal(prev["calls"][: s[0] - 1], z["calls"][: s[0] - 1])


def run(base, dest, mw, order, backend):
    import jax

    from qlk711.network import load
    from qlk711.physics import session

    cfg = configuration(base, mw, order, backend)
    folder = output(dest / f"{mw}-{order}")
    with exclusive(folder), session(folder, backend) as (o, _, env):
        step, pair, stamp = g.start(base, f"p{mw}", o.j)
        require(
            cfg["source"] == stamp and env["backend"] == backend and env["x64"],
            "Changed runtime or source",
        )
        sigfile = folder / "setup.json"
        seal(sigfile, {**cfg, "runtime": env})
        sig = sha(sigfile)
        initial = scenario.profiles(pair[0])
        solver_fn = solver(o.j)
        scales = read(EX / "checks/training_windows.json")
        weight = np.asarray(scales["weight"])
        scale = np.asarray(scales["scales"])
        records = {}
        for label, snap in cfg["models"].items():
            params = load(base / "train" / label, snap)

            def forecast(later, net=params):
                result = jax.device_get(
                    solver_fn(
                        step,
                        (net, np.float64(mw)),
                        pair,
                        np.float64(EARLY),
                        np.float64(later),
                    )
                )
                return fast.expand(initial, result, weight, scale)

            prev = None
            for policy in POLICIES:
                z, v, log = trial(folder, sig, label, policy, forecast)
                records[log.name] = sha(log)
                if z is not None:
                    np.testing.assert_array_equal(z["internal_state"][0], initial)
                    if prev is not None:
                        prefix(prev, z)
                prev = z
                print(
                    "CROSS",
                    mw,
                    order,
                    len(records),
                    label,
                    policy,
                    round(v["seconds"], 3),
                    len(z["calls"]) if z is not None else "failed",
                    flush=True,
                )
        require(cfg == configuration(base, mw, order, backend), "Inputs changed")
        seal(folder / "done.json", {"setup": sig, "files": records})
        print("Verified block", mw, order, len(records), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("mw", type=int, choices=POWERS)
    cli.add_argument("order", type=int, choices=range(len(SEEDS)))
    cli.add_argument("--backend", required=True, choices=["cpu", "gpu"])
    run(**vars(cli.parse_args()))
