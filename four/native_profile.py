"""Run an exported 7_11 file directly in stock TORAX on CPU or GPU, one model per process."""

from __future__ import annotations

import argparse
import pickle
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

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

from .forecast import as_state
from .freeze import dense_table
from .integrators import controller
from .startup_shape import Startup, check
from .steps import score

STEPS = {64: "uniform", 128: "twice", 256: "fourfold"}
POWERS = (VAL, *TEST)


def source(power):
    require(power in POWERS, "Choose a validation or comparison power")
    return REF / f"{power}MW/torax_states_2s.pkl"


def inputs(model, powers, counts):
    require(model.is_file() and model.suffix == ".qlknn", "Use a trusted QLKNN file")
    require(len(powers) == len(set(powers)) > 0, "Select distinct powers")
    require(
        len(counts) == len(set(counts)) > 0 and set(counts) <= STEPS.keys(),
        "Choose distinct startup counts",
    )
    cfg = EX / "checks/training_windows.json"
    files = verify_inputs([cfg, *(source(m) for m in powers)])
    scripts = (
        "qlk711/stock.py",
        "four/steps.py",
        "four/integrators.py",
        "four/forecast.py",
        "four/scenario.py",
        "four/startup_shape.py",
        "four/metrics.py",
        "four/native_profile.py",
    )
    return {
        "model": sha(model),
        "powers": list(powers),
        "counts": list(counts),
        "inputs": files,
        "code": {k: sha(ROOT / k) for k in scripts},
        "cap": 1.0,
        "switch": 2.0,
        "tolerance": 1.0e-5,
    }, read(cfg)


def device(backend):
    import jax

    require(
        jax.config.x64_enabled and jax.default_backend() == backend,
        "Use the requested device and float64",
    )
    versions = {k: version(k) for k in ("torax", "fusion_surrogates", "jax", "jaxlib", "numpy")}
    require(
        versions["torax"] == "2.0.0" and versions["fusion_surrogates"] == "0.4.8", "Wrong release"
    )
    return dict(backend=backend, device=jax.devices()[0].device_kind, versions=versions, x64=True)


def start(step, power, backend):
    import jax
    import jax.numpy as jnp

    fp = source(power)
    verify_inputs([fp])
    with fp.open("rb") as stream:
        raw = pickle.load(stream)
    require(
        raw["verified"] and raw["complete"] and raw["power_MW"] == power,
        "Unexpected initial state",
    )
    initial = as_state(jax.tree.map(jnp.asarray, (raw["states"][0], raw["posts"][0])))

    def advance(state, upper):
        s, p, bad = step(*state.pair, np.float64(power), np.float64(upper))
        if bool(bad) or int(s.solver_numeric_outputs.solver_error_state) != 0:
            raise ArithmeticError(f"Failed TORAX step at {state.t} with cap {upper}")
        return as_state((s, p))

    probe = advance(initial, 1 / 32)
    te = probe.pair[0].core_profiles.kinetic.T_e.value
    require(
        te.dtype == np.float64 and {d.platform for d in te.devices()} == {backend},
        "Wrong compiled step",
    )
    return initial, advance


def trajectory(dest, sig, power, count, initial, advance, weight, scales):
    name = STEPS[count]
    record = dest / f"{power}_{count}.json"
    fp = record.with_suffix(".npz")
    keys = dict(setup=sig, power=power, nominal=count)
    if not record.is_file():
        tick = perf_counter()
        try:
            z = controller(initial, advance, Startup(name), weight, scales)
        except (ArithmeticError, ValueError) as exc:
            seal(record, dict(**keys, complete=False, reason=str(exc)))
        else:
            elapsed = perf_counter() - tick
            check(z, name)
            save_arrays(fp, **z)
            seal(record, dict(**keys, complete=True, data=sha(fp), seconds=elapsed))
    item = read(record)
    require(all(item[k] == v for k, v in keys.items()), "Incompatible record")
    if item["complete"]:
        require(sha(fp) == item["data"], "Changed trajectory")
        z = load_arrays(fp)
        np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(z["internal_state"][0], initial.profiles)
        check(z, name)
        item.update(score(power, z))
    return record, item


def run(model, dest, powers, counts, backend):
    spec, cfg = inputs(model, powers, counts)
    spec["env"] = device(backend)
    from qlk711.stock import make_step

    with exclusive(dest):
        seal(dest / "setup.json", spec)
        sig = sha(dest / "setup.json")
        print("NATIVE", spec["env"], flush=True)
        step = make_step(model, 2.0, spec["tolerance"])
        files, rows = {}, []
        for mw in powers:
            first, advance = start(step, mw, backend)
            for n in counts:
                path, item = trajectory(
                    dest,
                    sig,
                    mw,
                    n,
                    first,
                    advance,
                    np.asarray(cfg["weight"]),
                    np.asarray(cfg["scales"]),
                )
                files[path.name] = sha(path)
                rows.append(item)
                print(
                    "PROFILE",
                    mw,
                    n,
                    item.get("calls"),
                    item.get("te_keV"),
                    item.get("reason", ""),
                    flush=True,
                )
        require(sha(model) == spec["model"], "Model changed during evaluation")
        dense_table(dest / "scores.csv", rows)
        failures = sum(not item["complete"] for item in rows)
        seal(
            dest / "done.json",
            dict(setup=sig, files=files, failed=failures, scores=sha(dest / "scores.csv")),
        )
        require(not failures, "Incomplete trajectories retained")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--powers", nargs="+", type=int, choices=POWERS, default=POWERS)
    cli.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=list(STEPS))
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = cli.parse_args()
    run(args.model.resolve(), output(args.dest), args.powers, args.steps, args.backend)
