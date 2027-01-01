"""Measure three fixed training powers in stock TORAX before evaluating any other power."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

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
from multistep.metrics import FIELDS, UNITS, volume_weights
from multistep.protocol import TIMES, TRAIN, require

from .forecast import as_state
from .native_profile import POWERS, STEPS, device, start, trajectory
from .profile_offset import fraction, read_anchor
from .startup_shape import check
from .view_native import FILES, read_export

COUNT = 128
RULE = STEPS[COUNT]
CONFIG = EX / "checks/training_windows.json"
SCRIPTS = (
    "four/PROFILE_OFFSET.zh-CN.md",
    "four/power_anchors.py",
    "four/profile_offset.py",
    "four/native_profile.py",
    "four/startup_shape.py",
    "four/forecast.py",
    "four/metrics.py",
    "four/integrators.py",
    "four/steps.py",
    "four/view_native.py",
    "qlk711/stock.py",
)


def states(mw):
    return REF / f"{mw}MW/torax_states_2s.pkl"


def truth(mw, coarse=False):
    fp = REF / f"{mw}MW" / ("coarse_all_steps.npz" if coarse else "reference_2s.npz")
    verify_inputs([fp])
    z = load_arrays(fp)
    idx = np.searchsorted(z["t_s"], TIMES)
    np.testing.assert_array_equal(z["t_s"][idx], TIMES)
    rho = z["rho"]
    w = volume_weights(rho, z["volume_m3"][idx])
    mask = (rho >= 0.25) & (rho < 0.9)
    values = np.stack([z[k][idx][:, mask] for k in FIELDS], axis=-1) / UNITS
    return values, w[:, mask], rho[mask], sha(fp)


def init_train(step, power):
    """Load only a release-verified training state. Do not change the native loader."""
    import jax
    import jax.numpy as jnp

    require(power in TRAIN, "Training anchors only")
    fp = states(power)
    verify_inputs([fp])
    with fp.open("rb") as stream:
        data = pickle.load(stream)
    require(
        data["verified"] and data["complete"] and data["power_MW"] == power,
        "Wrong initial state",
    )
    initial = as_state(jax.tree.map(jnp.asarray, (data["states"][0], data["posts"][0])))

    def advance(state, upper):
        s, p, bad = step(*state.pair, np.float64(power), np.float64(upper))
        if bool(bad) or int(s.solver_numeric_outputs.solver_error_state) != 0:
            raise ArithmeticError(f"Failed stock step at {state.t}")
        return as_state((s, p))

    return initial, advance


def plan(path, key, env):
    files = [CONFIG]
    for mw in TRAIN:
        folder = states(mw).parent
        files.extend([states(mw), folder / "reference_2s.npz", folder / "fine_all_steps.npz"])
    return {
        "key": key,
        "model": sha(path),
        "steps": COUNT,
        "cap": 1.0,
        "tolerance": 1.0e-5,
        "env": env,
        "inputs": verify_inputs(files),
        "code": {k: sha(ROOT / k) for k in SCRIPTS},
    }


def load_trial(folder, sig, mw):
    p = folder / f"{mw}_{COUNT}.json"
    fp = p.with_suffix(".npz")
    r = read(p)
    require(
        r["setup"] == sig
        and r["nominal"] == COUNT
        and r["power"] == mw
        and r["complete"]
        and r["data"] == sha(fp),
        "Unexpected power run",
    )
    z = load_arrays(fp)
    check(z, RULE)
    np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1e-8)
    verify_inputs([REF / f"{mw}MW/reference_2s.npz"])
    info = load_arrays(REF / f"{mw}MW/reference_2s.npz")
    domain = (info["rho"] >= 0.25) & (info["rho"] < 0.90)
    return z["internal_state"][z["targets"]][:, domain] / UNITS, sha(p)


def make_constants(folder, sig, model):
    ys, fs, records = [], [], {}
    rho = weight = None
    for mw in TRAIN:
        y, w, r, h = truth(mw)
        if weight is None:
            rho, weight = r, w
        np.testing.assert_array_equal(r, rho)
        np.testing.assert_allclose(w, weight, rtol=1.0e-12)
        f, d = load_trial(folder, sig, mw)
        ys.append(y)
        fs.append(f)
        records[str(mw)] = {"output": d, "reference": h}
    target = np.stack(ys)
    fitted = np.stack(fs)
    beta = fraction(target, fitted, weight)
    return {
        "powers": np.asarray(TRAIN),
        "t": TIMES,
        "model": np.asarray(model),
        "rho": rho,
        "weight": weight,
        "fraction": beta,
        "truth": target,
        "prediction": fitted,
    }, records


def confirm(folder, sig, model):
    anchor = folder / "anchors.npz"
    values, records = make_constants(folder, sig, model)
    restored = read_anchor(anchor)
    require(restored.keys() == values.keys(), "Changed model inputs")
    for k, v in values.items():
        if k == "fraction":
            np.testing.assert_allclose(v, restored[k], rtol=1.0e-12, atol=1.0e-13)
        else:
            np.testing.assert_array_equal(v, restored[k])
    return {"setup": sig, "anchors": sha(anchor), "sources": records}


def run(root, key, controls=False):
    from qlk711.stock import make_step

    path, _ = read_export(root, key)
    folder = output(root / "power_anchors" / key)
    with exclusive(folder):
        spec = plan(path, key, device("cpu"))
        cfg = read(CONFIG)
        seal(folder / "setup.json", spec)
        sig = sha(folder / "setup.json")
        step = make_step(path, 2.0, spec["tolerance"])

        def solve(mw, route, binding):
            first, advance = init_train(step, mw) if mw in TRAIN else start(step, mw, "cpu")
            p, item = trajectory(
                route,
                binding,
                mw,
                COUNT,
                first,
                advance,
                np.asarray(cfg["weight"]),
                np.asarray(cfg["scales"]),
            )
            require(item["complete"], "Incomplete run retained")
            print("POWER", key, mw, item["calls"], round(item["seconds"], 2), flush=True)
            return sha(p)

        for power in TRAIN:
            solve(power, folder, sig)
        a = folder / "anchors.npz"
        if not a.exists():
            values, _ = make_constants(folder, sig, spec["model"])
            save_arrays(a, **values)
        receipt = confirm(folder, sig, spec["model"])
        seal(folder / "fit.json", receipt)
        print("FIT", key, read_anchor(a)["fraction"].tolist(), flush=True)
        require(sha(path) == spec["model"], "Changed model")
        if controls:
            out = output(folder / "controls")
            config = {
                "fit": sha(folder / "fit.json"),
                "inputs": verify_inputs([states(m) for m in POWERS]),
            }
            seal(out / "setup.json", config)
            check_id = sha(out / "setup.json")
            records = {str(m): solve(m, out, check_id) for m in POWERS}
            require(sha(path) == spec["model"], "Changed model")
            seal(out / "done.json", {"setup": check_id, "records": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--key", required=True, choices=FILES)
    cli.add_argument("--controls", action="store_true")
    args = cli.parse_args()
    run(args.base.resolve(), args.key, args.controls)
