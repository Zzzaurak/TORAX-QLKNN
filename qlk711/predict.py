"""Run a trusted native .qlknn file or a portable .npz variant on the shared initial state.

This command is for reproduction of the archived ITER ramp. Future reference
values are read only for scoring. Each output file contains full-precision
profiles for a single power. All solver steps are saved alongside it.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np

from multistep.files import (
    REF,
    load_arrays,
    output,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
)
from multistep.metrics import Profiles
from multistep.protocol import TEST, TRAIN, VAL, require

from .audit import decompose
from .schemes import SCHEMES
from .stock import make_step, solve


def unpack(payload, net):
    from .config import MODEL_SHA
    from .network import parameter_shapes, validate
    from .point import predict

    require(str(payload["base"]) == MODEL_SHA, "Unexpected base checkpoint")
    params = {}
    for key, fields in parameter_shapes(str(payload["variant"])).items():
        params[key] = {k: payload[key + "." + k] for k in fields}
    validate(params, str(payload["variant"]))
    for name in ("input_mean", "input_stddev", "target_mean", "target_stddev"):
        np.testing.assert_array_equal(payload[name], getattr(net.model.config.stats_data, name))
    z = np.asarray(payload["input_mean"])[None, :]
    x = np.concatenate((z, z + payload["input_stddev"], z - payload["input_stddev"]))
    _, expected = predict(payload, x)
    p = jax.device_put(params)
    np.testing.assert_allclose(net.total(p, jax.device_put(x)), expected, rtol=1e-10, atol=1e-9)
    return p


def predict_cases(model, folder, dt, tol, powers):
    if model.suffix == ".qlknn":
        step = make_step(model, dt, tol)
        for mw in powers:
            yield mw, *solve(step, mw, 2.0)
        return

    from .physics import Physics, session

    with session(folder, jax.default_backend()) as (o, net, env):
        params = unpack(load_arrays(model), net)
        sim = Physics(o, net, dt, tol)
        for mw in powers:
            if mw == VAL:
                ref = sim.validation
            elif mw in TRAIN:
                ref = sim.refs[mw]
            else:
                ref = sim.test_reference(mw)
            log, pred, y = sim.predict(params, ref)
            require(log["complete"], f"Prediction ended at {log['end_s']} seconds")
            file = REF / f"{mw}MW/reference_2s.npz"
            verify_inputs([file])
            data = load_arrays(file)
            pair = Profiles(
                mw, data["t_s"], data["rho"], data["volume_m3"], np.asarray(sim.scale), pred, y
            )
            yield mw, pair, [s["dt"] for s in log["steps"]]


def forecast(model, folder, scheme, powers):
    require(jax.config.x64_enabled, "Set JAX_ENABLE_X64=true")
    require(
        model.suffix in (".qlknn", ".npz") and model.is_file(),
        "Expected an exported .qlknn or .npz file",
    )
    require(
        version("torax") == "2.0.0" and version("fusion_surrogates") == "0.4.8",
        "Use the release environment",
    )
    require(len(set(powers)) == len(powers) > 0, "Expected distinct powers")
    dt, tol = SCHEMES[scheme]
    setup = folder / "setup.json"
    seal(
        setup,
        dict(
            weights=sha(model),
            scheme=scheme,
            dt=dt,
            tolerance=tol,
            backend=jax.default_backend(),
            powers=powers,
            profile_seconds=2,
            solver=sha(
                Path(__file__).with_name("stock.py" if model.suffix == ".qlknn" else "physics.py")
            ),
            engine="TORAX" if model.suffix == ".qlknn" else "functional",
            runner=sha(Path(__file__)),
        ),
    )
    rows = []
    for mw, pair, steps in predict_cases(model, folder, dt, tol, powers):
        target = folder / f"profiles_{mw}.npz"
        save_arrays(target, **pair.arrays())
        row = dict(power=mw, **pair.score()[0], **decompose(pair)[0], internal=sum(map(len, steps)))
        rows.append(row)
        write(
            folder / f"profiles_{mw}.json",
            dict(settings=sha(setup), profiles=sha(target), metrics=row, accepted_dt_s=steps),
        )
        print(
            mw,
            scheme,
            "score",
            row["score"],
            "Te RMSE (keV)",
            row["te_keV"],
            "steps",
            row["internal"],
            flush=True,
        )
    table(folder / "by_power.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--scheme", choices=tuple(SCHEMES), default="main")
    cli.add_argument(
        "--powers", type=int, nargs="+", choices=sorted((*TRAIN, VAL, *TEST)), default=list(TEST)
    )
    args = cli.parse_args()
    forecast(args.model.resolve(), output(args.out), args.scheme, args.powers)
