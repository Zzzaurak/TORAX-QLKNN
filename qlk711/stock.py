"""Export a plain 7_11 network in the native format and replay with unmodified TORAX.

This entry point never imports the trainable provider. It advances one physical step at
a time, reading only the initial pair. Later target frames are used solely for scoring.
"""

from __future__ import annotations

import argparse
import pickle
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from multistep.archive import cross_check
from multistep.files import (
    EX,
    REF,
    SOURCE,
    load_arrays,
    output,
    read,
    save_arrays,
    sha,
    table,
    verify_inputs,
    write,
)
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import TIMES, VAL, require

from .config import MODEL, MODEL_SHA
from .network import Network, load


def export_plain(folder, record, dest):
    from fusion_surrogates.qlknn import qlknn_model
    from fusion_surrogates.qlknn.models import registry

    require(
        record["variant"] == "mlp" and dest.suffix == ".qlknn",
        "Only plain MLP weights use the native layout",
    )
    require(sha(Path(registry.MODELS[MODEL])) == MODEL_SHA, "Base changed")
    weights = load(folder, record)
    model = qlknn_model.QLKNNModel.load_model_from_name(MODEL)
    model.params = {"params": jax.tree.map(lambda x: np.asarray(x)[None, :], weights)}
    if not dest.is_file():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            name = Path(tmp) / "network.qlknn"
            model.export_model(str(name))
            name.replace(dest)
    restored = qlknn_model.QLKNNModel.load_model_from_path(str(dest))
    require(
        jax.tree.structure(model.params) == jax.tree.structure(restored.params),
        "Wrong exported structure",
    )
    for v, w in zip(jax.tree.leaves(model.params), jax.tree.leaves(restored.params), strict=True):
        np.testing.assert_array_equal(v, w)
    return restored


def make_step(path, dt=2.0, tol=1e-5):
    import torax
    from torax import experimental as tx
    from torax._src.orchestration import step_function

    for filename in ("qlknn_10d.py", "qlknn_transport_model.py"):
        require(
            sha(Path(torax.__file__).parent / "_src/transport_model" / filename)
            == sha(SOURCE / "vendor/torax_original" / filename),
            "Use the unmodified package for this test",
        )
    verify_inputs([EX / "configs/baseline.json", SOURCE / "vendor/iterhybrid.mat2cols"])
    cfg = read(EX / "configs/baseline.json")
    cfg["time_step_calculator"]["dt"] = dt
    cfg["solver"].update(residual_tol=tol, residual_coarse_tol=tol)
    cfg["geometry"]["geometry_directory"] = str(SOURCE / "vendor")
    tr = cfg["transport"]["core_transport_models"]["qlknn"]
    del tr["model_path"]
    if path:
        tr["model_path"] = str(path)
    tc = torax.ToraxConfig.from_dict(cfg)
    comp = tc.transport.core_transport_models["qlknn"]
    require(
        comp.collisionality_multiplier == 1.0
        and comp.ETG_correction_factor == 1.0 / 3
        and comp.ITG_flux_ratio_correction == 1.0
        and comp.rotation_mode.name == "OFF"
        and not comp.clip_inputs,
        "Wrong effective transport settings",
    )
    step = tx.make_step_fn(tc)
    step.runtime_params_provider(0.0)

    @jax.jit
    def advance(s, p, mw, upper):
        rp = step.runtime_params_provider.update_provider_from_mapping(
            {"sources.generic_heat.P_total": tx.TimeVaryingScalarUpdate(value=jnp.atleast_1d(mw * 1e6))}
        )
        state, post = step(s, p, max_dt=upper, runtime_params_overrides=rp)
        bad = step_function.has_any_step_error(
            state, post, rp.numerics.T_min_eV, bool(rp.time_step_calculator.allow_backtracking)
        )
        return state, post, bad

    return advance


def solve(advance, mw, dt, *, first=None):
    folder = REF / f"{mw}MW"
    fs = folder / "torax_states_2s.pkl"
    verify_inputs([fs, folder / "reference_2s.npz", EX / "checks/training_windows.json"])
    with fs.open("rb") as h:
        ref = pickle.load(h)
    require(ref["power_MW"] == mw and ref["complete"] and ref["verified"], "Bad initial state")
    s, p = jax.tree.map(jnp.asarray, (ref["states"][0], ref["posts"][0]))

    def y(s):
        cp = s.core_profiles.kinetic
        return np.stack((cp.T_i.value, cp.T_e.value, cp.n_e.value), axis=-1)

    ys = [y(s)]
    steps = []
    for goal in TIMES[1:]:
        dts = []
        for _ in range(128):
            if float(s.t) >= goal - 1e-8:
                break
            cap = first if float(s.t) == 0 and first is not None else dt
            upper = min(cap, float(goal) - float(s.t))
            s, p, bad = advance(s, p, np.float64(mw), np.float64(upper))
            require(
                not bool(bad)
                and int(s.solver_numeric_outputs.solver_error_state) == 0
                and float(s.dt) > 0,
                "Step failed",
            )
            dts.append(float(s.dt))
        require(abs(float(s.t) - goal) < 1e-8 and abs(sum(dts) - 2.0) < 1e-8, "Incomplete stock run")
        steps.append(dts)
        ys.append(y(s))
    z = load_arrays(folder / "reference_2s.npz")
    truth = np.stack([z[k] for k in FIELDS], axis=-1)
    scales = np.array(read(EX / "checks/training_windows.json")["scales"])
    result = Profiles(mw, z["t_s"], z["rho"], z["volume_m3"], scales, np.stack(ys), truth)
    cross_check(result)
    return result, steps


def warm_control(root, folder, which):
    from .warm import frozen

    weights, selected = frozen(root, which)
    path = folder / f"{which}.qlknn"
    model = export_plain(root / "warm", selected["snapshot"], path)
    net = Network()
    train = load_arrays(root / "data/fine_18.npz")["x"].reshape(-1, 10)
    delta = 0.0
    for i in range(0, len(train), 4096):
        x = jnp.asarray(train[i : i + 4096])
        delta = max(delta, float(abs(net.targets(weights, x) - model.predict_targets(x)).max()))
    require(delta < 1e-9, "Exported model readout changed")
    print("STOCK", which, sha(path), delta, flush=True)
    advance = make_step(path)
    rows = []
    for label, dt, first in [
        ("base", 2.0, None),
        ("split", 2.0, 2.0 / 3),
        ("half", 0.5, None),
        ("fine", 0.125, None),
    ]:
        result, steps = solve(advance, VAL, dt, first=first)
        if label == "base":
            target = load_arrays(root / "warm" / (selected["name"] + "_val.npz"))["prediction"]
            np.testing.assert_allclose(result.prediction, target, rtol=1e-7, atol=1e-9)
            gap = float(np.max(abs(result.prediction - target) / result.scales))
        stem = f"{which}_{label}"
        save_arrays(folder / f"{stem}.npz", **result.arrays())
        m, trace = result.score()
        info = dict(
            key=which,
            scheme=label,
            dt=dt,
            first=first,
            **m,
            initial_score=trace[0],
            rest=trace[1:].mean(),
            steps=sum(map(len, steps)),
        )
        rows.append(info)
        write(
            folder / f"{stem}.json",
            dict(
                metrics=info,
                accepted=steps,
                model=sha(path),
                selection=selected["snapshot"],
                target_gap=delta,
                base_profile_gap=gap,
            ),
        )
        print(
            "VALIDATION CONTROL",
            which,
            label,
            m["score"],
            m["te_keV"],
            info["steps"],
            steps[0],
            flush=True,
        )
        table(folder / f"{which}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--which", nargs="+", choices=["A", "B", "local", "te"], default=["B", "A"])
    args = parser.parse_args()
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Use CPU/x64")
    for which in args.which:
        warm_control(args.root.resolve(), output(args.folder), which)
