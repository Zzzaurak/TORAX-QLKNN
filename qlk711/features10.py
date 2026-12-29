"""Matched-pretraining control. Extract the native 10D representation at the same solver states.

Reproduce the original Zeff and collisionality mapping instead of feeding
ten 7_11 features to the older nine-feature model.
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    REF,
    SOURCE,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.point_model import FEATURES
from multistep.protocol import TRAIN, VAL, require


def setup():
    import jax
    import jax.numpy as jnp
    import torax
    from torax import experimental
    from torax._src.config import build_runtime_params
    from torax._src.core_profiles import solver_profiles, updaters
    from torax._src.internal_boundary_conditions import builder
    from torax._src.transport_model import qlknn_transport_model as qt

    raw = read(EX / "configs/baseline.json")
    raw["geometry"]["geometry_directory"] = str(SOURCE / "vendor")
    raw["transport"]["core_transport_models"]["qlknn"]["model_path"] = str(EX / "weights/A")
    tc = torax.ToraxConfig.from_dict(raw)
    tr = tc.transport.core_transport_models["qlknn"]
    require(
        tr.collisionality_multiplier == 0.25
        and tr.ITG_flux_ratio_correction == 1.0
        and tr.ETG_correction_factor == 1 / 3
        and not tr.clip_inputs
        and tr.rotation_mode.name == "OFF",
        "10D defaults changed",
    )
    step = experimental.make_step_fn(tc)
    step.runtime_params_provider(0.0)  # materialize cached interpolators before tracing
    component = tc.transport.core_transport_models["qlknn"].build_transport_model()
    model = qt.get_model(component.path, component.name)
    require(
        tuple(model.inputs_and_ranges)
        == ("Z_eff_face", "Ati", "Ate", "Ane", "q", "smag", "x", "Ti_Te", "log_nu_star_face"),
        "Input order changed",
    )

    def x_of(cp, rp, geo, mask):
        z = component._prepare_qualikiz_inputs(
            transport=rp.transport.core_transport_model_params["qlknn"],
            geo=geo,
            core_profiles=cp,
            two_point_mask=mask,
        )
        z = replace(z, x=z.x * z.epsilon[-1] / (1 / 3))
        return model.get_model_inputs_from_qualikiz_inputs(z)[7:24]

    @jax.jit
    def snapshot(s):
        rp = step.runtime_params_provider(s.t)
        ibc = builder.build_internal_boundary_conditions(
            runtime_params=rp,
            geo=s.geometry,
            core_profiles=s.core_profiles,
            pedestal_model_output=s.pedestal_output,
            internal_boundary_condition_model=step.solver.models.internal_boundary_condition_model,
            source_profiles=s.core_sources,
        )
        mask = ibc.get_two_point_face_mask(s.geometry)
        return x_of(s.core_profiles, rp, s.geometry, mask), mask

    def one(base, mask, t, ti, te, ne, psi):
        rp, geo = build_runtime_params.get_consistent_runtime_params_and_geometry(
            t=t,
            runtime_params_provider=step.runtime_params_provider,
            geometry_model=step.solver.models.geometry_model,
            edge_outputs=None,
            core_profiles=base,
        )
        # The current sets the right boundary of psi, independent of the preceding dt.
        # The dummy interval is used for an unused psidot constraint only.
        _, ss = updaters.provide_solver_states(jnp.float64(1.0), rp, rp, geo, base)
        ss = replace(
            ss,
            T_i=replace(ss.T_i, value=ti),
            T_e=replace(ss.T_e, value=te),
            n_e=replace(ss.n_e, value=ne),
            psi=replace(ss.psi, value=psi),
        )
        values = solver_profiles.SolverProfiles.from_solver_state(rp, geo, ss)
        cp = replace(base, kinetic=values.kinetic, ions=values.ions, poloidal_flux=values.poloidal_flux)
        return x_of(cp, rp, geo, mask), values.poloidal_flux.q_face

    return snapshot, jax.jit(jax.vmap(one, in_axes=(None, None, 0, 0, 0, 0, 0)))


def recover(root, out, snapshot, rebuild, mw, grid):
    import jax
    import jax.numpy as jnp

    require(mw in TRAIN or (mw == VAL and grid == "fine"), "Training or validation only")
    src = REF / f"{mw}MW"
    ref = src / "torax_states_2s.pkl"
    fp = src / (grid + "_all_steps.npz")
    inputs = verify_inputs(
        [ref, fp, EX / "configs/baseline.json", SOURCE / "vendor/iterhybrid.mat2cols"]
    )
    match = root / ("data" if grid == "fine" else "coarse") / f"{grid}_{mw}.npz"
    require(sha(match) == read(match.with_suffix(".json"))["sha256"], "7_11 block changed")
    d = load_arrays(match)
    with ref.open("rb") as h:
        saved = pickle.load(h)
    require(saved["power_MW"] == mw and saved["verified"] and saved["complete"], "Invalid reference")
    source = load_arrays(fp)
    t = source["t_s"]
    np.testing.assert_array_equal(t, d["t"])
    np.testing.assert_array_equal(source["rho_face"][7:24], d["rho"])
    state = saved["states"][0]
    _, mask = snapshot(jax.tree.map(jnp.asarray, state))
    cp = jax.tree.map(jnp.asarray, state.core_profiles)
    values = [t, *[source[k] for k in ("T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb")]]
    all_x = []
    for start in range(0, len(t), 256):
        ids = np.minimum(start + np.arange(256), len(t) - 1)
        x, q = rebuild(cp, mask, *(v[ids] for v in values))
        np.testing.assert_allclose(q, source["q_face"][ids], rtol=1e-9, atol=1e-10)
        all_x.append(np.asarray(x))
    x = np.concatenate(all_x)[: len(t)]
    require(x.shape == (len(t), 17, 9) and np.isfinite(x).all(), "Invalid 10D input")
    shared = d["x"][:, :, [0, 1, 2, 4, 5, 6, 7]]
    np.testing.assert_allclose(x[:, :, 1:8], shared, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(x[:, :, 8], d["x"][:, :, 8] + np.log10(0.25), rtol=1e-9, atol=1e-10)
    compare = saved["states"] if grid == "fine" else saved["states"][:1]
    direct = np.stack([np.asarray(snapshot(jax.tree.map(jnp.asarray, s))[0]) for s in compare])
    ix = np.searchsorted(t, [float(s.t) for s in compare])
    np.testing.assert_allclose(direct, x[ix], rtol=1e-9, atol=1e-10)
    path = out / match.name
    if path.exists():
        np.testing.assert_array_equal(load_arrays(path)["x"], x)
    else:
        save_arrays(path, x=x, features=FEATURES, t=t, rho=d["rho"], mw=mw)
    info = dict(
        mw=mw,
        grid=grid,
        rows=len(x) * 17,
        sha256=sha(path),
        source=sha(Path(__file__)),
        inputs=inputs,
        paired=sha(match),
        shared_gap=float(np.max(abs(x[:, :, 1:8] - shared))),
        physical_gap=float(np.max(abs(x[ix] - direct))),
        compared=len(compare) * 17,
        min_Zeff=float(x[:, :, 0].min()),
        max_Zeff=float(x[:, :, 0].max()),
    )
    seal(path.with_suffix(".json"), info)
    print("10D MATCH", grid, mw, info["rows"], info["shared_gap"], info["physical_gap"], flush=True)


def read_x(root, mw, grid):
    require(mw in TRAIN or (mw == VAL and grid == "fine"), "Control is confined to development powers")
    f = root / "features10" / f"{grid}_{mw}.npz"
    g = root / ("data" if grid == "fine" else "coarse") / f.name
    r = read(f.with_suffix(".json"))
    require(
        r["sha256"] == sha(f) and r["paired"] == sha(g) and r["source"] == sha(Path(__file__)),
        "Control block binding failed",
    )
    data = load_arrays(f)
    require(data["mw"] == mw and tuple(data["features"]) == FEATURES, "Wrong 10D inputs")
    match = load_arrays(g)
    np.testing.assert_array_equal(data["t"], match["t"])
    np.testing.assert_array_equal(data["rho"], match["rho"])
    return data["x"].reshape(-1, 9)


if __name__ == "__main__":
    import jax

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "Use CPU/x64")
    root = args.root.resolve()
    dest = output(root / "features10")
    with exclusive(dest):
        funcs = setup()
        for mw in (*TRAIN, VAL):
            recover(root, dest, *funcs, mw, "fine")
            if mw in TRAIN:
                recover(root, dest, *funcs, mw, "coarse")
