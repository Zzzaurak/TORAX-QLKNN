"""Recover the 7_11 feature vectors at *all* fine-grid states. No time interpolation.

Only the inputs needed for this particular, fixed-geometry ramp are rebuilt.
Every saved two-second restart provides a separate check of the reconstruction.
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
    exclusive,
    load_arrays,
    output,
    save_arrays,
    sha,
    verify_inputs,
    write,
)
from multistep.protocol import TEST, TIMES, TRAIN, VAL, require

from .config import CHANNELS, FEATURES, MODEL_SHA, configuration


def quadrature(t):
    """Trapezoidal integration over true elapsed seconds, normalized to 1."""
    t = np.asarray(t, dtype=float)
    require(
        t.ndim == 1 and len(t) > 1 and t[0] == 0 and t[-1] == 80 and np.all(np.diff(t) > 0),
        "Invalid fine grid",
    )
    h = np.diff(t)
    return (np.r_[h, 0.0] + np.r_[0.0, h]) / (2 * (t[-1] - t[0]))


def setup():
    import jax
    import jax.numpy as jnp
    from torax import experimental
    from torax._src.config import build_runtime_params
    from torax._src.core_profiles import solver_profiles, updaters
    from torax._src.internal_boundary_conditions import builder
    from torax._src.transport_model import qlknn_transport_model as qt

    tc = configuration()
    step = experimental.make_step_fn(tc)
    step.runtime_params_provider(0.0)  # materialize cached interpolators before tracing
    component = tc.transport.core_transport_models["qlknn"].build_transport_model()
    model = qt.get_model(component.path, component.name)
    require(tuple(model.inputs_and_ranges) == FEATURES, "Input order changed")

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


def case(mw, snapshot, rebuild):
    import jax
    import jax.numpy as jnp

    directory = REF / f"{mw}MW"
    state, fp, ff = [
        directory / x for x in ("torax_states_2s.pkl", "fine_all_steps.npz", "physical_fluxes.npz")
    ]
    inputs = verify_inputs([state, fp, ff])
    if mw not in TEST:
        anchor = EX / f"references/ref_{'val' if mw == VAL else 'train'}_{mw}.pkl"
        verify_inputs([anchor])
        require(sha(state) == sha(anchor), "Restart mismatch")
    with state.open("rb") as h:
        ref = pickle.load(h)
    require(ref["power_MW"] == mw and ref["verified"] and ref["complete"], "Invalid reference")
    fine = load_arrays(fp)
    flux = load_arrays(ff)
    t = fine["t_s"]
    w = quadrature(t)
    np.testing.assert_array_equal(t, flux["half_t_s"])
    np.testing.assert_array_equal(fine["rho_face"][7:24], flux["rho_face"])
    np.testing.assert_array_equal(flux["channels"], CHANNELS)
    y = flux["half_flux_GB"].transpose(0, 2, 1)
    require(y.shape == (len(t), 17, 3) and np.isfinite(y).all(), "Invalid physical fluxes")
    it = np.searchsorted(t, TIMES)
    np.testing.assert_array_equal(t[it], TIMES)
    np.testing.assert_array_equal([s.t for s in ref["states"]], TIMES)
    direct = []
    masks = []
    for s in ref["states"]:
        require(not s.core_profiles.fast_ions, "Unexpected fast ions")
        x, m = snapshot(jax.tree.map(jnp.asarray, s))
        direct.append(np.asarray(x))
        masks.append(np.asarray(m))
    require(np.all(np.array(masks) == masks[0]), "Two-point mask not constant")
    base = jax.tree.map(jnp.asarray, ref["states"][0].core_profiles)
    require(base.poloidal_flux.psi.right_face_grad_constraint is not None, "Expected current boundary")
    inputs_fine = [t] + [fine[k] for k in ("T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb")]
    # One compiled shape for all powers.
    blocks = []
    for start in range(0, len(t), 256):
        idx = np.minimum(start + np.arange(256), len(t) - 1)
        size = min(256, len(t) - start)
        xx, qq = rebuild(base, masks[0], *(v[idx] for v in inputs_fine))
        blocks.append((np.asarray(xx)[:size], np.asarray(qq)[:size]))
    x, q = [np.concatenate(v) for v in zip(*blocks, strict=True)]
    gap = np.abs(x[it] - direct)
    print(
        "RECOVERY",
        mw,
        len(t),
        "q",
        float(abs(q - fine["q_face"]).max()),
        "max errors",
        gap.max((0, 1)),
        flush=True,
    )
    np.testing.assert_allclose(q, fine["q_face"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(x[it], direct, rtol=1e-9, atol=1e-10)
    require(x.shape == (len(t), 17, 10) and np.isfinite(x).all(), "Invalid 7_11 feature data")
    return (
        dict(
            x=x,
            y=y,
            weight=w,
            t=t,
            rho=flux["rho_face"],
            power=mw,
            features=FEATURES,
            channels=CHANNELS,
            spectrum=flux["half_spectrum_id"],
            anchors=it,
        ),
        dict(
            power=mw,
            inputs=inputs,
            rows=len(t) * 17,
            states=len(t),
            anchor_rows=len(it) * 17,
            faces=17,
            max_input_delta=float(gap.max()),
            max_q_delta=float(abs(q - fine["q_face"]).max()),
            min_dt=float(np.diff(t).min()),
            max_dt=float(np.diff(t).max()),
            flux_quantiles=np.quantile(y, [0, 0.01, 0.5, 0.99, 1], axis=(0, 1)).tolist(),
        ),
    )


def prepare(folder, powers):
    import jax

    require(
        jax.default_backend() == "cpu" and jax.config.x64_enabled,
        "Use CPU with JAX_ENABLE_X64=true for preprocessing",
    )
    funcs = setup()
    for mw in powers:
        path = folder / f"fine_{mw}.npz"
        arr, record = case(mw, *funcs)
        if path.exists():
            old = load_arrays(path)
            for k, v in arr.items():
                np.testing.assert_array_equal(v, old[k])
        else:
            save_arrays(path, **arr)
        write(
            path.with_suffix(".json"),
            dict(record, model_sha=MODEL_SHA, sha256=sha(path), source=sha(Path(__file__))),
        )
        print("SAVED", path, record["rows"], record["flux_quantiles"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--test-only", action="store_true", help="Independent diagnostic only after selection"
    )
    args = p.parse_args()
    folder = output(args.out)
    with exclusive(folder):
        prepare(folder, TEST if args.test_only else (*TRAIN, VAL))
