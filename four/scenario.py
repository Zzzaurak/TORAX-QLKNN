"""Cold starts for new regimes. Only the physical specification and the t=0 check are used."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from multistep.files import EX, REF, SOURCE, load_arrays, read, sha, verify_inputs
from multistep.protocol import require
from qlk711.config import MODEL, MODEL_SHA

from .design import INITIAL, SEEDS, Arm
from .regimes import WAVE_MW, physical, settings


def parameters(case, sbdf=False):
    cfg_file, ref_file = EX / "configs/baseline.json", REF / "20MW/configuration.json"
    verify_inputs([cfg_file, ref_file, SOURCE / "vendor/iterhybrid.mat2cols"])
    cfg = settings(read(cfg_file), case)
    ref = settings(read(ref_file), case)
    require(physical(cfg) == physical(ref), "Changed physical inputs")
    if cfg["geometry"]["model_name"] == "chease":
        cfg["geometry"]["geometry_directory"] = str(SOURCE / "vendor")
    if sbdf:
        cfg["solver"] = ref["solver"]
    tr = cfg["transport"]["core_transport_models"]["qlknn"]
    del tr["model_path"]
    tr.update(
        qlknn_model_name=MODEL,
        collisionality_multiplier=1.0,
        ITG_flux_ratio_correction=1.0,
        ETG_correction_factor=1 / 3,
        clip_inputs=False,
    )
    return cfg


def prepare(case, src, sbdf=False):
    import torax
    from fusion_surrogates.qlknn.models import registry
    from torax._src.orchestration.run_simulation import prepare_simulation

    require(sha(Path(registry.MODELS[MODEL])) == MODEL_SHA, "7_11 weights changed")
    cfg = parameters(case, sbdf)
    fp = src / "setup.json"
    spec = read(fp)
    require(spec["case"] == case and spec["inputs"] == physical(cfg), "Different prescribed inputs")
    tc = torax.ToraxConfig.from_dict(cfg)
    component = tc.transport.core_transport_models["qlknn"]
    require(
        component.qlknn_model_name == MODEL
        and component.rotation_mode.name == "OFF"
        and not component.clip_inputs
        and component.collisionality_multiplier == 1
        and component.ETG_correction_factor == 1 / 3
        and component.ITG_flux_ratio_correction == 1,
        "Transport controls",
    )
    s, post, step = prepare_simulation(tc)
    z = src / "blocks/block_00000.npz"
    block = read(z.with_suffix(".json"))
    require(
        block["parent"] == sha(fp)
        and block["data"] == sha(z)
        and block["records"] == 1
        and block["t"] == float(s.t) == 0,
        "Wrong initial timestamp",
    )
    initial = load_arrays(z)
    actual = profiles(s)
    cp = s.core_profiles
    values = {
        "T_i_keV": actual[:, 0],
        "T_e_keV": actual[:, 1],
        "n_e_m3": actual[:, 2],
        "psi_Wb": cp.poloidal_flux.psi.value,
        "q_face": cp.poloidal_flux.q_face,
        "volume_m3": np.diff(s.geometry.volume_face),
    }
    for key, y in values.items():
        np.testing.assert_allclose(y, initial[key][0], atol=1e-10, rtol=1e-11, err_msg=f"{case}: {key}")
    geo = read(src / "geometry.json")
    np.testing.assert_allclose(s.geometry.rho_norm, geo["rho"], atol=1e-14, rtol=0)
    base = step.runtime_params_provider
    h = cfg["sources"]["generic_heat"]
    drive = []
    for time in np.arange(0.0, 81.0, 5.0):
        p = base(time)
        heat = p.sources["generic_heat"]
        power = float(heat.P_total)
        target = (
            np.interp(time, list(WAVE_MW), list(WAVE_MW.values())) * 1e6 if case == "wave" else 20e6
        )
        i = float(p.profile_conditions.I_p)
        expected = np.interp(time, [0, 80], [3e6, 9e6 if case == "current" else 10.5e6])
        np.testing.assert_allclose(
            [power, i, heat.gaussian_location, heat.gaussian_width],
            [target, expected, h["gaussian_location"], h["gaussian_width"]],
            rtol=1e-12,
        )
        drive.append([float(time), power, i])
    info = dict(
        case=case,
        physical=physical(cfg),
        check=sha(fp),
        initial=sha(z),
        forcing=drive,
        initialization="Independent TORAX 7_11 initialization from prescribed inputs",
        solver=cfg["solver"],
        dt=cfg["time_step_calculator"],
    )
    return step, (s, post), info


def profiles(s):
    c = s.core_profiles.kinetic
    return np.stack((c.T_i.value, c.T_e.value, c.n_e.value), axis=-1)


def archived(root):
    warm = root / "longfit"
    first = read(warm / "paired_q1_e24.json")["snapshot"]
    src = root / "resolved/best2"
    old = read(src / "val_120.json")["snapshot"]
    require(
        first["sha256"] == INITIAL
        and old["sha256"] == "69bfb9ca14e8a580e64648aef21a46123df5eee8fcee3b0e8e7c5e3b84a5d4eb",
        "Wrong historical baseline",
    )
    return {
        "base": (None, dict(variant="mlp", sha256=MODEL_SHA)),
        "warm": (warm, first),
        "original": (src, old),
    }


def selected(base, roles):
    from .freeze import read_lock, snapshot

    lock, _ = read_lock(base)
    catalog = {}
    for role in roles:
        a, b, n = lock["choices"][role]
        for i, seed in enumerate(SEEDS):
            catalog[f"{role}{i}"] = snapshot(base, lock, Arm(a, b, seed), n)
    return catalog


def load_catalog(net, catalog):
    from qlk711.network import load

    return {k: (net.init if root is None else load(root, snap)) for k, (root, snap) in catalog.items()}
