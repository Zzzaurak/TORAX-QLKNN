"""Rebuild the independent coarse QuaLiKiz run only for training powers.

A coarse state has the same time as every other fine state. Its inputs, q and
flux targets belong to its own solution. Never attach a coarse target to fine X.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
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
from multistep.protocol import TRAIN, require

from .config import CHANNELS, FEATURES, MODEL_SHA
from .dataset import quadrature, setup
from .flux import get_block


def sources(mw):
    require(mw in TRAIN, "Only the training set may enter the grid ablation")
    home = REF / f"{mw}MW"
    return [home / n for n in ("torax_states_2s.pkl", "coarse_all_steps.npz", "physical_fluxes.npz")]


def recover(data, dest, mw, snapshot, rebuild):
    files = sources(mw)
    hashes = verify_inputs(files)
    with files[0].open("rb") as handle:
        saved = pickle.load(handle)
    require(saved["power_MW"] == mw and saved["complete"] and saved["verified"], "Wrong reference")
    states = load_arrays(files[1])
    spectra = load_arrays(files[2])
    time = states["t_s"]
    np.testing.assert_array_equal(spectra["base_t_s"], time)
    np.testing.assert_array_equal(spectra["half_t_s"][::2], time)
    np.testing.assert_array_equal(spectra["channels"], CHANNELS)
    np.testing.assert_array_equal(spectra["rho_face"], states["rho_face"][7:24])
    common = set(spectra["base_spectrum_id"]) & set(spectra["half_spectrum_id"])
    require(common == {spectra["base_spectrum_id"][0]}, "More than the initial spectrum is shared")
    xfine, yfine, _ = get_block(data, mw)
    initial, mask = snapshot(jax.tree.map(jnp.asarray, saved["states"][0]))
    cp = jax.tree.map(jnp.asarray, saved["states"][0].core_profiles)
    values = [time, *[states[k] for k in ("T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb")]]
    all_x = []
    all_q = []
    for start in range(0, len(time), 256):
        idx = np.minimum(np.arange(256) + start, len(time) - 1)
        x, q = rebuild(cp, mask, *(v[idx] for v in values))
        all_x.append(np.asarray(x))
        all_q.append(np.asarray(q))
    x, q = (np.concatenate(items)[: len(time)] for items in (all_x, all_q))
    y = spectra["base_flux_GB"].transpose(0, 2, 1)
    np.testing.assert_allclose(x[0], initial, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q, states["q_face"], rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(y[0], yfine[0])
    np.testing.assert_allclose(x[0], xfine[0], rtol=1e-9, atol=1e-10)
    arrays = dict(
        t=time,
        x=x,
        y=y,
        weight=quadrature(time),
        power=mw,
        rho=spectra["rho_face"],
        spectrum=spectra["base_spectrum_id"],
        features=FEATURES,
        channels=CHANNELS,
    )
    path = dest / f"coarse_{mw}.npz"
    if path.is_file():
        before = load_arrays(path)
        for k, v in arrays.items():
            np.testing.assert_array_equal(before[k], v)
    else:
        save_arrays(path, **arrays)
    info = dict(
        power=mw,
        inputs=hashes,
        model=MODEL_SHA,
        rows=len(time) * 17,
        states=len(time),
        sha256=sha(path),
        fine=sha(data / f"fine_{mw}.npz"),
        source=sha(Path(__file__)),
        q_gap=float(abs(q - states["q_face"]).max()),
        initial_gap=float(abs(x[0] - initial).max()),
        mean_abs_flux_gap=abs(y - yfine[::2]).mean((0, 1)).tolist(),
        shared_spectra=len(common),
    )
    seal(path.with_suffix(".json"), info)
    print("COARSE", mw, info["rows"], info["q_gap"], info["shared_spectra"], flush=True)


def paired(data, dest, mw):
    x, y, _ = get_block(data, mw)
    path = dest / f"coarse_{mw}.npz"
    coarse = load_arrays(path)
    record = read(path.with_suffix(".json"))
    require(
        sha(path) == record["sha256"]
        and sha(data / f"fine_{mw}.npz") == record["fine"]
        and record["inputs"] == verify_inputs(sources(mw))
        and record["source"] == sha(Path(__file__))
        and record["model"] == MODEL_SHA
        and record["power"] == mw
        and coarse["power"] == mw,
        "Grid binding failed",
    )
    t = coarse["t"]
    np.testing.assert_array_equal(t, load_arrays(data / f"fine_{mw}.npz")["t"][::2])
    w = quadrature(t)
    np.testing.assert_array_equal(w, coarse["weight"])
    require(
        x[::2].shape == coarse["x"].shape
        and y[::2].shape == coarse["y"].shape
        and np.isfinite(coarse["x"]).all()
        and np.isfinite(coarse["y"]).all(),
        "Bad coarse arrays",
    )
    return (x[::2], y[::2], w), (coarse["x"], coarse["y"], w)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    dest = output(root / "coarse")
    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "Use CPU/x64")
    with exclusive(dest):
        functions = setup()
        for power in TRAIN:
            recover(root / "data", dest, power, *functions)
            paired(root / "data", dest, power)
