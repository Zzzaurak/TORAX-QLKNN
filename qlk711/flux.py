"""Local QuaLiKiz supervision with physical time weights and radii balanced within each power."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from multistep.files import REF, load_arrays, read, sha, verify_inputs
from multistep.protocol import TIMES, TRAIN, VAL, require

from .config import CHANNELS, FEATURES, MODEL_SHA
from .dataset import quadrature


class Batch(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    scale: np.ndarray
    weight: np.ndarray


def get_block(folder: Path, mw: int):
    file = folder / f"fine_{mw}.npz"
    info = read(file.with_suffix(".json"))
    names = ("torax_states_2s.pkl", "fine_all_steps.npz", "physical_fluxes.npz")
    originals = verify_inputs([REF / f"{mw}MW" / k for k in names])
    require(
        info["inputs"] == originals
        and info["model_sha"] == MODEL_SHA
        and info["sha256"] == sha(file)
        and info["source"] == sha(Path(__file__).with_name("dataset.py"))
        and info["power"] == mw,
        "Incorrect feature provenance",
    )
    data = load_arrays(file)
    require(
        data["power"] == mw
        and tuple(data["features"]) == FEATURES
        and tuple(data["channels"]) == CHANNELS,
        "Power, feature or channel mismatch",
    )
    w = quadrature(data["t"])
    np.testing.assert_array_equal(w, data["weight"])
    np.testing.assert_array_equal(data["t"][data["anchors"]], TIMES)
    np.testing.assert_allclose(data["rho"], np.arange(7, 24) * 0.04, rtol=0, atol=1e-12)
    x, y = data["x"], data["y"]
    require(
        x.shape == (len(w), 17, 10)
        and y.shape == (len(w), 17, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Invalid training arrays",
    )
    return x, y, w


def fit_scales(blocks):
    """Per-face RMS, with a channel-wise floor from the inner 16 faces."""
    rms = np.sqrt(np.mean([np.sum(w[:, None, None] * y**2, axis=0) for x, y, w in blocks], axis=0))
    scales = np.maximum(rms, np.median(rms[:16], axis=0))
    require(
        scales.shape == (17, 3) and np.isfinite(scales).all() and scales.min() > 0, "Bad flux scales"
    )
    return scales


def flatten(blocks, scales):
    n = sum(len(t) * 17 for x, y, t in blocks)
    inputs = []
    labels = []
    weights = []
    for x, y, w in blocks:
        inputs.append(x.reshape(-1, 10))
        labels.append(y.reshape(-1, 3))
        weights.append(np.repeat(w, 17) * n / (17 * len(blocks)))
    batch = Batch(
        np.concatenate(inputs),
        np.concatenate(labels),
        np.tile(scales, (n // 17, 1)),
        np.concatenate(weights),
    )
    np.testing.assert_allclose(batch.weight.mean(), 1.0, atol=1.0e-14)
    return batch


def training(folder):
    blocks = [get_block(folder, mw) for mw in TRAIN]
    scales = fit_scales(blocks)
    train = flatten(blocks, scales)
    val = flatten([get_block(folder, VAL)], scales)
    require(len(train.x) == 302209 and len(val.x) == 102969, "Fine-grid coverage changed")
    return train, val, scales


def loss_vector(network, params, batch):
    """Signed asinh residuals preserve negative flux and compress sharp transients."""
    import jax.numpy as jnp

    x, y, s, w = batch
    yhat = network.total(params, x)
    return jnp.mean(w[:, None] * (jnp.arcsinh(yhat / s) - jnp.arcsinh(y / s)) ** 2, axis=0)


def subset(data, ids):
    return Batch(*(a[ids] for a in data))
