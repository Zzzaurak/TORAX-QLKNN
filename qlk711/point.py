"""Portable float64 NumPy evaluation for our exported QLKNN_7_11 checkpoints.

Only for local flux predictions. Use TORAX to predict evolving profiles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FEATURES = ("Ati", "Ate", "Ane", "Ani", "q", "smag", "x", "Ti_Te", "LogNuStar", "normni")
OUTPUTS = ("qi_itg", "qe_itg", "pfe_itg", "qe_tem", "qi_tem", "pfe_tem", "qe_etg", "gamma_max")
TOTALS = ("efi_GB_main_ion", "efe_GB", "pfe_GB")
TARGETS = (
    "itgleading",
    "itgqediv",
    "temleading",
    "temqidiv",
    "tempfediv",
    "etgleading",
    "itgpfediv",
    "gamma_max",
)
VARIANTS = ("mlp", "residual", "layernorm", "layernorm_residual")


def predict(archive, x):
    """Return (eight reconstructed outputs, three pre-smoothing effective fluxes)."""
    for k, names in [
        ("features", FEATURES),
        ("outputs", OUTPUTS),
        ("targets", TARGETS),
        ("totals", TOTALS),
    ]:
        if tuple(archive[k]) != names:
            raise ValueError("Unexpected " + k)
    variant = str(archive["variant"])
    y = np.asarray(x)
    if y.ndim != 2 or y.shape[1] != 10 or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
        raise ValueError("Provide an N by 10 real feature array, with no NaNs or infinities")

    def array(key, shape):
        val = archive[key]
        if val.shape != shape or val.dtype.kind != "f" or not np.isfinite(val).all():
            raise ValueError("Invalid " + key)
        return val.astype(np.float64, copy=False)

    if variant not in VARIANTS:
        raise ValueError("Unknown 7_11 variant")
    sd = array("input_stddev", (10,))
    if np.any(sd <= 0):
        raise ValueError("Invalid standard deviation")
    h = (y.astype(np.float64) - array("input_mean", (10,))) / sd

    def linear(h, key, width):
        return h @ array(key + ".kernel", (h.shape[1], width)) + array(key + ".bias", (width,))

    for i in range(5):
        h = np.tanh(linear(h, f"Dense_{i}", 133))
    if "layernorm" in variant:
        z = h - h.mean(axis=1, keepdims=True)
        h = z / np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1e-6)
        h = h * array("norm.scale", (133,)) + array("norm.bias", (133,))
    t = linear(h, "Dense_5", 8)
    if "residual" in variant:
        t += linear(np.tanh(linear(h, "down", 32)), "up", 8)
    t = t * array("target_stddev", (8,)) + array("target_mean", (8,))
    itg = np.maximum(t[:, 0], 0)
    tem = np.maximum(t[:, 2], 0)
    etg = np.maximum(t[:, 5], 0)
    out = np.column_stack(
        (
            itg,
            itg * t[:, 1],
            itg * t[:, 6],
            tem,
            tem * t[:, 3],
            tem * t[:, 4],
            etg,
            np.maximum(t[:, 7], 0),
        )
    )
    # The transport configuration uses ITG correction 1, ETG correction 1/3 and no rotation.
    total = np.column_stack(
        (out[:, 0] + out[:, 4], out[:, 1] + out[:, 3] + etg / 3.0, out[:, 2] + out[:, 5])
    )
    if not np.isfinite(out).all() or not np.isfinite(total).all():
        raise ArithmeticError("Non-finite prediction")
    return out, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (
        np.load(args.weights, allow_pickle=False) as model,
        np.load(args.inputs, allow_pickle=False) as inputs,
    ):
        if tuple(inputs["features"]) != FEATURES:
            raise ValueError("Expected " + str(FEATURES))
        modes, flux = predict(model, inputs["X"])
    with args.output.open("xb") as f:
        np.savez_compressed(f, modes=modes, output_names=OUTPUTS, flux=flux, channels=TOTALS)
    print("Predicted", len(flux), "rows")


if __name__ == "__main__":
    main()
