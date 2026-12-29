"""Portable float64 QLKNN point prediction from numeric NPZ files. Requires only NumPy.

Computes eight local outputs for supplied nine-feature rows. It does not integrate TORAX.
The export tool includes each head's original affine scaling and network order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FEATURES = ("Zeff", "Ati", "Ate", "An", "q", "smag", "x", "Ti_Te", "logNustar")
OUTPUTS = ("qi_itg", "qe_itg", "pfe_itg", "qe_tem", "qi_tem", "pfe_tem", "qe_etg", "gamma_max")
HEADS = (
    "net_itgleading",
    "net_itgqediv",
    "net_itgpfediv",
    "net_temleading",
    "net_temqidiv",
    "net_tempfediv",
    "net_etgleading",
    "net_gamma_max",
)
SIZES = ((9, 128), (128, 128), (128, 128), (128, 1))


def shapes(kind: str) -> dict:
    if kind not in ("mlp", "layernorm", "residual", "layernorm_residual"):
        raise ValueError(f"Unknown architecture {kind}")
    spec = {f"Dense_{i}": {"bias": (n,), "kernel": (m, n)} for i, (m, n) in enumerate(SIZES)}
    if "layernorm" in kind:
        spec["HiddenNorm"] = {"bias": (128,), "scale": (128,)}
    if "residual" in kind:
        spec.update(
            CorrectionIn=dict(bias=(32,), kernel=(128, 32)), CorrectionOut=dict(bias=(1,), kernel=(32, 1))
        )
    return spec


def validate(model) -> str:
    for key, names in (("features", FEATURES), ("heads", HEADS), ("outputs", OUTPUTS)):
        if tuple(model[key]) != names:
            raise ValueError(f"Incompatible {key} order")
    kind = str(model["architecture"])
    needed = {
        f"{key}.{attr}": (8, *shape) for key, layer in shapes(kind).items() for attr, shape in layer.items()
    }
    needed.update(x_shift=(8, 9), x_scale=(8, 9), y_shift=(8,), y_scale=(8,))
    for name, shape in needed.items():
        v = model[name]
        if v.shape != shape or v.dtype != np.float64 or not np.isfinite(v).all():
            raise ValueError(f"Invalid tensor {name}")
    if np.any(model["y_scale"] == 0) or ("layernorm" in kind and float(model["eps"]) != 1e-6):
        raise ValueError("Incompatible QLKNN scaling or LayerNorm epsilon")
    return kind


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    """Return physical outputs (N, 8) for unscaled inputs (N, 9), including log10(Nustar)."""
    kind = validate(model)
    x = np.asarray(x)
    if x.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric features")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix with nine columns")
    out = np.empty((len(x), 8))
    for h in range(8):

        def dense(z, layer, head=h):
            return z @ model[layer + ".kernel"][head] + model[layer + ".bias"][head]

        z = x * model["x_scale"][h] + model["x_shift"][h]
        for layer in ("Dense_0", "Dense_1", "Dense_2"):
            z = np.tanh(dense(z, layer))
        if "layernorm" in kind:
            z -= z.mean(axis=-1, keepdims=True)
            z /= np.sqrt((z * z).mean(axis=-1, keepdims=True) + float(model["eps"]))
            z = z * model["HiddenNorm.scale"][h] + model["HiddenNorm.bias"][h]
        result = dense(z, "Dense_3")
        if "residual" in kind:
            result += dense(np.tanh(dense(z, "CorrectionIn")), "CorrectionOut")
        out[:, h] = (result[:, 0] - model["y_shift"][h]) / model["y_scale"][h]
    # Leading heat fluxes are non-negative. The ratio heads retain their signs.
    for head in (0, 3, 6):
        out[:, head] = np.maximum(out[:, head], 0)
    out[:, 1:3] *= out[:, 0:1]
    out[:, 4:6] *= out[:, 3:4]
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite network output")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path, help="NPZ with X (N,9) and feature_names")
    parser.add_argument("output", type=Path, help="New NPZ file for prediction and output_names")
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as src, np.load(args.model, allow_pickle=False) as weights:
        if tuple(src["feature_names"]) != FEATURES:
            raise ValueError("Unexpected feature order")
        model = dict(weights)
        validate(model)
        x = src["X"]
        if x.ndim != 2 or x.shape[1] != len(FEATURES):
            raise ValueError("Expected a matrix with nine columns")
        output = np.empty((len(x), len(OUTPUTS)))
        for start in range(0, len(x), 4096):
            output[start : start + 4096] = predict(model, x[start : start + 4096])
    with args.output.open("xb") as f:
        np.savez_compressed(f, prediction=output, output_names=np.array(OUTPUTS))
    print("SAVED", len(output), "rows", args.output)


if __name__ == "__main__":
    main()
