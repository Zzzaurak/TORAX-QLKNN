"""Run the optional local particle correction in NumPy or with stock TORAX 2.0.0.

Run this standalone file in a fresh Python process. Use one bundle for the
process, with one thread responsible for constructing and compiling models.
No installed file is edited. The .qlknn file alone is the original two-step model.
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np


def load(root):
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for f in ("base.npz", "base.qlknn", "head.npz", "point.py"):
        if sha256((root / f).read_bytes()).hexdigest() != meta["files"][f]:
            raise ValueError("Changed component " + f)
    with np.load(root / "head.npz", allow_pickle=False) as z:
        head = dict(z)
    dims = {"centers": (306, 10), "ratio": (306, 1), "scales": (10,), "gain": (), "sigma": ()}
    if head.keys() != dims.keys() or any(
        head[k].shape != v or not np.isfinite(head[k]).all() for k, v in dims.items()
    ):
        raise ValueError("Bad local head")
    if np.any(head["scales"] <= 0) or head["sigma"] <= 0 or not 0 <= head["gain"] <= 1:
        raise ValueError("Bad kernel scale or gain")
    return head


def correction(x, head, xp=np):
    d = (x[..., None, :] - head["centers"]) / head["scales"]
    w = xp.exp(-0.5 * xp.sum(d * d, axis=-1) / head["sigma"] ** 2)
    return head["gain"] * (w @ head["ratio"]) / (0.1 + xp.sum(w, axis=-1, keepdims=True))


def predict(root, x):
    """Return eight mode outputs and three total fluxes for a real N x 10 input."""
    root = Path(root)
    head = load(root)
    if __package__:
        from qlk711.point import predict as original
    else:
        from point import predict as original
    with np.load(root / "base.npz", allow_pickle=False) as w:
        out, total = original(w, x)
    delta = correction(np.asarray(x, dtype=np.float64), head).ravel()
    out[:, 2] += out[:, 0] * delta
    out[:, 5] += out[:, 3] * delta
    total[:, 2] = out[:, 2] + out[:, 5]
    if not np.isfinite(total).all():
        raise ArithmeticError("Invalid total")
    return out, total


@contextmanager
def with_torax(root):
    """Return the absolute model path. Build and run the simulator inside this context.

    The model loader dispatches exclusively on that path, only in this process.
    Use an unmodified 2.0.0 installation, CPU or CUDA with 64-bit JAX enabled.
    Do not reuse compiled steps outside the context or change bundles in a process.
    """
    from importlib.metadata import version

    import jax
    import jax.numpy as jnp
    from torax._src.transport_model import qlknn_transport_model as qt
    from torax._src.transport_model.qlknn_model_wrapper import QLKNNModelWrapper

    if (
        version("torax") != "2.0.0"
        or version("fusion_surrogates") != "0.4.8"
        or not jax.config.x64_enabled
    ):
        raise RuntimeError("Use TORAX 2.0.0, fusion_surrogates 0.4.8 and x64")
    head = load(root)
    base = (Path(root) / "base.qlknn").resolve()
    original = qt.get_model
    loaded = {}
    used = []

    def open_model(path, name):
        if not path or Path(path).resolve() != base:
            return original(path, name)
        if name not in loaded:
            model = QLKNNModelWrapper(str(base), name)
            raw = model.predict

            def evaluate(inputs):
                used.append(True)
                outputs = raw(inputs)
                amount = correction(inputs, head, jnp)
                return {
                    **outputs,
                    "pfe_itg": outputs["pfe_itg"] + outputs["qi_itg"] * amount,
                    "pfe_tem": outputs["pfe_tem"] + outputs["qe_tem"] * amount,
                }

            model.predict = evaluate
            loaded[name] = model
        return loaded[name]

    qt.get_model = open_model
    try:
        yield base
        if not used:
            raise RuntimeError(
                "No corrected prediction was traced. Use a fresh process and the supplied absolute model path."
            )
    finally:
        qt.get_model = original


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, nargs="?")
    cli.add_argument("--save", type=Path)
    cli.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    src = args.inputs if args.inputs else args.bundle / "example.npz"
    with np.load(src, allow_pickle=False) as f:
        modes, flux = predict(args.bundle, f["X"])
        if args.inputs is None:
            np.testing.assert_allclose(flux, f["expected"], rtol=1e-10, atol=1e-10)
    if args.save is not None:
        np.savez_compressed(args.save, modes=modes, flux=flux)
    print("OK", len(flux), "points", flux.shape)
