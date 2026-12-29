"""Factorial hidden-layer ablations. Use only inside runtime.isolated."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .protocol import SEED, require

WIDTH = 32
EPS = 1.0e-6
CORE_LAYERS = tuple(f"Dense_{i}" for i in range(4))


@dataclass(frozen=True)
class Variant:
    name: str
    normalize: bool
    residual: bool

    def initialize(self, baseline: dict) -> dict:
        """Copy the B trunk into all arms. The correction readout starts at zero."""
        rng = np.random.default_rng(SEED)
        result = {}
        for net in sorted(baseline):
            layers = dict(baseline[net]["params"])
            require(set(layers) == set(CORE_LAYERS), "Expected original dense layers")
            dim = layers["Dense_3"]["kernel"].shape[0]
            if self.normalize:
                layers["HiddenNorm"] = dict(scale=np.ones(dim), bias=np.zeros(dim))
            if self.residual:
                limit = np.sqrt(6 / (dim + WIDTH))
                layers["CorrectionIn"] = dict(
                    kernel=rng.uniform(-limit, limit, (dim, WIDTH)), bias=np.zeros(WIDTH)
                )
                layers["CorrectionOut"] = dict(kernel=np.zeros((WIDTH, 1)), bias=np.zeros(1))
            result[net] = {"params": layers}
        return result


PLAIN = Variant("mlp", False, False)
NORM = Variant("layernorm", True, False)
RESIDUAL = Variant("residual", False, True)
BOTH = Variant("layernorm_residual", True, True)
VARIANTS = (PLAIN, NORM, RESIDUAL, BOTH)


@contextmanager
def hidden_layers(original):
    """Limit the MLP replacement to the temporary, verified TORAX import.

    All feature scaling, clipping, flux reconstruction and provider plumbing
    stay in the same TORAX classes. Each call dispatches on its parameter tree,
    so JAX sees distinct PyTree structures for the four independently fitted arms.
    """
    import flax.linen as nn
    import jax.numpy as jnp
    from torax._src.transport_model import qlknn_10d, qlknn_transport_model

    class HiddenMLP(nn.Module):
        hidden_sizes: list[int]
        activations: list[str]

        @nn.compact
        def __call__(self, x):
            require(
                tuple(self.hidden_sizes) == (128, 128, 128, 1)
                and tuple(self.activations) == ("tanh", "tanh", "tanh", "none"),
                "Unexpected network layout",
            )
            for i in range(3):
                x = nn.tanh(nn.Dense(128, name=f"Dense_{i}")(x))
            if self.has_variable("params", "HiddenNorm"):
                x = nn.LayerNorm(
                    epsilon=EPS,
                    dtype=jnp.float64,
                    param_dtype=jnp.float64,
                    use_fast_variance=False,
                    force_float32_reductions=False,
                    name="HiddenNorm",
                )(x)
            y = nn.Dense(1, name="Dense_3")(x)
            if self.has_variable("params", "CorrectionOut"):
                correction = nn.tanh(nn.Dense(WIDTH, name="CorrectionIn")(x))
                y = y + nn.Dense(1, name="CorrectionOut")(correction)
            return y

    previous = qlknn_10d.MLP
    qlknn_transport_model.get_model.cache_clear()
    qlknn_10d.MLP = HiddenMLP
    try:
        yield
    finally:
        qlknn_transport_model.get_model.cache_clear()
        qlknn_10d.MLP = previous


class VariantWeights:
    """Verify extra tensors separately and retain the original 64-tensor trunk check."""

    def __init__(self, source, template):
        self.q = source.q
        self.treehash = source.treehash
        self.load_params = source.load_params
        self.changes = source.changes
        self._source = source
        self._template = template

    def verify_params(self, params):
        tree = self._source.jax.tree
        require(tree.structure(params) == tree.structure(self._template), "Parameter structure changed")
        for a, ref in zip(tree.leaves(params), tree.leaves(self._template), strict=True):
            require(
                a.shape == ref.shape and a.dtype == np.float64 and np.isfinite(np.asarray(a)).all(),
                "Invalid architecture parameters",
            )
        return self.treehash(params)

    def changed(self, report):
        expected = {
            net: {layer: set(tensors) for layer, tensors in params["params"].items()}
            for net, params in self._template.items()
        }
        observed = {
            net: {layer: set(tensors) for layer, tensors in layers.items()} for net, layers in report.items()
        }
        require(observed == expected, "Missing parameter updates in architecture report")
        trunk = {name: {key: layers[key] for key in CORE_LAYERS} for name, layers in report.items()}
        for layers in report.values():
            for name, delta in layers.items():
                if name not in CORE_LAYERS:
                    require(
                        all(np.isfinite(v) and v > 0 for v in delta.values()),
                        f"Extra tensor never updated in {name}",
                    )
        return self._source.changed(trunk)
