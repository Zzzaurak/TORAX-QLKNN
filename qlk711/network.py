"""Functional 7_11 interface, usable only in the isolated training process.

The packaged weights have one leading replica dimension. In optimization each
leaf is instead a single float64 matrix or vector, with the original name.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from multistep.files import load_arrays, save_arrays, sha
from multistep.protocol import SEED, require

from .config import FEATURES, MODEL, TARGETS

VARIANTS = ("mlp", "residual", "layernorm", "layernorm_residual")
EPS = 1e-6
WIDTH = 32


def parameter_shapes(variant):
    require(variant in VARIANTS, "Unknown variant")
    widths = (10, 133, 133, 133, 133, 133, 8)
    shapes = {
        f"Dense_{i}": {"kernel": (d, widths[i + 1]), "bias": (widths[i + 1],)}
        for i, d in enumerate(widths[:-1])
    }
    if "layernorm" in variant:
        shapes["norm"] = {"scale": (133,), "bias": (133,)}
    if "residual" in variant:
        shapes["down"] = {"kernel": (133, WIDTH), "bias": (WIDTH,)}
        shapes["up"] = {"kernel": (WIDTH, 8), "bias": (8,)}
    return shapes


def validate(params, variant):
    shapes = parameter_shapes(variant)
    require(params.keys() == shapes.keys(), "Unexpected layers")
    for key, sp in shapes.items():
        require(params[key].keys() == sp.keys(), "Unexpected parameter names")
        for name, shape in sp.items():
            x = np.asarray(params[key][name])
            require(
                x.shape == shape and x.dtype == np.float64 and np.isfinite(x).all(),
                f"Invalid {key}.{name}",
            )


def initialize(base, variant):
    validate(base, "mlp")
    require(variant in VARIANTS, "Unknown variant")
    p = dict(base)
    if "layernorm" in variant:
        p["norm"] = {"scale": np.ones(133), "bias": np.zeros(133)}
    if "residual" in variant:
        u = np.sqrt(6 / (133 + WIDTH))
        p["down"] = {
            "kernel": np.random.default_rng(SEED).uniform(-u, u, (133, WIDTH)),
            "bias": np.zeros(WIDTH),
        }
        p["up"] = {"kernel": np.zeros((WIDTH, 8)), "bias": np.zeros(8)}
    validate(p, variant)
    return jax.tree.map(jnp.asarray, p)


def save(path: Path, params, variant):
    validate(params, variant)
    fields = {
        key + "." + attr: np.asarray(a) for key, layer in params.items() for attr, a in layer.items()
    }
    if path.exists():
        check = load_arrays(path)
        require(fields.keys() == check.keys(), "Stored parameter names changed")
        for key, v in fields.items():
            np.testing.assert_array_equal(check[key], v)
    else:
        save_arrays(path, **fields)
    return {"file": path.name, "sha256": sha(path), "variant": variant}


def load(folder, record):
    path = folder / record["file"]
    require(path.parent == folder and sha(path) == record["sha256"], "Weight file changed")
    params = {}
    for k, v in load_arrays(path).items():
        key, name = k.split(".")
        params.setdefault(key, {})[name] = v
    validate(params, record["variant"])
    return jax.tree.map(jnp.asarray, params)


class Network:
    def __init__(self):
        from torax._src.transport_model import qlknn_transport_model

        self.wrapper = qlknn_transport_model.get_model("", MODEL)
        self.model = m = self.wrapper._model
        cfg = m.config
        require(
            tuple(cfg.input_names) == FEATURES
            and tuple(cfg.target_names) == TARGETS
            and cfg.normalize_inputs
            and cfg.normalize_targets
            and cfg.network_config.activation == "tanh"
            and cfg.network_config.num_hiddens == 5
            and cfg.network_config.hidden_size == 133,
            "7_11 model layout changed",
        )
        self.init = jax.tree.map(lambda a: jnp.asarray(a[0], dtype=jnp.float64), m.params["params"])
        validate(self.init, "mlp")

    def targets(self, p, x):
        from fusion_surrogates.common import transforms

        stats = self.model.config.stats_data
        h = transforms.normalize(x, mean=stats.input_mean, stddev=stats.input_stddev)

        def dense(u, name):
            layer = p[name]
            return u @ layer["kernel"] + layer["bias"]

        for i in range(5):
            h = jnp.tanh(dense(h, f"Dense_{i}"))
        if "norm" in p:
            z = h - h.mean(-1, keepdims=True)
            h = z * jax.lax.rsqrt(jnp.mean(z * z, axis=-1, keepdims=True) + EPS)
            h = h * p["norm"]["scale"] + p["norm"]["bias"]
        y = dense(h, "Dense_5")
        if "down" in p:
            y = y + dense(jnp.tanh(dense(h, "down")), "up")
        return transforms.unnormalize(y, mean=stats.target_mean, stddev=stats.target_stddev)

    def modes(self, p, x):
        y = self.targets(p, x)
        return {
            self.wrapper._flux_name_map.get(name, name): self.model.get_flux_from_targets(y, name)
            for name in self.model.config.flux_map
        }

    def total(self, p, x):
        return combine(self.modes(p, x))


def combine(y):
    """Pre-smoothing Qi, Qe and electron particle flux in the actual TORAX configuration."""
    return jnp.concatenate(
        (
            y["qi_itg"] + y["qi_tem"],
            y["qe_itg"] + y["qe_tem"] + y["qe_etg"] / 3.0,
            y["pfe_itg"] + y["pfe_tem"],
        ),
        axis=-1,
    )


@contextmanager
def trainable(net):
    """Use the runtime copy's explicit nn_params hook. Never edit site-packages."""
    from torax._src.transport_model import qlknn_model_wrapper as q

    before = q.QLKNNModelWrapper.predict

    def predict(self, inputs, params=None):
        if params is None:
            return before(self, inputs)
        require(self.name == MODEL, "Expected only the pinned 7_11 model")
        return net.modes(params, inputs)

    q.QLKNNModelWrapper.predict = predict
    try:
        yield
    finally:
        q.QLKNNModelWrapper.predict = before
