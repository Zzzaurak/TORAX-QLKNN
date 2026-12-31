"""Analytic forward derivatives for the fixed, normalized Gaussian particle correction.

Only the state is differentiated. This module is for inference or state sensitivities,
not for optimizing the sample locations, amplitudes or original parameters.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

if __package__:
    from . import particle_runtime as runtime
else:
    import particle_runtime as runtime


def prepare(head, *, matrix=False):
    import jax
    import jax.numpy as jnp

    scale = jnp.asarray(head["scales"])
    sigma2 = jnp.asarray(head["sigma"]) ** 2
    centers = jnp.asarray(head["centers"])
    pivot = jnp.asarray(np.mean(head["centers"], axis=0))
    c = (centers - pivot) / scale
    norm = jnp.sum(c * c, axis=-1)
    target = jnp.asarray(head["ratio"])
    gain = jnp.asarray(head["gain"])

    def summaries(x):
        if matrix:
            u = (x - pivot) / scale
            squared = jnp.sum(u * u, axis=-1, keepdims=True) + norm - 2 * (u @ c.T)
        else:
            squared = jnp.sum(((x[..., None, :] - centers) / scale) ** 2, axis=-1)
        w = jnp.exp(-0.5 * squared / sigma2)
        den = 0.1 + w.sum(axis=-1, keepdims=True)
        top = gain * (w @ target) / den
        return top, w, den

    @jax.custom_jvp
    def apply(x):
        return summaries(x)[0]

    @apply.defjvp
    def tangent(primals, tangents):
        (x,) = primals
        (dx,) = tangents
        y, w, den = summaries(x)
        # Differentiate the numerator and denominator together. Each face
        # depends on its own features; compute the 10 derivatives only once.
        a = w * (gain * target[:, 0] - y) / den
        u = (x - pivot) / scale
        grad = (a @ c - u * a.sum(axis=-1, keepdims=True)) / (sigma2 * scale)
        return y, jnp.sum(grad * dx, axis=-1, keepdims=True)

    return apply


@contextmanager
def with_torax(root, *, matrix=False):
    """Same fresh-process constraints and stock-model path as particle_runtime."""
    head = runtime.load(root)
    fast = prepare(head, matrix=matrix)
    default = runtime.correction

    def run(x, params, xp=np):
        if xp is np:
            return default(x, params, xp)
        return fast(x)

    runtime.correction = run
    try:
        with runtime.with_torax(root) as model:
            yield model
    finally:
        runtime.correction = default
