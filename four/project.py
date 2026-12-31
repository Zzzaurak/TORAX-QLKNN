"""Euclidean projection of an Adam displacement onto three first-order half spaces."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from multistep.protocol import require

from .balance import cosine

EPS = 2e-10


def project(gram, dots, length):
    """Return coefficients a such that d + Σ a_i g_i is the closest admissible direction.

    d = old - tentative. Solve the KKT conditions in normalized coordinates by
    enumerating at most eight active sets. Zero-gradient constraints are vacuous.
    """
    gram = np.asarray(gram, dtype=np.float64)
    dots = np.asarray(dots, dtype=np.float64)
    require(
        gram.shape == (3, 3)
        and dots.shape == (3,)
        and np.isfinite(gram).all()
        and np.isfinite(dots).all()
        and np.isfinite(length)
        and length > 0,
        "Projection arguments",
    )
    g = np.sqrt(np.maximum(0.0, np.diag(gram)))
    c = cosine(gram)
    c = 0.5 * (c + c.T)
    v = np.divide(dots, g * length, out=np.zeros_like(g), where=g > 0)
    require(
        np.linalg.eigvalsh(c).min() >= -1e-8 and np.max(abs(v)) <= 1.0 + 1e-8, "Invalid angle matrix"
    )
    active = np.flatnonzero(g > 0)
    choices = []
    for n in range(len(active) + 1):
        for s in combinations(active, n):
            coeff = np.zeros(3)
            a = list(s)
            if a:
                eq = c[np.ix_(a, a)]
                rhs = -v[a]
                coeff[a] = np.linalg.lstsq(eq, rhs, rcond=1e-12)[0]
                if np.min(coeff) < -EPS:
                    continue
            after = v + c @ coeff
            if after.min() < -EPS or (a and np.max(abs(after[a])) > EPS):
                continue
            changesq = coeff @ c @ coeff
            choices.append((float(max(0.0, changesq)), coeff))
    require(bool(choices), "Unresolved projection")
    cost, dual = min(choices, key=lambda z: z[0])
    require(0.0 <= cost <= 1.0 + 1e-7, "Not an orthogonal cone projection")
    weights = np.divide(dual * length, g, out=np.zeros_like(g), where=g > 0)
    ratio = np.sqrt(max(0.0, 1.0 - cost))
    return weights, ratio


def change():
    import jax
    import jax.numpy as jnp

    @jax.jit
    def apply(before, raw, jac, correction, multiplier):
        adjusted = jax.tree.map(lambda p, g: p - jnp.einsum("i,i...->...", correction, g[:3]), raw, jac)
        scaled = jax.tree.map(lambda a, b: a + (b - a) * multiplier, before, raw)
        return adjusted, scaled

    return apply
