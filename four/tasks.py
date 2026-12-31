"""Task-resolved derivatives on matched, differentiable TORAX windows."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from multistep.protocol import Method, require
from multistep.selection import validate_steps
from qlk711.protocol import Arm
from qlk711.rollout import unpack

from .balance import balance, cosine

TWO = Arm("two", Method("multi", 2))
PLAN = TWO.method.plan()


def restrict(gradients, gate):
    if gate is None:
        return gradients
    return {
        **gradients,
        "up": {
            "kernel": gradients["up"]["kernel"] * gate,
            "bias": gradients["up"]["bias"] * jnp.max(gate, axis=0),
        },
    }


@jax.jit
def matrices(g_avg, ge, gn, gl, gate):
    """One row per physical task, fourth row is the actual auxiliary gradient."""
    jac = jax.tree.map(lambda a, e, n, l: jnp.stack((3 * a - e - n, e, n, l)), g_avg, ge, gn, gl)
    jac = restrict(jac, gate)

    def gram(group):
        x = jnp.concatenate([v.reshape((4, -1)) for v in jax.tree.leaves(group)], axis=1)
        return x @ x.T

    shared = {k: jac[k] for k in [f"Dense_{i}" for i in range(5)]}
    return jac, gram(jac), gram(shared), gram(jac["Dense_4"])


@partial(jax.jit, static_argnames=("original",))
def combined(coef, jac, raw, gl, gate, *, original):
    if original:
        return restrict(raw, gate), restrict(gl, gate)
    gt = jax.tree.map(lambda x: jnp.einsum("a,a...->...", coef, x[:3]), jac)
    return gt, restrict(gl, gate)


@jax.jit
def displacement(p, after, jac):
    """Dot products against the actual proposed descent direction, including Adam momentum."""
    dt = jax.tree.map(lambda a, b: a - b, p, after)
    norms = jnp.sqrt(sum(jnp.vdot(x, x) for x in jax.tree.leaves(dt)))
    dots = sum(
        a.reshape((4, -1)) @ b.ravel()
        for a, b in zip(jax.tree.leaves(jac), jax.tree.leaves(dt), strict=True)
    )
    return dots, norms


def derivatives(sim, params, mw, origin, batch, gate=None, verify=False):
    args = sim.arguments(mw, origin, PLAN, TWO)
    (obj, (ev, loss)), mean = sim.gradient(params, *args)
    # Reuse the same executable and state. The weights only enter after the complete rollout.
    inputs = args[:-1]
    vec = np.eye(3, dtype=np.float64)
    (_, (_, l_e)), ge = sim.gradient(params, *inputs, vec[1])
    (_, (_, l_n)), gn = sim.gradient(params, *inputs, vec[2])
    (aux, fluxes), gl = sim.aux(params, batch, np.float64(0.1))
    jac, gram, shared, last = matrices(mean, ge, gn, gl, gate)
    g, h, z, values = np.asarray(gram), np.asarray(shared), np.asarray(last), np.asarray(loss)
    require(all(np.isfinite(v).all() for v in (g, h, z, values)), "Nonfinite task derivative")
    np.testing.assert_array_equal(values, l_e)
    np.testing.assert_array_equal(values, l_n)
    np.testing.assert_allclose(values.mean(), obj, rtol=1e-12, atol=1e-16)
    direct = None
    if verify:
        (_, (_, l_i)), gi = sim.gradient(params, *inputs, vec[0])
        np.testing.assert_array_equal(values, l_i)
        observed = restrict(gi, gate)
        direct = max(
            float(np.max(np.abs(np.asarray(a[0]) - np.asarray(b))))
            for a, b in zip(jax.tree.leaves(jac), jax.tree.leaves(observed), strict=True)
        )
        scale = float(np.sqrt(g[0, 0]))
        require(direct <= 1.0e-8 * scale + 1.0e-11, "Three-task derivative failed linearity")
    goals = [origin + 2, origin + 4]
    steps, _ = unpack(ev, goals, sim.cap)
    validate_steps(steps, goals, sim.cap)
    row = dict(
        power=mw,
        start=origin,
        loss=values.tolist(),
        objective=float(obj),
        auxiliary=float(aux),
        flux=np.asarray(fluxes).tolist(),
        steps=steps,
        full=g.tolist(),
        trunk=h.tolist(),
        last=z.tolist(),
        ti_reconstruction_gap=direct,
    )
    return row, (jac, mean, gl)


def update(sim, params, opt, gradients, row, gate, method, state, base, order):
    jac, mean, gl = gradients
    gram = np.asarray(row["full"])
    coef, nxt, transform = balance(
        method, state, gram, np.asarray(row["last"]), np.asarray(row["loss"]), base, order
    )
    original = method in ("mean", "heads", "shared", "sparse")
    gt, aux = combined(coef, jac, mean, gl, gate, original=original)
    updated, adam, norm, *_ = sim.apply(params, opt, gt, aux, np.float64(TWO.lr))
    dots, dn = displacement(params, updated, jac)
    dots = np.asarray(dots)
    norm = float(norm)
    dn = float(dn)
    require(np.isfinite(norm) and np.isfinite(dots).all() and 0 < dn < 1, "Nonfinite or null update")
    predicted = np.r_[coef, 1.0]
    np.testing.assert_allclose(
        norm, np.sqrt(max(0.0, predicted @ gram @ predicted)), rtol=1.0e-8, atol=1.0e-11
    )
    row.update(
        coef=coef.tolist(),
        transform=transform.tolist(),
        norm=norm,
        delta_norm=dn,
        descent_dots=dots.tolist(),
        actual_cos=(dots / np.maximum(dn * np.sqrt(np.maximum(0.0, np.diag(gram))), 1e-40)).tolist(),
        post_cos=cosine(transform @ gram[:3, :3] @ transform.T).tolist(),
    )
    return updated, adam, nxt
