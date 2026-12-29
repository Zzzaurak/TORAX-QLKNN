"""One compiled graph for plans with different numbers of physical segments."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.protocol import CLIP, TIMES, require
from multistep.solver import advance, diagnostics, profiles

from .flux import loss_vector, subset
from .physics import Physics

MAX_SEGMENTS = 15


def padded(indices, resets, weights):
    n = len(indices)
    require(
        0 < n <= MAX_SEGMENTS and len(resets) == len(weights) == n and min(weights) > 0,
        "Invalid plan shape",
    )
    return (
        np.pad(indices, (0, MAX_SEGMENTS - n), constant_values=0),
        np.pad(resets, (0, MAX_SEGMENTS - n), constant_values=False),
        np.pad(weights, (0, MAX_SEGMENTS - n), constant_values=0.0),
    )


def unpack(raw, goals, cap):
    return diagnostics(jax.tree.map(lambda x: x[: len(goals)], raw), goals, cap)


def blank(pair, cap):
    s, _ = pair
    stat = s.solver_numeric_outputs
    zeros = lambda x: jnp.zeros((cap,), dtype=jnp.asarray(x).dtype)
    trace = (
        zeros(False),
        zeros(s.dt),
        zeros(stat.outer_solver_iterations),
        zeros(stat.inner_solver_iterations),
        zeros(stat.solver_error_state),
        zeros(stat.sawtooth_crash),
    )
    return pair, (jnp.bool_(True), s.t, profiles(s), trace)


class Simulator(Physics):
    def __init__(self, original, net, train, val, cap, dt=2.0):
        super().__init__(original, net, dt)
        self.bank()
        self.cap = cap
        self.train, self.val = jax.device_put((train, val))
        self.value = jax.jit(self.objective)
        self.gradient = jax.jit(jax.value_and_grad(self.objective, has_aux=True))
        self.point = jax.jit(lambda p, b: loss_vector(net, p, b))
        self.aux = jax.jit(jax.value_and_grad(self.local, has_aux=True))
        self.tx = optax.chain(optax.clip_by_global_norm(CLIP), optax.scale_by_adam())
        self.apply = jax.jit(self.update)
        self.draw_batch = jax.jit(subset)

    def arguments(self, mw, t0, plan, arm):
        bank, power, idx, resets, wt = self.window(mw, t0, plan)
        gains = np.where(t0 + 2 * (np.array(plan.indices) + 1) <= 20, arm.early_weight, 1.0)
        wt = wt * gains
        # The denominator is fixed in time: a larger early weight changes relative window importance.
        return (bank, power, *padded(idx, resets, wt), np.array([1.0, arm.te_weight, 1.0]))

    def objective(self, params, bank, power, indices, resets, weights, channels):
        frames, truth = bank
        provider = self.joint.power_provider(self.base, params, power)

        def restart(i):
            return self.structure.unflatten([x[i] for x in frames])

        def body(pair, inputs):
            i, reset, weight = inputs
            target = (i % len(TIMES) + 1) * 2.0

            def take(old):
                source = jax.lax.cond(reset, restart, lambda _: old, i)
                return advance(self.joint, self.step, provider, source, target, self.cap)

            pair, ev = jax.lax.cond(weight > 0, take, lambda x: blank(x, self.cap), pair)
            d = (ev[2] - truth[i + 1]) / self.scale
            fields = jnp.sum(d * d * self.weight[:, None], axis=0)
            return pair, (fields, ev)

        _, (fields, ev) = jax.lax.scan(body, restart(indices[0]), (indices, resets, weights))
        average = weights @ fields
        return (average @ channels) / jnp.sum(channels), (ev, average)

    def local(self, params, batch, factor):
        vec = loss_vector(self.net, params, batch)
        return factor * jnp.mean(vec), vec

    def update(self, p, opt, gt, gl, lr):
        grad = jax.tree.map(jnp.add, gt, gl)
        change, state = self.tx.update(grad, opt, p)
        updated = jax.tree.map(lambda x, d: x - lr * d, p, change)
        layer_norms = {k: optax.global_norm(g) for k, g in grad.items()}
        gnorm = optax.global_norm(grad)
        tnorm, lnorm = optax.global_norm(gt), optax.global_norm(gl)
        dot = sum(jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(gt), jax.tree.leaves(gl), strict=True))
        return updated, state, gnorm, tnorm, lnorm, dot, jnp.stack(list(layer_norms.values()))
