"""Two active 2 s intervals with the same provider, backtracking and return format."""

import ctypes
import gc

import jax
import jax.numpy as jnp
import numpy as np

from multistep.protocol import require
from multistep.solver import advance, reference_values


def trim():
    free = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if free is not None:
        free(0)


def specialize(sim, trace=False):
    # Stage one requested initial pair only. The other 13 positions in the
    # interface for general K are padding with zero weight and no solver calls.
    def arguments(mw, t0, plan, arm):
        require(
            plan.indices == (0, 1)
            and plan.resets == (True, False)
            and plan.weights == (0.5, 0.5)
            and arm.early_weight == 1
            and arm.te_weight == 1,
            "Only the equally weighted two-step task is implemented",
        )
        i = t0 // 2
        ref = sim.refs[mw]
        pair = ref["states"][i], ref["posts"][i]
        require(
            float(pair[0].t) == t0 and i + 2 < len(ref["states"]),
            "Window outside training case",
        )
        truth = truths[mw][i + 1 : i + 3]
        actual = jax.device_put(pair)
        return (
            actual,
            np.float64(mw),
            np.array([t0 + 2.0, t0 + 4.0]),
            truth,
            np.ones(3, dtype=np.float64),
        )

    def objective(p, pair, mw, goals, truth, channels):
        provider = sim.joint.power_provider(sim.base, p, mw)

        def body(current, inputs):
            stop, target = inputs
            new, ev = advance(sim.joint, sim.step, provider, current, stop, sim.cap)
            diff = (ev[2] - target) / sim.scale
            val = jnp.sum(diff * diff * sim.weight[:, None], axis=0)
            return new, (ev, val)

        _, (ev, fields) = jax.lax.scan(body, pair, (goals, truth))
        avg = jnp.mean(fields, axis=0)
        return (avg @ channels) / jnp.sum(channels), (ev, avg)

    truths = {k: reference_values(z) for k, z in sim.refs.items()}
    sim.arguments = arguments

    @jax.jit
    def forward(p, pair, mw, goals, truth):
        def components(params):
            _, (evidence, avg) = objective(params, pair, mw, goals, truth, jnp.ones(3))
            return avg, evidence

        return jax.vjp(components, p, has_aux=True)

    @jax.jit
    def backward(pull, channels):
        return pull(channels / jnp.sum(channels))[0]

    cache = []

    def gradient(p, pair, mw, goals, truth, channels):
        # Per-window linearization is the same for the four channel combinations.
        # Reuse only when all argument objects are the very same instances.
        keys = (p, pair, mw, goals, truth)
        if not cache or not all(x is y for x, y in zip(cache[0], keys, strict=True)):
            cache.clear()
            if trace:
                print("LINEARIZE", int(mw), int(goals[0]), flush=True)
            values, pull, ev = forward(*keys)
            jax.block_until_ready((values, ev))
            cache.extend([keys, (values, pull, ev)])
            gc.collect()
            trim()
            if trace:
                print("PULLBACK", flush=True)
        avg, pull, ev = cache[1]
        return ((avg @ channels) / jnp.sum(channels), (ev, avg)), backward(
            pull, channels
        )

    sim.gradient = gradient

    del sim.data, sim.val, sim.validation
    gc.collect()
    jax.clear_caches()
    trim()
