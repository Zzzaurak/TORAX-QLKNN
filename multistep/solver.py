"""A differentiable segment scan over paired restarts and one uninterrupted evaluation.

The archived train_joint and trainable_qlknn modules enter only through runtime.isolated.
"""

from __future__ import annotations

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .files import EX, read
from .metrics import score
from .protocol import (
    CLIP,
    EVAL_CAP,
    FLUX,
    GAMMA,
    LR,
    TIMES,
    TRAIN,
    TRAIN_CAP,
    VAL,
    Plan,
    require,
)


def profiles(state):
    kinetic = state.core_profiles.kinetic
    return jnp.stack((kinetic.T_i.value, kinetic.T_e.value, kinetic.n_e.value), axis=-1)


def host_reference(joint, path):
    """Use the archival reader but keep the hundreds of tiny leaves per frame on the host."""
    with jax.default_device(jax.devices("cpu")[0]):
        ref = joint.load_reference(path)
        for field in ("states", "posts"):
            ref[field] = [jax.tree.map(np.asarray, frame) for frame in ref[field]]
    return ref


def reference_values(ref) -> np.ndarray:
    np.testing.assert_array_equal([float(s.t) for s in ref["states"]], TIMES)
    require(
        len(ref["posts"]) == len(TIMES) and all(p is not None for p in ref["posts"]),
        "Missing paired post-processing outputs",
    )

    def physical(state):
        k = state.core_profiles.kinetic
        return np.stack((k.T_i.value, k.T_e.value, k.n_e.value), axis=-1)

    return np.stack([physical(s) for s in ref["states"]])


def advance(joint, step, provider, pair, target, cap):
    """Same bounded stepping as train_joint.advance_to with per-step solver diagnostics."""

    def body(carry, _):
        (state, post), failed = carry
        active = (state.t < target - 1e-8) & ~failed

        def take(previous):
            s, p = previous
            return step(s, p, max_dt=target - s.t, runtime_params_overrides=provider)

        nxt, out = jax.lax.cond(active, take, lambda x: x, (state, post))
        status = nxt.solver_numeric_outputs
        bad = (status.solver_error_state != 0) | joint.step_function.has_any_step_error(
            nxt, out, provider.numerics.T_min_eV, bool(provider.time_step_calculator.allow_backtracking)
        )
        trace = (
            active,
            nxt.dt,
            status.outer_solver_iterations,
            status.inner_solver_iterations,
            status.solver_error_state,
            status.sawtooth_crash,
        )
        return ((nxt, out), failed | (active & bad)), trace

    (pair, failed), trace = jax.lax.scan(body, (pair, jnp.array(False)), None, length=cap)
    state, post = pair
    prediction = profiles(state)
    # TORAX uses -inf for "no pedestal transition" and NaN for missing q surfaces.
    # has_any_step_error handles the TORAX-specific NaN rules at each internal step.
    finite = jnp.all(jnp.isfinite(prediction)) & jnp.all(prediction > 0)
    ok = ~failed & finite & (jnp.abs(state.t - target) < 1e-8)
    return (state, post), (ok, state.t, prediction, trace)


def diagnostics(raw, goals, cap: int) -> tuple[list[dict], np.ndarray]:
    ok, ends, prediction, trace = jax.device_get(raw)
    active, dts, outer, inner, codes, crash = trace
    require(active.shape == (len(goals), cap), "Wrong number of supervised segments")
    records = []
    for i, goal in enumerate(goals):
        n = int(active[i].sum())
        dt = dts[i, :n]
        valid = (
            ok[i]
            and 1 <= n <= cap
            and active[i, :n].all()
            and abs(ends[i] - goal) < 1e-8
            and np.isfinite(dt).all()
            and (dt > 0).all()
            and abs(dt.sum() - 2) < 1e-8
            and (codes[i, :n] == 0).all()
            and np.isfinite(prediction[i]).all()
            and prediction[i].min() > 0
        )
        records.append(
            dict(
                goal=int(goal),
                stop=float(ends[i]) if np.isfinite(ends[i]) else None,
                accepted=n,
                ok=bool(valid),
                dt=[float(h) if np.isfinite(h) else None for h in dt],
                outer=outer[i, :n].tolist(),
                inner=inner[i, :n].tolist(),
                codes=codes[i, :n].tolist(),
                sawtooth=crash[i, :n].tolist(),
            )
        )
    return records, prediction


class Solver:
    """Compile by segment count. Reset masks and absolute times are dynamic inputs."""

    def __init__(self, original):
        self.original = original
        self.joint = joint = original.j
        self.model, self.official = original.q.load_model(EX / "weights/A")
        self.initial = original.load_params(EX / "weights/B.pkl")
        expected = read(EX / "checks/initialization.json")["weights"]["point"]["parameters"]
        require(original.verify_params(self.initial) == expected, "Incorrect B parameter tree")
        self.step = joint.build_step(EX / "configs/baseline.json")
        self.base = self.step.runtime_params_provider
        self.refs = {mw: host_reference(joint, EX / f"references/ref_train_{mw}.pkl") for mw in TRAIN}
        self.validation = host_reference(joint, EX / f"references/ref_val_{VAL}.pkl")
        require(
            all(r["power_MW"] == power for power, r in {**self.refs, VAL: self.validation}.items()),
            "Reference power changed",
        )
        with jax.default_device(jax.devices("cpu")[0]):
            scales = joint.training_scales(list(self.refs.values()))
        self.scale, self.weight = jax.device_put(jax.device_get(scales))
        rules = read(EX / "checks/training_windows.json")
        np.testing.assert_allclose(self.scale, rules["scales"], rtol=1e-12)
        np.testing.assert_allclose(self.weight, rules["weight"], rtol=1e-12)
        self.point = original.pointdata("train")
        self.point_val = original.pointdata("val")
        np.testing.assert_array_equal(self.point[3], self.point_val[3])
        # Stack individual array leaves, not TORAX dataclasses with scalar shape constraints.
        pairs = [(s, p) for r in self.refs.values() for s, p in zip(r["states"], r["posts"], strict=True)]
        self.structure = jax.tree.structure(pairs[0])
        flat = [self.structure.flatten_up_to(pair) for pair in pairs]
        bank = tuple(np.stack(column) for column in zip(*flat, strict=True))
        targets = np.concatenate([reference_values(r) for r in self.refs.values()])
        self.data = jax.device_put((bank, targets))
        self.value = jax.jit(self._loss)
        self.gradient = jax.jit(jax.value_and_grad(self._loss, has_aux=True))
        self.forward = jax.jit(self._free)
        self.aux = jax.jit(jax.value_and_grad(self._point_loss, has_aux=True))
        self.point_score = jax.jit(self._point_loss)
        self.tx = optax.chain(
            optax.clip_by_global_norm(CLIP), optax.adam(learning_rate=LR, b1=0.9, b2=0.999, eps=1e-8)
        )
        self.apply = jax.jit(self._apply)

    def window(self, power: int, t0: int, plan: Plan):
        require(
            power in TRAIN and t0 in TIMES and t0 + 2 * (1 + max(plan.indices)) <= 80,
            "Window outside a training trajectory",
        )
        start = TRAIN.index(power) * len(TIMES) + t0 // 2
        indices = start + np.asarray(plan.indices, dtype=np.int32)
        return (self.data, np.float64(power), indices, np.array(plan.resets), np.array(plan.weights))

    def _loss(self, params, data, power, indices, resets, weights):
        bank, targets = data
        provider = self.joint.power_provider(self.base, params, power)

        def restart(index):
            return self.structure.unflatten([column[index] for column in bank])

        def segment(pair, args):
            index, reset = args
            source = jax.lax.cond(reset, restart, lambda _: pair, index)
            target = (index % len(TIMES) + 1) * 2.0
            pair, evidence = advance(self.joint, self.step, provider, source, target, TRAIN_CAP)
            err = (evidence[2] - targets[index + 1]) / self.scale
            return pair, (jnp.sum(err**2 * self.weight[:, None]) / 3, evidence)

        _, (losses, evidence) = jax.lax.scan(segment, restart(indices[0]), (indices, resets))
        return jnp.sum(losses * weights), evidence

    def _point_loss(self, params, x, y, mask, scales):
        flux, gamma = self.original.q.point_loss(params, x, y, mask, scales, self.model)
        return FLUX * flux + GAMMA * gamma, (flux, gamma)

    def batch(self, rows):
        return tuple(field[rows] for field in self.point[:3]) + (self.point[3],)

    def _apply(self, params, state, trajectory, local):
        combined = jax.tree.map(jnp.add, trajectory, local)
        updates, state = self.tx.update(combined, state, params)
        norms = {name: optax.global_norm(g) for name, g in combined.items()}
        traj_norms = {name: optax.global_norm(g) for name, g in trajectory.items()}
        return optax.apply_updates(params, updates), state, optax.global_norm(combined), norms, traj_norms

    def _free(self, params, power, initial):
        provider = self.joint.power_provider(self.base, params, power)

        def segment(pair, target):
            return advance(self.joint, self.step, provider, pair, target, EVAL_CAP)

        # The only inputs to inference are the parameters, power and initial pair.
        return jax.lax.scan(segment, initial, jnp.asarray(TIMES[1:], dtype=jnp.float64))[1]

    def predict(self, params, ref) -> tuple[dict, np.ndarray, np.ndarray]:
        power = int(ref["power_MW"])
        initial = (ref["states"][0], ref["posts"][0])
        truth = reference_values(ref)
        start = perf_counter()
        raw = jax.block_until_ready(self.forward(params, np.float64(power), initial))
        seconds = perf_counter() - start
        steps, pred = diagnostics(raw, TIMES[1:], EVAL_CAP)
        n = next((i for i, row in enumerate(steps) if not row["ok"]), len(steps))
        complete = n == 40
        metrics = (
            score(pred - truth[1:], np.asarray(self.scale), np.asarray(self.weight))[0] if complete else {}
        )
        info = dict(
            power=power,
            complete=complete,
            end_s=2 * n,
            seconds=seconds,
            steps=steps[: n + 1],
            score=metrics.get("score"),
            metrics=metrics,
        )
        return info, np.concatenate((truth[:1], pred[:n])), truth
