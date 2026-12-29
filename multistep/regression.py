"""Compare to the released functions on actual paired restarts, before optimization."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .files import write
from .protocol import PROBES, TRAIN, TRAIN_CAP, Method, require, starts
from .solver import Solver, diagnostics


def difference(first, second, *, rtol=1e-8, atol=1e-11) -> dict:
    """Check all float64 leaves, including small, zero and inactive gradients."""
    a, b = jax.device_get((first, second))
    require(jax.tree.structure(a) == jax.tree.structure(b), "Different pytrees")
    peak, squared, scale, size = 0.0, 0.0, 0.0, 0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        require(
            x.dtype == y.dtype == np.float64 and np.isfinite(x).all() and np.isfinite(y).all(),
            "Nonfinite or non-float64 value",
        )
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)
        peak = max(peak, float(np.max(np.abs(x - y))))
        squared += float(np.sum((x - y) ** 2))
        scale += float(np.sum(y**2))
        size += x.size
    return dict(count=size, max_abs=peak, relative_l2=(squared / max(scale, 1e-30)) ** 0.5)


def regression(solver: Solver, out: Path) -> dict:
    import paired_training as legacy

    start = perf_counter()
    original = solver.original
    jp = solver.joint
    windows = [w for mw in TRAIN for w in jp.make_windows(solver.refs[mw])]
    native_keys = starts(2, common=False)
    for (mw, t), window in zip(native_keys, windows, strict=True):
        ref = solver.refs[mw]
        require(int(window["power"]) == mw, "Wrong restart power")
        np.testing.assert_array_equal(window["times"], [t, t + 2, t + 4])
        for i in range(2):
            for name in ("states", "posts"):
                require(window[name][i] is ref[name][t // 2 + i], "Restart pair changed")
            np.testing.assert_array_equal(
                window["targets"][i], solver.data[1][TRAIN.index(mw) * 41 + t // 2 + i + 1]
            )
    x = solver.point[0]
    direct = solver.model.predict(x)
    expected = jnp.concatenate([direct[name] for name in original.q.OUTPUT_NAMES], axis=1)
    explicit = original.q.predict(solver.official, x, solver.model)
    report = dict(windows=len(windows), point=difference(explicit, expected, rtol=1e-11, atol=1e-13))
    print("REGRESSION", report, flush=True)
    write(out / "regression_progress.json", report)
    forward = original.make_forward(solver.base, solver.step)

    @jax.jit
    def native(state, post, target):
        s, _, n, ok, dt = jp.advance_to(solver.step, solver.base, state, post, target)
        return n, ok, dt, jp.get_profiles(s)

    # The unmodified provider at nominal power must see precisely the same MLP.
    comparisons = []
    for t in (0, 20, 40, 60, 76):
        w = windows[native_keys.index((20, t))]
        st, po, target = w["states"][0], w["posts"][0], w["times"][1]
        n, ok, dt, y = native(st, po, target)
        _, (n1, ok1, dt1, code, stop, y1) = forward(solver.official, w["power"], st, po, target)
        require(
            bool(ok & ok1) and int(n) == int(n1) and int(code) == 0 and abs(float(stop) - t - 2) < 1e-8,
            "Native and explicit providers did not both converge",
        )
        np.testing.assert_allclose(dt, dt1, rtol=1e-12, atol=1e-13)
        comparisons.append(
            dict(start_s=t, accepted=int(n), profiles=difference(y1 / solver.scale, y / solver.scale))
        )
    report["native_20MW"] = comparisons
    write(out / "regression_progress.json", report)
    print("NATIVE", len(comparisons), flush=True)

    funcs, *_ = legacy.create_functions(solver.base, solver.step, solver.scale, solver.weight, solver.model)
    power, t0 = PROBES[0]
    w = windows[native_keys.index((power, t0))]
    for mode in ("single", "multi"):
        before = perf_counter()
        (old, evidence), old_gradient = funcs[mode][1](solver.initial, w)
        counts, ok, dts = jax.device_get(evidence)
        require(bool(ok), "Released solver failed")
        print("ORIGINAL", mode, float(old), perf_counter() - before, flush=True)
        args = solver.window(power, t0, Method(mode, 2).plan())
        (new, raw), gradient = solver.gradient(solver.initial, *args)
        records, prediction = diagnostics(raw, [t0 + 2, t0 + 4], TRAIN_CAP)
        require(all(r["ok"] for r in records), "New solver failed")
        np.testing.assert_array_equal([r["accepted"] for r in records], counts)
        outputs = []
        for i in range(2):
            if not i or mode == "single":
                st, po = w["states"][i], w["posts"][i]
            (st, po), (_, good, dt, code, _, y) = forward(
                solver.initial, w["power"], st, po, w["times"][i + 1]
            )
            require(bool(good) and int(code) == 0, "Profile replay failed")
            np.testing.assert_allclose(dt, dts[i], rtol=0, atol=1e-10)
            np.testing.assert_allclose(records[i]["dt"], dts[i, : counts[i]], rtol=0, atol=1e-10)
            outputs.append(np.asarray(y))
        report[mode] = dict(
            power=power,
            start_s=t0,
            steps=records,
            loss=float(new),
            loss_error=difference(new, old),
            profiles=difference(prediction / solver.scale, np.stack(outputs) / solver.scale),
            gradient=difference(gradient, old_gradient),
        )
        print("MATCHED", mode, report[mode]["gradient"], flush=True)
        write(out / "regression_progress.json", report)
    report.update(passed=True, seconds=perf_counter() - start)
    return report
