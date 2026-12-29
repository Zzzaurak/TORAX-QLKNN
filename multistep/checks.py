"""Acceptance checks on training powers only, plus a timed 19 MW warm-up."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import jax
import numpy as np

from .files import write
from .fit import Experiment, restore, save_resume
from .protocol import PROBES, TRAIN_CAP, Method, require
from .regression import difference
from .solver import diagnostics


def compile_info(fn, *args) -> dict:
    before = perf_counter()
    lowered = fn.lower(*args)
    traced = perf_counter()
    compiled = lowered.compile()
    elapsed = perf_counter() - traced
    memory = compiled.memory_analysis()
    return dict(
        trace_s=traced - before,
        compile_or_cache_s=elapsed,
        temp_bytes=memory.temp_size_in_bytes,
        arguments_bytes=memory.argument_size_in_bytes,
        output_bytes=memory.output_size_in_bytes,
    )


def warmup(exp: Experiment) -> dict:
    import paired_training as legacy

    s = exp.solver
    p = s.initial
    batch = s.batch(exp.schedule["point"][0])
    start = time()
    aux = compile_info(s.aux, p, *batch)
    (loss, _), ga = s.aux(p, *batch)
    val, path = legacy.max_param(ga, ["net_gamma_max"])
    require(abs(val) > 1e-12 and all(g.dtype == np.float64 for g in jax.tree.leaves(ga)), "No gamma gradient")
    rows = []
    for h in (1e-4, 1e-5, 1e-6):
        plus, minus = (float(s.aux(legacy.perturb(p, path, sign * h), *batch)[0][0]) for sign in (1, -1))
        fd = (plus - minus) / (2 * h)
        rows.append(dict(h=h, ad=val, fd=fd, relative=legacy.agreement(val, fd)))
    require(sum(r["relative"] < 1e-4 for r in rows) >= 2, "Point gradient check failed")
    update = compile_info(s.apply, p, s.tx.init(p), ga, ga)
    ref = s.validation
    forecast = compile_info(s.forward, p, np.float64(19), (ref["states"][0], ref["posts"][0]))
    initial, _, _ = s.predict(p, ref)
    require(initial["complete"], "Initial 19 MW validation incomplete")
    result = dict(
        start=start,
        end=time(),
        auxiliary=aux,
        optimizer=update,
        inference=forecast,
        point=float(loss),
        gamma_param=path,
        gamma=rows,
        validation=dict(initial, update=0),
    )
    print("WARMUP", initial["score"], initial["seconds"], flush=True)
    return result


def same_branch(a: list, b: list) -> str | None:
    if len(a) != len(b) or not all(row["ok"] for row in b):
        return "incomplete or rejected interval"
    for left, right in zip(a, b, strict=True):
        for key in ("goal", "accepted", "outer", "inner", "codes", "sawtooth"):
            if left[key] != right[key]:
                return f"{key} changed at {left['goal']} s"
        if not np.allclose(left["dt"], right["dt"], rtol=0, atol=1e-10):
            return f"accepted dt changed at {left['goal']} s"
    return None


def probe_plan(method: Method):
    if method.mode == "scheduled":
        # At K=2 either possible draw is already a baseline. Longer probes
        # include both resets and retained predictions in the same window.
        return method.plan(tuple(i % 2 == 1 for i in range(method.k - 1)))
    return method.plan()


def finite_differences(exp: Experiment, method: Method, log: Path) -> dict:
    import paired_training as legacy

    solver = exp.solver
    params = solver.initial
    plan = probe_plan(method)
    evidence, passed = [], {}
    families = {f: [n for n in params if f in n] for f in ("itg", "tem", "etg")}
    for mw, t in PROBES:
        args = solver.window(mw, t, plan)
        goals = [t + 2 * (j + 1) for j in plan.indices]
        (loss, raw), grads = solver.gradient(params, *args)
        trace, _ = diagnostics(raw, goals, TRAIN_CAP)
        require(all(row["ok"] for row in trace) and np.isfinite(float(loss)), "Probe did not converge")
        require(
            all(g.dtype == np.float64 and np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads)),
            "Nonfinite or non-float64 trajectory derivative",
        )
        for family, names in families.items():
            if family in passed:
                continue
            ad, path = legacy.max_param(grads, names)
            if abs(ad) <= 1e-10:
                evidence.append(dict(power=mw, t0=t, family=family, inactive=True))
                continue
            good = []
            for h in (1e-4, 1e-5, 1e-6):
                diffs = []
                details = []
                reasons = []
                for sign in (1, -1):
                    value, data = solver.value(legacy.perturb(params, path, sign * h), *args)
                    perturbed, _ = diagnostics(data, goals, TRAIN_CAP)
                    change = same_branch(trace, perturbed)
                    if change:
                        reasons.append(f"{sign:+d}: {change}")
                    details.append(perturbed)
                    diffs.append(float(value))
                fd = (diffs[0] - diffs[1]) / (2 * h) if not reasons else None
                error = legacy.agreement(ad, fd) if fd is not None else None
                if fd is not None and fd * ad > 0 and error < 0.05:
                    good.append(error)
                evidence.append(
                    dict(
                        power=mw,
                        t0=t,
                        family=family,
                        param=path,
                        h=h,
                        loss=float(loss),
                        ad=ad,
                        fd=fd,
                        relative=error,
                        branch_changes=reasons,
                        base=trace,
                        positive=details[0],
                        negative=details[1],
                    )
                )
            if len(good) >= 2:
                passed[family] = dict(power=mw, t0=t, best=min(good), matching=len(good))
            write(log, dict(verified=passed, records=evidence, plan=plan._asdict()))
        print("DERIVATIVES", method.name, mw, t, passed, flush=True)
        if len(passed) == 3:
            break
    require(len(passed) == 3, f"Not all transport families verified for {method.name}")
    return dict(verified=passed, records=evidence, plan=plan._asdict())


def identities(exp: Experiment, k: int) -> dict:
    """Check profiles, loss and full pre-clipping gradients, including local loss."""
    s = exp.solver
    p = s.initial
    mw, t = PROBES[0]
    (aux, _), ga = s.aux(p, *s.batch(exp.schedule["point"][0]))

    def run(plan):
        (loss, raw), gt = s.gradient(p, *s.window(mw, t, plan))
        trace, pred = diagnostics(raw, [t + 2 * (i + 1) for i in plan.indices], TRAIN_CAP)
        require(all(row["ok"] for row in trace), "Failed identity check interval")
        return np.asarray(loss + aux), jax.tree.map(np.add, gt, ga), pred, trace

    controls, report = {}, {}
    for mode in ("single", "multi"):
        mask = (mode == "single",) * (k - 1)
        baseline = run(Method(mode, k).plan())
        sampled = run(Method("scheduled", k).plan(mask))
        require(baseline[-1] == sampled[-1], "Extreme mask changed solver diagnostics")
        report[mode] = difference(baseline[:-1], sampled[:-1], rtol=0, atol=0)
        controls[mode] = baseline
    u, v = controls["single"], controls["multi"]
    mixed = run(Method("equal", k).plan())
    expected = jax.tree.map(lambda a, b: (a + b) * 0.5, u[:2], v[:2])
    report["equal_loss"] = difference(mixed[0], expected[0])
    report["equal_full_gradient"] = difference(mixed[1], expected[1])
    report["equal_profiles"] = difference(mixed[2] / s.scale, np.concatenate((v[2], u[2][1:])) / s.scale)
    require(
        len(mixed[-1]) == 2 * k - 1 and same_branch(mixed[-1], v[3] + u[3][1:]) is None,
        "Equal-loss solver path changed",
    )
    return report


def restart_check(exp: Experiment, method: Method, initial_val: dict) -> dict:
    """Compare the second actual update with and without serialization, bit for bit."""
    state, row1 = exp.step(method, exp.initial_state(), 0)
    key = exp.key(method)
    with TemporaryDirectory(dir=exp.out) as tmp:
        path = Path(tmp) / "resume.pkl"
        save_resume(path, key, exp.rng, state, [row1], [initial_val])
        expected, r1 = exp.step(method, state, 1)
        reloaded, history, _ = restore(path, key, exp.rng)
        actual, r2 = exp.step(method, reloaded, len(history))
    np.testing.assert_equal(r1["steps"], r2["steps"])
    require(r1["total"] == r2["total"], "Restart changed objective")
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(a, b)
    source = exp.solver.original
    digest = source.verify_params(actual[0])
    require(digest != source.verify_params(exp.solver.initial), "Optimizer did not update weights")
    return dict(
        equal=True,
        cursor=1,
        parameters=digest,
        optimizer=source.treehash(actual[1]),
        seconds=[row1["seconds"], r1["seconds"], r2["seconds"]],
        internal=[sum(r["accepted"] for r in row["steps"]) for row in (row1, r1, r2)],
    )


def check_method(exp: Experiment, method: Method, initial: dict, out: Path) -> dict:
    start = time()
    print("CHECK", method.name, flush=True)
    args = exp.solver.window(*PROBES[0], probe_plan(method))
    compiled = {
        name: compile_info(getattr(exp.solver, name), exp.solver.initial, *args)
        for name in ("gradient", "value")
    }
    print("COMPILED", method.name, compiled, flush=True)
    checks = finite_differences(exp, method, out / f"{method.name}_progress.json")
    resume = restart_check(exp, method, initial)
    memory = jax.devices()[0].memory_stats() or {}
    peak = memory.get("peak_bytes_in_use")
    print("VERIFIED", method.name, resume["seconds"], "peak_bytes", peak, flush=True)
    return dict(
        method=method.name,
        started=start,
        finished=time(),
        compiled=compiled,
        derivatives=checks,
        resume=resume,
        process_peak_bytes=peak,
        passed=True,
    )
