"""Numerical acceptance on training powers, before optimization."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import jax
import numpy as np

from multistep.checks import compile_info, probe_plan, same_branch
from multistep.protocol import PROBES, Method, require
from multistep.regression import difference

from .rollout import unpack


def run(sim, initial, arm, mw, t, plan):
    args = sim.arguments(mw, t, plan, arm)
    (objective, (ev, _)), g = sim.gradient(initial, *args)
    goals = [t + 2 * (i + 1) for i in plan.indices]
    steps, pred = unpack(ev, goals, sim.cap)
    require(all(r["ok"] for r in steps) and np.isfinite(float(objective)), "Probe did not converge")
    require(
        all(a.dtype == np.float64 and np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(g)),
        "Invalid probe gradients",
    )
    return args, goals, steps, pred, float(objective), g


def shift(p, layer, idx, d):
    return {**p, layer: {**p[layer], "kernel": p[layer]["kernel"].at[idx].add(d)}}


def probe(sim, initial, arm):
    """Two-scale central differences in active output-family directions."""
    passed = {}
    records = []
    groups = {"ITG": [0, 1, 6], "TEM": [2, 3, 4], "ETG": [5]}
    if "down" in initial:
        groups["residual"] = [0, 1, 2, 3, 4, 5, 6]
    plan = probe_plan(arm.method)
    for mw, t in PROBES:
        args, goals, steps, _, loss, g = run(sim, initial, arm, mw, t, plan)
        for group, cols in groups.items():
            if group in passed:
                continue
            layer = "up" if group == "residual" else "Dense_5"
            grad = np.asarray(g[layer]["kernel"])
            peak = abs(grad[:, cols])
            i, j = map(int, np.unravel_index(peak.argmax(), peak.shape))
            idx = (i, cols[j])
            ad = float(grad[idx])
            if abs(ad) < 1e-10:
                continue
            ok = []
            for h in (1e-5, 1e-6, 1e-7, 1.0e-4):
                reasons = []
                fp = []
                for sign in (1, -1):
                    v, (ev, _) = sim.value(shift(initial, layer, idx, sign * h), *args)
                    check, _ = unpack(ev, goals, sim.cap)
                    reason = same_branch(steps, check)
                    if reason or not np.isfinite(float(v)):
                        reasons.append(reason or "non-finite")
                    fp.append(float(v))
                fd = (fp[0] - fp[1]) / (2 * h) if not reasons else None
                gap = abs(fd - ad) / max(abs(fd), abs(ad)) if fd is not None else None
                if gap is not None and gap < 0.05 and fd * ad > 0:
                    ok.append(gap)
                records.append(
                    dict(
                        family=group,
                        layer=layer,
                        ij=idx,
                        mw=mw,
                        start=t,
                        h=h,
                        loss=loss,
                        ad=ad,
                        fd=fd,
                        gap=gap,
                        changed=reasons,
                    )
                )
                if len(ok) >= 2:
                    break
            if len(ok) >= 2:
                passed[group] = max(ok)
        if passed.keys() == groups.keys():
            break
    return dict(
        verified=passed, records=records, plan=plan._asdict(), passed=passed.keys() == groups.keys()
    )


def identities(sim, p, arm, k, point):
    """Use identical masks, branch-shared first step and a single auxiliary gradient."""
    (local, _), gl = sim.aux(p, point, np.float64(arm.local))

    def observe(plan):
        _, _, steps, pred, loss, g = run(sim, p, arm, *PROBES[0], plan)
        return (np.asarray(loss + local), jax.tree.map(np.add, g, gl), pred), steps

    controls = {}
    report = {}
    for m in ("single", "multi"):
        a, sa = observe(Method(m, k).plan())
        b, sb = observe(Method("scheduled", k).plan((m == "single",) * (k - 1)))
        require(sa == sb, "Different branches at mask endpoint")
        report[m] = difference(a, b, rtol=0.0, atol=0.0)
        controls[m] = (a, sa)
    (a, sa), (b, sb) = controls["single"], controls["multi"]
    c, sc = observe(Method("equal", k).plan())
    require(same_branch(sc, sb + sa[1:]) is None, "Changed branches in averaged trajectory")
    report["equal_profiles"] = difference(c[2] / sim.scale, np.concatenate((b[2], a[2][1:])) / sim.scale)
    report["equal_full_gradient"] = difference(
        c[1], jax.tree.map(lambda x, y: (x + y) * 0.5, a[1], b[1])
    )
    report["equal_loss"] = difference(c[0], (a[0] + b[0]) * 0.5)
    return report


def local_check(sim, p, batch):
    (value, _), g = sim.aux(p, batch, np.float64(0.1))
    layer = "Dense_0"
    grad = np.asarray(g[layer]["kernel"])
    ij = tuple(map(int, np.unravel_index(abs(grad).argmax(), grad.shape)))
    ad = float(grad[ij])
    gaps = []
    for h in (1.0e-5, 1.0e-6):
        plus, minus = [
            float(sim.aux(shift(p, layer, ij, sign * h), batch, np.float64(0.1))[0][0])
            for sign in (1, -1)
        ]
        gaps.append(abs((plus - minus) / (2 * h) - ad) / max(abs(ad), 1e-12))
    require(abs(ad) > 1e-9 and max(gaps) < 1e-4, "Local derivative mismatch")
    return dict(layer=layer, ij=ij, loss=float(value), ad=ad, gaps=gaps)


def acceptance(experiment, first, report_path):
    from multistep.files import write

    exp = experiment
    sim, p, arm = exp.sim, exp.initial, exp.arm
    batch = exp.batch(0)
    record = {}
    if first:
        args = sim.arguments(*PROBES[0], probe_plan(arm.method), arm)
        for fn in ("gradient", "value"):
            print("COMPILING", arm.key, fn, flush=True)
            record[fn] = compile_info(getattr(sim, fn), p, *args)
            print("COMPILED", fn, record[fn], flush=True)
        record["point"] = local_check(sim, p, batch)
    t = perf_counter()
    record["derivatives"] = probe(sim, p, arm)
    write(report_path, record)
    require(record["derivatives"]["passed"], f"Check gradients for {arm.key}")
    if first and exp.phase == "matrix":
        record["identities"] = {k: identities(sim, p, arm, k, batch) for k in (2, 4, 8)}
    # A real second update from a reloaded optimizer, equal leaf by leaf.
    state, one = exp.step(exp.begin(), 0)
    with TemporaryDirectory(dir=exp.folder) as tmp:
        path = Path(tmp) / "resume.pkl"
        exp.store(path, state, [one], [{"update": 0}])
        resumed, history, _ = exp.reload(path)
        s0, r0 = exp.step(state, 1)
        s1, r1 = exp.step(resumed, len(history))
        require(r0["steps"] == r1["steps"] and r0["total"] == r1["total"], "Interrupted update changed")
        for a, b in zip(jax.tree.leaves(s0), jax.tree.leaves(s1), strict=True):
            np.testing.assert_array_equal(a, b)
    record.update(
        restart_equal=True,
        elapsed=perf_counter() - t,
        first_update_s=one["seconds"],
        second_update_s=r0["seconds"],
        backend_peak=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
        binding=exp.key,
        passed=True,
    )
    write(report_path, record)
    print("VERIFIED", arm.key, record["derivatives"]["verified"], record["second_update_s"], flush=True)
