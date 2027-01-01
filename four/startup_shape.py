"""Matched startup schedules for fixed 7_11 weights. No targets enter step choice."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    REF,
    ROOT,
    exclusive,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import TEST, VAL, require

from .boundary import patch
from .forecast import adapter, as_state, file_label, one_step, setup
from .integrators import TOL, controller, work
from .joint_steps import stepper
from .scenario import load_catalog, prepare, selected

POWERS = tuple(map(str, (VAL, *TEST)))
PHYSICAL = ("control", "current", "boundary", "circular", "jprofile")
ROLES = ("reference", "primary")
PROTOCOL = ROOT / "four/STARTUP_SHAPE.zh-CN.md"

SEGMENTS = {
    "uniform": ((2.0, 1 / 32),),
    "early": ((0.25, 1 / 128), (0.5, 1 / 32), (2.0, 1 / 16)),
    "late": ((1.5, 1 / 16), (1.75, 1 / 32), (2.0, 1 / 128)),
    "twice": ((2.0, 1 / 64),),
    "fourfold": ((2.0, 1 / 128),),
}


@dataclass(frozen=True)
class Startup:
    name: str
    family = "fixed"

    def initial(self):
        return self.fixed(0.0)

    def fixed(self, t):
        for end, cap in SEGMENTS[self.name]:
            if t < end - TOL:
                return min(cap, end - t)
        return 1.0


def schedules(case):
    require(case in POWERS + PHYSICAL, "Unknown input")
    keep = tuple(SEGMENTS) if case in POWERS else ("uniform", "early", "late")
    return {k: {"phases": [list(p) for p in SEGMENTS[k]], "after": 1.0} for k in keep}


def check(z, name):
    t = z["internal_t"]
    calls = z["calls"]
    require(
        t[0] == 0 and len(calls) + 1 == len(t) and (np.diff(t) > 0).all(),
        "Invalid path",
    )
    np.testing.assert_allclose(calls[:, 0], t[:-1], atol=TOL, rtol=0)
    np.testing.assert_allclose(calls[:, 1], t[1:], atol=TOL, rtol=0)
    for end, _ in SEGMENTS[name]:
        require(np.min(abs(t - end)) < TOL, "Missed phase boundary")
    rule = Startup(name)
    ends = (np.floor((t[:-1] + TOL) / 2) + 1) * 2
    expected = np.minimum(ends - t[:-1], [rule.fixed(x) for x in t[:-1]])
    np.testing.assert_allclose(calls[:, 2], expected, atol=TOL, rtol=0)
    require(np.all(np.diff(t) <= expected + TOL), "Startup step exceeded cap")
    return work(z)


def power_file(case):
    require(case in POWERS, "Unknown legacy power")
    if int(case) == VAL:
        return EX / f"references/ref_val_{case}.pkl"
    return REF / f"{case}MW/torax_states_2s.pkl"


def context(joint, case, reference, config):
    if case in POWERS:
        from types import SimpleNamespace

        from multistep.solver import host_reference
        from qlk711.config import configuration

        # Only stage the requested restart for an inference-only batch.
        fp = power_file(case)
        verify_inputs([fp])
        prior = host_reference(joint, fp)
        require(prior["power_MW"] == int(case), "Unexpected startup input")
        init = as_state((prior["states"][0], prior["posts"][0]))
        step = joint.experimental.make_step_fn(configuration(2.0, 1.0e-5))
        base = step.runtime_params_provider
        base(0.0)
        fn = stepper(SimpleNamespace(joint=joint, step=step, base=base))
        info = {"power": int(case), "check": sha(fp)}
        return init, lambda p: fn(p, int(case)), np.asarray(config["weight"]), info

    step, pair, info = prepare(case, reference / (case + "-2"))
    geo = pair[0].geometry
    rho = np.asarray(geo.rho_norm)
    w = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.90))
    fn = one_step(joint)
    return as_state(pair), lambda p: adapter(fn, step, p), w / w.sum(), info


def simulate(dest, case, key, name, initial, advance, weight, scale, proof):
    label = file_label(case, key, name)
    stamp = dest / (label + ".json")
    fp = dest / (label + ".npz")
    meta = {"case": case, "key": key, "scheme": name, "binding": proof}
    if not stamp.exists():
        start = perf_counter()
        try:
            z = controller(initial, advance, Startup(name), weight, scale)
        except (ArithmeticError, ValueError) as exc:
            seal(
                stamp,
                {
                    **meta,
                    "complete": False,
                    "error": str(exc),
                    "seconds": perf_counter() - start,
                },
            )
        else:
            duration = perf_counter() - start
            stats = check(z, name)
            save_arrays(fp, **z)
            seal(
                stamp,
                {
                    **meta,
                    **stats,
                    "seconds": duration,
                    "complete": True,
                    "data": sha(fp),
                },
            )
    rec = read(stamp)
    require(all(rec[k] == v for k, v in meta.items()), "Stale startup schedule")
    require(not rec["complete"] or sha(fp) == rec["data"], "Changed forecast")
    print(
        label,
        rec.get("calls"),
        round(rec["seconds"], 3),
        rec.get("error", ""),
        flush=True,
    )
    return label, sha(stamp)


def run(base, reference, dest, case, backend):
    from qlk711.physics import session

    catalog = selected(base, ROLES)
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    config = read(cfg)
    scale = np.asarray(config["scales"])
    with exclusive(dest), session(dest, backend) as (original, net, env):
        sources = (
            "startup_shape",
            "joint_steps",
            "forecast",
            "scenario",
            "boundary",
            "regimes",
            "integrators",
        )
        plan = setup(catalog, [case], schedules(case), env, dest, sources)
        start, follow, w, details = context(original.j, case, reference, config)
        inputs = dest / (case + ".json")
        seal(
            inputs,
            {
                **details,
                "plan": plan,
                "weight": w.tolist(),
                "scale": scale.tolist(),
                "protocol": sha(PROTOCOL),
            },
        )
        proof = sha(inputs)
        files = {}
        for key, p in load_catalog(net, catalog).items():
            advance = follow(p)
            for method in schedules(case):
                label, digest = simulate(
                    dest, case, key, method, start, advance, w, scale, proof
                )
                files[label] = digest
        seal(
            dest / "complete.json",
            {"plan": plan, "files": files, "cases": {case: proof}},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "reference", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--case", choices=POWERS + PHYSICAL, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    with patch() if args.case == "boundary" else nullcontext():
        run(
            args.base,
            args.reference,
            output(args.dest / args.case),
            args.case,
            args.backend,
        )
