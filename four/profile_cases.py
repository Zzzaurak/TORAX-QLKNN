"""Forecast refined startup caps with a shared or a newly computed 64-step control."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import require

from .boundary import patch
from .cap_cases import ROLES
from .fast import compile_path, expand
from .forecast import file_label, setup
from .native_profile import STEPS
from .physical_data import ALL
from .pooled_grid import pooled
from .portion_results import weights
from .scenario import load_catalog, prepare, profiles, selected
from .startup_shape import check

DOC = ROOT / "four/PROFILE_CASES.zh-CN.md"
CONTROLS = {
    "reference0": "cap_cases",
    "primary0": "cap_cases",
    "avgA": "pooled_grid",
    "avgD": "pooled_grid",
}
CAPS = {STEPS[n]: dict(start=2 / n, cap=1.0) for n in (128, 256)}
MATCHED = {STEPS[n]: dict(start=2 / n, cap=1.0) for n in STEPS}


def models(base):
    primary = selected(base, ROLES)
    lookup = {**primary, **pooled(base)}
    return {key: lookup[key] for key in CONTROLS}


def forecast(dest, key, case, method, binding, call, initial, w, scale):
    require(method in MATCHED, "Invalid refinement")
    name = file_label(case, key, method)
    record = dest / (name + ".json")
    data = record.with_suffix(".npz")
    meta = dict(case=case, key=key, scheme=method, binding=binding)
    if not record.exists():
        t = perf_counter()
        raw = call(MATCHED[method]["start"], MATCHED[method]["cap"])
        seconds = perf_counter() - t
        try:
            z = expand(initial, raw, w, scale)
        except ArithmeticError as exc:
            values = dict(complete=False, error=str(exc))
        else:
            work = check(z, method)
            save_arrays(data, **z)
            values = dict(complete=True, data=sha(data), **work)
        seal(record, dict(**meta, seconds=seconds, **values))
    item = read(record)
    require(all(item[k] == v for k, v in meta.items()), "Wrong linked model or schedule")
    if item["complete"]:
        require(item["data"] == sha(data), "Modified time path")
        vals = load_arrays(data)
        np.testing.assert_array_equal(initial, vals["internal_state"][0])
        require(all(item[k] == v for k, v in check(vals, method).items()), "Wrong step records")
    print(name, item.get("calls"), round(item["seconds"], 2), item.get("error", ""), flush=True)
    return name, sha(record)


def run(base, reference, case, backend, matched=False):
    import jax

    from qlk711.physics import session

    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    catalog = models(base)
    limits = MATCHED if matched else CAPS
    dest = output(base / ("profile_matched" if matched else "profile_cases") / case)
    with exclusive(dest), session(dest, backend) as (o, net, env):
        sources = (
            "profile_cases",
            "native_profile",
            "pooled_grid",
            "order_cases",
            "pooled_weights",
            "cap_cases",
            "fast",
            "forecast",
            "scenario",
            "integrators",
            "startup_shape",
            "boundary",
            "regimes",
        )
        plan = setup(catalog, [case], limits, env, dest, sources)
        step, pair, info = prepare(case, reference / (case + "-2"))
        initial = profiles(pair[0])
        geo = pair[0].geometry
        w = weights(np.asarray(geo.rho_norm), np.diff(geo.volume_face)[None])[0]
        f = dest / (case + ".json")
        seal(
            f, dict(**info, plan=plan, weight=w.tolist(), scale=scale.tolist(), protocol=sha(DOC))
        )
        proof = sha(f)
        solve = compile_path(o.j)
        files = {}
        for key, p in load_catalog(net, catalog).items():

            def call(first, later, network=p):
                return jax.device_get(
                    solve(step, network, pair, np.float64(first), np.float64(later))
                )

            for method in limits:
                label, digest = forecast(dest, key, case, method, proof, call, initial, w, scale)
                files[label] = digest
        seal(dest / "complete.json", dict(plan=plan, files=files, cases={case: proof}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "reference"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--case", choices=ALL, required=True)
    cli.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    cli.add_argument("--matched", action="store_true", help="Recompute all three caps together")
    args = cli.parse_args()
    with patch() if args.case == "boundary" else nullcontext():
        run(args.base, args.reference, args.case, args.backend, args.matched)
