"""Test a uniform post-startup step cap on held physical settings."""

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
from .fast import compile_path, expand
from .fixed_grid import check
from .forecast import file_label, setup
from .integrators import work
from .physical_data import ALL
from .scenario import load_catalog, prepare, profiles, selected

START = 1 / 32
LATER = {"two": 2.0, "one": 1.0, "half": 0.5}
METHODS = {name: {"start": START, "cap": v} for name, v in LATER.items()}
ROLES = ("reference", "primary")


def forecast(folder, name, case, method, signature, call, initial, weight, scale):
    """Persist an attempted solve only after all its arrays have been written."""
    tag = file_label(case, name, method)
    file = folder / (tag + ".npz")
    log = file.with_suffix(".json")
    meta = {"case": case, "key": name, "scheme": method, "binding": signature}
    if not log.exists():
        start = perf_counter()
        raw = call(START, LATER[method])
        elapsed = perf_counter() - start
        try:
            z = expand(initial, raw, weight, scale)
        except ArithmeticError as error:
            result = {"complete": False, "error": str(error)}
        else:
            save_arrays(file, **z)
            result = {"complete": True, "data": sha(file), **work(z)}
        seal(log, {**meta, "seconds": elapsed, **result})
    v = read(log)
    require(all(v[k] == value for k, value in meta.items()), "Stale time-grid forecast")
    if v["complete"]:
        require(v["data"] == sha(file), "Changed trajectory")
    print(tag, v.get("calls"), round(v["seconds"], 3), v.get("error", ""), flush=True)
    return tag, sha(log), load_arrays(file) if v["complete"] else None


def run(base, reference, dest, case, backend):
    import jax

    from qlk711.physics import session

    catalog = selected(base, ROLES)
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    with exclusive(dest), session(dest, backend) as (original, net, env):
        sources = (
            "cap_cases",
            "fast",
            "boundary",
            "fixed_grid",
            "forecast",
            "scenario",
            "integrators",
            "regimes",
        )
        sig = setup(catalog, [case], METHODS, env, dest, sources)
        params = load_catalog(net, catalog)
        step, pair, info = prepare(case, reference / (case + "-2"))
        initial = profiles(pair[0])
        geo = pair[0].geometry
        rho = np.asarray(geo.rho_norm)
        weights = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.90))
        weights = weights / weights.sum()
        inputs = dest / (case + ".json")
        seal(
            inputs,
            {
                **info,
                "plan": sig,
                "weight": weights.tolist(),
                "scale": scale.tolist(),
                "protocol": sha(ROOT / "four/CAP_CASES.zh-CN.md"),
            },
        )
        binding = sha(inputs)
        solve = compile_path(original.j)

        def runner(parameter):
            def apply(first, later):
                return jax.device_get(
                    solve(step, parameter, pair, np.float64(first), np.float64(later))
                )

            return apply

        files = {}
        for k, p in params.items():
            call = runner(p)
            before = None
            for method, cap in LATER.items():
                label, digest, data = forecast(
                    dest, k, case, method, binding, call, initial, weights, scale
                )
                files[label] = digest
                if method == "two":
                    before = data
                if before is not None and data is not None:
                    check(before, data, cap)
        seal(dest / "complete.json", {"plan": sig, "files": files, "cases": {case: binding}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "reference", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--case", choices=ALL, required=True)
    parser.add_argument("--backend", choices=("gpu", "cpu"), required=True)
    args = parser.parse_args()
    with patch() if args.case == "boundary" else nullcontext():
        run(args.base, args.reference, output(args.dest / args.case), args.case, args.backend)
