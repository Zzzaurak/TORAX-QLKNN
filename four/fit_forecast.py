"""Evaluate all 40 paired models and the eight means using a single inference rule."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from multistep.files import EX, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import require

from . import native_profile, startup_shape
from .boundary import patch
from .fast import compile_path
from .fit_export import KEYS, verified
from .forecast import setup
from .physical_data import ALL
from .portion_results import weights
from .profile_cases import MATCHED, forecast
from .scenario import load_catalog, prepare, profiles

METHOD = "twice"
LIMITS = {METHOD: MATCHED[METHOD]}
SOURCES = (
    "fit_forecast",
    "fit_export",
    "fit_check",
    "fit_design",
    "profile_cases",
    "native_profile",
    "fast",
    "forecast",
    "scenario",
    "integrators",
    "startup_shape",
    "joint_steps",
    "boundary",
    "regimes",
)
DOC = ROOT / "four/MATCHED_FIT.zh-CN.md"
CASES = (*startup_shape.POWERS, *ALL)


def arguments(case, bank, means):
    require(
        case in CASES and LIMITS[METHOD] == {"start": 1 / 64, "cap": 1.0},
        "Unexpected test",
    )
    return {**bank, **means} if case in startup_shape.POWERS else means


def run(study, reference, case, backend):
    import jax

    from qlk711.physics import session

    bank, means, lock = verified(study)
    models = arguments(case, bank, means)
    folder = output(study / "forecast" / case)
    path = EX / "checks/training_windows.json"
    verify_inputs([path])
    cfg = read(path)
    scale = np.asarray(cfg["scales"])
    legacy = case in startup_shape.POWERS
    with exclusive(folder), session(folder, backend) as (o, net, env):
        sig = setup(models, [case], LIMITS, env, folder, SOURCES)
        if legacy:
            first, follow, w, info = startup_shape.context(o.j, case, None, cfg)
        else:
            step, pair, info = prepare(case, reference / (case + "-2"))
            first = profiles(pair[0])
            geo = pair[0].geometry
            w = weights(np.asarray(geo.rho_norm), np.diff(geo.volume_face)[None])[0]
            fn = compile_path(o.j)
        f = folder / (case + ".json")
        seal(
            f,
            {
                **info,
                "plan": sig,
                "models": lock,
                "protocol": sha(DOC),
                "weight": w.tolist(),
                "scale": scale.tolist(),
            },
        )
        proof = sha(f)
        records = {}
        for key, p in load_catalog(net, models).items():
            if legacy:
                tag, h = startup_shape.simulate(
                    folder, case, key, METHOD, first, follow(p), w, scale, proof
                )
            else:

                def call(start, tail, params=p):
                    return jax.device_get(
                        fn(step, params, pair, np.float64(start), np.float64(tail))
                    )

                tag, h = forecast(
                    folder, key, case, METHOD, proof, call, first, w, scale
                )
            records[tag] = h
        require(len(records) == len(models), "Duplicate prediction")
        seal(
            folder / "complete.json",
            {"plan": sig, "files": records, "cases": {case: proof}},
        )


def native(study, name, backend):
    verified(study)
    model = study / "export/weights" / (name + ".qlknn")
    dest = output(study / "native" / name)
    native_profile.run(model, dest, list(native_profile.POWERS), [128], backend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--reference", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--case", choices=CASES)
    group.add_argument("--native", choices=KEYS)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    a = parser.parse_args()
    if a.native:
        native(a.study.resolve(), a.native, a.backend)
    else:
        require(
            a.case not in ALL or a.reference is not None,
            "Supply the physical reference directory",
        )
        with patch() if a.case == "boundary" else nullcontext():
            run(a.study.resolve(), a.reference, a.case, a.backend)
