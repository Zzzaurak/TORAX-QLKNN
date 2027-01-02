"""Blind forecasts for six displaced-source combinations. Only t=0 is checked."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import EX, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import require

from . import profile_cases, response_nn, scenario
from .external_contrasts import NAMES
from .fast import compile_path
from .forecast import setup
from .heat_location import BACKGROUNDS, DOC, check_setup, configured
from .portion_results import weights

METHOD = "twice"
SOURCES = (
    "location_nn",
    "heat_location",
    "response_nn",
    "profile_cases",
    "native_profile",
    "pooled_grid",
    "transfer_average",
    "fit_export",
    "fast",
    "forecast",
    "scenario",
    "integrators",
    "startup_shape",
    "boundary",
    "regimes",
)


def catalog(base, study):
    bank = profile_cases.models(base)
    extras = response_nn.models(base, study)
    require(all(bank[k] == extras[k] for k in ("avgA", "avgD")), "Average controls changed")
    bank.update(extras)
    require(set(bank) == set(NAMES) and len(bank) == 18, "All prespecified models required")
    return {k: bank[k] for k in NAMES}


def run(base, study, home, case):
    import jax

    from qlk711.physics import session

    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    controls = catalog(base, study)
    src = home / "physical" / (case + "-2")
    plan = check_setup(src, case, 2)
    limits = {METHOD: profile_cases.MATCHED[METHOD]}
    require(limits[METHOD] == {"start": 1 / 64, "cap": 1.0}, "Unexpected step policy")
    folder = output(home / "forecast" / case)
    with exclusive(folder), session(folder, "cpu") as (o, net, env):
        sig = setup(controls, [case], limits, env, folder, SOURCES)
        with configured(scenario):
            step, pair, info = scenario.prepare(case, src)
        initial = scenario.profiles(pair[0])
        geo = pair[0].geometry
        w = weights(np.asarray(geo.rho_norm), np.diff(geo.volume_face)[None])[0]
        require(
            info["physical"] == plan["inputs"] and plan["protocol"] == sha(DOC),
            "Wrong displacement",
        )
        fp = folder / (case + ".json")
        seal(
            fp,
            dict(
                **info,
                plan=sig,
                protocol=sha(DOC),
                contract=sha(src / "contract.json"),
                weight=w.tolist(),
                scale=scale.tolist(),
            ),
        )
        proof = sha(fp)
        solve = compile_path(o.j)
        files = {}
        for key, p in scenario.load_catalog(net, controls).items():

            def execute(first, later, network=p):
                return jax.device_get(
                    solve(step, network, pair, np.float64(first), np.float64(later))
                )

            name, digest = profile_cases.forecast(
                folder, key, case, METHOD, proof, execute, initial, w, scale
            )
            files[name] = digest
        seal(folder / "complete.json", {"plan": sig, "files": files, "cases": {case: proof}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "study", "home"):
        cli.add_argument(key, type=Path)
    cli.add_argument("case", choices=BACKGROUNDS)
    a = cli.parse_args()
    run(a.base.resolve(), a.study.resolve(), a.home.resolve(), a.case)
