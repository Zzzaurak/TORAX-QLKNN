"""Freeze the closure, replace only time integration for a controlled geometry comparison."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import require

from . import heat_location, matched, scenario
from .forecast import setup
from .location_nn import catalog
from .mesh import make_step
from .regimes import time_grid

CASES = ("jprofile", "circular")
PLACES = ("standard", "displaced")
DOC = ROOT / "four/GEOMETRY.zh-CN.md"
SOURCES = (
    "geometry_solver",
    "matched",
    "mesh",
    "forecast",
    "boundary",
    "scenario",
    "regimes",
    "heat_location",
    "location_nn",
    "transfer_average",
    "fit_export",
)


@contextmanager
def short_grids():
    """Use exactly the first four seconds of the recorded SBDF2 time grids."""
    original = matched.time_grid
    try:
        matched.time_grid = lambda level: heat_location.limits(level)[0]
        yield
    finally:
        matched.time_grid = original


def reference(base, case, place):
    require(case in CASES and place in PLACES, "Unplanned setting")
    if place == "standard":
        for j in (1, 2):
            d = base / "revised" / f"{case}-{j}"
            change = read(d / "transition.json")
            require(
                change["since"] == 2
                and change["before"] == {"chi": 30.0, "D": 15.0}
                and change["after"] == {"chi": 10.0, "D": 5.0}
                and sha(d / "transition.json") == read(d / "branch_done.json")["change"],
                "Incorrect reference stabilizer binding",
            )
            np.testing.assert_array_equal(read(d / "setup.json")["grid"], time_grid(j))
    else:
        d = base / "heat-location/physical" / (case + "-2")
        plan = heat_location.check_setup(d, case, 2)
        require(
            plan["change"] == 2.0 and plan["solver_after"] == [10.0, 5.0],
            "Unexpected stabilization",
        )
    return d


def compare_existing(base, root, case, lv, params):
    folder = base / "quad"
    label = f"{case}_original_{lv}"
    plan = read(folder / "plan.json")
    receipt = read(folder / "complete.json")
    fp = folder / (label + ".json")
    info = read(fp)
    require(
        receipt["plan"] == sha(folder / "plan.json")
        and plan["models"]["original"] == params
        and receipt["files"][label] == sha(fp)
        and info["complete"]
        and info["binding"] == receipt["cases"][case] == sha(folder / (case + ".json"))
        and info["data"] == sha(fp.with_suffix(".npz")),
        "Stale long simulation",
    )
    x = load_arrays(fp.with_suffix(".npz"))
    b = root / (label + ".json")
    q = read(b)
    res = {"complete": q["complete"], "long": sha(fp), "short": sha(b)}
    if q["complete"]:
        short = load_arrays(b.with_suffix(".npz"))
        n = len(short["internal_t"])
        np.testing.assert_array_equal(x["internal_t"][:n], short["internal_t"])
        gap = np.max(np.abs(short["internal_state"] / x["internal_state"][:n] - 1))
        res.update(steps=n - 1, gap=float(gap), same=bool(gap <= 1.0e-9))
    return res


def run(base, old, study, dest, case, place):
    from qlk711.physics import session

    inputs = reference(base, case, place)
    bank = catalog(base, study)
    if place == "standard":
        bank = {"original": scenario.archived(old)["original"], **bank}
    root = output(dest / place / case)
    with (
        exclusive(root),
        session(root, "cpu") as (o, net, env),
        TemporaryDirectory(dir=root) as tmp,
    ):
        engine, stepper = matched.implementation(Path(tmp), o.j)
        signature = setup(bank, [case], [1, 2], env, root, SOURCES)
        with heat_location.configured(scenario) if place == "displaced" else nullcontext():
            default, pair, info = scenario.prepare(case, inputs, sbdf=True)
            later = make_step(case, 10.0, 5.0)
        seal(
            root / (case + ".json"),
            dict(
                **info,
                place=place,
                plan=signature,
                protocol=sha(DOC),
                start=0,
                cut=2,
                stop=4,
                before=[30.0, 15.0],
                after=[10.0, 5.0],
            ),
        )
        binding = sha(root / (case + ".json"))
        checks = {}
        files = {}
        with short_grids():
            for name, params in scenario.load_catalog(net, bank).items():

                def advance(x, y, h, network=params):
                    engine.step = default if float(x.t) < 2 else later
                    return stepper(engine.step, network, x, y, h)

                for lv in (1, 2):
                    label = f"{case}_{name}_{lv}"
                    files[label] = matched.run_grid(
                        engine, advance, pair, lv, label, root, binding
                    )
                    if name == "original":
                        checks[label] = compare_existing(base, root, case, lv, bank[name][1])
                        print("REPLAY", checks[label], flush=True)
        seal(
            root / "complete.json",
            {"plan": signature, "cases": {case: binding}, "files": files, "replay": checks},
        )
        print(
            "SUMMARY",
            case,
            place,
            len(files),
            sum(not read(root / (k + ".json"))["complete"] for k in files),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "old", "study", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("place", choices=PLACES)
    a = cli.parse_args()
    run(a.base.resolve(), a.old.resolve(), a.study.resolve(), a.dest.resolve(), a.case, a.place)
