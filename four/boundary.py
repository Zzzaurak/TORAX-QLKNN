"""Match the low-current density boundary while retaining the 10.5 MA current ramp.

An additional frozen regime. All original nine runs and their bound source files are
unchanged. Only the two prescribed density fractions are replaced. The direct source
hash and all the new time series are recorded next to each result.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from multistep.files import output, seal, sha
from multistep.protocol import require

from .regimes import settings, time_grid


def times():
    # Exact nodes on both physical grids and all dyadic start caps. Also keep all knots
    # within 0.0625 s so that interpolation between prescribed times is negligible.
    return np.unique(np.concatenate((time_grid(2), np.arange(0.0, 80.0001, 1 / 32))))


def fraction(t, low, high):
    old = 3.0 + 7.5 * t / 80.0
    slow = 3.0 + 6 * t / 80.0
    return (low + (high - low) * t / 80.0) * (slow / old)


def forcing():
    t = times()
    data = []
    errors = []
    for low, high in ((0.1, 0.3), (0.3, 0.7)):
        v = fraction(t, low, high)
        data.append({str(float(x)): float(y) for x, y in zip(t, v, strict=True)})
        pts = (t[:-1] + t[1:]) * 0.5
        errors.append(float(np.max(abs(np.interp(pts, t, v) / fraction(pts, low, high) - 1))))
    return data, max(errors)


def alternate(config, case):
    require(case == "boundary", "Match densities only in the extra boundary control")
    c = settings(config, "control")
    p = c["profile_conditions"]
    s = c["pedestal"]["structure_model"]
    require(
        p["n_e_right_bc_is_f_GW"]
        and p["n_e_right_bc"] == {"0": 0.1, "80": 0.3}
        and s["n_e_top_is_f_GW"]
        and s["n_e_top"] == {"0": 0.3, "80": 0.7},
        "Boundary model changed",
    )
    (p["n_e_right_bc"], s["n_e_top"]), gap = forcing()
    require(gap < 1e-6, "Interpolation too coarse")
    return c


@contextmanager
def patch():
    from . import reference, scenario

    before = reference.settings, scenario.settings
    reference.settings = scenario.settings = alternate
    try:
        yield
    finally:
        reference.settings, scenario.settings = before


def run(args):
    from . import forecast, matched, reference

    dest = output(args.dest)
    arrays, gap = forcing()
    seal(
        dest / "intervention.json",
        dict(
            case="boundary",
            implementation=sha(Path(__file__)),
            density_target="current",
            current_target="control",
            error_midpoint=gap,
            fGW=arrays,
        ),
    )
    with patch():
        if args.stage == "reference":
            args.case = "boundary"
            reference.run_cli(args)
        else:
            args.cases = ["boundary"]
            if args.stage == "forecast":
                forecast.run(args)
            else:
                matched.run(args)


if __name__ == "__main__":
    from .forecast import arguments
    from .integrators import SCHEMES

    cli = argparse.ArgumentParser(description=__doc__)
    jobs = cli.add_subparsers(dest="stage", required=True)
    ref = jobs.add_parser("reference")
    ref.add_argument("dest", type=Path)
    ref.add_argument("--level", type=int, choices=(1, 2), required=True)
    ref.add_argument("--cores", type=int, required=True)
    ref.add_argument("--build", type=Path, required=True)
    ref.add_argument("--block", type=int, default=16)
    ref.add_argument("--stop", type=int)
    for name in ("forecast", "matched"):
        job = jobs.add_parser(name)
        arguments(job)
        if name == "forecast":
            job.add_argument(
                "--rules",
                nargs="+",
                choices=SCHEMES,
                default=("resolved", "short", "speed4", "double3"),
            )
            job.set_defaults(backend="cpu")
        else:
            job.add_argument("--levels", nargs="+", choices=(1, 2), type=int, default=(1, 2))
    run(cli.parse_args())
