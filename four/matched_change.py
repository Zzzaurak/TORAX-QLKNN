"""Repeat the independent neural SBDF2 forecasts with an explicit stabilization change."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from multistep.files import exclusive, output, read, seal, sha
from multistep.protocol import require

from .boundary import patch
from .forecast import setup
from .matched import implementation, run_grid
from .mesh import make_step
from .physical_data import ALL
from .scenario import archived, load_catalog, prepare


def run(args):
    from qlk711.physics import session

    inputs = archived(args.old)
    select = {"original": inputs["original"]}
    dest = output(args.dest)
    with exclusive(dest), session(dest, "cpu") as (o, net, env), TemporaryDirectory(dir=dest) as tmp:
        params = load_catalog(net, select)["original"]
        engine, stepper = implementation(Path(tmp), o.j)
        sig = setup(
            select,
            args.cases,
            args.levels,
            env,
            dest,
            ("matched_change", "matched", "mesh", "forecast", "boundary", "scenario", "regimes"),
        )
        proofs = {}
        checks = {}
        for case in args.cases:
            cfg = read(args.reference / (case + "-2") / "transition.json")
            stop = cfg["since"]
            # Level 4 is a neural-only sensitivity check. The two actual Fortran
            # levels must agree on the change in stabilization used for all grids.
            for level in (1, 2):
                q = read(args.reference / f"{case}-{level}" / "transition.json")
                require(
                    q["since"] == stop and q["after"] == cfg["after"], "Differing integration regimes"
                )
            with patch() if case == "boundary" else nullcontext():
                default, pair, info = prepare(case, args.reference / (case + "-2"), sbdf=True)
                after = make_step(case, cfg["after"]["chi"], cfg["after"]["D"])
            seal(dest / (case + ".json"), dict(plan=sig, transition=cfg, **info))
            checks[case] = sha(dest / (case + ".json"))

            def advance(x, y, h):
                engine.step = default if float(x.t) < stop else after
                return stepper(engine.step, params, x, y, h)

            for level in args.levels:
                label = f"{case}_original_{level}"
                proofs[label] = run_grid(engine, advance, pair, level, label, dest, checks[case])
        seal(dest / "complete.json", dict(plan=sig, cases=checks, files=proofs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "reference", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    cli.add_argument("--levels", nargs="+", type=int, choices=(1, 2, 4), default=(1, 2))
    run(cli.parse_args())
