"""Run a trusted exported 7_11 .qlknn file with unmodified TORAX from the shared initial state.

This command is for reproduction of the archived ITER ramp. Future reference
values are read only for scoring. Each output file contains full-precision
profiles for a single power. All solver steps are saved alongside it.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import jax

from multistep.files import output, save_arrays, seal, sha, table, write
from multistep.protocol import TEST, TRAIN, VAL, require

from .audit import decompose
from .schemes import SCHEMES
from .stock import make_step, solve


def forecast(model, folder, scheme, powers):
    require(jax.config.x64_enabled, "Set JAX_ENABLE_X64=true")
    require(model.suffix == ".qlknn" and model.is_file(), "Supply one trusted native .qlknn file")
    require(
        version("torax") == "2.0.0" and version("fusion_surrogates") == "0.4.8",
        "Use the release environment",
    )
    require(len(set(powers)) == len(powers) > 0, "Expected distinct powers")
    dt, tol = SCHEMES[scheme]
    setup = folder / "setup.json"
    seal(
        setup,
        dict(
            weights=sha(model),
            scheme=scheme,
            dt=dt,
            tolerance=tol,
            backend=jax.default_backend(),
            powers=powers,
            profile_seconds=2,
            solver=sha(Path(__file__).with_name("stock.py")),
        ),
    )
    step = make_step(model, dt, tol)
    rows = []
    for mw in powers:
        pair, steps = solve(step, mw, 2.0)
        target = folder / f"profiles_{mw}.npz"
        save_arrays(target, **pair.arrays())
        row = dict(power=mw, **pair.score()[0], **decompose(pair)[0], internal=sum(map(len, steps)))
        rows.append(row)
        write(
            folder / f"profiles_{mw}.json",
            dict(settings=sha(setup), profiles=sha(target), metrics=row, accepted_dt_s=steps),
        )
        print(
            mw,
            scheme,
            "score",
            row["score"],
            "Te RMSE (keV)",
            row["te_keV"],
            "steps",
            row["internal"],
            flush=True,
        )
    table(folder / "by_power.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--scheme", choices=tuple(SCHEMES), default="main")
    cli.add_argument(
        "--powers", type=int, nargs="+", choices=sorted((*TRAIN, VAL, *TEST)), default=list(TEST)
    )
    args = cli.parse_args()
    forecast(args.model.resolve(), output(args.out), args.scheme, args.powers)
