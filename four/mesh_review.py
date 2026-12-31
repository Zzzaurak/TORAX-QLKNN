"""Compare only neural SBDF2 solutions, including one extra level with no Fortran counterpart."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, sha, write
from multistep.protocol import TIMES, require

from .freeze import dense_table
from .physical_data import ALL
from .regime_score import cases, pair_quality
from .regimes import time_grid


def grid(z, level, cell_volume, rho):
    times = time_grid(level)
    np.testing.assert_array_equal(times, z["internal_t"])
    np.testing.assert_array_equal(z["internal_t"][z["targets"]], TIMES)
    require(z["internal_state"].shape == (len(times), 25, 3), "Incorrect profile bank")
    return dict(
        t_s=times,
        internal_state=z["internal_state"],
        anchors=z["targets"],
        rho=rho,
        volume_m3=np.broadcast_to(cell_volume, (len(times), 25)),
    )


def review(reference, folders, dest):
    data = {}
    weights = set()
    tags = {"sbdf1": 1, "sbdf2": 2, "revised_sbdf1": 1, "revised_sbdf2": 2, "revised_sbdf4": 4}
    for folder in folders:
        for rec, z, sig in cases(folder):
            name, tag = rec["case"], rec["method"]
            require(
                tag in tags and rec["model"] == "original" and (name, tag) not in data, "Ambiguous run"
            )
            src = reference / (name + "-2")
            ini = src / "blocks/block_00000.npz"
            require(
                sig == sha(src / "setup.json") and read(ini.with_suffix(".json"))["data"] == sha(ini),
                "Changed physical initialization",
            )
            cell_volume = load_arrays(ini)["volume_m3"][0]
            rho = np.array(read(src / "geometry.json")["rho"])
            weights.add(rec["weight"])
            data[name, tag] = grid(z, tags[tag], cell_volume, rho) if z is not None else None
    require(len(weights) == 1 and len(data) == len(ALL) * len(tags), "Missing neural grids")
    checks = []
    scans = []
    for name in ALL:
        for run, low, high in (
            ("prior", "sbdf1", "sbdf2"),
            ("switch", "revised_sbdf1", "revised_sbdf2"),
            ("switch_fine", "revised_sbdf2", "revised_sbdf4"),
        ):
            a = data[name, low]
            b = data[name, high]
            if a is None or b is None:
                checks.append(dict(case=name, kind=run, complete=False))
                continue
            result, blocks = pair_quality(name, a, b)
            checks.append(dict(kind=run, complete=True, **result))
            scans.extend(dict(kind=run, **v) for v in blocks)
    dense_table(dest / "neural_grids.csv", checks)
    dense_table(dest / "neural_intervals.csv", scans)
    write(
        dest / "neural_checks.json",
        dict(
            inputs=[sha(d / "complete.json") for d in folders],
            weight=next(iter(weights)),
            summaries={k: sha(dest / (k + ".csv")) for k in ("neural_grids", "neural_intervals")},
            code=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("runs", type=Path, nargs="+")
    args = cli.parse_args()
    review(args.reference, args.runs, output(args.dest))
