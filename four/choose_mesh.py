"""Choose the post-2 s stabilization once, solely on 20 MW training-case checks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    load_arrays,
    output,
    read,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.protocol import require

from .calibration import overlap

PARAMETERS = ((30, 15), (10, 5), (3, 1))


def choose(mesh, calibration, dest):
    fp = REF / "20MW/fine_all_steps.npz"
    verify_inputs([fp])
    original = load_arrays(fp)
    cfg = read(calibration / "setup.json")
    require(
        cfg["archive"] == sha(REF / "20MW/torax_states_2s.pkl") and cfg["start"] == 26,
        "Only the old 20 MW training case",
    )
    with mesh.open() as f:
        screening = {(int(r["chi"]), int(r["D"])): r for r in csv.DictReader(f)}
    scores = []
    proofs = {}
    for a, b in PARAMETERS:
        key = f"{a}-{b}-32"
        folder = calibration / key
        v = read(folder / "done.json")
        require(
            v["source"] == sha(calibration / "setup.json") and v["data"] == sha(folder / "physics.npz"),
            "Different calibration",
        )
        proofs[key] = sha(folder / "done.json")
        fields = screening[a, b]
        good = fields.get("pass_all") == "True" and v["complete"]
        objective = None
        matched = None
        if v["complete"]:
            z = load_arrays(folder / "physics.npz")
            np.testing.assert_array_equal(z["t_s"], np.linspace(26, 28, 33))
            common, errors = overlap(original, z["t_s"], original["volume_m3"][0], z["prediction"])
            common[0] = False
            matched = int(common.sum())
            require(matched >= 1 and common[-1], "No true common anchor")
            objective = float(np.mean(errors[common] ** 2))
        scores.append(
            dict(
                chi=a,
                D=b,
                screen=fields.get("peak"),
                completed=v["complete"],
                eligible=good,
                matches=matched,
                relative_mse=objective,
            )
        )
    valid = [r for r in scores if r["eligible"]]
    winner = min(valid, key=lambda r: (r["relative_mse"], r["chi"], r["D"])) if valid else scores[0]
    table(dest / "numerical_candidates.csv", scores)
    lock = dict(
        chi=winner["chi"],
        D=winner["D"],
        change_at=2.0,
        fallback=not valid,
        power_MW=20,
        protocol=sha(ROOT / "four/NUMERICS.zh-CN.md"),
        source=sha(Path(__file__)),
        calibration=proofs,
        reference=sha(fp),
        stability=sha(mesh),
        scores=sha(dest / "numerical_candidates.csv"),
    )
    seal(dest / "numerics.json", lock)
    print(winner)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path)
    cli.add_argument("interval", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    choose(args.mesh, args.interval, output(args.dest))
