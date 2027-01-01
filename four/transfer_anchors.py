"""Fit output-only calibration for the six single-file weight averages.

Only 18/20/22 MW states and references are used here. Neither the pretraining
nor the trajectory optimization is repeated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, output, read, save_arrays, seal, sha
from multistep.protocol import TRAIN, require

from . import power_anchors as prior
from .transfer_average import GROUPS, verified

PROTOCOL = ROOT / "four/TRANSFER_CALIBRATION.zh-CN.md"


def binding(root, key, env):
    require(key in GROUPS, "Unknown export")
    path = root / "weights" / (key + ".qlknn")
    spec = prior.plan(path, key, env)
    require(
        read(root / "weights/models.json")["models"][key]["native"] == spec["model"],
        "Native model mismatch",
    )
    return {
        **spec,
        "manifest": sha(root / "weights/models.json"),
        "experiment": sha(PROTOCOL),
        "script": sha(Path(__file__)),
    }


def check(root, key):
    d = root / "calibration" / key
    cfg = read(d / "setup.json")
    env = cfg["env"]
    require(env["backend"] == "cpu" and env["x64"], "Expected CPU float64")
    require(cfg == binding(root, key, env), "Wrong calibration settings")
    proof = prior.confirm(d, sha(d / "setup.json"), cfg["model"])
    require(proof == read(d / "fit.json"), "Changed training paths")
    return d / "anchors.npz"


def fit(base, key):
    from qlk711.stock import make_step

    verified(base)
    root = base / "transfer_average"
    path = root / "weights" / (key + ".qlknn")
    folder = output(root / "calibration" / key)
    with exclusive(folder):
        spec = binding(root, key, prior.device("cpu"))
        seal(folder / "setup.json", spec)
        sig = sha(folder / "setup.json")
        cfg = read(prior.CONFIG)
        step = make_step(path, 2.0, spec["tolerance"])
        for mw in TRAIN:
            first, advance = prior.init_train(step, mw)
            _, row = prior.trajectory(
                folder,
                sig,
                mw,
                prior.COUNT,
                first,
                advance,
                np.asarray(cfg["weight"]),
                np.asarray(cfg["scales"]),
            )
            require(row["complete"], "Incomplete training power retained")
            print("ANCHOR", key, mw, row["calls"], round(row["seconds"], 2), flush=True)
        anchor = folder / "anchors.npz"
        if not anchor.exists():
            values, _ = prior.make_constants(folder, sig, spec["model"])
            save_arrays(anchor, **values)
        seal(folder / "fit.json", prior.confirm(folder, sig, spec["model"]))
        check(root, key)
        print("COEFFICIENTS", key, prior.read_anchor(anchor)["fraction"].tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--key", choices=GROUPS, required=True)
    args = parser.parse_args()
    fit(args.base.resolve(), args.key)
