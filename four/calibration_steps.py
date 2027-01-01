"""Run extra training anchors at 64 and 256 startup steps, six fixed single networks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.metrics import UNITS
from multistep.protocol import TIMES, TRAIN, require

from . import power_anchors as a
from .native_profile import STEPS
from .transfer_anchors import binding
from .transfer_average import GROUPS, verified

COUNTS = (64, 256)
DOC = ROOT / "four/CALIBRATION_STEPS.zh-CN.md"


def plan(root, key, env):
    common = binding(root, key, env)
    require(common.pop("steps") == 128, "Base integration changed")
    return {
        **common,
        "counts": list(COUNTS),
        "implementation": sha(Path(__file__)),
        "design": sha(DOC),
    }


def checked(d, sig, power, n):
    require(power in TRAIN and n in COUNTS, "Training only")
    p = d / f"{power}_{n}.json"
    f = p.with_suffix(".npz")
    m = read(p)
    require(
        m["complete"]
        and m["power"] == power
        and m["nominal"] == n
        and m["setup"] == sig
        and m["data"] == sha(f),
        "Unmatched training power",
    )
    z = load_arrays(f)
    a.check(z, STEPS[n])
    np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1e-8)
    ref = REF / f"{power}MW/reference_2s.npz"
    verify_inputs([ref])
    rho = load_arrays(ref)["rho"]
    return z["internal_state"][z["targets"]][:, (rho >= 0.25) & (rho < 0.9)] / UNITS, sha(p)


def fit(base, key):
    from qlk711.stock import make_step

    verified(base)
    root = base / "transfer_average"
    folder = output(root / "calibration_steps" / key)
    model = root / "weights" / (key + ".qlknn")
    with exclusive(folder):
        spec = plan(root, key, a.device("cpu"))
        seal(folder / "setup.json", spec)
        sig = sha(folder / "setup.json")
        step = make_step(model, 2.0, spec["tolerance"])
        cfg = read(a.CONFIG)
        proof = {}
        for mw in TRAIN:
            first, advance = a.init_train(step, mw)
            for n in COUNTS:
                f, item = a.trajectory(
                    folder,
                    sig,
                    mw,
                    n,
                    first,
                    advance,
                    np.asarray(cfg["weight"]),
                    np.asarray(cfg["scales"]),
                )
                require(item["complete"], "Incomplete training path retained")
                _, proof[f.name] = checked(folder, sig, mw, n)
                print(
                    "TRAIN-STEP", key, mw, n, item["calls"], round(item["seconds"], 2), flush=True
                )
        require(sha(model) == spec["model"], "Native model changed")
        seal(folder / "done.json", {"setup": sig, "results": proof})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--key", choices=GROUPS, required=True)
    args = parser.parse_args()
    fit(args.base.resolve(), args.key)
