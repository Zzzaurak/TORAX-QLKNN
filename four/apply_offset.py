"""Apply the 128-step training-power corrections to a completed four.native_profile run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, read, sha
from multistep.metrics import UNITS
from multistep.protocol import TIMES, require

from .native_profile import POWERS, STEPS, inputs
from .profile_offset import read_anchor, variants
from .startup_shape import check


def convert(anchor, z, weight, mw):
    check(z, STEPS[128])
    np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1.0e-8)
    require(
        weight.shape == (25,) and (weight >= 0).all() and (weight > 0).sum() == 16, "Scoring mask"
    )
    np.testing.assert_allclose(
        anchor["weight"], np.broadcast_to(weight[weight > 0], (41, 16)), rtol=1.0e-10, atol=1.0e-14
    )
    y = z["internal_state"][z["targets"]][:, weight > 0] / UNITS
    return variants(anchor["truth"], anchor["prediction"], anchor["weight"], y, mw)


def predict(model, folder, anchors, mw, target):
    anchor = read_anchor(anchors)
    setup = read(folder / "setup.json")
    env = setup.pop("env")
    require(
        mw in POWERS and mw in setup["powers"] and 128 in setup["counts"], "Missing 128-step path"
    )
    expected, cfg = inputs(model, setup["powers"], setup["counts"])
    require(
        setup == expected and setup["model"] == str(anchor["model"]) and env["x64"],
        "Mismatched weights or integration",
    )
    done = read(folder / "done.json")
    file = folder / f"{mw}_128.json"
    array = file.with_suffix(".npz")
    item = read(file)
    require(
        sha(folder / "setup.json") == done["setup"] == item["setup"]
        and done["files"][file.name] == sha(file)
        and item["complete"]
        and item["power"] == mw
        and item["nominal"] == 128
        and item["data"] == sha(array),
        "Changed prediction",
    )
    result = convert(anchor, load_arrays(array), np.asarray(cfg["weight"]), mw)
    require(all(v.min() > 0 for v in result.values()), "Nonpositive output. No file written")
    with target.open("xb") as f:
        np.savez_compressed(
            f,
            **result,
            t=TIMES,
            rho=anchor["rho"],
            model=anchor["model"],
            power=mw,
            anchor_sha=sha(anchors),
            source_sha=sha(array),
            units=np.array(["keV", "keV", "1e19 m^-3"]),
        )
    print("Saved", target, "for", mw, "MW, each profile", result["raw"].shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for q in ("model", "native_run", "anchors", "new_file"):
        cli.add_argument(q, type=Path)
    cli.add_argument("--power", required=True, choices=POWERS, type=int)
    args = cli.parse_args()
    predict(args.model, args.native_run, args.anchors, args.power, args.new_file)
