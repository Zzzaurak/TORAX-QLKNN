"""Apply training-only corrections to a verified, cap-matched single forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, read, sha
from multistep.metrics import UNITS
from multistep.protocol import TIMES, require

from . import native_profile, predict_caps
from .later_calibration import DOC
from .profile_offset import fraction, variants
from .single_clock import LATER


def controls(model_sha, env, proof, seconds):
    """Select the anchor by weight bytes and cap. No target score enters the choice."""
    require(
        proof["env"] == env and env["x64"] and proof["protocol"] == sha(DOC),
        "Use the same double-precision device and software as the training runs",
    )
    names = [k for k, v in proof["models"].items() if v["weight"] == model_sha]
    require(len(names) == 1 and seconds in LATER.values(), "Unknown or ambiguous weight or cap")
    cap = next(k for k, v in LATER.items() if v == seconds)
    return names[0], cap


def predict(model, run, results, dest):
    record = read(run / "verified.json")
    spec = read(run / "setup.json")
    power = record["power_MW"]
    seconds = record["later_seconds"]
    env = spec["env"]
    require(
        power in native_profile.POWERS
        and record["anchor"] is None
        and env["backend"] == record["backend"],
        "Expected an uncorrected evaluation forecast",
    )
    expected, cfg = native_profile.inputs(model, [power], [128])
    expected.update(cap=seconds, env=env)
    for k in ("predict_caps", "paired_clock_scores", "power_anchors"):
        path = f"four/{k}.py"
        expected["code"][path] = sha(ROOT / path)
    path = run / "trajectory.npz"
    require(
        expected == spec
        and spec["model"] == record["weight"]
        and all(sha(run / f) == record["outputs"][f] for f in ("setup.json", "trajectory.npz")),
        "Changed prediction, solver or weights",
    )
    proof = read(results / "proof.json")
    name, cap = controls(spec["model"], env, proof, seconds)
    source = results / "profiles.npz"
    require(sha(source) == proof["files"][source.name], "Anchor archive changed")
    z = load_arrays(path)
    predict_caps.check(z, seconds)
    keep = np.asarray(cfg["weight"]) > 0
    y = z["internal_state"][z["targets"]][:, keep] / UNITS
    # The archive also contains held profiles for the independent audit. Open only training data.
    with np.load(source, allow_pickle=False) as data:
        rho = data["rho"]
        w = data["w"]
        target = data["train"]
        fitted = data[f"train_{name}_{cap}"]
    require(
        rho.shape == (16,) and np.all(np.diff(rho) > 0) and 0.25 <= rho[0] < rho[-1] < 0.9,
        "Invalid radius grid",
    )
    np.testing.assert_allclose(
        w, np.broadcast_to(np.asarray(cfg["weight"])[keep], (41, 16)), atol=1e-13, rtol=1e-10
    )
    values = variants(target, fitted, w, y, power)
    require(all(v.min() > 0 for v in values.values()), "Nonpositive correction")
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            **values,
            t=TIMES,
            rho=rho,
            model=spec["model"],
            power=power,
            later_seconds=seconds,
            fraction=fraction(target, fitted, w),
            archive=proof["files"][source.name],
            forecast=record["outputs"][path.name],
            units=np.array(["keV", "keV", "1e19 m^-3"]),
        )
    print("Saved", name, power, "MW", seconds, "s", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "run", "results", "dest"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    predict(args.model, args.run, args.results, args.dest)
