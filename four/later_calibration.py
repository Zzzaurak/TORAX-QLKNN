"""Train-only anchor predictions at each later cap, with the same native model as scoring."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.metrics import UNITS
from multistep.protocol import TRAIN, require

from . import power_anchors as base
from .integrators import Scheme, controller
from .native_profile import device
from .predict_caps import check
from .single_clock import LATER
from .single_clock_scores import MODELS

DOC = ROOT / "four/LATER_CALIBRATION.zh-CN.md"


def parameters(model, key, env):
    require(key in MODELS and model.suffix == ".qlknn", "Expected a native network")
    header = base.plan(model, key, env)
    require(header.pop("cap") == 1.0 and header["steps"] == 128, "Changed startup")
    return {
        **header,
        "later": LATER,
        "protocol": sha(DOC),
        "additional": {
            k: sha(ROOT / "four" / (k + ".py"))
            for k in ("later_calibration", "single_clock", "predict_caps", "single_clock_scores")
        },
    }


def entry(folder, stamp, power, key):
    require(
        power in TRAIN and key in LATER,
        "Only specified training powers and limits may enter a fit",
    )
    file = folder / f"{power}_{key}.json"
    info = read(file)
    require(
        info["stamp"] == stamp and info["power"] == power and info["cap"] == key, "Stale path"
    )
    y = None
    if info["complete"]:
        path = file.with_suffix(".npz")
        require(sha(path) == info["data"], "Training values have changed")
        z = load_arrays(path)
        check(z, LATER[key])
        truth, w, rho, _ = base.truth(power)
        keep = np.array(read(base.CONFIG)["weight"]) > 0
        y = z["internal_state"][z["targets"]][:, keep] / UNITS
        np.testing.assert_array_equal(y[0], truth[0])
        np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=0, atol=1.0e-12)
        require(
            y.shape == truth.shape == (41, 16, 3) and len(rho) == 16, "Different training grid"
        )
    return y, info, sha(file)


def inspect(folder, model, key):
    plan = read(folder / "setup.json")
    done = read(folder / "done.json")
    env = plan["env"]
    require(
        parameters(model, key, env) == plan
        and env["x64"]
        and done["setup"] == sha(folder / "setup.json"),
        "Input mismatch",
    )
    rows = {}
    files = {}
    for power in TRAIN:
        for cap in LATER:
            y, _, h = entry(folder, done["setup"], power, cap)
            rows[power, cap] = y
            files[f"{power}_{cap}.json"] = h
    require(
        files == done["files"] and sum(t is None for t in rows.values()) == done["failed"],
        "Incomplete group",
    )
    return rows, env


def fit(model, key, folder, backend):
    from qlk711.stock import make_step

    spec = parameters(model, key, device(backend))
    cfg = read(base.CONFIG)
    seal(folder / "setup.json", spec)
    sig = sha(folder / "setup.json")
    count = 0
    files = {}
    step = make_step(model, 2.0, spec["tolerance"])
    for power in TRAIN:
        initial, advance = base.init_train(step, power)
        for tag, limit in LATER.items():
            file = folder / f"{power}_{tag}.json"
            if not file.exists():
                row = {"stamp": sig, "power": power, "cap": tag}
                begin = perf_counter()
                try:
                    z = controller(
                        initial,
                        advance,
                        Scheme("fixed", 1 / 64, limit),
                        np.array(cfg["weight"]),
                        np.array(cfg["scales"]),
                    )
                except (ValueError, ArithmeticError) as err:
                    row.update(complete=False, error=str(err))
                else:
                    elapsed = perf_counter() - begin
                    check(z, limit)
                    np.testing.assert_array_equal(z["internal_state"][0], initial.profiles)
                    save_arrays(file.with_suffix(".npz"), **z)
                    row.update(
                        complete=True,
                        data=sha(file.with_suffix(".npz")),
                        seconds=elapsed,
                        calls=len(z["calls"]),
                    )
                seal(file, row)
            pred, rec, digest = entry(folder, sig, power, tag)
            files[file.name] = digest
            count += int(pred is None)
            print("ANCHOR", key, power, tag, rec.get("calls"), rec.get("error", ""), flush=True)
    require(sha(model) == spec["model"], "Model changed")
    seal(folder / "done.json", {"setup": sig, "files": files, "failed": count})
    inspect(folder, model, key)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("key", choices=MODELS)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    a = cli.parse_args()
    root = output(a.dest / a.key)
    with exclusive(root):
        fit(a.model.resolve(), a.key, root, a.backend)
