"""Build a separate 0–4 s flux pool for the post-holdout geometry experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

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
from multistep.protocol import require
from qlk711 import dataset
from qlk711.config import CHANNELS, FEATURES

from . import features, physical_data, scenario
from .heat_location import limits

DOC = ROOT / "four/GEOMETRY_TRANSFER.zh-CN.md"
CASES = {"control": "control", "magnetic": "jprofile", "circle": "circular"}
ARMS = ("old", *CASES)
NODES = 463
SAMPLES = 17 * NODES


def timing(t):
    t = np.asarray(t)
    np.testing.assert_array_equal(t, limits(2)[0])
    h = np.diff(t)
    w = (np.r_[0.0, h] + np.r_[h, 0.0]) / 8.0
    require(
        w.shape == (NODES,) and w.min() > 0 and abs(w.sum() - 1) < 1.0e-12,
        "Wrong local quadrature",
    )
    return w


def factory(case):
    import torax

    require(case in CASES.values(), "Unexpected geometry")
    config = torax.ToraxConfig.from_dict(scenario.parameters(case))
    with patch.object(dataset, "configuration", return_value=config):
        return dataset.setup()


def extract(runs, folder, arm):
    case = CASES[arm]
    d, stamp = physical_data.verified(runs / "physical", case, 2)
    src = runs / "revised" / (case + "-2")
    require(
        stamp["source"] == sha(src / "done.json")
        and stamp["setup"] == sha(src / "setup.json"),
        "Different physical state",
    )
    early = {
        k: d[k][:NODES]
        for k in ("t_s", "T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb", "q_face", "raw")
    }
    for k in ("channels", "inputs"):
        early[k] = d[k]
    t = early["t_s"]
    w = timing(t)
    y = d["flux"][:NODES]
    states = [
        features.trusted_pair(src / "blocks", stamp["anchor_pairs"][str(i)])[0]
        for i in (0, 2, 4)
    ]
    # The old five-case inventory is immutable. This separate split supplies its own configuration factory.
    with patch.object(features, "functions", factory):
        x, checked = features.reconstruct(case, early, states)
    require(
        checked["count"] == 3
        and tuple(d["channels"]) == CHANNELS
        and x.shape == (NODES, 17, 10)
        and y.shape == (NODES, 17, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Invalid physical features",
    )
    arrays = {
        "x": x,
        "y": y,
        "t": t,
        "w": w,
        "features": FEATURES,
        "channels": CHANNELS,
    }
    path = folder / (arm + ".npz")
    if not path.exists():
        save_arrays(path, **arrays)
    check = load_arrays(path)
    for k, v in arrays.items():
        np.testing.assert_array_equal(v, check[k])
    print(
        "POOL",
        case,
        len(x),
        t[0],
        t[-1],
        checked["max_anchor"],
        checked["max_q"],
        flush=True,
    )
    return {"case": case, "source": stamp["data"], "proof": checked, "input": sha(path)}


def prepare(runs, root):
    import jax

    require(
        jax.default_backend() == "cpu" and jax.config.x64_enabled,
        "Use CPU x64 for extraction",
    )
    folder = output(root / "data")
    with exclusive(folder):
        proof = {name: extract(runs, folder, name) for name in CASES}
        seal(
            folder / "input.json",
            {
                "plan": sha(DOC),
                "data": proof,
                "script": sha(Path(__file__)),
                "features": sha(Path(features.__file__)),
                "builder": sha(Path(dataset.__file__)),
            },
        )


def get(root, arm):
    folder = root / "data"
    info = read(folder / "input.json")
    require(
        info["plan"] == sha(DOC)
        and info["script"] == sha(Path(__file__))
        and info["features"] == sha(Path(features.__file__))
        and info["builder"] == sha(Path(dataset.__file__)),
        "New sources",
    )
    stamp = info["data"][arm]
    path = folder / (arm + ".npz")
    require(
        stamp["case"] == CASES[arm] and sha(path) == stamp["input"], "Unbound inputs"
    )
    z = load_arrays(path)
    np.testing.assert_array_equal(timing(z["t"]), z["w"])
    require(
        tuple(z["features"]) == FEATURES and tuple(z["channels"]) == CHANNELS,
        "Wrong axes",
    )
    return z["x"], z["y"], z["w"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    prepare(args.runs, args.root)
