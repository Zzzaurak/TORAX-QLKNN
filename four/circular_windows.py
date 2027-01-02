"""Three overlapping time windows for post-holdout circular geometry adaptation."""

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
from qlk711.config import CHANNELS, FEATURES

from . import features, physical_data
from . import geometry_pool as prior
from .regimes import time_grid

DOC = ROOT / "four/GEOMETRY_HISTORY.zh-CN.md"
SPAN = {"early": (0, 4), "full": (0, 18), "late": (14, 18)}
NODES = {"early": 463, "full": 911, "late": 129}
ARMS = tuple(k + s for k in SPAN for s in ("", "_keep"))
CASES = ("restart", "displaced", "free", "p19", "p17", "p21", "p23")


def segment(t, name):
    require(name in SPAN, "Unknown range")
    l, r = SPAN[name]
    target = time_grid(2)
    grid = target[(target >= l) & (target <= r)]
    idx = np.flatnonzero((t >= l) & (t <= r))
    np.testing.assert_array_equal(t[idx], grid)
    require(len(idx) == NODES[name] and grid[0] == l and grid[-1] == r, "Invalid range")
    h = np.diff(grid)
    w = (np.r_[0.0, h] + np.r_[h, 0.0]) / (2 * (r - l))
    require(w.min() > 0 and abs(w.sum() - 1) < 1.0e-12, "Incorrect quadrature")
    return idx, w


def prepare(base, root):
    import jax

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "Use CPU x64")
    d, stamp = physical_data.verified(base / "physical", "circular", 2)
    src = base / "revised/circular-2"
    require(
        stamp["source"] == sha(src / "done.json")
        and stamp["setup"] == sha(src / "setup.json"),
        "Changed circular reference",
    )
    n = NODES["full"]
    sections = {
        k: d[k][:n]
        for k in ("t_s", "T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb", "q_face", "raw")
    }
    for k in ("channels", "inputs"):
        sections[k] = d[k]
    t = sections["t_s"]
    require(t[0] == 0 and t[-1] == 18, "Time cutoff")
    y = d["flux"][:n]
    states = [
        features.trusted_pair(src / "blocks", stamp["anchor_pairs"][str(i)])[0]
        for i in range(0, 19, 2)
    ]
    with patch.object(features, "functions", prior.factory):
        x, proof = features.reconstruct("circular", sections, states)
    require(
        proof["count"] == 10
        and tuple(d["channels"]) == CHANNELS
        and x.shape == (n, 17, 10)
        and y.shape == (n, 17, 3)
        and np.isfinite(y).all()
        and np.isfinite(x).all(),
        "Invalid data",
    )
    previous = base / "geometry-adaptation"
    x0, y0, w0 = prior.get(previous, "circle")
    early, wt = segment(t, "early")
    for a, b in [(x0, x[early]), (y0, y[early]), (w0, wt)]:
        np.testing.assert_array_equal(a, b)
    home = output(root / "data")
    with exclusive(home):
        p = home / "circle.npz"
        arrays = {"x": x, "y": y, "t": t, "features": FEATURES, "channels": CHANNELS}
        if not p.exists():
            save_arrays(p, **arrays)
        z = load_arrays(p)
        for k, v in arrays.items():
            np.testing.assert_array_equal(z[k], v)
        seal(
            home / "input.json",
            {
                "data": sha(p),
                "history": sha(previous / "data/input.json"),
                "source": stamp["data"],
                "proof": proof,
                "code": sha(Path(__file__)),
                "doc": sha(DOC),
                "counts": NODES,
                "features": sha(Path(features.__file__)),
            },
        )
    print("Bound support", NODES, proof, flush=True)


def get(root):
    home = root / "data"
    p = home / "circle.npz"
    v = read(home / "input.json")
    require(
        v["data"] == sha(p)
        and v["code"] == sha(Path(__file__))
        and v["doc"] == sha(DOC)
        and v["counts"] == NODES
        and v["features"] == sha(Path(features.__file__)),
        "Different training data",
    )
    z = load_arrays(p)
    require(
        tuple(z["features"]) == FEATURES
        and tuple(z["channels"]) == CHANNELS
        and z["t"][-1] == 18
        and z["t"].min() == 0
        and len(z["t"]) == NODES["full"],
        "Incorrect training scope",
    )
    result = {}
    for k in SPAN:
        idx, w = segment(z["t"], k)
        result[k] = (z["x"][idx], z["y"][idx], w)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    prepare(args.runs, args.root)
