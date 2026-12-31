"""Physical flux training pairs at every accepted node of the five expansion cases.

The feature builder is the archived 7_11 recovery path. Its configuration factory is
temporarily supplied with the actual case. Check all ten inputs against direct extraction
from each available restart, and the original scan columns at all physical times.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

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
from multistep.protocol import TIMES, require
from qlk711 import dataset
from qlk711.config import CHANNELS, FEATURES

from .physical_data import INPUTS, TRAIN_EXTRA, verified
from .scenario import parameters


def functions(name):
    import torax

    require(name in TRAIN_EXTRA, "Only released expansion cases")
    tc = torax.ToraxConfig.from_dict(parameters(name))
    before = dataset.configuration
    try:
        dataset.configuration = lambda: tc
        return dataset.setup()
    finally:
        dataset.configuration = before


def trusted_pair(folder, record):
    # Only our own committed trajectory restarts are used. Never open an external pickle.
    path = folder / record["name"]
    require(
        path.parent == folder
        and path.name == f"state_{record['index']:05}.pkl"
        and sha(path) == record["sha256"],
        "Unbound state",
    )
    with path.open("rb") as f:
        state, post, _ = pickle.load(f)
    return state, post


def reconstruct(name, d, states):
    import jax
    import jax.numpy as jnp

    snapshot, recover = functions(name)
    t = d["t_s"]
    direct = []
    masks = []
    indices = []
    for state in states:
        idx = int(np.searchsorted(t, float(state.t)))
        require(float(state.t) == t[idx] and not state.core_profiles.fast_ions, "Mismatched restart")
        x, m = snapshot(jax.tree.map(jnp.asarray, state))
        masks.append(np.asarray(m))
        direct.append(np.asarray(x))
        indices.append(idx)
    require(np.all(np.array(masks) == masks[0]), "Time-varying interpolation mask")
    cp = jax.tree.map(jnp.asarray, states[0].core_profiles)
    rebuild = []
    for start in range(0, len(t), 256):
        idx = np.minimum(np.arange(start, start + 256), len(t) - 1)
        n = min(256, len(t) - start)
        x, q = recover(
            cp, masks[0], *(d[k][idx] for k in ("t_s", "T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb"))
        )
        rebuild.append((np.asarray(x)[:n], np.asarray(q)[:n]))
    x, q = [np.concatenate(columns) for columns in zip(*rebuild, strict=True)]
    np.testing.assert_allclose(q, d["q_face"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(x[indices], direct, rtol=1e-9, atol=1e-10)
    # The projected normalized radius includes the epsilon correction from the 7_11 interface.
    require(tuple(d["inputs"]) == INPUTS and tuple(d["channels"]) == CHANNELS, "Wrong scan columns")
    raw = {k: d["raw"][:, :, i] for i, k in enumerate(INPUTS)}
    mapping = dict(
        Ati=raw["Ati0"],
        Ate=raw["Ate"],
        Ane=raw["Ane"],
        Ani=raw["Ani0"],
        q=raw["q"],
        smag=raw["smag"],
        Ti_Te=raw["Ti0"] / raw["Te"],
        normni=raw["ni0"],
    )
    ratio = x[..., FEATURES.index("x")] / raw["x"]
    require(np.isfinite(ratio).all() and np.all(ratio > 0), "Invalid normalized radius")
    np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-9, atol=1e-10)
    gaps = {}
    for field, original in mapping.items():
        restored = x[..., FEATURES.index(field)]
        gaps[field] = float(np.max(abs(original - restored)))
        np.testing.assert_allclose(restored, original, rtol=1e-9, atol=1e-10, err_msg=field)
    audit = dict(
        count=len(indices),
        max_anchor=float(np.max(abs(x[indices] - direct))),
        raw_delta=gaps,
        max_q=float(np.max(abs(q - d["q_face"]))),
        radius_factor=float(ratio[0, 0]),
    )
    return x, audit


def make(source, physical, dest, name, level):
    d, proof = verified(physical, name, level)
    base = source / f"{name}-{level}"
    require(proof["setup"] == sha(base / "setup.json"), "Physical inputs changed")
    states = [trusted_pair(base / "blocks", proof["anchor_pairs"][str(t)])[0] for t in TIMES]
    x, audit = reconstruct(name, d, states)
    y = d["flux"]
    t = d["t_s"]
    w = dataset.quadrature(t)
    require(
        x.shape == (len(t), 17, 10)
        and y.shape == (len(t), 17, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Invalid flux batch",
    )
    fp = dest / (base.name + ".npz")
    arrays = dict(
        t=t,
        x=x,
        y=y,
        weight=w,
        channels=CHANNELS,
        features=FEATURES,
        rho=d["rho_face"][7:24],
        spectrum=d["spectrum"],
        anchors=d["anchors"],
    )
    if not fp.exists():
        save_arrays(fp, **arrays)
    else:
        prev = load_arrays(fp)
        for k, v in arrays.items():
            np.testing.assert_array_equal(v, prev[k])
    seal(
        fp.with_suffix(".json"),
        dict(
            name=name,
            level=level,
            **audit,
            version=sha(Path(__file__)),
            builder=sha(ROOT / "qlk711/dataset.py"),
            data=sha(fp),
            input=sha(physical / f"{name}-{level}.json"),
            rows=len(t) * 17,
        ),
    )
    print("FEATURES", name, level, len(t) * 17, audit, flush=True)


def new_block(dest, name, level):
    require(name in TRAIN_EXTRA and level in (1, 2), "Unexpected training case")
    fp = dest / f"{name}-{level}.npz"
    info = read(fp.with_suffix(".json"))
    require(
        info["version"] == sha(Path(__file__))
        and info["builder"] == sha(ROOT / "qlk711/dataset.py")
        and info["data"] == sha(fp)
        and info["name"] == name
        and info["level"] == level,
        "Expanded features changed",
    )
    batch = load_arrays(fp)
    np.testing.assert_array_equal(batch["weight"], dataset.quadrature(batch["t"]))
    np.testing.assert_array_equal(batch["t"][batch["anchors"]], TIMES)
    np.testing.assert_array_equal(batch["features"], FEATURES)
    np.testing.assert_array_equal(batch["channels"], CHANNELS)
    return batch["x"], batch["y"], batch["weight"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("physical", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--cases", nargs="+", choices=TRAIN_EXTRA, default=TRAIN_EXTRA)
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest):
        for case in args.cases:
            for level in (1, 2):
                make(args.reference, args.physical, dest, case, level)
