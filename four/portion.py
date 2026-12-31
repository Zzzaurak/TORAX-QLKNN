"""Audit real, shared checkpoints independently of the completion of the 80 s run.

This is a separate data product. It has no training interface and no padding.
Every prefix is sealed with its own endpoint and final committed state.
"""

from __future__ import annotations

import argparse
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
from qlk711.config import CHANNELS, FEATURES

from .features import trusted_pair
from .flux_test import snapshotter
from .local_refine import early
from .physical_data import ALL, FIELDS, INPUTS, pack_spectra


def matches(x, raw):
    values = {k: raw[:, :, i] for i, k in enumerate(INPUTS)}
    compare = {
        "Ati": values["Ati0"],
        "Ate": values["Ate"],
        "Ane": values["Ane"],
        "Ani": values["Ani0"],
        "Ti_Te": values["Ti0"] / values["Te"],
        "normni": values["ni0"],
        "q": values["q"],
        "smag": values["smag"],
    }
    require(x.shape == (*raw.shape[:2], 10) and np.isfinite(x).all(), "Feature snapshot")
    peaks = {}
    for key, v in compare.items():
        actual = x[:, :, FEATURES.index(key)]
        np.testing.assert_allclose(actual, v, rtol=1e-8, atol=1e-9, err_msg=key)
        peaks[key] = float(abs(actual - v).max())
    return peaks


def identifier(case, level, end):
    require(case in ALL and level in (1, 2) and end in TIMES[1:], "Unknown numerical interval")
    return f"{case}-{level}-to-{end}"


def verified(dest, case, level, end):
    file = dest / (identifier(case, level, end) + ".npz")
    meta = read(file.with_suffix(".json"))
    require(
        meta["profiles"] == sha(file)
        and meta["case"] == case
        and meta["level"] == level
        and meta["end"] == end
        and meta["code"] == sha(Path(__file__))
        and all(sha(ROOT / "four" / (k + ".py")) == digest for k, digest in meta["scripts"].items()),
        "Prefix changed",
    )
    v = load_arrays(file)
    np.testing.assert_array_equal(v["t"][v["indices"]], TIMES[TIMES <= end])
    np.testing.assert_array_equal(v["features"], FEATURES)
    np.testing.assert_array_equal(v["channels"], CHANNELS)
    require(
        v["x"].shape == (end // 2 + 1, 17, 10)
        and v["flux"].shape == (end // 2 + 1, 17, 3)
        and np.isfinite(v["flux"]).all(),
        "Missing direct labels",
    )
    return v, meta


def extract(source, case, level, end, dest, snapshot):
    import jax
    import jax.numpy as jnp

    home = source / f"{case}-{level}"
    root = early(home, end)
    ts = TIMES[TIMES <= end]
    ix = np.searchsorted(root["t"], ts)
    np.testing.assert_array_equal(root["t"][ix], ts)
    anchors = root["y"][ix]
    require(
        np.all(np.isfinite(root["y"])) and root["y"].min() > 0 and root["v"].min() > 0,
        "Invalid reference state",
    )
    data = {k: anchors[:, :, i] for i, k in enumerate(FIELDS)}
    data.update(spectrum=np.asarray(root["calls"])[ix], t_s=ts)
    spectra, rows, stats = pack_spectra(home, data)
    fp = dest / (identifier(case, level, end) + ".npz")
    fixed = dict(
        case=case,
        level=level,
        end=end,
        code=sha(Path(__file__)),
        scripts={
            k: sha(ROOT / "four" / (k + ".py"))
            for k in ("local_refine", "physical_data", "features", "flux_test", "boundary", "scenario")
        },
        setup=sha(home / "setup.json"),
        chain=root["chain"],
        transition=sha(home / "transition.json"),
        states={str(int(t)): root["anchors"][t]["state"] for t in ts},
        spectra=[r["sha256"] for r in rows],
        alignment=stats,
    )
    if fp.with_suffix(".json").exists():
        _, record = verified(dest, case, level, end)
        require(all(record[k] == v for k, v in fixed.items()), "Changed physical prefix")
        return
    features = []
    for t, j in zip(ts, ix, strict=True):
        item = root["anchors"][t]
        require(item["index"] == j, "Bad restart index")
        s, _ = trusted_pair(
            home / "blocks", dict(index=j, name=item["state_file"], sha256=item["state"])
        )
        require(float(s.t) == t, "Wrong time for physical closure")
        from .scenario import profiles

        np.testing.assert_array_equal(profiles(s), root["y"][j])
        x, _ = snapshot(jax.tree.map(jnp.asarray, s))
        features.append(np.asarray(x))
    x = np.stack(features)
    gaps = matches(x, spectra["raw"])
    save_arrays(
        fp,
        x=x,
        y=root["y"],
        t=root["t"],
        volume=root["v"],
        indices=ix,
        spectrum=data["spectrum"],
        features=FEATURES,
        **spectra,
    )
    seal(fp.with_suffix(".json"), dict(**fixed, features=gaps, profiles=sha(fp)))
    verified(dest, case, level, end)
    print("PORTION", case, level, end, len(root["t"]), len(x) * 17, max(gaps.values()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    cli.add_argument("--levels", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    cli.add_argument("--end", type=int, choices=TIMES[1:], required=True)
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest):
        for case in args.cases:
            extract_one = snapshotter(case)
            for level in args.levels:
                extract(args.source, case, level, args.end, dest, extract_one)
