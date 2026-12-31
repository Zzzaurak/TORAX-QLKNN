"""Descriptive coverage of actual solver inputs, without using any target flux or forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, seal, sha
from multistep.protocol import TEST, TIMES, TRAIN, VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block

from .design import SEEDS
from .expansion import orders
from .freeze import dense_table
from .physical_data import ALL, TRAIN_EXTRA
from .portion import verified
from .portion_results import regime


def closest(target, library, scale):
    """Match both the physical time and the face number. No free time shifts."""
    require(
        target.shape == library.shape[1:]
        and target.ndim == 3
        and target.shape[1:] == (17, 10)
        and len(library) > 0
        and scale.shape == (10,)
        and np.all(scale > 0),
        "Need aligned 7_11 faces and valid scaling",
    )
    delta = (target[None] - library) / scale
    size = np.linalg.norm(delta, axis=-1)
    require(np.isfinite(size).all(), "Nonfinite distance")
    i = size.argmin(axis=0)
    t, r = np.indices(i.shape)
    return size[i, t, r], delta[i, t, r]


def tree(matrices, scale):
    from scipy.spatial import cKDTree

    x = np.concatenate([v.reshape(-1, 10) for v in matrices])
    return cKDTree(x / scale, leafsize=24, compact_nodes=True)


def source(old, extra, scales, receipts):
    from qlk711.coarse import paired

    anchors = {}
    points = []
    for mw in (*TRAIN, VAL, *TEST):
        file = old / "data" / f"fine_{mw}.npz"
        x, _, _ = get_block(old / "data", mw)
        v = load_arrays(file)
        anchors[str(mw)] = x[v["anchors"]]
        receipts[str(mw)] = sha(file)
        if mw in TRAIN:
            points.extend((x, paired(old / "data", old / "coarse", mw)[1][0]))
            receipts[f"coarse_{mw}"] = sha(old / "coarse" / f"coarse_{mw}.npz")
    pools = {"archive": tree(points, scales)}
    require(pools["archive"].n == 453339, "Incomplete archive")
    if extra:
        from .features import new_block

        points = []
        for name in TRAIN_EXTRA:
            for level in (1, 2):
                x, _, _ = new_block(extra, name, level)
                file = extra / f"{name}-{level}.npz"
                receipts[f"{name}-{level}"] = sha(file)
                if level == 2:
                    anchors[name] = x[load_arrays(file)["anchors"]]
                points.append(x)
        pools["additional"] = tree(points, scales)
        require(pools["additional"].n == 507875, "Incomplete expansion")
        for seed in SEEDS:
            v = orders(seed)
            for mixed in (False, True):
                starts = []
                for (mw, t), idx in zip(v["origins"], v["replaced"], strict=True):
                    key = TRAIN_EXTRA[idx] if mixed and idx >= 0 else str(mw)
                    starts.append(anchors[key][t // 2])
                pools[seed, mixed] = tree(starts, scales)
    return anchors, pools


def collect(values, scales, pools, paired, more, other):
    out = {}
    d, delta = closest(values, paired, scales)
    out["aligned"] = d
    if other is not None:
        out["mesh"] = np.linalg.norm((values - other) / scales, axis=-1)
    if more is not None:
        out["aligned_plus"] = np.minimum(d, closest(values, more, scales)[0])
    out["any"] = pools["archive"].query(values / scales, workers=1)[0]
    if "additional" in pools:
        obs = pools["additional"].query(values / scales, workers=1)[0]
        out["any_plus"] = np.minimum(out["any"], obs)
        for mixed, label in ((False, "windows"), (True, "swapped")):
            measures = [pools[s, mixed].query(values / scales, workers=1)[0] for s in SEEDS]
            out[label] = np.mean(measures, axis=0)
    return out, delta


def run(args):
    pack = load_arrays(args.weights)
    scales = pack["input_stddev"]
    require(
        tuple(pack["features"]) == FEATURES and str(pack["base"]) == MODEL_SHA,
        "Wrong standardization",
    )
    end = args.end
    require(
        end in TIMES[1:]
        and len(set(args.cut)) == len(args.cut) > 0
        and all(0 < t <= end and t % 2 == 0 for t in args.cut),
        "Bad time window",
    )
    require(
        set(TRAIN_EXTRA) <= set(args.cases) and len(args.cases) == len(set(args.cases)),
        "Need all five added conditions",
    )
    receipts = {}
    anchors, pools = source(args.old, args.extra, scales, receipts)
    ix = slice(1, end // 2 + 1)
    old = np.stack([anchors[str(mw)][ix] for mw in TRAIN])
    signals = {str(mw): anchors[str(mw)][ix] for mw in (VAL, *TEST)}
    coarse = {}
    for case in args.cases:
        for level in (1, 2):
            z, meta = verified(args.reference, case, level, end)
            np.testing.assert_allclose(
                z["rho_face"][7:24], np.arange(7, 24) * 0.04, rtol=0, atol=1e-12
            )
            receipts[f"{case}_grid_{level}"] = meta["profiles"]
            (signals if level == 2 else coarse)[case] = z["x"][ix]
        if case in anchors:
            np.testing.assert_allclose(anchors[case][ix], signals[case], rtol=1e-8, atol=1e-9)
    extra = np.stack([signals[name] for name in TRAIN_EXTRA])
    rows = []
    for name, x in signals.items():
        in_fit = name in TRAIN_EXTRA
        role = "legacy" if name.isdigit() else regime(name)
        ds, offsets = collect(x, scales, pools, old, None if in_fit else extra, coarse.get(name))
        for t in args.cut:
            n = t // 2
            entry = {"case": name, "role": role, "end": t, "rows": n * 17}
            for k, a in ds.items():
                if in_fit and k in ("any_plus", "windows", "swapped"):
                    continue
                for stat, func in (
                    ("median", np.median),
                    ("mean", np.mean),
                    ("p95", lambda v: np.quantile(v, 0.95)),
                ):
                    entry[k + "_" + stat] = func(a[:n])
            for i, k in enumerate(FEATURES):
                entry["sq_" + k] = np.mean(offsets[:n, :, i] ** 2)
            np.testing.assert_allclose(
                sum(entry["sq_" + k] for k in FEATURES), np.mean(ds["aligned"][:n] ** 2)
            )
            rows.append(entry)
    dest = output(args.dest)
    dense_table(dest / "inputs.csv", rows)
    seal(
        dest / "audit.json",
        {
            "sources": receipts,
            "standardization": sha(args.weights),
            "code": sha(Path(__file__)),
            "inputs": sha(dest / "inputs.csv"),
            "cut": args.cut,
            "end": end,
            "expanded": bool(args.extra),
            "pools": {str(k): t.n for k, t in pools.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "weights", "reference", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--extra", type=Path, help="Include full training pools after both levels are verified"
    )
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--cut", type=int, nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    run(parser.parse_args())
