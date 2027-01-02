"""Audit identical and nearby inputs separately from solver accuracy and model fitting."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, seal, sha, table
from multistep.protocol import TEST, TRAIN, VAL, require
from qlk711.coarse import paired
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block

from .features import new_block
from .physical_data import EXTERNAL, TRAIN_EXTRA
from .portion import identifier, verified


def exact_key(x):
    require(
        x.ndim == 2 and x.shape[1] == 10 and x.dtype == np.float64 and np.isfinite(x).all(),
        "Expected 10 finite double inputs",
    )
    values = np.ascontiguousarray(x + 0.0)
    return values.view(np.dtype((np.void, values.strides[0]))).ravel()


def seen(keys, x):
    values = exact_key(x)
    positions = np.searchsorted(keys, values)
    return (positions < len(keys)) & (keys[np.minimum(positions, len(keys) - 1)] == values)


def inspect(x, y, initial):
    require(
        y.shape == (len(x), 3)
        and np.isfinite(y).all()
        and initial.dtype == bool
        and initial.shape == (len(x),)
        and len(x) > 0,
        "Bad rows",
    )
    values = exact_key(x)
    keys, start, counts = np.unique(values, return_index=True, return_counts=True)
    multiple = counts > 1
    size = counts[multiple]
    if not len(size):
        repeated = changed = exceeds = outside = groups_with_later = 0
        peak = 0.0
    else:
        duplicate_keys = keys[multiple]
        ids = np.flatnonzero(np.isin(values, duplicate_keys))
        groups = np.searchsorted(duplicate_keys, values[ids])
        first = start[multiple][groups]
        check = y[first]
        err = abs(y[ids] - check)
        np.testing.assert_array_equal(x[first], x[ids])
        repeated = len(ids)
        changed = int(np.any(err > 0, axis=1).sum())
        exceeds = int(np.any(err > 1.0e-7 + 1.0e-6 * abs(check), axis=1).sum())
        outside = int((~initial[ids]).sum())
        groups_with_later = len(np.unique(groups[~initial[ids]]))
        peak = float(err.max())
    return keys, {
        "rows": len(x),
        "unique": len(keys),
        "excess": len(x) - len(keys),
        "multiple_groups": len(size),
        "multiple_rows": repeated,
        "max_copies": int(counts.max()),
        "later_rows": outside,
        "later_groups": groups_with_later,
        "different": changed,
        "beyond_tolerance": exceeds,
        "max_abs": peak,
    }


def describe(x, w, keys, tree, scale):
    require(
        x.shape == (len(w), 17, 10) and np.all(w > 0) and np.isfinite(w).all(),
        "Need all 17 faces per time",
    )
    x = x.reshape(-1, 10)
    weight = np.repeat(w / (w.sum() * 17), 17)
    exact = seen(keys, x)
    distances = tree.query(x / scale, workers=1)[0]
    require(np.all(distances[exact] == 0), "Inconsistent exact matches")
    out = {
        "times": len(w),
        "rows": len(x),
        "minimum": float(distances.min()),
        "median": float(np.median(distances)),
    }
    for name, mask in [
        ("exact", exact),
        ("e8", distances <= 1.0e-8),
        ("e5", distances <= 1.0e-5),
        ("e3", distances <= 1.0e-3),
    ]:
        out[name + "_rows"] = int(mask.sum())
        out[name + "_times"] = int(mask.reshape(-1, 17).any(axis=1).sum())
        out[name + "_full_states"] = int(mask.reshape(-1, 17).all(axis=1).sum())
        out[name + "_fraction"] = float(mask.mean())
        out[name + "_mass"] = float(weight[mask].sum())
    return out


def group_inputs(old, extra, proof):
    base = old / "data"
    for mw in TRAIN:
        x, y, _ = get_block(base, mw)
        a, b, _ = paired(base, old / "coarse", mw)[1]
        proof[str(mw)] = sha(base / f"fine_{mw}.npz")
        proof["coarse_" + str(mw)] = sha(old / f"coarse/coarse_{mw}.npz")
        yield x, y
        yield a, b
    if extra is not None:
        for name, lv in product(TRAIN_EXTRA, (1, 2)):
            x, y, _ = new_block(extra, name, lv)
            proof[f"{name}-{lv}"] = sha(extra / f"{name}-{lv}.npz")
            yield x, y


def queries(old, held, proof):
    for mw in (VAL, *TEST):
        x, _, w = get_block(old / "data", mw)
        p = old / f"data/fine_{mw}.npz"
        proof[str(mw)] = sha(p)
        anchor = load_arrays(p)["anchors"]
        yield str(mw), 2, "initial", x[:1], w[:1]
        yield str(mw), 2, "all_later", x[1:], w[1:]
        yield str(mw), 2, "scored", x[anchor[1:]], np.ones(40)
    for case, lv in product(("control", *EXTERNAL), (1, 2)):
        z, meta = verified(held, case, lv, 80)
        proof[identifier(case, lv, 80)] = meta["profiles"]
        yield case, lv, "initial", z["x"][:1], np.ones(1)
        yield case, lv, "scored", z["x"][1:], np.ones(40)


def evaluate(old, extra, held, scale, out, proof):
    from scipy.spatial import cKDTree

    label = "expanded" if extra else "prior"
    blocks = list(group_inputs(old, extra, proof))
    x = np.concatenate([v.reshape(-1, 10) for v, _ in blocks])
    y = np.concatenate([v.reshape(-1, 3) for _, v in blocks])
    flag = np.repeat(np.concatenate([np.arange(len(v)) == 0 for v, _ in blocks]), 17)
    del blocks
    keys, summary = inspect(x, y, flag)
    require(len(x) == (961214 if extra else 453339), "Wrong training library")
    tree = cKDTree(x / scale, leafsize=24)
    print(label, summary, flush=True)
    for case, level, cut, v, w in queries(old, held, proof):
        r = describe(v, w, keys, tree, scale)
        print(
            label,
            case,
            level,
            cut,
            r["rows"],
            r["exact_rows"],
            r["e8_rows"],
            r["e5_rows"],
            r["e3_rows"],
            r["minimum"],
            flush=True,
        )
        out.append({"pool": label, "case": case, "level": level, "cut": cut, **r})
    return {"pool": label, **summary}


def run(old, extra, held, weights, dest):
    pack = load_arrays(weights)
    scale = pack["input_stddev"]
    require(
        tuple(pack["features"]) == FEATURES
        and str(pack["base"]) == MODEL_SHA
        and scale.shape == (10,)
        and scale.min() > 0,
        "Incompatible input scaling",
    )
    proof = {"scales": sha(weights), "code": sha(Path(__file__))}
    rows = []
    with exclusive(output(dest)):
        libraries = [evaluate(old, k, held, scale, rows, proof) for k in (None, extra)]
        require(len(rows) == 64, "Incomplete scope")
        table(dest / "overlap.csv", rows)
        table(dest / "training.csv", libraries)
        seal(
            dest / "evidence.json",
            {**proof, "tables": {k: sha(dest / (k + ".csv")) for k in ("overlap", "training")}},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "extra", "held", "weights", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
