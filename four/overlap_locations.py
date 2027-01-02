"""Locate collisions flagged by the ten-coordinate audit without comparing query labels."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha, table
from multistep.protocol import TEST, TRAIN, VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block

from . import input_overlap as prior


def compare(proof, x, packed_training, keys, t, weights, scale, rows, scope, tree, paths):
    """Check each input, not its flux value, against all earlier matched positions."""
    library = scope["pool"]
    power = scope["case"]
    n = len(t)
    require(
        x.shape == (n, 17, 10) and len(weights) == n and t.min() > 0, "Unexpected input scope"
    )
    query = x.reshape(-1, 10)
    packed = prior.exact_key(query)
    unique = prior.seen(keys, query)
    close = tree.query(query / scale, distance_upper_bound=0.00002, workers=1)[0]
    time = np.repeat(t, 17)
    probability = np.repeat(weights / (17 * sum(weights)), 17)
    label = {"pool": library, "case": power}
    windows = []
    for tag, mask in (("exact", unique), ("e8", close <= 1.0e-8), ("e5", close <= 1.0e-5)):
        require(
            int(mask.sum()) == int(scope[tag + "_rows"]),
            f"{library} {power} {tag} overlap count changed",
        )
        np.testing.assert_allclose(
            probability[mask].sum(), float(scope[tag + "_mass"]), atol=1.0e-12
        )
        for early in (True, False):
            chosen = mask & ((time <= 2) == early)
            at = time[chosen]
            windows.append(
                {
                    **label,
                    "match": tag,
                    "end": 2 if early else 80,
                    "rows": len(at),
                    "mass": probability[chosen].sum(),
                    "first": at.min() if len(at) else None,
                    "last": at.max() if len(at) else None,
                }
            )
    for idx in np.flatnonzero(unique):
        same = np.flatnonzero(packed_training == packed[idx])
        names = set()
        same_time = 0
        same_face = 0
        for j in same:
            name, features, local = locate(paths, j)
            proof_key = name.removeprefix("fine_")
            require(proof_key in proof, "Unexpected feature source")
            row, face = divmod(int(local), 17)
            np.testing.assert_array_equal(features["x"][row, face], query[idx])
            names.add(name)
            same_face += face == idx % 17
            same_time += features["t"][row] == time[idx]
        rows.append(
            {
                **label,
                "t": time[idx],
                "face": idx % 17 + 7,
                "rho": (idx % 17 + 7) / 25,
                "matches": len(same),
                "sources": " ".join(sorted(names)),
                "same_time": int(same_time),
                "same_face": int(same_face),
                "mass": probability[idx],
            }
        )
    return windows


def locate(paths, i):
    for name, v in paths:
        count = len(v["t"]) * 17
        if i < count:
            return name, v, i
        i -= count
    raise ValueError("Unattributed training row")


def run(old, extra, weights, summary, dest):
    import csv

    from scipy.spatial import cKDTree

    proof = read(summary / "evidence.json")
    require(
        proof["code"] == sha(Path(prior.__file__))
        and proof["scales"] == sha(weights)
        and proof["tables"]["overlap"] == sha(summary / "overlap.csv"),
        "Overlap audit mismatch",
    )
    with (summary / "overlap.csv").open(newline="") as f:
        ledger = {
            (q["pool"], q["case"]): q for q in csv.DictReader(f) if q["cut"] == "all_later"
        }
    p = load_arrays(weights)
    require(tuple(p["features"]) == FEATURES and str(p["base"]) == MODEL_SHA, "Wrong features")
    scale = p["input_stddev"]
    files = []
    for mw in TRAIN:
        files.extend(
            [
                (f"fine_{mw}", old / f"data/fine_{mw}.npz"),
                (f"coarse_{mw}", old / f"coarse/coarse_{mw}.npz"),
            ]
        )
    rows = []
    cuts = []
    alignment = []
    paths = []
    for pool in ("prior", "expanded"):
        if pool == "expanded":
            for case, level in product(prior.TRAIN_EXTRA, (1, 2)):
                name = f"{case}-{level}"
                fp = extra / (name + ".npz")
                record = read(fp.with_suffix(".json"))
                require(record["data"] == proof[name], "Mismatch in training data")
                alignment.append(
                    {
                        "case": case,
                        "level": level,
                        "rows": record["rows"],
                        "q": record["raw_delta"]["q"],
                        "smag": record["raw_delta"]["smag"],
                        "max_anchor": record["max_anchor"],
                        "radius_factor": record["radius_factor"],
                    }
                )
                files.append((name, fp))
        for name, fp in files:
            require(proof[name.removeprefix("fine_")] == sha(fp), "Training file drift")
            with np.load(fp, allow_pickle=False) as f:
                paths.append((name, {"x": f["x"], "t": f["t"]}))
        train = np.concatenate([p["x"].reshape(-1, 10) for _, p in paths])
        require(
            len(train) == (453339 if pool == "prior" else 961214), "Incomplete training library"
        )
        packed = prior.exact_key(train)
        keys = np.unique(packed)
        tree = cKDTree(train / scale, leafsize=24)
        for mw in (VAL, *TEST):
            fp = old / f"data/fine_{mw}.npz"
            require(sha(fp) == proof[str(mw)], "Query changed")
            x, _, w = get_block(old / "data", mw)
            with np.load(fp, allow_pickle=False) as f:
                cuts.extend(
                    compare(
                        proof,
                        x[1:],
                        packed,
                        keys,
                        f["t"][1:],
                        w[1:],
                        scale,
                        rows,
                        ledger[pool, str(mw)],
                        tree,
                        paths,
                    )
                )
        del train, packed, keys, tree
        paths.clear()
    with exclusive(output(dest)):
        checks = {}
        for k, values in (("matches", rows), ("nearby", cuts), ("alignment", alignment)):
            file = dest / (k + ".csv")
            table(file, values)
            checks[k] = sha(file)
        seal(
            dest / "proof.json",
            {
                "files": checks,
                "source": sha(summary / "evidence.json"),
                "code": sha(Path(__file__)),
            },
        )
    print("Matched rows", len(rows), "of which later than 2 s", sum(r["t"] > 2 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "extra", "weights", "summary", "dest"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
