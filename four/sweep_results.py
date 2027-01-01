"""Recompute every short-band sensitivity pair using the same archived temperature targets."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, seal, sha
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import TEST, require

from .design import SEEDS
from .forecast import file_label
from .freeze import dense_table
from .metrics import original, trace
from .midpoint import RULES, score
from .midpoint import compare as middle_compare
from .time_sweep import CAPS, CELLS, ROLES, baseline, compare, initial

POLICIES = ("original", "quarter", "middle", "sixteenth", "thirtysecond", "shifted")
FIELDS = ("ti", "te", "ne")


def distance(a, b, w):
    """Fixed scoring region, seven output points, both arrays include the initial state."""
    require(a.shape == b.shape == (41, 25, 3) and w.shape == (41, 25), "Profile grid")
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    delta = np.sum(w[..., None] * ((a - b) / UNITS) ** 2, axis=1)
    out = {}
    for key, span in (("band", slice(8, 15)), ("after", slice(15, 41)), ("all", slice(1, 41))):
        for field, value in zip(FIELDS, np.sqrt(delta[span].mean(axis=0)), strict=True):
            out[key + "_" + field] = float(value)
    return out


def receipt(base, dest):
    _, control, first, design = initial(base)
    setup = read(dest / "setup.json")
    require(
        setup == dict(design, rules=list(RULES), policies={p: list(v) for p, v in CAPS.items()}),
        "Unmatched sweep protocol",
    )
    require(
        read(base / "midpoint/setup.json")["code"] == sha(ROOT / "four/midpoint.py"),
        "Original midpoint code",
    )
    receipt = {"middle": first}
    for key in CAPS:
        src = dest / key / "complete.json"
        q = read(src)
        require(
            q["setup"] == sha(dest / "setup.json")
            and q["policy"] == key
            and len(q["records"]) == len(CELLS),
            "Missing refinements",
        )
        receipt[key] = q
    return control, receipt


def gather(base, root, proof, receipts, label):
    before = baseline(base, label, proof)
    runs = {"original": (before, 0.0)}
    for name, q in receipts.items():
        file = (base / "midpoint" if name == "middle" else root / name) / (label + ".json")
        v = read(file)
        require(sha(file) == q["records"][label], "Stale run")
        if name == "middle":
            require(
                v["binding"] == q["setup"] and v["control"] == proof["records"][label],
                "Initial pairing",
            )
        else:
            require(
                v["setup"] == q["setup"]
                and v["source"] == proof["records"][label]
                and v["policy"] == name
                and v["label"] == label,
                "Invalid source",
            )
        if not v["complete"]:
            runs[name] = (None, None)
            continue
        arr = file.with_suffix(".npz")
        require(v["data" if name == "middle" else "arrays"] == sha(arr), "Changed states")
        z = load_arrays(arr)
        gap = middle_compare(before, z) if name == "middle" else compare(before, z, name)
        runs[name] = (z, gap)
    return runs


def run(base, dest):
    root = base / "time_sweep"
    proof, receipts = receipt(base, root)
    rows, changes, counts = [], [], []
    bank = {}
    for role, seed, power, rule in CELLS:
        label = file_label(str(power), role + str(seed), rule)
        runs = gather(base, root, proof, receipts, label)
        y = {}
        w = None
        head = dict(power=power, seed=seed, role=role, rule=rule)
        for policy in POLICIES:
            z, gap = runs[policy]
            v = dict(**head, policy=policy, complete=z is not None, prefix_gap=gap)
            if z is not None:
                y[policy] = z["internal_state"][z["targets"]]
                pr = original(power, y[policy])
                w = volume_weights(pr.rho, pr.volume_m3)
                local = trace(pr)[7:14].mean(axis=0) ** 0.5
                v.update(score(z, power))
                v.update({"middle_" + k: a for k, a in zip(FIELDS, local, strict=True)})
                np.testing.assert_allclose(v["middle_te"], v["te_16_28"], rtol=1e-12)
            bank[role, seed, power, rule, policy] = v
            rows.append(v)
        for lo, hi in zip(POLICIES[:4], POLICIES[1:5], strict=True):
            valid = lo in y and hi in y
            changes.append(
                dict(
                    **head,
                    lo=lo,
                    hi=hi,
                    complete=valid,
                    **(distance(y[lo], y[hi], w) if valid else {}),
                )
            )
    for rule, policy in product(RULES, POLICIES):
        pairs = []
        for s, p in product(SEEDS, TEST):
            vals = [bank[r, s, p, rule, k] for k, r in product(("original", policy), ROLES)]
            if all(v["complete"] for v in vals):
                a, b, c, d = [v["te_keV"] for v in vals]
                pairs.append((a - b, c - d))
        current = dict(rule=rule, policy=policy, completed=len(pairs), total=len(SEEDS) * len(TEST))
        if current["completed"] == current["total"]:
            x, y = np.array(pairs).T
            by_order = y.reshape(len(SEEDS), len(TEST)).mean(axis=1)
            current.update(
                te_diff=y.mean(),
                order_wins=(by_order < 0).sum().item(),
                wins=(y < 0).sum().item(),
                flips=(x * y < 0).sum().item(),
            )
        counts.append(current)
    output_files = {}
    for name, table in (("outcomes", rows), ("adjacent", changes), ("comparisons", counts)):
        file = dest / (name + ".csv")
        dense_table(file, table)
        output_files[name] = sha(file)
    seal(
        dest / "audit.json",
        dict(
            setup=sha(root / "setup.json"),
            files=output_files,
            records={k: sha(root / k / "complete.json") for k in CAPS},
            code=sha(Path(__file__)),
            runs=len(rows),
            failures=sum(not r["complete"] for r in rows),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.base, output(args.dest))
