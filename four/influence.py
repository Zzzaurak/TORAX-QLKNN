"""Outlier and startup sensitivity of the fixed-weight timestep results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, sha, write
from multistep.protocol import TEST, TIMES, require

from .freeze import dense_table
from .integrators import SCHEMES
from .metrics import original, trace


def energy(source, name):
    done = read(source / "test/done.json")
    result = []
    for mw in TEST:
        f = source / f"test/{name}_{mw}.json"
        r = read(f)
        require(done["by_case"][f.stem] == sha(f), "Changed timestep proof")
        if not r["complete"]:
            return None
        require(sha(f.with_suffix(".npz")) == r["data"], "Changed predicted states")
        z = load_arrays(f.with_suffix(".npz"))
        result.append(trace(original(mw, z["internal_state"][z["targets"]])))
    return np.stack(result)


def details(a):
    t = a[:, :, 1]
    i, j = np.unravel_index(t.argmax(), t.shape)
    return dict(
        te=float(np.sqrt(t.mean(axis=1)).mean()),
        ti=float(np.sqrt(a[:, :, 0].mean(axis=1)).mean()),
        ne=float(np.sqrt(a[:, :, 2].mean(axis=1)).mean()),
        te_4_end=float(np.sqrt(t[:, 1:].mean(axis=1)).mean()),
        te_excluding_23_24=float(
            np.mean(
                [
                    np.sqrt(np.delete(y, 11).mean()) if k == 23 else np.sqrt(y.mean())
                    for k, y in zip(TEST, t, strict=True)
                ]
            )
        ),
        te_max_mw=TEST[i],
        te_max_t=int(TIMES[j + 1]),
        te_max=float(np.sqrt(t[i, j])),
        te_mse=float(t.mean()),
        te_23_24=float(np.sqrt(t[TEST.index(23), 11])),
        te_2=float(np.sqrt(t[:, 0]).mean()),
        ne_tail_share=float(a[:, -3:, 2].sum() / a[:, :, 2].sum()),
    )


def contrast(a, b):
    d = a[:, :, 1] - b[:, :, 1]
    total = d.sum()
    return dict(
        shift_te_square_sum=float(total),
        first_shift=float(d[:, 0].sum()),
        peak_shift=float(d[TEST.index(23), 11]),
        first_fraction=float(d[:, 0].sum() / total) if abs(total) > 1e-14 else None,
        peak_fraction=float(d[TEST.index(23), 11] / total) if abs(total) > 1e-14 else None,
        te_improved_frames=int((d > 0).sum()),
        te_worse_frames=int((d < 0).sum()),
    )


def run(dest, principal, warm):
    rows = []
    receipt = {}
    primary = {}
    items = [("joint", principal)]
    if warm is not None:
        items.append(("warm", warm))
    for label, src in items:
        receipt[label] = sha(src / "test/done.json")
        baseline = energy(src, "resolved")
        for name in SCHEMES:
            x = energy(src, name)
            if x is None:
                rows.append(dict(weights=label, scheme=name, complete=False))
                continue
            rows.append(
                dict(weights=label, scheme=name, complete=True, **details(x), **contrast(baseline, x))
            )
            primary[label, name] = x
    dense_table(dest / "influence.csv", rows)
    proof = dict(source=receipt, influence=sha(dest / "influence.csv"))
    if warm is not None:
        matched = []
        for name in SCHEMES:
            if ("joint", name) in primary and ("warm", name) in primary:
                a, b = primary["warm", name], primary["joint", name]
                before, after = details(a), details(b)
                paired = {}
                for field in ("te", "ti", "ne", "te_4_end", "te_excluding_23_24", "te_23_24"):
                    paired["warm_" + field] = before[field]
                    paired["joint_" + field] = after[field]
                    paired["pct_" + field] = 100.0 * (1.0 - after[field] / before[field])
                matched.append(dict(scheme=name, **paired, **contrast(a, b)))
        dense_table(dest / "warm_joint.csv", matched)
        proof["warm_vs_joint"] = sha(dest / "warm_joint.csv")
    write(dest / "influence.json", proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("primary", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--warm", type=Path)
    args = cli.parse_args()
    run(output(args.dest), args.primary, args.warm)
