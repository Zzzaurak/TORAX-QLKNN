"""Recompute the three-channel factorial and exact frame decompositions with NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import permutations, product
from pathlib import Path

import numpy as np

MASKS = tuple(f"{i:03b}" for i in range(8))
POWERS = (19, 17, 21, 23)
PAIRS = (*tuple(str(i) for i in range(5)), "warm")
SCHEMES = ("regular", "compact")
GRIDS = ("basic", "fine")
NAMES = ("ti", "te", "ne")
CHANNELS = ("ion", "electron", "particle")
STEPS = tuple(range(2, 81, 2))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def names(pair, mw, scheme, mask):
    return f"p{pair}_{mask}_{mw}_{scheme}"


def powers(pred, goal, w):
    require(
        pred.shape == goal.shape == (41, 16, 3)
        and np.all(pred > 0)
        and np.all(goal > 0)
        and w.shape == (41, 16)
        and np.all(w > 0),
        "Invalid forecast",
    )
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(pred[0], goal[0], atol=1.0e-12, rtol=1.0e-10)
    return np.einsum("ij,ijk->ik", w[1:], (pred[1:] - goal[1:]) ** 2)


def additive(squared):
    """Return RMSEs, six-order marginal effects and their exact additive time breakdown."""
    require(set(squared) == set(MASKS), "Incomplete channel factorial")
    a = np.stack([squared[k] for k in MASKS])
    require(
        a.ndim == 2 and a.shape[1] > 0 and np.isfinite(a).all() and a.min() >= 0,
        "Invalid per-frame squared errors",
    )
    n = a.shape[1]
    rmse = np.sqrt(a.mean(axis=1))
    marginal = []
    delta = []
    for order in permutations(range(3)):
        k = 0
        effects = np.zeros(3)
        curve = np.zeros((n, 3))
        for j in order:
            next_id = k + (4 >> j)
            effects[j] = rmse[k] - rmse[next_id]
            denom = (rmse[k] + rmse[next_id]) * n
            if denom:
                curve[:, j] = (a[k] - a[next_id]) / denom
            k = next_id
        np.testing.assert_allclose(curve.sum(axis=0), effects, atol=3.0e-13, rtol=1.0e-10)
        marginal.append(effects)
        delta.append(curve)
    net = rmse[0] - rmse[-1]
    parts = np.mean(marginal, axis=0)
    frames = np.mean(delta, axis=0)
    np.testing.assert_allclose(net, parts.sum(), atol=1.0e-13)
    np.testing.assert_allclose(frames.sum(axis=0), parts, rtol=1.0e-10, atol=1.0e-13)
    row = {"before": rmse[0], "after": rmse[-1], "total": net}
    for j, tag in enumerate(CHANNELS):
        row[tag] = parts[j]
        row["only_" + tag] = rmse[0] - rmse[4 >> j]
        row["min_" + tag] = min(v[j] for v in marginal)
        row["max_" + tag] = max(v[j] for v in marginal)
    return row, frames


def windows(name):
    out = {"all": np.ones(40, dtype=bool)}
    if name == "te":
        out["omit20_22"] = ~np.isin(STEPS, [20, 22])
    if name == "ne":
        out["stop78"] = np.array(STEPS) != 80
    return out


def factorial(group, sq, effects, frames):
    for j, name in enumerate(NAMES):
        for tag, keep in windows(name).items():
            header = {**group, "field": name}
            e = {k: v[keep, j] for k, v in sq.items()}
            row, profile = additive(e)
            effects.append({**header, "window": tag, **row})
            if tag != "all":
                continue
            den = 40 * (row["before"] + row["after"])
            direct = (e["000"] - e["111"]) / den if den else np.zeros(40)
            np.testing.assert_allclose(direct.sum(), row["total"], atol=1.0e-13)
            for t, v, d in zip(STEPS, profile, direct, strict=True):
                frames.append(
                    {
                        **header,
                        "t": t,
                        "direct": d,
                        "path_sum": v.sum(),
                        **dict(zip(CHANNELS, v, strict=True)),
                    }
                )


def marked_sites(group, local, rho, frames, sites):
    """Refine the two previously identified Te frames into spatial contributions."""
    # Flat 40 x 16 average equals the time average of the weighted radial sum.
    squared = {k: (16.0 * v).ravel() for k, v in local.items()}
    row, factors = additive(squared)
    factors = factors.reshape(40, 16, 3)
    denom = 40 * (row["before"] + row["after"])
    direct = (local["000"] - local["111"]) / denom if denom else np.zeros((40, 16))
    te = [r for r in frames[-120:] if r["field"] == "te"]
    np.testing.assert_allclose(
        factors.sum(axis=1), [[r[k] for k in CHANNELS] for r in te], rtol=1.0e-10, atol=1.0e-13
    )
    np.testing.assert_allclose(
        direct.sum(axis=1), [r["direct"] for r in te], rtol=1.0e-10, atol=1.0e-13
    )
    np.testing.assert_allclose(rho[:3], [0.26, 0.30, 0.34], rtol=0, atol=1.0e-12)
    for t in (20, 22):
        i = STEPS.index(t)
        for j, r in enumerate(rho):
            x = factors[i, j]
            sites.append(
                {
                    **group,
                    "t": t,
                    "rho": r,
                    "marked": j < 3,
                    "direct": direct[i, j],
                    "path_sum": x.sum(),
                    **dict(zip(CHANNELS, x, strict=True)),
                }
            )


def reference_key(mw, grid):
    return f"target_{mw}_{grid}"


def active_control(pair, mask, scheme):
    return mask in ("000", "111") and scheme == ("compact" if pair == "warm" else "regular")


def compute(z, records, pairs):
    require(len(pairs) == len(set(pairs)) and set(pairs) <= set(PAIRS), "Wrong comparisons")
    require(
        all(a.dtype == np.float64 and np.isfinite(a).all() for a in z.values()), "Invalid arrays"
    )
    need = {names(p, m, s, k) for p, m, s, k in product(pairs, POWERS, SCHEMES, MASKS)}
    require(set(records) == need, "Missing run records")
    fields = set()
    sites = []
    scores, effects, frames, controls = [], [], [], []
    for mw in POWERS:
        key = f"rho_{mw}"
        fields.add(key)
        rho = z[key]
        require(
            rho.shape == (16,)
            and rho.min() >= 0.25
            and rho.max() < 0.90
            and np.all(np.diff(rho) > 0),
            "Wrong grid",
        )
    for pair, mw, scheme, grid in product(pairs, POWERS, SCHEMES, GRIDS):
        group = {"pair": pair, "mw": mw, "schedule": scheme, "grid": grid}
        ref = reference_key(mw, grid)
        fields.update((ref, ref + "_weight"))
        y, w = z[ref], z[ref + "_weight"]
        local = {}
        sq = {}
        for mask in MASKS:
            key = names(pair, mw, scheme, mask)
            entry = records[key]
            header = {**group, "mask": mask, "complete": entry["complete"]}
            row = {**header, **dict.fromkeys((*NAMES, "no20_22", "to78", "calls", "inner"))}
            scores.append(row)
            if not entry["complete"]:
                require(key not in z and entry["reason"], "Failed path imputed")
                continue
            fields.add(key)
            profile = z[key]
            v = sq[mask] = powers(profile, y, w)
            local[mask] = (profile[1:, :, 1] - y[1:, :, 1]) ** 2 * w[1:]
            rmse = np.sqrt(v.mean(axis=0))
            if grid == "fine":
                np.testing.assert_allclose(rmse, entry["fine"], rtol=1.0e-9, atol=1.0e-12)
            row.update(dict(zip(NAMES, rmse, strict=True)))
            row.update(
                no20_22=np.sqrt(v[windows("te")["omit20_22"], 1].mean()),
                to78=np.sqrt(v[:-1, 2].mean()),
                calls=entry["calls"],
                inner=entry["inner"],
            )
            if active_control(pair, mask, scheme) and grid == "fine":
                other = "previous_" + key
                fields.add(other)
                old = powers(z[other], y, w)
                gap = abs(z[other] - profile)
                prior = np.sqrt(old.mean(axis=0))
                controls.append(
                    {
                        **header,
                        "old": prior[1],
                        "new": rmse[1],
                        "delta": rmse[1] - prior[1],
                        "ti_max": gap[..., 0].max(),
                        "te_max": gap[..., 1].max(),
                        "ne_max": gap[..., 2].max(),
                    }
                )
        if len(sq) == 8:
            factorial(group, sq, effects, frames)
            marked_sites(group, local, z[f"rho_{mw}"], frames, sites)
    require(set(z) == fields, "Missing or unbound profile")
    return {
        "scores": scores,
        "effects": effects,
        "frames": frames,
        "controls": controls,
        "sites": sites,
    }


def verify(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    require(
        meta["audit"] == sha(Path(__file__))
        and meta["profiles"] == sha(folder / "profiles.npz"),
        "Modified numerical evidence",
    )
    pairs = meta["pairs"]
    require(pairs == list(PAIRS), "Expected all six pairs")
    with np.load(folder / "profiles.npz", allow_pickle=False) as stream:
        tables = compute(dict(stream), meta["records"], pairs)
    require(set(meta["tables"]) == {k for k, v in tables.items() if v}, "Table inventory")
    for k, rows in tables.items():
        p = folder / (k + ".csv")
        if not rows:
            require(not p.exists(), "Unexpected results")
            continue
        require(meta["tables"][k] == sha(p), "Modified table")
        with p.open(encoding="utf8", newline="") as h:
            for a, b in zip(rows, csv.DictReader(h), strict=True):
                require(list(a) == list(b), "Wrong header")
                for col, v in a.items():
                    if v is None or isinstance(v, (int, bool, str)):
                        require(b[col] == ("" if v is None else str(v)), "Changed run")
                    else:
                        require(
                            math.isclose(v, float(b[col]), rel_tol=1.0e-9, abs_tol=1.0e-12),
                            "Inconsistent " + k + " " + col,
                        )
    print(
        "Neural channels",
        len(meta["records"]),
        "runs,",
        sum(not row["complete"] for row in meta["records"].values()),
        "failed,",
        len(tables["effects"]),
        "attributions,",
        len(tables["frames"]),
        "frames",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    verify(cli.parse_args().folder)
