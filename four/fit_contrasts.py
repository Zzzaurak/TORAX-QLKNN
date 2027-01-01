"""Factorial differences within each training order. Powers and seeds are never pooled as iid."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

from multistep.protocol import TEST, VAL, require

from .design import SEEDS
from .fit_design import CELLS, LEVELS, METHODS, PRE, label

FIELDS = ("ti", "te", "ne", "dense_te", "calls", "inner")
AXES = ("training", "pre", "method")
LEVEL = (tuple(LEVELS), PRE, METHODS)
POWERS = (VAL, *TEST)
SLOTS = (*SEEDS, "native")


def pairs():
    for i, key in enumerate(AXES):
        for cell in CELLS:
            if cell[i] == LEVEL[i][0]:
                yield key, cell, (*cell[:i], LEVEL[i][1], *cell[i + 1 :])


def paired(x, y):
    """Rows are seed orders, columns are separate powers, right minus left."""
    require(
        x.shape == y.shape
        and x.ndim == 2
        and x.shape[0] in (1, 5)
        and min(x.shape) > 0
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Invalid paired block",
    )
    delta = y - x
    by_order = delta.mean(axis=1)
    alt = delta.mean(axis=0)
    row = {
        "control": float(x.mean()),
        "trial": float(y.mean()),
        "delta": float(delta.mean()),
        "percent": float(100 * delta.mean() / x.mean()) if x.mean() else None,
        "wins": int((by_order < 0).sum()),
        "orders": len(by_order),
        "worst_order": float(by_order.max()),
        "best_order": float(by_order.min()),
        "powers_won": int((alt < 0).sum()),
        "powers": len(alt),
    }
    for prefix, changes in (("order", by_order), ("power", alt)):
        if len(changes) > 1:
            drop = (changes.sum() - changes) / (len(changes) - 1)
            row[prefix + "_drop_max"] = float(np.max(drop))
            row[prefix + "_drop_min"] = float(np.min(drop))
    return row


def contrasts(values):
    """Average the per-cell power score within each seed before taking signed contrasts."""
    require(set(values) == set(CELLS), "Need the eight treatment cells")
    block = np.stack([values[c] for c in CELLS])
    require(block.ndim == 3 and np.isfinite(block).all(), "Invalid treatment scores")
    # Use +1 for the second named level, -1 for the first. For two
    # factors the result is a difference of differences at fixed third level,
    # averaged across its two levels. Three factors yield the unscaled triple difference.
    signs = np.array(
        [[1 if cell[i] == a[1] else -1 for i, a in enumerate(LEVEL)] for cell in CELLS]
    )
    out = {}
    for n in (1, 2, 3):
        for dims in combinations(range(3), n):
            w = np.prod(signs[:, dims], axis=1) / 2 ** (3 - n)
            effect = np.einsum("i,ijk->jk", w, block)
            out["*".join(AXES[j] for j in dims)] = effect
    return out


def summarize(bank):
    """Incomplete cells remain visible and never contribute a partial mean or a contrast."""
    require(set(bank) == set(product(CELLS, SLOTS, POWERS)), "Incomplete result index")
    rows = []
    differences = []
    effects = []
    for sample in (*POWERS, "repeat"):
        powers = TEST if sample == "repeat" else (sample,)
        for mode, orders in (("individual", SEEDS), ("native", ("native",))):
            blocks = {}
            for cell in CELLS:
                items = [bank[cell, s, m] for s, m in product(orders, powers)]
                ok = sum(x is not None for x in items)
                rec = {
                    "sample": sample,
                    "mode": mode,
                    "model": label(cell),
                    "complete": ok,
                    "expected": len(items),
                }
                if ok == len(items):
                    blocks[cell] = block = {
                        k: np.array([float(x[k]) for x in items]).reshape(
                            len(orders), len(powers)
                        )
                        for k in FIELDS
                    }
                    require(
                        all(
                            np.isfinite(v).all() and v.min() >= 0
                            for v in block.values()
                        ),
                        "Invalid score",
                    )
                    rec.update({k: float(v.mean()) for k, v in block.items()})
                rows.append(rec)
            for axis, a, b in pairs():
                for k in FIELDS:
                    good = a in blocks and b in blocks
                    item = {
                        "sample": sample,
                        "mode": mode,
                        "contrast": axis,
                        "left": label(a),
                        "right": label(b),
                        "metric": k,
                        "complete": good,
                    }
                    if good:
                        item.update(paired(blocks[a][k], blocks[b][k]))
                    differences.append(item)
            if len(blocks) == len(CELLS):
                for k in FIELDS:
                    for key, d in contrasts({c: blocks[c][k] for c in CELLS}).items():
                        v = d.mean(axis=1)
                        effects.append(
                            {
                                "sample": sample,
                                "mode": mode,
                                "effect": key,
                                "metric": k,
                                "delta": float(v.mean()),
                                "min": float(v.min()),
                                "max": float(v.max()),
                                "orders": len(v),
                                "negative": int((v < 0).sum()),
                            }
                        )
    return rows, differences, effects
