"""Paired regime replacement schedules, fixed before checking any expanded model."""

from __future__ import annotations

from itertools import product

import numpy as np

from multistep.protocol import TRAIN, require

from .design import BUDGET, SEEDS, plan
from .physical_data import TRAIN_EXTRA

EPOCHS = 8
UPDATES = 1181
LR = 6e-6
PRE = ("none", "old", "mix")
ORIGINS = ("old", "mix")
CELLS = tuple(product(PRE, ORIGINS))
STAGES = ("check", "early", "windows", "flux", "rest", "all")


def tasks(stage):
    """Partition the same six cells by the physical inputs available to the run."""
    require(stage in STAGES, "Unknown transfer stage")
    held = (("none", "old"), ("old", "old"))
    if stage == "check":
        return ()
    if stage == "early":
        return held
    if stage == "windows":
        # True L2 trajectories are complete. No new point labels have been read yet.
        return tuple(k for k in CELLS if k[0] != "mix" and k[1] == "mix")
    if stage == "flux":
        return tuple(k for k in CELLS if k[0] == "mix")
    if stage == "rest":
        return tuple(k for k in CELLS if k not in held)
    return CELLS


def stream(rng, rows: int, count: int):
    return np.concatenate([rng.permutation(rows) for _ in range((count + rows - 1) // rows)])[
        :count
    ].astype(np.int32)


def paired_stream(rng, rows: int, count: int, batch: int):
    """Visit all rows per pass in both the full control and its retained half.

    Simply dropping the back half of each batch in a shuffled stream can omit
    rows. Fill one control permutation at a time, choosing its shared positions
    from rows still unseen in the retained stream. At a retained-pass boundary,
    draw the start of the next pass from the complement of the finishing rows.
    This also keeps the control a permutation when rows is not a multiple of
    the batch width.
    """
    require(rows > 0 and count > 0 and batch > 0 and batch % 2 == 0, "Invalid paired stream")
    unseen = np.ones(rows, dtype=bool)
    result = np.empty(count, dtype=np.int32)
    for start in range(0, count, rows):
        block = result[start : start + rows]
        shared = (start + np.arange(len(block))) % batch < batch // 2
        need = int(shared.sum())
        order = rng.permutation(rows)
        available = unseen[order]
        keep = order[available][:need]
        if len(keep) == need:
            unseen[keep] = False
        else:
            new = order[~available][: need - len(keep)]
            unseen.fill(True)
            unseen[new] = False
            keep = np.concatenate((keep, new))
        block[shared] = keep
        spare = np.ones(rows, dtype=bool)
        spare[keep] = False
        block[~shared] = order[spare[order]][: len(block) - need]
    return result


def batches(seed, first_size, extra_size, batch):
    """The retained half is bit-identical in both groups. Each pool cycles through permutations."""
    require(
        seed in SEEDS and first_size > 0 and extra_size > 0 and batch in (128, 256), "Batch definition"
    )
    rng = np.random.default_rng(seed + batch + 120)
    full = paired_stream(rng, first_size, EPOCHS * UPDATES * batch, batch).reshape(
        EPOCHS, UPDATES, batch
    )
    other = stream(rng, extra_size, EPOCHS * UPDATES * batch // 2).reshape(EPOCHS, UPDATES, batch // 2)
    mixed = full.copy()
    mixed[:, :, batch // 2 :] = other + first_size
    return full, mixed


def replacement(seed):
    """Switch 60 of 120 D windows, preserving all times and all 256-row auxiliary batches."""
    seq = plan(seed)
    rng = np.random.default_rng(seed + 631)
    mw, t = seq["D"].T
    index = np.array([TRAIN.index(i) for i in mw])
    band = t // 10
    flip = (index + band + np.arange(BUDGET) // 24 + int(rng.integers(2))) % 2 == 0
    code = np.full(BUDGET, -1, dtype=np.int32)
    names = rng.permutation(len(TRAIN_EXTRA))
    cursor = 0
    for k in rng.permutation(8):
        pos = np.flatnonzero((band == k) & flip)
        tags = names[np.arange(cursor, cursor + len(pos)) % len(names)]
        cursor += len(pos)
        code[pos] = rng.permutation(tags)
    require(sum(flip) == 60 and np.all(np.bincount(index[flip]) == 20), "Unmatched old powers")
    require(np.all(np.bincount(code[flip]) == 12), "Unmatched additional regimes")
    for k in range(8):
        require(
            set(code[(band == k) & flip]) == set(range(len(TRAIN_EXTRA))), "Incomplete time coverage"
        )
    return code


def orders(seed):
    seq = plan(seed)
    return dict(origins=seq["D"], replaced=replacement(seed), point=seq["point"])


def label(pre, windows, seed):
    require((pre, windows) in CELLS and seed in SEEDS, "Unknown cell")
    return f"{pre}-{windows}-{seed}"
