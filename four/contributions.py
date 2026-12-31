"""Account for RMSE changes in physical units before averaging paired orders and powers."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, seal, sha
from multistep.metrics import RMSE
from multistep.protocol import TEST, TIMES, VAL, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .evaluate import row_key
from .freeze import dense_table, read_lock, snapshot
from .metrics import original, trace

POWERS = (VAL, *TEST)
BANDS = {
    "start": slice(0, 1),
    "early": slice(1, 10),
    "middle": slice(10, 34),
    "late": slice(34, 37),
    "before_end": slice(37, 39),
    "last": slice(39, 40),
}


def breakdown(baseline, candidate):
    """Two arrays of per-frame MSE, ending in time × channel. Positive values favor candidate."""
    a, b = np.asarray(baseline, float), np.asarray(candidate, float)
    require(
        a.shape == b.shape and a.ndim >= 2 and a.shape[-2:] == (40, 3), "Expected 40 paired frames"
    )
    require(np.isfinite(a + b).all() and np.all(a >= 0) and np.all(b >= 0), "Invalid MSE")
    n = a.shape[-2]
    x, y = (np.sqrt(t.mean(axis=-2, keepdims=True)) for t in (a, b))
    denom = n * (x + y)
    pieces = np.divide(a - b, denom, out=np.zeros_like(a), where=denom > 0)
    np.testing.assert_allclose(pieces.sum(axis=-2), (x - y).squeeze(-2), rtol=1e-11, atol=1e-14)

    # Delete an output timestamp from scoring only. Predictions are never restarted.
    def delete_each(z):
        return np.stack([np.delete(z, i, axis=-2).mean(axis=-2) ** 0.5 for i in range(n)], axis=-2)

    omitted = delete_each(a) - delete_each(b)
    return x.squeeze(-2), y.squeeze(-2), pieces, omitted


def grid(base, lock, binding, arm, update):
    """Use the stored complete rollouts, independently bound to their native training snapshots."""
    root = base / "evaluation"
    a, b, s = arm.sampler, arm.strategy, arm.seed
    label = row_key(a, b, update, s)
    d = root / label
    manifest = read(d / "complete.json")
    model = read(d / "model.json")
    require(
        binding["models"][label] == sha(d / "complete.json")
        and manifest["model"] == sha(d / "model.json")
        and model["binding"] == binding["setup"]
        and model["snapshot"] == snapshot(base, lock, arm, update)[1],
        "Unmatched checkpoint",
    )
    result = []
    for mw in POWERS:
        fp = d / f"{mw}.json"
        rec = read(fp)
        require(
            manifest["records"][str(mw)] == sha(fp)
            and rec["binding"] == manifest["model"]
            and rec["power"] == mw
            and rec["complete"]
            and rec["data"] == sha(fp.with_suffix(".npz")),
            "Incomplete or unpaired forecast",
        )
        v = load_arrays(fp.with_suffix(".npz"))
        tr = trace(original(mw, v["prediction"], v["reference"]))
        np.testing.assert_allclose(
            np.sqrt(tr.mean(axis=0)), [rec["metrics"][k] for k in RMSE], rtol=1e-11, atol=1e-14
        )
        result.append(tr)
    return np.stack(result)


def summarize(terms, tags):
    """Report contributions, sign stability and within-cell leave-one-timestamp-out effects."""
    x, y, fractions, omitted = terms
    rows, times = [], []
    for label, subset in [("test", slice(1, None)), *((str(p), [i]) for i, p in enumerate(POWERS))]:
        before, after = [z[:, subset].mean(axis=1) for z in (x, y)]
        gap = before - after
        pieces, removal = [z[:, subset].mean(axis=(0, 1)) for z in (fractions, omitted)]
        for k, name in enumerate(RMSE):
            part = {key: float(pieces[sel, k].sum()) for key, sel in BANDS.items()}
            total = float(gap[:, k].mean())
            np.testing.assert_allclose(sum(part.values()), total, atol=1e-14)
            item = {**tags, "group": label, "metric": name}
            rows.append(
                {
                    **item,
                    "baseline": before[:, k].mean(),
                    "value": after[:, k].mean(),
                    "gain": total,
                    "wins": int((gap[:, k] > 0).sum()),
                    "first_four": gap[:-1, k].mean(),
                    "last_order": gap[-1, k],
                    **part,
                    "omit_min": removal[:, k].min(),
                    "omit_max": removal[:, k].max(),
                    "omissions_improve": int((removal[:, k] > 0).sum()),
                }
            )
            for i, t in enumerate(TIMES[1:]):
                times.append(
                    {
                        **item,
                        "time_s": t,
                        "contribution": pieces[i, k],
                        "without_time": removal[i, k],
                    }
                )
    return rows, times


def run(base, dest):
    lock, digest = read_lock(base)
    root = base / "evaluation"
    binding = read(root / "done.json")
    require(
        binding["setup"] == sha(root / "setup.json")
        and read(root / "setup.json")["choices"] == digest,
        "Incomplete evaluation",
    )
    ref = tuple(lock["choices"]["reference"])
    entries = [(a, b, BUDGET) for a, b in product(SAMPLERS, STRATEGIES)]
    keys = list(dict.fromkeys([*entries, tuple(lock["choices"]["primary"]), ("A", "mean", 0)]))
    tensors = {
        k: np.stack([grid(base, lock, binding, Arm(k[0], k[1], s), k[2]) for s in SEEDS])
        for k in keys
    }
    bands, frames = [], []
    for key in keys:
        controls = [ref]
        if key in entries:
            controls.extend([(key[0], "mean", BUDGET), ("A", key[1], BUDGET)])
        for peer in dict.fromkeys(controls):
            if key == peer:
                continue
            tags = {"candidate": "-".join(map(str, key)), "control": "-".join(map(str, peer))}
            rows, times = summarize(breakdown(tensors[peer], tensors[key]), tags)
            bands.extend(rows)
            frames.extend(times)
    dense_table(dest / "bands.csv", bands)
    dense_table(dest / "frames.csv", frames)
    seal(
        dest / "checks.json",
        {
            "lock": digest,
            "evaluation": sha(root / "done.json"),
            "code": sha(Path(__file__)),
            "methods": len(keys),
            "comparisons": len(bands) // (len(RMSE) * (len(POWERS) + 1)),
            "bands": sha(dest / "bands.csv"),
            "frames": sha(dest / "frames.csv"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest))
