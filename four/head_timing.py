"""Post-hoc endpoint leverage in the paired particle-head controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, sha, write
from multistep.protocol import TEST, TIMES, VAL, require

from .design import SEEDS
from .freeze import dense_table, read_lock
from .head_results import read_outputs
from .metrics import detail, original, trace
from .recheck_head import METHODS
from .strong import HASHES

PARTS = {
    "early": slice(None, 34),
    "late": slice(34, 37),
    "before_end": slice(37, 39),
    "last": slice(39, 40),
}


def split(before, after):
    """Inputs are per-frame squared errors, indexed by order, power and time."""
    require(
        before.shape == after.shape and before.ndim == 3 and before.shape[-1] == 40,
        "Matched scored frames",
    )
    require(
        np.isfinite(before + after).all() and min(before.min(), after.min()) >= 0,
        "Invalid squared error",
    )
    base, estimate = before.mean(axis=(0, 1)), after.mean(axis=(0, 1))
    total = base.sum()
    require(total > 0, "Positive baseline energy required")
    gains = base - estimate
    curve = [
        dict(
            t=t, ref_rms=float(a**0.5), alt_rms=float(b**0.5), mse_improvement=d, scaled_gain=d / total
        )
        for t, a, b, d in zip(TIMES[1:], base, estimate, gains, strict=True)
    ]
    stats = dict(net=float(gains.sum() / total), denominator=int(before.shape[0] * before.shape[1]))
    for key, k in (("", 40), ("to78_", 39), ("to74_", 37)):
        # Use the original aggregation rule separately at each endpoint.
        ref, alt = [np.sqrt(a[:, :, :k].mean(axis=2)) for a in (before, after)]
        stats.update(
            {
                key + "baseline": ref.mean(),
                key + "candidate": alt.mean(),
                key + "wins": int((alt.mean(axis=1) < ref.mean(axis=1)).sum()),
                key + "wins_by_power": int((alt < ref).sum()),
            }
        )
    for key, sl in PARTS.items():
        stats[key] = gains[sl].sum() / total
        stats[key + "_rms_before"] = base[sl].mean() ** 0.5
        stats[key + "_rms_after"] = estimate[sl].mean() ** 0.5
    np.testing.assert_allclose(sum(stats[k] for k in PARTS), stats["net"], atol=1e-12)
    return stats, curve


def run(base, dest):
    lock, selection = read_lock(base)
    prior, proof, _ = read_outputs(base, lock)
    traces = {}
    for r in prior:
        order = r["order"]
        folder = base / "head_check" / order / "prior"
        mw = int(r["power"])
        tag = r["tag"]
        top = r["model"] if order == "history" else tag[0]
        suffix = "" if order == "history" else order
        require(top + suffix + r["kind"] == tag and r["complete"] == "True", "Incomplete branch pair")
        data = load_arrays(folder / f"{r['method']}_{tag}_{mw}.npz")
        obj = original(mw, data["prediction"], data["reference"])
        rec = detail(obj)
        for key in ("ti_keV", "te_keV", "ne_1e19_m3", "ne_76_80", "ne_80"):
            np.testing.assert_allclose(float(r[key]), rec[key], rtol=1e-10)
        idx = 0 if order == "history" else int(order)
        traces[top, r["method"], mw, idx, r["kind"]] = trace(obj)
    count = 6 * len(SEEDS) + 2 * len(HASHES)
    require(len(traces) == count * len(METHODS) * (1 + len(TEST)), "Missing branch traces")
    rows, series = [], []
    for top in ("A", "D", *HASHES):
        n = 1 if top in HASHES else len(SEEDS)
        for method in METHODS:
            for grp, power in (("test", TEST), ("val", (VAL,)), *((str(k), (k,)) for k in TEST)):
                for kind in ("tail", "span", "reverse") if top == "A" else ("tail",):
                    a, b = [
                        np.array([[traces[top, method, mw, j, q] for mw in power] for j in range(n)])
                        for q in ("base", kind)
                    ]
                    for ch, key in enumerate(("ti", "te", "ne")):
                        common = dict(
                            trainer=top, method=method, subset=grp, branch=kind, channel=key, orders=n
                        )
                        stats, curve = split(a[..., ch], b[..., ch])
                        rows.append(dict(**common, **stats))
                        series.extend(dict(**common, **v) for v in curve)
    dense_table(dest / "curves.csv", series)
    dense_table(dest / "parts.csv", rows)
    write(
        dest / "done.json",
        dict(
            selection=selection,
            records=proof,
            script=sha(Path(__file__)),
            curves=sha(dest / "curves.csv"),
            parts=sha(dest / "parts.csv"),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest))
