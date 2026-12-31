"""Keep predictions frozen and exchange only the reference grid for the old power scan.

Also expose every per-frame error, including the influence of the known outlier, and
the average prediction across orders as a separately labeled descriptive statistic.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from multistep.archive import reference
from multistep.files import (
    EX,
    REF,
    load_arrays,
    output,
    read,
    sha,
    verify_inputs,
    write,
)
from multistep.metrics import FIELDS, UNITS, Profiles
from multistep.protocol import TEST, TIMES, TRAIN, VAL, require

from .design import SEEDS
from .evaluate import row_key
from .freeze import dense_table, read_lock
from .metrics import detail, pooled, trace
from .regime_score import pair_quality


def power_only(mw):
    a, b = (18, 20) if mw < 20 else (20, 22)
    data = []
    for p in (a, b):
        fp = REF / f"{p}MW/reference_2s.npz"
        verify_inputs([fp])
        q = load_arrays(fp)
        data.append(np.stack([q[k] for k in FIELDS], axis=-1))
    return data[0] + (mw - a) / (b - a) * (data[1] - data[0])


def old_grids(dest):
    checks = []
    times = []
    for mw in sorted((*TRAIN, VAL, *TEST)):
        x = []
        for level in ("coarse", "fine"):
            fp = REF / f"{mw}MW/{level}_all_steps.npz"
            verify_inputs([fp])
            v = load_arrays(fp)
            v["anchors"] = np.searchsorted(v["t_s"], TIMES)
            x.append(v)
        q, parts = pair_quality(str(mw), *x)
        checks.append(q)
        times.extend(parts)
    dense_table(dest / "old_grids.csv", checks)
    dense_table(dest / "old_intervals.csv", times)


def summarize(items, mw, profile, header):
    group = []
    for j, v in enumerate(items):
        row = replace(profile, prediction=v)
        group.append(detail(row))
    report = pooled(group)
    report["te_exclude_23_24"] = float(
        np.mean(
            [
                np.sqrt(max(0, 40 * v["te_mse"] - v["te_24"] ** 2) / 39) if mw == 23 else v["te_keV"]
                for v in group
            ]
        )
    )
    return dict(**header, power=mw, **report)


def sensitivity(base, dest):
    folder = base / "evaluation"
    lock, digest = read_lock(base)
    proof = read(folder / "done.json")
    cfg = read(folder / "setup.json")
    require(
        proof["setup"] == sha(folder / "setup.json") and cfg["choices"] == digest,
        "Missing test release",
    )
    params = read(EX / "checks/training_windows.json")
    keys = list(cfg["keys"])
    cases = []
    averaged = []
    events = []
    traces = []
    for mw in TEST:
        profiles = {}
        for grid in ("fine", "coarse"):
            geometry, target = reference(mw, coarse=grid == "coarse")
            profiles[grid] = Profiles(
                mw, **geometry, scales=np.array(params["scales"]), reference=target, prediction=target
            )
        for sampler, strategy, n in keys:
            header = dict(sampler=sampler, strategy=strategy, update=n)
            preds = []
            for s in SEEDS:
                tag = row_key(sampler, strategy, n, s)
                run = folder / tag
                m = read(run / f"{mw}.json")
                require(
                    sha(run / "complete.json") == proof["models"][tag]
                    and sha(run / f"{mw}.json") == read(run / "complete.json")["records"][str(mw)]
                    and sha(run / f"{mw}.npz") == m["data"],
                    "Changed model outputs",
                )
                if not m["complete"]:
                    continue
                v = load_arrays(run / f"{mw}.npz")
                np.testing.assert_array_equal(profiles["fine"].reference, v["reference"])
                preds.append(v["prediction"])
                for name, p in profiles.items():
                    rec = replace(p, prediction=v["prediction"])
                    stats = detail(rec)
                    cases.append(dict(**header, power=mw, seed=s, grid=name, **stats))
                    if name == "fine":
                        np.testing.assert_allclose(stats["score"], m["score"], rtol=1e-10)
                        signals = np.sqrt(trace(rec))
                        for t, y, step in zip(TIMES[1:], signals, m["steps"], strict=True):
                            traces.append(
                                dict(
                                    **header,
                                    power=mw,
                                    seed=s,
                                    t=t,
                                    ti=y[0],
                                    te=y[1],
                                    ne=y[2],
                                    accepted=step["accepted"],
                                    inner=sum(step["inner"]),
                                    outer=sum(step["outer"]),
                                )
                            )
            if len(preds) != len(SEEDS):
                continue
            for grid, p in profiles.items():
                averaged.append(summarize(preds, mw, p, dict(**header, grid=grid)))
            # Hold each seed-pair fixed, including the pre-training contribution.
            if n == 120:
                delta = (np.array(preds) - profiles["fine"].reference) / UNITS
                events.append(
                    dict(
                        **header,
                        power=mw,
                        sd_ne_80_r066=float(np.std(delta[:, -1, 16, 2], ddof=1)),
                        signed_ne_80_r066=float(np.mean(delta[:, -1, 16, 2])),
                        peak_abs_te_r066=float(np.max(abs(delta[:, :, 16, 1]))),
                    )
                )
        for name, p in profiles.items():
            averaged.append(
                summarize(
                    [power_only(mw)],
                    mw,
                    p,
                    dict(sampler="training", strategy="linear", update=0, grid=name),
                )
            )
    dense_table(dest / "reference_per_seed.csv", cases)
    dense_table(dest / "frames.csv", traces)
    dense_table(dest / "radial.csv", events)
    dense_table(dest / "reference_per_power.csv", averaged)
    bins = {}
    for r in averaged:
        key = r["sampler"], r["strategy"], r["update"], r["grid"]
        bins.setdefault(key, []).append(r)
    headline = []
    for key, rows in sorted(bins.items()):
        if len(rows) != len(TEST):
            continue
        a, b, n, g = key
        ignore = {"sampler", "strategy", "update", "grid", "power"}
        headline.append(
            dict(
                sampler=a,
                strategy=b,
                update=n,
                grid=g,
                **pooled([{k: v for k, v in r.items() if k not in ignore} for r in rows]),
            )
        )
    dense_table(dest / "reference.csv", headline)
    write(
        dest / "reference.json",
        dict(
            selection=lock["choices"],
            test=sha(folder / "done.json"),
            labels_only=True,
            tables={
                k: sha(dest / (k + ".csv"))
                for k in (
                    "reference",
                    "reference_per_power",
                    "reference_per_seed",
                    "frames",
                    "radial",
                    "old_grids",
                    "old_intervals",
                )
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--grids-only", action="store_true")
    args = cli.parse_args()
    dest = output(args.dest)
    old_grids(dest)
    if not args.grids_only:
        sensitivity(args.base, dest)
