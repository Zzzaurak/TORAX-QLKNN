"""Paired post-selection comparisons. The independent training unit is the paired order.

Repeated powers and 40 scoring times are never treated as optimization replicates.
"""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import output, read, sha, write
from multistep.protocol import TEST, VAL, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES
from .freeze import dense_table, read_lock

MEASURES = (
    "score",
    "ti_keV",
    "te_keV",
    "te_drop_peak",
    "ne_1e19_m3",
    "ne_2_68",
    "ne_70_80",
    "ne_76_80",
    "ne_80",
    "ne_80_bias",
    "ne_80_r066",
    "te_2",
    "te_4_80",
    "te_24",
    "te_22_80",
    "score_2_74",
    "score_76_80",
)
METRIC = ("score", "ti_keV", "te_keV", "ne_1e19_m3")
SAMPLING = (
    ("B", "A"),
    ("C", "A"),
    ("D", "A"),
    ("E", "A"),
    ("U", "A"),
    ("C", "U"),
    ("E", "U"),
    ("D", "B"),
    ("C", "B"),
    ("E", "B"),
)
PAIRS = tuple((k, "mean") for k in STRATEGIES[1:]) + (
    ("heads", "shared"),
    ("heads", "sparse"),
    ("sparse", "shared"),
)


def rows(fp):
    with fp.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def comparison(pairs):
    """An exact enumeration of sign flips, used descriptively with five orders."""
    a, b = np.asarray(pairs, dtype=np.float64).T
    require(a.shape == (len(SEEDS),) and np.isfinite(a + b).all(), "Need five valid matched pairs")
    d = a - b
    observed = np.abs(d.sum())
    flips = np.array(list(product([-1.0, 1.0], repeat=len(d))))
    extreme = np.abs(flips @ d) >= observed - max(1e-18, 1e-12 * observed)
    fewer = np.array([np.delete(d, i).mean() for i in range(len(d))])
    return dict(
        value=float(a.mean()),
        baseline=float(b.mean()),
        difference=float(d.mean()),
        reduction_pct=None if b.mean() <= 0 else float(-100 * d.mean() / b.mean()),
        paired_sd=float(d.std(ddof=1)),
        first_four_value=float(a[:-1].mean()),
        first_four_baseline=float(b[:-1].mean()),
        first_four_difference=float(d[:-1].mean()),
        fifth_difference=float(d[-1]),
        lowest=float(d.min()),
        highest=float(d.max()),
        wins=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        leave_min=float(fewer.min()),
        leave_max=float(fewer.max()),
        flip_fraction=float(extreme.mean()),
    )


def key(r):
    return r["sampler"], r["strategy"], int(r["update"])


def ablations(lock):
    ref = tuple(lock["choices"]["reference"])
    for role, choice in lock["choices"].items():
        yield "selection", role, tuple(choice), ref
    for a, b in product(SAMPLERS, STRATEGIES):
        yield "fixed", a + "-" + b, (a, b, BUDGET), ref
    for s in STRATEGIES:
        for a, b in SAMPLING:
            yield "sampler", s, (a, s, BUDGET), (b, s, BUDGET)
    for s in SAMPLERS:
        for a, b in PAIRS:
            yield "strategy", s, (s, a, BUDGET), (s, b, BUDGET)
    yield "starting_point", "A", ref, ("A", "mean", 0)
    yield "starting_point", "primary", tuple(lock["choices"]["primary"]), ("A", "mean", 0)


def reduce_power(rows_in):
    bank = {}
    for r in rows_in:
        bank.setdefault((key(r), int(r["seed"])), {})[int(r["power"])] = r
    result = {}
    for (group, seed), m in bank.items():
        for tag, subset in [("val", (VAL,)), ("test", TEST), *((str(k), (k,)) for k in TEST)]:
            require(set(m) == {VAL, *TEST}, "Missing trace")
            if not all(m[j]["complete"] == "True" for j in subset):
                continue
            values = {
                k: float(np.mean([float(m[j][k]) for j in subset]))
                for k in MEASURES
                if k != "te_drop_peak"
            }

            def excluded(j):
                if j != 23:
                    return float(m[j]["te_keV"])
                mse = 40.0 * float(m[23]["te_mse"])
                peak = float(m[23]["te_24"]) ** 2
                return np.sqrt(max(mse - peak, 0.0) / 39)

            values["te_drop_peak"] = float(np.mean([excluded(j) for j in subset]))
            result[tag, group, seed] = values
    return result


def contrasts(lock, results):
    changes = []
    for cat, label, a, b in ablations(lock):
        for stage in ("val", "test", *(str(k) for k in TEST)):
            for k in MEASURES:
                pairs = []
                for seed in SEEDS:
                    if (stage, a, seed) in results and (stage, b, seed) in results:
                        pairs.append((results[stage, a, seed][k], results[stage, b, seed][k]))
                r = dict(
                    effect=cat,
                    condition=label,
                    challenger="-".join(map(str, a)),
                    reference="-".join(map(str, b)),
                    group=stage,
                    measure=k,
                    count=len(pairs),
                )
                if len(pairs) == len(SEEDS):
                    r.update(comparison(pairs))
                    if "bias" in k or "r066" in k:
                        r.update(reduction_pct=None, wins=None)
                changes.append(r)
    return changes


def gradients(file):
    stats = []
    groups = {}
    for v in rows(file):
        p = v["sampler"], v["strategy"], int(v["seed"])
        groups.setdefault(p, []).append(v)
    for (a, b, seed), values in sorted(groups.items()):
        require(len(values) == BUDGET, "Wrong number of updates")
        for label, condition in (
            ("all", lambda t: True),
            ("early", lambda t: t < 20),
            ("middle", lambda t: 20 <= t < 60),
            ("late", lambda t: t >= 60),
            ("terminal", lambda t: t >= 72),
        ):
            part = [v for v in values if condition(int(v["start"]))]
            rec = dict(sampler=a, strategy=b, seed=seed, band=label, updates=len(part))
            if part:

                def x(k):
                    return np.array([float(v[k]) for v in part])

                for pair in ("ie", "in", "en"):
                    for space in ("full", "trunk", "last", "post"):
                        name = space + "_" + pair
                        z = x(name)
                        rec[name + "_neg"] = np.mean(z < -1e-10)
                        rec[name + "_neg_strict"] = np.mean(z < 0)
                        rec[name + "_strong"] = np.mean(z < -0.5)
                        rec[name + "_mean"] = z.mean()
                for j in ("ti", "te", "ne", "local"):
                    rec[j + "_loss"] = x(j).mean()
                    rec[j + "_norm"] = x("full_norm_" + j).mean()
                    rec[j + "_coef"] = x("coef_" + j).mean()
                    rec[j + "_coef_end"] = x("coef_" + j)[-1]
                    rec[j + "_opposed"] = np.mean(x("raw_" + j) < 0)
                    rec[j + "_adam_opposed"] = np.mean(x("adam_" + j) < 0)
                    rec[j + "_alignment"] = x("adam_" + j).mean()
                rec["clipped"] = np.mean(x("norm") > 1.0)
            stats.append(rec)
    return stats


def factors(z):
    """Effects averaged paired within each order, explicit about the crossed conditions."""
    out = []
    for stage in ("val", "test"):
        for metric in MEASURES:
            for name, levels, others in (
                ("sampler", SAMPLING, STRATEGIES),
                ("strategy", PAIRS, SAMPLERS),
            ):
                for a, b in levels:

                    def mean(seed, k):
                        keys = [(k, u, BUDGET) if name == "sampler" else (u, k, BUDGET) for u in others]
                        return float(np.mean([z[stage, key, seed][metric] for key in keys]))

                    v = dict(group=stage, effect=name, measure=metric, challenger=a, reference=b)
                    try:
                        pairs = [(mean(s, a), mean(s, b)) for s in SEEDS]
                    except KeyError:
                        v["complete"] = False
                    else:
                        v.update(complete=True, **comparison(pairs))
                        if "bias" in metric or "r066" in metric:
                            v.update(reduction_pct=None, wins=None)
                    out.append(v)
    return out


def run(base, dest):
    lock, sig = read_lock(base)
    folder = base / "evaluation"
    meta = read(folder / "done.json")
    require(
        meta["setup"] == sha(folder / "setup.json")
        and read(folder / "setup.json")["choices"] == sig
        and all(sha(folder / (k + ".csv")) == v for k, v in meta["files"].items()),
        "Holdout result changed",
    )
    for k, w in meta["models"].items():
        src = folder / k
        done = read(src / "complete.json")
        require(
            w == sha(src / "complete.json") and done["model"] == sha(src / "model.json"),
            "Model binding",
        )
        for m, v in done["records"].items():
            fp = src / (m + ".json")
            require(
                v == sha(fp) and read(fp)["data"] == sha(src / (m + ".npz")), "Forecast record changed"
            )
    bank = reduce_power(rows(folder / "per_power.csv"))
    for r in rows(folder / "per_seed.csv"):
        if r["complete"] != "True":
            continue
        stats = bank["test", key(r), int(r["seed"])]
        np.testing.assert_allclose(
            [float(r[k]) for k in METRIC], [stats[k] for k in METRIC], rtol=1e-11
        )
    dense_table(dest / "contrasts.csv", contrasts(lock, bank))
    dense_table(dest / "marginal.csv", factors(bank))
    dense_table(dest / "gradients.csv", gradients(base / "selection/updates.csv"))
    write(
        dest / "evidence.json",
        dict(
            choices=lock["choices"],
            lock=sig,
            evaluation=sha(folder / "done.json"),
            comparisons=sha(dest / "contrasts.csv"),
            marginal=sha(dest / "marginal.csv"),
            gradients=sha(dest / "gradients.csv"),
            failed=meta["failed"],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest))
