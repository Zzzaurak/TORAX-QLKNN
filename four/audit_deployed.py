"""Paired, post-selection deployment controls using only arrays, digests and NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

ACTIONS = ("mean", "pcgrad", "gradnorm", "uncertainty", "shared", "heads", "sparse")
SAMPLERS = tuple("ABCDEU")
ORDERS = tuple(range(5))
SEEDS = tuple(20261210 + 101 * i for i in ORDERS)
TEST = (17, 21, 23)
POWERS = (19, *TEST)
SCHEDULES = ("regular", "quarter", "half")
GRIDS = ("basic", "fine")
ARMS = tuple(product(SAMPLERS, ACTIONS))
A = ("A", "mean")
D = ("D", "pcgrad")
METRICS = ("ti", "te", "ne", "score", "te_omit", "ne_to78", "te24")
TOTALS = (*METRICS, "calls", "inner")
BUDGETS = {"quarter": 0.25, "half": 0.5}
TIMES = np.arange(0.0, 81.0, 2.0)
EPS = 1.0e-8


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def label(arm, i):
    return f"{arm[0]}-{arm[1]}-{SEEDS[i]}"


def key(mw, arm, i, scheme):
    return f"p{mw}_{label(arm, i)}_{scheme}"


def clock(c, scheme):
    need(
        c.ndim == 2 and c.shape[1] == 6 and 1 <= len(c) <= 768, "Misaligned step record"
    )
    t = np.r_[0.0, c[:, 1]]
    np.testing.assert_allclose(t[:-1], c[:, 0], rtol=0, atol=EPS)
    goals = 2 + 2 * np.floor((t[:-1] + EPS) / 2.0)
    limits = np.where(t[:-1] < 2 - EPS, 1 / 64, BUDGETS[scheme])
    np.testing.assert_allclose(
        c[:, 2], np.minimum(limits, goals - t[:-1]), rtol=0, atol=EPS
    )
    need(
        abs(t[-1] - 80.0) < EPS
        and (np.diff(t) > 0).all()
        and (np.diff(t) <= c[:, 2] + EPS).all()
        and np.array_equal(c[:, 3:], np.rint(c[:, 3:]))
        and c[:, 3:].min() >= 0
        and np.all(c[:, 5] == 0),
        "Step error",
    )
    out = np.searchsorted(t, TIMES - EPS)
    need(out[-1] == len(c) and np.all(abs(t[out] - TIMES) < EPS), "Missed node")
    return int(out[1])


def metrics(x, y, w, s):
    need(
        x.shape == y.shape == (41, 16, 3) and w.shape == (41, 16) and s.shape == (3,),
        "Wrong shape",
    )
    need(min(x.min(), y.min(), w.min(), s.min()) > 0, "Invalid physical field")
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(x[0], y[0], atol=1.0e-11, rtol=1.0e-11)
    e = np.sum(w[1:, :, None] * (x[1:] - y[1:]) ** 2, axis=1)
    r = np.sqrt(e.mean(axis=0))
    return dict(
        zip(
            METRICS,
            (
                *r,
                np.mean(e / s**2),
                np.sqrt(e[~np.isin(TIMES[1:], [20, 22]), 1].mean()),
                np.sqrt(e[:-1, 2].mean()),
                np.sqrt(e[11, 1]),
            ),
            strict=True,
        )
    )


def average(rows, cols=TOTALS):
    need(len(rows) > 0, "No group")
    if any(r is None for r in rows):
        return None
    return {k: fmean(float(r[k]) for r in rows) for k in cols}


def choose(validation, rule):
    """Use no test-power values, including during a fold-specific selection."""
    need(
        rule in ("guarded", "electron") and set(validation) == set(ARMS),
        "Wrong selection",
    )
    pool = {k: v for k, v in validation.items() if v is not None}
    if rule == "guarded":
        if A not in pool:
            return None, 0
        base = pool[A]
        pool = {
            k: v
            for k, v in pool.items()
            if v["te"] <= base["te"] and v["ne"] <= base["ne"]
        }
    if not pool:
        return None, 0
    field = "te" if rule == "electron" else "score"
    return min(pool, key=lambda k: (pool[k][field], k)), len(pool)


def contrasts():
    for s in SAMPLERS[1:]:
        yield s + "-A", [(s, t) for t in ACTIONS], [("A", t) for t in ACTIONS]
    yield "E-U", [("E", t) for t in ACTIONS], [("U", t) for t in ACTIONS]
    for t in ACTIONS[1:]:
        yield t + "-mean", [(s, t) for s in SAMPLERS], [(s, "mean") for s in SAMPLERS]
    yield "Dpc-Amean", [D], [A]


def tables_for(cube):
    # cube entries are scores per order, role and power at a single resolution.
    need(
        len(cube) == 840 and set(cube) == set(product(ARMS, ORDERS, POWERS)),
        "Incomplete block",
    )

    def gather(arms, orders, powers):
        return average([cube[k] for k in product(arms, orders, powers)])

    cells = []
    selections = []
    effects = []

    def pack(tag, v):
        return {tag + k: None if v is None else v[k] for k in TOTALS}

    for arm in ARMS:
        v = gather([arm], ORDERS, [19])
        t = gather([arm], ORDERS, TEST)
        row = {"sampler": arm[0], "strategy": arm[1], **pack("val_", v), **pack("", t)}
        for mw in TEST:
            r = gather([arm], ORDERS, [mw])
            row[f"te{mw}"] = None if r is None else r["te"]
        cells.append(row)
    for leave in (-1, *ORDERS):
        fitting = [i for i in ORDERS if i != leave]
        held = ORDERS if leave < 0 else [leave]
        valid = {arm: gather([arm], fitting, [19]) for arm in ARMS}
        for rule in ("electron", "guarded"):
            arm, count = choose(valid, rule)
            v = gather([arm], held, [19]) if arm else None
            t = gather([arm], held, TEST) if arm else None
            selections.append(
                {
                    "omit": leave,
                    "rule": rule,
                    "eligible": count,
                    "sampler": arm[0] if arm else None,
                    "strategy": arm[1] if arm else None,
                    **pack("fit_", valid.get(arm)),
                    **pack("val_", v),
                    **pack("base_val_", gather([A], held, [19])),
                    **pack("", t),
                    **pack("base_", gather([A], held, TEST)),
                }
            )
    for name, arms, ref in contrasts():
        for order, scope in product(ORDERS, (0, *POWERS)):
            support = TEST if scope == 0 else (scope,)
            new, before = (gather(x, [order], support) for x in (arms, ref))
            effects.append(
                {
                    "pair": name,
                    "order": order,
                    "power": scope,
                    **pack("ref_", before),
                    **pack("new_", new),
                }
            )
    return {"cells": cells, "selection": selections, "effects": effects}


def compute(z, meta):
    allkeys = set()

    def take(k):
        allkeys.add(k)
        return z[k]

    need(
        all(q.dtype == np.float64 and np.isfinite(q).all() for q in z.values()),
        "Use finite double precision",
    )
    expected = {label(k, i) for k, i in product(ARMS, ORDERS)}
    need(set(meta["models"]) == expected and len(expected) == 210, "Wrong model list")
    for name, b in meta["models"].items():
        a = name.split("-")[1]
        need(
            b["variant"]
            == ("residual" if a in ("heads", "sparse", "shared") else "mlp")
            and len(bytes.fromhex(b["sha256"])) == 32,
            "Missing network",
        )
    s = take("scale")
    series = meta["records"]
    want = {
        key(mw, arm, i, p) for mw, arm, i, p in product(POWERS, ARMS, ORDERS, SCHEDULES)
    }
    controls = {
        key(mw, arm, i, "quarter") for mw, arm, i in product(POWERS, (A, D), ORDERS)
    }
    gpu = {int(mw) for mw in meta["gpu"]}
    need(
        gpu <= {19, 23}
        and all(v["backend"] == "gpu" and v["x64"] for v in meta["gpu"].values()),
        "Unexpected device",
    )
    need(meta["cpu"]["backend"] == "cpu" and meta["cpu"]["x64"], "Wrong backend")
    mirrored = {
        key(mw, arm, 0, policy) for mw, arm, policy in product(gpu, ARMS, BUDGETS)
    }
    need(
        set(series) == want
        and set(meta["gpu_records"]) == mirrored
        and set(meta["native"]) == controls,
        "Missing series",
    )
    cubes = {k: {} for k in product(SCHEDULES, GRIDS)}
    scores = []
    checks = []

    def measure(x, mw, grid):
        tag = f"target_{mw}_{grid}"
        return metrics(x, take(tag), take(tag + "_weight"), s)

    def record(name, policy, r):
        if not r["complete"]:
            need(bool(r["reason"]), "Failure reason required")
            return None, None
        x = take(name)
        c = take(name + "_steps")
        cut = clock(c, policy)
        need(
            len(c) == r["calls"] and c[:, 3].sum() == r["inner"] and r["seconds"] > 0,
            "Changed step total",
        )
        return x, c[:cut]

    for mw in POWERS:
        rho = take(f"rho_{mw}")
        need(
            rho.shape == (16,)
            and rho.min() >= 0.25
            and rho.max() < 0.9
            and np.all(np.diff(rho) > 0),
            "Wrong scoring cells",
        )
        for i, arm in product(ORDERS, ARMS):
            head = {"mw": mw, "order": i, "sampler": arm[0], "strategy": arm[1]}
            prefix = None
            start = None
            for policy in SCHEDULES:
                name = key(mw, arm, i, policy)
                r = series[name]
                need(
                    r["model"] == meta["models"][label(arm, i)]["sha256"],
                    "Parameter binding",
                )
                if policy == "regular":
                    need(
                        r["complete"] and r["calls"] >= 55 and r["inner"] >= 0,
                        "Missing prior",
                    )
                    x = take(name)
                else:
                    x, history = record(name, policy, r)
                    if x is not None:
                        if prefix is not None:
                            np.testing.assert_array_equal(history, prefix)
                            np.testing.assert_array_equal(x[:2], start)
                        start, prefix = x[:2], history
                for grid in GRIDS:
                    m = (
                        None
                        if x is None
                        else {
                            **measure(x, mw, grid),
                            "calls": r["calls"],
                            "inner": r["inner"],
                        }
                    )
                    cubes[policy, grid][arm, i, mw] = m
                    scores.append(
                        {
                            **head,
                            "schedule": policy,
                            "grid": grid,
                            "complete": m is not None,
                            **{k: m[k] if m is not None else None for k in TOTALS},
                        }
                    )
                for group, inventory in [("gpu", mirrored), ("native", controls)]:
                    if name not in inventory:
                        continue
                    if group == "gpu":
                        alt = meta["gpu_records"][name]
                        need(alt["model"] == r["model"], "Different replicated model")
                        y, _ = record("gpu_" + name, policy, alt)
                        backend = meta["gpu"][str(mw)]["device"]
                    else:
                        alt = meta["native"][name]
                        y = take("native_" + name) if alt["complete"] else None
                        backend = "native_cpu"
                    ok = x is not None and y is not None
                    row = {
                        **head,
                        "schedule": policy,
                        "device": backend,
                        "complete": ok,
                        "call_delta": None,
                        "inner_delta": None,
                        "max_ti": None,
                        "max_te": None,
                        "max_ne": None,
                        "te_error_delta": None,
                    }
                    if ok:
                        diff = abs(y - x).max(axis=(0, 1))
                        row.update(
                            call_delta=alt["calls"] - r["calls"],
                            inner_delta=alt["inner"] - r["inner"],
                            max_ti=diff[0],
                            max_te=diff[1],
                            max_ne=diff[2],
                            te_error_delta=measure(y, mw, "fine")["te"]
                            - measure(x, mw, "fine")["te"],
                        )
                    checks.append(row)
    need(set(z) == allkeys, "Unassigned data")
    tables = {"scores": scores, "controls": checks}
    for (scheme, grid), cube in cubes.items():
        for field, rows in tables_for(cube).items():
            tables.setdefault(field, []).extend(
                [{"schedule": scheme, "grid": grid, **r} for r in rows]
            )
    return tables


def compare_tables(folder, meta, tables):
    need(tables.keys() == meta["tables"].keys(), "Unexpected table list")
    for tag, rows in tables.items():
        p = folder / (tag + ".csv")
        need(meta["tables"][tag] == digest(p), "Changed " + tag + " table")
        with p.open(encoding="utf8", newline="") as stream:
            for row, expected in zip(csv.DictReader(stream), rows, strict=True):
                need(list(row) == list(expected), "Wrong columns for " + tag)
                for k, x in expected.items():
                    if x is None or isinstance(x, (str, int)):
                        need(row[k] == ("" if x is None else str(x)), "Wrong " + k)
                    else:
                        need(
                            math.isclose(
                                float(row[k]), x, rel_tol=1.0e-9, abs_tol=1.0e-12
                            ),
                            "Wrong " + k,
                        )


def verify(folder, paired=None):
    meta = json.loads((folder / "manifest.json").read_text())
    need(
        meta["arrays"] == digest(folder / "paths.npz")
        and meta["audit"] == digest(Path(__file__))
        and meta["doc"] == digest(folder / "DEPLOYED_CROSS.zh-CN.md"),
        "Evidence binding",
    )
    with np.load(folder / "paths.npz", allow_pickle=False) as f:
        z = dict(f)
    if paired is not None:
        need(
            meta["paired"] == digest(paired / "manifest.json"),
            "Wrong common-clock folder",
        )
        spec = json.loads((paired / "manifest.json").read_text())
        need(digest(paired / "paths.npz") == spec["paths"], "Changed native controls")
        with np.load(paired / "paths.npz", allow_pickle=False) as src:
            for mw, i, arm in product(POWERS, ORDERS, (A, D)):
                k = key(mw, arm, i, "quarter")
                side = "a" if arm == A else "d"
                if meta["native"][k]["complete"]:
                    np.testing.assert_array_equal(
                        z["native_" + k], src[f"o{i}_{mw}_compact_free_{side}"]
                    )
            for k, value in z.items():
                if k.startswith(("target_", "rho_")):
                    np.testing.assert_array_equal(value, src[k])
    tables = compute(z, meta)
    compare_tables(folder, meta, tables)
    print(
        "Deployment",
        len(meta["models"]),
        "parameters,",
        len(meta["records"]),
        "paths including regular,",
        sum(not r["complete"] for r in meta["records"].values()),
        "failed,",
        len(tables["controls"]),
        "controls",
    )
    for r in tables["selection"]:
        if r["omit"] == -1 and r["grid"] == "fine":
            print(
                r["schedule"],
                r["rule"],
                r["sampler"],
                r["strategy"],
                r["val_te"],
                r["te"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--paired", type=Path)
    args = parser.parse_args()
    verify(args.folder, args.paired)
