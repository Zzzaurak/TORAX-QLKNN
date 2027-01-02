"""Independently recompute the restart and reverse-replay evidence with NumPy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

PARTS = ("control", "forecast", "repeat")
CASES = ("control", "current", "boundary", "circular", "jprofile")
ALL = (*CASES, "wave", "location", "width", "temperature", "density")
FIELDS = ("ti", "te", "ne")
CAPS = (2.0, 0.125, 0.03125)
SLOTS = ("u64-30", "u128-10", "u256-10", "a122-10", "a122-30", "a244-10", "a244-30")
PAIRS = (
    ("u64-10", "u128-10"),
    ("u128-10", "u256-10"),
    ("a122-10", "a244-10"),
    ("a122-30", "a244-30"),
)
ANCHORS = ("a122", "a244", "u64-10")
FILES = {
    "control": ("checks", "trials", "profiles", "distance"),
    "forecast": ("physical", "profiles", "means", "controls", "restart-changes"),
    "repeat": ("repeat", "by_case"),
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def truth(s):
    need(s in ("True", "False"), "Expected boolean")
    return s == "True"


def records(folder, k):
    with (folder / (k + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(folder, k, *fields):
    rows = records(folder, k)
    out = {tuple(r[f] for f in fields): r for r in rows}
    need(len(out) == len(rows), f"Duplicate {k}")
    return out


def compare(row, **values):
    for k, v in values.items():
        s = row[k]
        if v is None:
            need(s == "", "Undefined " + k)
        elif isinstance(v, (float, np.floating)):
            need(
                math.isclose(float(s), v, abs_tol=2e-12, rel_tol=1.0e-8),
                f"{k} mismatch {s} vs {v}",
            )
        else:
            need(str(v) == s, f"{k} mismatch {s} vs {v}")


def field_values(row, arr, prefix=""):
    compare(row, **{prefix + k: y for k, y in zip(FIELDS, arr, strict=True)})


def weights(rho, volume):
    need(
        rho.shape == volume.shape == (25,) and np.all(np.diff(rho) > 0) and np.all(volume > 0),
        "Invalid radius or volumes",
    )
    w = volume * ((rho >= 0.25) & (rho < 0.90))
    need(np.count_nonzero(w) == 16, "Unexpected scored domain")
    return w / w.sum()


def path(z, key, start, steps, uniform=True):
    t = z[key + "_t"]
    y = z[key + "_y"]
    need(
        y.shape == (steps + 1, 25, 3)
        and t.shape == (steps + 1,)
        and np.all(y > 0)
        and t[0] == start
        and t[-1] == start + 2
        and np.all(np.diff(t) > 0),
        "State or time errors",
    )
    if uniform:
        np.testing.assert_allclose(
            t, np.linspace(start, start + 2, steps + 1), rtol=0, atol=1.0e-10
        )
    return t, y


def norm(x, w):
    return np.sqrt(w @ (x * x))


def mesh(row, a, b, vol, w):
    ta, pa = a
    tb, pb = b
    np.testing.assert_allclose(ta, tb[::2], rtol=0, atol=1.0e-10)
    np.testing.assert_array_equal(pa[0], pb[0])
    diff = pa - pb[::2]

    def power(x):
        return np.einsum("ijk,j->ik", x * x, vol)

    err = np.sqrt(power(diff) / power(pb[::2]))
    peak = err.max()
    compare(row, peak=peak, n=len(ta), at_end=err[-1].max(), passed=bool(peak < 0.01))
    at = np.flatnonzero(abs(ta - float(row["when"])) <= 1.0e-10)
    need(len(at) == 1, "Grid peak not on a common node")
    np.testing.assert_allclose(err[at[0]].max(), peak, atol=1.0e-13, rtol=1.0e-9)
    field_values(row, err.max(axis=0), "peak_")
    field_values(row, norm(diff[-1], w), "end_")


def decompose(parts, w, effects):
    scale = np.sqrt(w[:, None])
    start, timing, coeff, both, old = (
        scale * parts[k][1][-1] for k in ("u64-10", "a244-10", "u64-30", "a244-30", "a244")
    )
    a = start - timing
    b = coeff - both
    c = start - coeff
    d = timing - both
    displacement = start - old
    size = np.linalg.norm(displacement, axis=0)
    terms = {"timing": (a + b) / 2, "stabilizer": (c + d) / 2, "remainder": both - old}
    np.testing.assert_allclose(sum(terms.values()), displacement, atol=1.0e-13, rtol=1.0e-11)
    need(set(effects) == set(product(FIELDS, terms)), "Incomplete projections")
    for j, k in enumerate(FIELDS):
        projection = 0.0
        for key, x in terms.items():
            q = x[:, j]
            axis = ortho = None
            if size[j] > 1.0e-12:
                unit = displacement[:, j] / size[j]
                axis = float(q @ unit)
                ortho = np.linalg.norm(q - unit * axis)
                projection += axis
            compare(
                effects[k, key],
                total=size[j],
                length=np.linalg.norm(q),
                projection=axis,
                orthogonal=ortho,
            )
        np.testing.assert_allclose(projection, size[j], atol=1.0e-12, rtol=1.0e-10)


def control(folder, z):
    qs = indexed(folder, "trials", "schedule", "chi")
    need({"-".join(k) for k in qs} == set(SLOTS), "Unregistered control runs")
    w = weights(z["rho"], z["volume"])
    states = {}
    for k in (*ANCHORS, *SLOTS):
        schedule = k.split("-")[0]
        n = int(schedule[1:])
        if k not in ANCHORS:
            row = qs[tuple(k.split("-"))]
            compare(row, steps=n)
            if not truth(row["complete"]):
                continue
            need(
                int(row["calls"]) == n + 1 and float(row["residual"]) <= 1e-8,
                "Invalid control trial",
            )
        t, y = path(z, k, 24, n, schedule.startswith("u"))
        if k not in ANCHORS:
            np.testing.assert_array_equal(y[0], states["u64-10"][1][0])
        if schedule.startswith("a"):
            np.testing.assert_array_equal(
                t[np.array([0, 44, 60, 122]) * (n // 122)], [24, 25, 25.5, 26]
            )
            if k not in ANCHORS:
                np.testing.assert_array_equal(t, states[schedule][0])
        states[k] = t, y
    need(len(z) == 2 * len(states) + 2, "Unbound control arrays")
    dist = indexed(folder, "distance", "key", "when", "target")
    cells = indexed(folder, "profiles", "key", "when", "index")
    for k, (_, x) in states.items():
        for t, i in (("24", 0), ("26", -1)):
            for ref in ANCHORS:
                field_values(dist.pop((k, t, ref)), norm(x[i] - states[ref][1][i], w))
            for j in np.flatnonzero(w > 0):
                row = cells.pop((k, t, str(j)))
                compare(row, rho=z["rho"][j], w=w[j])
                field_values(row, x[i, j])
    need(not dist and not cells, "Extra control scores")
    refinement = indexed(folder, "checks", "coarse", "fine")
    need(set(refinement) == set(PAIRS), "Control checks omitted")
    for (a, b), r in refinement.items():
        ok = a in states and b in states
        compare(r, complete=ok)
        if ok:
            mesh(r, states[a], states[b], z["volume"], w)
    if {"u64-30", "a244-10", "a244-30"}.issubset(states):
        decompose(states, w, indexed(folder, "decomposition", "field", "term"))
    else:
        need(not (folder / "decomposition.csv").exists(), "Unexpected attribution")
    print("Control 26 s", len(states), "paths incl. 3 inputs, 4 mesh comparisons")


def motion(row, x, y, w):
    """Verify vectors of change relative to a frozen initial profile."""
    dot = np.einsum("ij,ij,i->j", x, y, w)
    signal = norm(y, w)
    moved = norm(x, w)
    error = norm(x - y, w)
    for i, k in enumerate(FIELDS):
        compare(
            row[k],
            signal=signal[i],
            move=moved[i],
            error=error[i],
            ratio=error[i] / signal[i] if signal[i] else None,
            projection=dot[i] / signal[i] ** 2 if signal[i] else None,
            cosine=dot[i] / (signal[i] * moved[i]) if signal[i] * moved[i] else None,
        )


def grouped_means(folder, raw):
    pools = defaultdict(list)
    for r in raw:
        group = r["model"][:-1] if r["group"] in ("locked", "extra") else r["model"]
        pools[r["case"], r["start"], r["level"], r["cap"], group].append(r)
    means = indexed(folder, "means", "case", "start", "level", "cap", "model")
    need(set(pools) == set(means), "Wrong results by group")
    for key, group in pools.items():
        count = 5 if group[0]["group"] in ("locked", "extra") else 1
        need(len(group) == count, "Missing training orders")
        good = sum(truth(r["complete"]) for r in group)
        out = means[key]
        compare(out, n=count, ok=good, pair_pass=group[0]["pair_pass"])
        for k in (*FIELDS, "calls"):
            if good < count:
                for tail in ("", "_lo", "_hi"):
                    need(out.get(k + tail, "") == "", "Failed order imputed")
            else:
                vals = [float(r[k]) for r in group]
                compare(out, **{k: np.mean(vals), k + "_lo": min(vals), k + "_hi": max(vals)})


def prediction_name(label, model, cap):
    return f"{label}_{model}_c{CAPS.index(cap)}"


def reference(z, label, start, checks, keys):
    v = z[label + "_volume"]
    w = weights(z[label + "_rho"], v)
    keys.update((label + "_volume", label + "_rho"))
    goals = {}
    for level in (2, 4, 8, 16):
        key = f"{label}_L{level}"
        if level > 2:
            if level not in checks:
                break
            if not truth(checks[level]["complete"]):
                break
        keys.update((key + "_t", key + "_y"))
        trial = path(z, key, start, (32 if start == 22 else 64) * level)
        if level > 2:
            mesh(checks[level], goals[level // 2], trial, v, w)
            if level > 4:
                need(not truth(checks[level // 2]["passed"]), "Unexpected refinement")
        goals[level] = trial
    need(
        set(goals) - {2} == {level for level, q in checks.items() if truth(q["complete"])},
        "Non-contiguous reference grids",
    )
    return w, goals


SOURCES = {
    "old": ("base", "warm", "original"),
    "head": ("kr0", "krtail01"),
    "locked": tuple(f"{k}{i}" for k in ("primary", "reference") for i in range(5)),
    "extra": tuple(
        f"{x}{y}{i}" for x, y, i in product(("None", "Mix", "Old"), ("Old", "Mix"), range(5))
    ),
}


def forecast(folder, z):
    index = ("case", "start", "level", "model", "cap")
    scores = indexed(folder, "profiles", *index)
    changes = indexed(folder, "restart-changes", *index, "field")
    grids = indexed(folder, "physical", *index[:3])
    gaps = indexed(folder, "controls", "case", "start", "model", "cap")
    n = 0
    keys = set()
    grouped_means(folder, scores.values())
    models = [(group, m, cap) for group, ms in SOURCES.items() for m, cap in product(ms, CAPS)]
    models.append(("constant", "constant", 0.0))
    n_pass = 0
    for case, start in product(CASES, (22, 78)):
        label = f"{case}_{start}"
        pair = (case, str(start))
        checks = {int(k[-1]): grids.pop(k) for k in list(grids) if k[:2] == pair}
        need(4 in checks and set(checks) <= {4, 8, 16}, "Missing primary grid")
        w, goals = reference(z, label, start, checks, keys)
        init = goals[2][1][0]
        checked = truth(checks[max(goals)]["passed"]) if len(goals) > 1 else False
        n_pass += checked
        finals = {}
        for group, m, cap in models:
            path_key = prediction_name(label, m, cap) if cap else None
            y = z.get(path_key) if cap else init
            if y is not None:
                need(y.shape == (25, 3) and y.min() > 0, "Invalid model state")
                if cap:
                    keys.add(path_key)
                    n += 1
                finals[m, cap] = y
            calls = None
            for lv, (_, v) in goals.items():
                key = (*pair, str(lv), m, str(cap))
                r = scores.pop(key)
                compare(
                    r,
                    complete=y is not None,
                    group=group,
                    end=start + 2,
                    pair_pass=checks[max(4, lv)].get("passed", "") == "True",
                )
                calls = calls if calls is not None else int(r["calls"])
                need(int(r["calls"]) == calls, "Call counts changed between references")
                if y is None:
                    need(not any(r.get(field) for field in FIELDS), "Error imputed")
                    continue
                field_values(r, norm(y - v[-1], w))
                series = {k: changes.pop((*key, k)) for k in FIELDS}
                motion(series, y - init, v[-1] - init, w)
                for k, item in series.items():
                    compare(
                        item,
                        last=lv == max(goals),
                        checked=checked,
                        designated=k == ("te" if start == 22 else "ne"),
                    )
        for m, cap in product(("kr0", "reference0"), CAPS):
            if (m, cap) in finals and ("original", cap) in finals:
                peak = np.max(abs(finals[m, cap] / finals["original", cap] - 1))
                compare(gaps.pop((*pair, m, str(cap))), peak=peak, sensitive=bool(peak > 1.0e-6))
    need(
        set(z) == keys and not (scores or changes or grids or gaps), "Unaccounted forecast data"
    )
    print("Forecasts", n, "/ 1350. Final mesh passes", n_pass, "/ 10")


def flux_checks(a, b):
    need(a.shape == b.shape == (3, 17), "Expected 3 channels and 17 faces")
    err = abs(a - b)
    peak = np.unravel_index(err.argmax(), err.shape)
    rel = np.sqrt((err**2).sum(axis=1)) / np.maximum(np.sqrt((a * a).sum(axis=1)), 1.0e-12)
    return {
        "exact": int((err == 0).sum()),
        "total": 51,
        "max_abs": err.max(),
        "max_rel": rel.max(),
        "strict": bool(np.all(err <= 1.0e-7 + 1.0e-6 * abs(b))),
        "flagged": bool(rel.max() > 1.0e-4),
        "channel": ("ion", "electron", "particle")[peak[0]],
        "face": peak[1] + 7,
        "ion_rel": rel[0],
        "electron_rel": rel[1],
        "particle_rel": rel[2],
    }


def repeat(folder, z):
    detail = records(folder, "repeat")
    summary = indexed(folder, "by_case", "key")
    count = 0
    need(
        len(detail) == 820 and set(z) == {"spectra"} and z["spectra"].shape == (820, 2, 3, 17),
        "Incomplete reverse replay",
    )
    items = defaultdict(dict)
    for r, (a, b) in zip(detail, z["spectra"], strict=True):
        key = r["case"] + "-" + r["level"]
        i = int(r["repeat_id"])
        need(i not in items[key] and float(r["time_s"]) == 82 - 2 * i, "Wrong reverse time")
        x = flux_checks(a, b)
        compare(r, **x)
        x["input_abs"] = float(r["input_abs"])
        items[key][i] = x
        count += x["flagged"]
    need(
        set(items) == {f"{case}-{level}" for case, level in product(ALL, (1, 2))},
        "Wrong replay pairs",
    )
    for key, entries in items.items():
        need(set(entries) == set(range(1, 42)), "Incomplete replay")
        worst = max(entries, key=lambda i: entries[i]["max_rel"])
        v = list(entries.values())
        compare(
            summary.pop((key,)),
            scans=41,
            total=2091,
            exact=sum(x["exact"] for x in v),
            strict_pass=sum(x["strict"] for x in v),
            identical_scans=sum(x["exact"] == 51 for x in v),
            flagged=sum(x["flagged"] for x in v),
            worst_relative=entries[worst]["max_rel"],
            max_abs=max(x["max_abs"] for x in v),
            max_input_abs=max(x["input_abs"] for x in v),
        )
    need(not summary, "Unknown replay")
    print("Reverse replay", count, "/ 820 above 1e-4")


def audit(home, part):
    folder = home / part
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    need(meta["audit"] == digest(Path(__file__)) and meta["part"] == part, "Changed audit")
    expected = {"arrays.npz", *(k + ".csv" for k in FILES[part])}
    if part == "control" and (folder / "decomposition.csv").is_file():
        expected.add("decomposition.csv")
    need(
        set(meta["files"]) == expected
        and all(digest(folder / k) == v for k, v in meta["files"].items()),
        "Missing or changed files",
    )
    with np.load(folder / "arrays.npz", allow_pickle=False) as src:
        z = dict(src)
    need(
        all(x.dtype == np.float64 and np.isfinite(x).all() for x in z.values()),
        "Arrays must contain finite float64 values",
    )
    {"control": control, "forecast": forecast, "repeat": repeat}[part](folder, z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--part", choices=PARTS)
    args = parser.parse_args()
    for key in (args.part,) if args.part else PARTS:
        audit(args.root, key)
