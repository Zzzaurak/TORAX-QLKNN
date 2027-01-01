"""Check whether the two-frame startup effect survives evaluation at true internal nodes."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, output, seal, sha
from multistep.protocol import require

from .design import SAMPLERS, SEEDS, STRATEGIES
from .factor import NAMES, RULES, build, tag
from .freeze import dense_table, read_lock
from .local_refine import discrepancy
from .portion import verified
from .portion_results import weights
from .regime_score import cases
from .regimes import time_grid

END = 4.0
TOL = 1.0e-9


def locate(time, query):
    time, query = map(np.asarray, (time, query))
    require(
        time.ndim == query.ndim == 1
        and len(time) >= 2
        and len(query) > 0
        and np.all(np.diff(time) > 0)
        and np.all(np.diff(query) > 0),
        "Bad time axis",
    )
    idx = np.clip(np.searchsorted(time, query), 1, len(time) - 1)
    back = np.abs(time[idx - 1] - query) < np.abs(time[idx] - query)
    ix = idx - back.astype(int)
    return ix, np.abs(time[ix] - query) <= TOL


def shared_marks():
    # Nominal times common to both schedules and both physical integrations.
    nominal = np.arange(1, 17, dtype=float) / 8.0
    for k in (1, 2):
        _, present = locate(time_grid(k), nominal)
        nominal = nominal[present]
    return (*map(float, nominal), END)


MARKS = shared_marks()


def evaluate(tref, truth, w, time, pred):
    require(
        tref[0] == time[0] == 0.0 and tref[-1] == END and abs(time[-1] - END) < TOL,
        "Incomplete interval",
    )
    require(
        pred.shape == (len(time), 25) and truth.shape == w.shape == (len(tref), 25),
        "Expected Te profiles",
    )
    np.testing.assert_allclose(np.sum(w, axis=1), 1.0, rtol=1.0e-13)
    np.testing.assert_allclose(pred[0], truth[0], rtol=1.0e-11, atol=1.0e-10)
    ix, ok = locate(tref, MARKS)
    take, exact = locate(time, MARKS)
    require(ok.all() and exact[-2:].all(), "Missing requested time")
    # Evaluate interpolation only on the stored reference nodes.
    upper = np.clip(np.searchsorted(time, tref), 1, len(time) - 1)
    alpha = ((tref - time[upper - 1]) / (time[upper] - time[upper - 1]))[:, None]
    estimate = pred[upper - 1] + alpha * (pred[upper] - pred[upper - 1])
    mse = np.sum((estimate - truth) ** 2 * w, axis=1)
    observed = pred[take[exact]]
    selected = ix[exact]
    direct = np.sum((observed - truth[selected]) ** 2 * w[selected], axis=1)
    np.testing.assert_allclose(mse[selected], direct, atol=1.0e-11, rtol=1.0e-9)
    result = {"frames": float(np.sqrt(direct[-2:].mean()))}
    for name, a, b in (("first", 0.0, 2.0), ("second", 2.0, 4.0), ("dense", 0.0, 4.0)):
        keep = (tref >= a) & (tref <= b)
        result[name] = float(np.sqrt(np.trapezoid(mse[keep], tref[keep]) / (b - a)))
    peaks = np.full(len(MARKS), np.nan)
    peaks[exact] = np.sqrt(direct)
    return result, peaks, np.sqrt(mse)


def compare(bank, times, out, series):
    require(set(bank) == set(product(SAMPLERS, STRATEGIES, SEEDS, RULES)), "Missing trajectories")
    present = np.isfinite(np.stack([a[1] for a in bank.values()])).all(axis=0)
    early = present & (np.array(MARKS) <= 2.0)
    require(early.sum() >= 2, "No usable common startup samples")
    keys = list(product(SAMPLERS, STRATEGIES, SEEDS))
    for a, b, s in keys:
        raw = {}
        for k in RULES:
            stats, points, _ = bank[a, b, s, k]
            raw[k] = dict(**stats, common=float(np.sqrt(np.mean(points[early] ** 2))))
            raw[k].update({f"t{MARKS[i]:g}": points[i] for i in np.flatnonzero(present)})
        p, q = (raw[k] for k in RULES)
        for field, x in p.items():
            out.append(
                dict(
                    sampler=a,
                    strategy=b,
                    seed=s,
                    metric=field,
                    baseline=x,
                    short=q[field],
                    change=q[field] - x,
                )
            )
    a, b = [np.stack([bank[(*k, r)][2] for k in keys]) for r in RULES]
    marks = np.array(MARKS)[present]
    for i, t in enumerate(times):
        series.append(
            dict(
                t=t,
                node=bool(np.any(abs(marks - t) < TOL)),
                count=len(a),
                wins=int((b[:, i] < a[:, i]).sum()),
                baseline=a[:, i].mean(),
                short=b[:, i].mean(),
            )
        )
    return marks.tolist()


def run(base, reference, dest):
    lock, sig = read_lock(base)
    sources = [p for seed in SEEDS for p in build(base, seed, lock)]
    labels = {tag(*k): k for k in product(SAMPLERS, STRATEGIES, SEEDS)}
    forecasts = {}
    links = {}
    for path in sources:
        for h, z, src in cases(path):
            c = h["case"]
            key = (c, *labels[h["model"]], h["method"])
            require(
                z is not None and key not in forecasts and links.setdefault(c, src) == src,
                "Incomplete control",
            )
            n = z["targets"][2] + 1
            forecasts[key] = (z["internal_t"][:n].copy(), z["internal_state"][:n, :, 1].copy())
    require(len(forecasts) == 2100, "Missing models")
    results = []
    curves = []
    refs = []
    for case in NAMES:
        levels = [verified(reference, case, level, 18) for level in (1, 2)]
        c, f = (v for v, m in levels)
        np.testing.assert_allclose(c["t"], f["t"][::2], rtol=0, atol=TOL)
        np.testing.assert_allclose(c["volume"], f["volume"][::2], rtol=1.0e-12)
        np.testing.assert_array_equal(c["rho"], f["rho"])
        peak = discrepancy(c["y"], f["y"][::2], c["volume"])[c["t"] <= END].max()
        require(peak < 0.01 and levels[1][1]["setup"] == links[case], "Unverified reference")
        for level, (v, m) in enumerate(levels, 1):
            use = v["t"] <= END
            t = v["t"][use]
            u = weights(v["rho"], v["volume"][use])
            block = {}
            for key in product(SAMPLERS, STRATEGIES, SEEDS, RULES):
                block[key] = evaluate(t, v["y"][use, :, 1], u, *forecasts[(case, *key)])
            out = []
            series = []
            common = compare(block, t, out, series)
            results.extend(dict(case=case, level=level, **r) for r in out)
            curves.extend(dict(case=case, level=level, **r) for r in series)
            refs.append(dict(case=case, level=level, source=m["profiles"], common=common))
            print(case, level, common, flush=True)
    files = {}
    for name, vals in (("paired", results), ("curves", curves)):
        fp = dest / (name + ".csv")
        dense_table(fp, vals)
        files[name] = sha(fp)
    seal(
        dest / "proof.json",
        dict(
            code=sha(Path(__file__)),
            models=sig,
            references=refs,
            forecasts=[sha(p / "complete.json") for p in sources],
            files=files,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reference", "dest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        run(args.base, args.reference, args.dest)
