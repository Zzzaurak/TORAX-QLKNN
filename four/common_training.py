"""Measure A versus D on either independent or identical accepted TORAX time grids."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.protocol import TIMES, require

from . import neural_channels as routing
from .integrators import TMIN, TOL, work
from .paired_clock import POWERS, Trace, workers

SCHEMES = routing.SCHEDULES
ORDERS = range(5)
MODES = ("free", "shared")


def specification(weights, order):
    require(order in ORDERS, "Invalid order")
    paths, ex = routing.pair_files(weights, weights, str(order))
    config, _ = routing.design(paths, ex, str(order), "000", {})
    for key in ("env", "mask", "plan"):
        config.pop(key)
    config.update(
        source_files={
            file: sha(ROOT / "four" / file)
            for file in (
                "COMMON_TRAINING.zh-CN.md",
                "common_training.py",
                "paired_clock.py",
            )
        },
        modes=list(MODES),
        full_clock=True,
        tolerance=1.0e-5,
    )
    return paths, config


def solve(exchange, power, scheme, mode):
    """Reject both proposals in shared mode, including any disagreement during startup."""
    require(mode in MODES and power in POWERS, "Unknown trial")
    tr = [Trace(x) for x in exchange("reset", [power] * 2)]
    np.testing.assert_array_equal(tr[0].states[0], tr[1].states[0])
    for goal in TIMES[1:]:
        retry = None
        while min(x.t for x in tr) < goal - TOL:
            if mode == "shared":
                now = tr[0].t
                require(abs(now - tr[1].t) < TOL, "Lost time alignment")
                cap = min(goal - now, scheme.fixed(now)) if retry is None else retry
                caps = [cap, cap]
            else:
                caps = [
                    min(goal - x.t, scheme.fixed(x.t)) if x.t < goal - TOL else None
                    for x in tr
                ]
            trials = exchange("try", caps)
            accept = mode == "free" or abs(trials[0][0] - trials[1][0]) < 1.0e-11
            for x, cap, trial in zip(tr, caps, trials, strict=True):
                if cap is not None:
                    x.add(cap, trial, accept)
                    require(len(x.calls) <= 24000, "Runaway clock")
            if accept:
                exchange("accept", caps)
                retry = None
            else:
                retry = min(v[0] for v in trials) - tr[0].t
                if not TMIN <= retry < caps[0]:
                    raise ArithmeticError("Cannot shorten both proposals")
        for x in tr:
            require(abs(x.t - goal) < TOL, "Missed output")
            x.at.append(len(x.times) - 1)
    return [x.finish() for x in tr]


def verify(pair, scheme, mode):
    require(len(pair) == 2 and mode in MODES, "Missing partner")
    np.testing.assert_array_equal(
        pair[0]["internal_state"][0], pair[1]["internal_state"][0]
    )
    for z in pair:
        if mode == "free":
            routing.check(z, scheme)
        work(z)
        t, y, c, a = (
            z[k] for k in ("internal_t", "internal_state", "calls", "attempts")
        )
        require(
            y.shape == (len(t), 25, 3)
            and np.isfinite(y).all()
            and y.min() > 0
            and np.isfinite(c).all()
            and np.isfinite(a).all()
            and a.shape == (len(c), 9)
            and c.shape[1] == 6
            and np.isin(a[:, 6], [0, 1]).all()
            and (a[:, 7] == 1).all()
            and np.array_equal(a[:, 6], a[:, 8]),
            "Bad paired trace",
        )
        mask = a[:, 6].astype(bool)
        np.testing.assert_allclose(c[mask, :2], np.c_[t[:-1], t[1:]], atol=TOL, rtol=0)
        np.testing.assert_allclose(c[:, [0, 2]], a[:, :2], atol=TOL, rtol=0)
        np.testing.assert_allclose(c[:, 1] - c[:, 0], a[:, 2], atol=TOL, rtol=0)
        require(
            (a[:, 2] > 0).all() and (a[:, 2] <= a[:, 1] + TOL).all(), "Bad duration"
        )
    if mode == "free":
        return
    left, right = pair
    np.testing.assert_allclose(
        left["internal_t"], right["internal_t"], atol=TOL, rtol=0
    )
    np.testing.assert_allclose(
        left["calls"][:, [0, 2]], right["calls"][:, [0, 2]], atol=TOL, rtol=0
    )
    for z in pair:
        np.testing.assert_array_equal(
            z["attempts"][:, 6],
            abs(left["calls"][:, 1] - right["calls"][:, 1]) < 1.0e-11,
        )
    retry = None
    now = 0.0
    for a, b, ok in zip(
        left["calls"], right["calls"], left["attempts"][:, 6], strict=True
    ):
        goal = 2 * (1 + np.floor((now + TOL) / 2))
        cap = min(scheme.fixed(now), goal - now) if retry is None else retry
        require(abs(a[0] - now) < TOL and abs(a[2] - cap) < TOL, "Wrong common bound")
        if ok:
            now = a[1]
            retry = None
        else:
            retry = min(a[1], b[1]) - now
            require(TMIN <= retry < cap, "Invalid reduced bound")
    require(retry is None and abs(now - TIMES[-1]) < TOL, "Partial trace")


def prefix(free, shared):
    rejected = np.flatnonzero(shared[0]["attempts"][:, 6] == 0)
    n = int(rejected[0]) if len(rejected) else len(shared[0]["calls"])
    last = n + int(bool(len(rejected)))
    for x, y in zip(free, shared, strict=True):
        np.testing.assert_allclose(
            x["calls"][:last], y["calls"][:last], rtol=0, atol=TOL
        )
        np.testing.assert_allclose(
            x["internal_state"][: n + 1],
            y["internal_state"][: n + 1],
            rtol=1.0e-11,
            atol=1.0e-12,
        )
        if not len(rejected):
            require(len(x["calls"]) == n, "Changed independent count")
    return n


def trial(root, sig, mw, name, mode, exchange=None):
    stamp = root / f"{mw}-{name}-{mode}.json"
    files = [stamp.with_name(f"{stamp.stem}-{i}.npz") for i in range(2)]
    meta = {"setup": sig, "power": mw, "schedule": name, "mode": mode}
    if not stamp.exists():
        require(exchange is not None, "No prior result")
        tic = monotonic()
        try:
            pair = solve(exchange, mw, SCHEMES[name], mode)
        except ArithmeticError as exc:
            seal(stamp, {**meta, "complete": False, "reason": str(exc)})
        else:
            verify(pair, SCHEMES[name], mode)
            for f, z in zip(files, pair, strict=True):
                save_arrays(f, **z)
            seal(
                stamp,
                {
                    **meta,
                    "complete": True,
                    "files": [sha(f) for f in files],
                    "seconds": monotonic() - tic,
                },
            )
    r = read(stamp)
    require(all(r[k] == v for k, v in meta.items()), "Wrong run")
    pair = None
    if r["complete"]:
        require([sha(f) for f in files] == r["files"], "Unverified run")
        pair = [load_arrays(f) for f in files]
        verify(pair, SCHEMES[name], mode)
    return pair, stamp


def run(weights, base, order):
    files, setup = specification(weights, order)
    root = output(base / str(order))
    with exclusive(root), workers(files) as (exchange, env):
        seal(root / "setup.json", dict(**setup, env=env))
        sig = sha(root / "setup.json")
        done = {}
        for mw, name in product(POWERS, SCHEMES):
            paths = {}
            for mode in MODES:
                x, stamp = trial(root, sig, mw, name, mode, exchange)
                done[stamp.name] = sha(stamp)
                if x is not None:
                    paths[mode] = x
                print(
                    "TRIAL",
                    order,
                    mw,
                    name,
                    mode,
                    [work(z)["calls"] for z in x] if x else "FAILED",
                    flush=True,
                )
            if len(paths) == 2:
                print("SAME", prefix(**paths), flush=True)
        seal(root / "done.json", {"setup": sig, "files": done})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("base", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--order", type=int, choices=ORDERS)
    action.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report is None:
        run(args.weights, args.base, args.order)
    else:
        from four.common_scores import report

        report(args.weights, args.base, args.report)
