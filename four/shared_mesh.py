"""Replay the same two training segments with independent or synchronized substeps."""

from __future__ import annotations

import numpy as np

from multistep.protocol import require

from .step_paths import GRID_EPS

CANDIDATES = ("before", "projected", "scaled")
CAPS = {"independent": 2.0, "common": 2.0, "one": 1.0, "eighth": 0.125}
MAX_TRIALS = 256


def requested(now, goal, upper):
    return min(upper, goal - np.max(now))


def run(first, functions, upper):
    """Only move on after every solver succeeds at matching times.

    A rejected attempt never updates the stored state/post pair. Each solver
    still applies its own error handling and backtracking inside a call.
    """
    states = [first] * len(functions)
    trials = []
    outputs = []
    require(len(functions) in (1, 3) and upper > 0 and first.t >= 2, "Bad mesh trial")
    try:
        for segment in (1, 2):
            goal = first.t + 2 * segment
            limit = upper
            while min(x.t for x in states) < goal - GRID_EPS:
                if len(trials) >= MAX_TRIALS:
                    raise ArithmeticError("Exceeded the synchronized trial budget")
                h = requested([s.t for s in states], goal, limit)
                if h <= GRID_EPS:
                    raise ArithmeticError("No common positive time increment")
                step = {"goal": goal, "request": float(h), "calls": []}
                trials.append(step)
                new = []
                for f, old in zip(functions, states, strict=True):
                    x = f(old, np.float64(h))
                    if not (
                        old.t < x.t <= old.t + h + GRID_EPS
                        and np.isfinite(x.profiles).all()
                        and x.profiles.min() > 0
                    ):
                        raise ArithmeticError("Invalid candidate state")
                    step["calls"].append([x.t, x.inner, x.outer])
                    new.append(x)
                times = [x.t for x in new]
                same = max(times) - min(times) <= GRID_EPS
                step["accepted"] = same
                if same:
                    states, limit = new, upper
                else:
                    limit = min(x.t - y.t for x, y in zip(new, states, strict=True))
                    if limit >= h:
                        raise ArithmeticError("Backtracking failed to reduce the common step")
            outputs.append([s.profiles.tolist() for s in states])
    except ArithmeticError as ex:
        return {"ok": False, "reason": str(ex), "trials": trials}
    return {"ok": True, "outputs": outputs, "trials": trials}


def checked(result, start, width, cap):
    """Check the trial/retry ledger independently before scoring either prediction."""
    attempts = result["trials"]
    require(0 < len(attempts) <= MAX_TRIALS, "Invalid trial count")
    if not result["ok"]:
        require(bool(result["reason"]), "Missing error record")
        return None
    now = np.full(width, start, dtype=float)
    goal = start + 2
    limit = cap
    times = []
    for row in attempts:
        require(goal <= start + 4 and goal == row["goal"], "Unexpected segment")
        calls = np.array(row["calls"])
        h = row["request"]
        require(
            calls.shape == (width, 3)
            and np.isfinite(calls).all()
            and np.all(calls[:, 1:] >= 0)
            and 0 < h <= cap + GRID_EPS
            and abs(h - min(goal - now.max(), limit)) <= GRID_EPS,
            "Unexpected trial record",
        )
        dt = calls[:, 0] - now
        require(dt.min() > 0 and dt.max() <= h + GRID_EPS, "Invalid accepted duration")
        same = np.ptp(calls[:, 0]) <= GRID_EPS
        require(same == row["accepted"], "Accepted different time grids")
        if same:
            now = calls[:, 0]
            times.append(now.tolist())
            limit = cap
            if now.min() >= goal - GRID_EPS:
                goal += 2
        else:
            limit = dt.min()
            require(limit < h, "Invalid retry request")
    y = np.asarray(result["outputs"])
    require(
        goal == start + 6
        and (abs(now - (start + 4)) <= GRID_EPS).all()
        and y.shape == (2, width, 25, 3)
        and np.isfinite(y).all()
        and y.min() > 0,
        "Incomplete forecasts",
    )
    return y, np.asarray(times)


def losses(outputs, targets, weight, scale):
    require(
        targets.shape == (2, 25, 3)
        and outputs.shape == (2, 3, 25, 3)
        and weight.shape == (25,)
        and np.isclose(weight.sum(), 1.0)
        and (weight >= 0).all()
        and (weight > 0).sum() == 16
        and scale.shape == (3,)
        and (scale > 0).all(),
        "Unmatched loss arrays",
    )
    err = (outputs - targets[:, None]) / scale
    result = np.mean(np.sum(weight[None, None, :, None] * err**2, axis=2), axis=0)
    require(np.isfinite(result).all() and result[0].min() > 0, "Invalid training losses")
    return result
