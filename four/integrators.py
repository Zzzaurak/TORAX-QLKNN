"""Causal step controllers. This module cannot see a reference trajectory or fitted weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from multistep.protocol import TIMES, require

TMIN = 1.0e-5
TMAX = 2.0
TOL = 1.0e-8


@dataclass(frozen=True)
class Scheme:
    family: str
    start: float
    cap: float = 2.0
    target: float = 0.0
    end: float = 2.0

    def initial(self):
        return self.start

    def fixed(self, t):
        return self.start if t < 2 - TOL else (min(self.cap, self.end) if t >= 70 - TOL else self.cap)


SCHEMES = {
    "default": Scheme("fixed", 2.0),
    "resolved": Scheme("fixed", 0.125),
    "sharper": Scheme("fixed", 0.0625),
    "short": Scheme("fixed", 0.03125),
    "half": Scheme("fixed", 0.5, 0.5),
    "fine": Scheme("fixed", 0.125, 0.125),
    "tail": Scheme("fixed", 0.125, 2.0, end=0.125),
    "fixed1": Scheme("fixed", 0.125, 1.0),
    "fixed05": Scheme("fixed", 0.125, 0.5),
    "fixed025": Scheme("fixed", 0.125, 0.25),
    "dense": Scheme("fixed", 0.03125, 0.125),
    **{
        f"speed{i}": Scheme("speed", 0.03125, target=x)
        for i, x in enumerate((0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625))
    },
    **{
        f"double{i}": Scheme("double", 0.25, target=x)
        for i, x in enumerate((0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001))
    },
}


@dataclass(frozen=True)
class State:
    pair: object
    t: float
    profiles: np.ndarray
    inner: int = 0
    outer: int = 0


def controller(first: State, advance: Callable, scheme: Scheme, weight: np.ndarray, scales: np.ndarray):
    """Trace all trial calls. Each trial begins at an accepted state or its own substep.

    For backward Euler the step-doubling difference estimates the leading
    local error of the refined state when no extra backtracking occurs.
    """
    require(
        first.t == 0 and scheme.family in ("fixed", "speed", "double"),
        "Bad initial integration settings",
    )
    require(weight.shape == (25,) and scales.shape == (3,) and np.min(scales) > 0, "Bad scales")
    trajectory = [first.profiles]
    times = [first.t]
    at = [0]
    calls = []
    attempts = []
    state = first
    next_h = scheme.initial()

    def measure(diff):
        return np.sqrt(np.sum(weight[:, None] * (diff / scales) ** 2, axis=0))

    def one(old, cap, role):
        nxt = advance(old, np.float64(cap))
        actual = nxt.t - old.t
        require(
            0.0 < actual <= cap + TOL and np.isfinite(nxt.profiles).all() and nxt.profiles.min() > 0,
            "Invalid solver advance",
        )
        calls.append([old.t, nxt.t, cap, nxt.inner, nxt.outer, role])
        require(len(calls) <= 24000, "Excessive trial calls")
        return nxt

    for goal in TIMES[1:]:
        while state.t < float(goal) - TOL:
            upper = scheme.fixed(state.t) if scheme.family == "fixed" else next_h
            cap = min(float(goal) - state.t, upper)
            begin = len(calls)
            future = one(state, cap, 0)
            h = future.t - state.t
            kept = [future]
            err = measure(future.profiles - state.profiles)
            accepted = True
            if scheme.family == "double":
                sub = state
                kept = []
                for stop in (state.t + 0.5 * h, future.t):
                    while sub.t < stop - TOL:
                        sub = one(sub, stop - sub.t, 1)
                        kept.append(sub)
                    require(abs(sub.t - stop) < TOL, "Half path changed target")
                err = measure(sub.profiles - future.profiles)
                accepted = bool(err.max() <= scheme.target)
                if not accepted:
                    require(h > TMIN + TOL, "Cannot meet tolerance")
                gain = 0.9 * np.sqrt(scheme.target / max(err.max(), 1.0e-16))
                next_h = float(np.clip(h * np.clip(gain, 0.2, 2.0 if accepted else 0.8), TMIN, TMAX))
            elif scheme.family == "speed":
                # State changes per second estimated from the last accepted interval.
                speed = err.max() / h
                next_h = float(
                    np.clip(
                        0.9 * scheme.target / (1.0e-12 + speed), max(TMIN, h * 0.2), min(2 * h, TMAX)
                    )
                )
            attempts.append(
                [state.t, cap, h, *err, accepted, len(calls) - begin, len(kept) if accepted else 0]
            )
            if accepted:
                for item in kept:
                    times.append(item.t)
                    trajectory.append(item.profiles)
                state = kept[-1]
        require(abs(state.t - goal) < TOL and len(times) - 1 > at[-1], "Missed output time")
        at.append(len(times) - 1)
    return dict(
        internal_t=np.array(times),
        internal_state=np.stack(trajectory),
        targets=np.array(at),
        calls=np.array(calls),
        attempts=np.array(attempts),
    )


def work(data):
    ts = data["internal_t"]
    trials = data["attempts"]
    calls = data["calls"]
    np.testing.assert_allclose(ts[data["targets"]], TIMES, rtol=0, atol=TOL)
    require(np.all(np.diff(ts) > 0) and trials[:, 7].sum() == len(calls), "Call accounting failed")
    require(trials[:, 8].sum() + 1 == len(ts), "Accepted substep count changed")
    return dict(
        accepted=len(ts) - 1,
        calls=len(calls),
        trials=len(trials),
        rejected=int((trials[:, 6] == 0).sum()),
        inner=int(calls[:, 3].sum()),
        outer=int(calls[:, 4].sum()),
        shortened=int(((calls[:, 1] - calls[:, 0]) < calls[:, 2] - TOL).sum()),
        first_calls=int((calls[:, 0] < 2 - TOL).sum()),
        end_calls=int((calls[:, 0] >= 70 - TOL).sum()),
        first_steps=int(data["targets"][1]),
        end_steps=int(data["targets"][-1] - data["targets"][35]),
        min_step=float(np.min(np.diff(ts))),
        max_step=float(np.max(np.diff(ts))),
    )
