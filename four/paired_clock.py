"""Advance two stock TORAX runs on the same accepted time points after two seconds.

Each solver runs in a separate CPU process. Only a proposed step length and the
accept or retry decision are shared. Neither side gets the other side's state.
"""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing
import os
import traceback
from pathlib import Path
from time import monotonic

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import TIMES, require

from .integrators import TMIN, TOL, work
from .native_profile import POWERS, STEPS, device, inputs, start
from .startup_shape import check
from .view_native import read_export

PAIRS = {
    "preheat": (("OldOld", 128), ("MixOld", 128)),
    "baseline": (("avgA", 128), ("OldOld", 128)),
    "startup": (("NoneOld", 64), ("NoneOld", 128)),
}
CAPS = {"one": 1.0, "quarter": 0.25}
DOC = ROOT / "four/PAIRED_CLOCK.zh-CN.md"


def controls(root, key, n):
    if key == "avgA":
        from . import power_anchors as a

        path, _ = read_export(root, key)
        base = root / "power_anchors" / key
        spec = read(base / "setup.json")
        require(
            spec == a.plan(path, key, spec["env"])
            and spec["env"]["backend"] == "cpu"
            and spec["env"]["x64"],
            "Invalid calibration run",
        )
        require(
            read(base / "fit.json") == a.confirm(base, sha(base / "setup.json"), spec["model"]),
            "Calibration drift",
        )
        d = base / "controls"
        require(
            read(d / "setup.json")
            == {
                "fit": sha(base / "fit.json"),
                "inputs": verify_inputs([a.states(p) for p in POWERS]),
            },
            "Wrong initial states",
        )
    else:
        from .transfer_average import verified

        verified(root)
        base = root / "transfer_average"
        path = base / "weights" / (key + ".qlknn")
        d = base / "native" / key
        args = read(d / "setup.json")
        env = args.pop("env")
        cfg, _ = inputs(path, list(POWERS), list(STEPS))
        require(args == cfg and env["backend"] == "cpu" and env["x64"], "Native replay drift")
    receipt = read(d / "done.json")
    require(receipt["setup"] == sha(d / "setup.json"), "Unbound controls")
    files = {}
    for mw in POWERS:
        p = d / f"{mw}_{n}.json"
        t = read(p)
        h = receipt["records"][str(mw)] if key == "avgA" else receipt["files"][p.name]
        f = p.with_suffix(".npz")
        require(
            h == sha(p)
            and t["data"] == sha(f)
            and t["complete"]
            and t["setup"] == receipt["setup"]
            and t["nominal"] == n
            and t["power"] == mw,
            "Missing control path",
        )
        check(load_arrays(f), STEPS[n])
        files[mw] = f
    return path, files, {"model": sha(path), "controls": sha(d / "done.json"), "count": n}


def process(pipe, path, cpu):
    try:
        require(cpu in os.sched_getaffinity(0), "Process outside allocation")
        os.sched_setaffinity(0, {cpu})
        from qlk711.stock import make_step

        env = device("cpu")
        step = make_step(path, 2.0, 1.0e-5)
        pipe.send(("ok", env))
        while True:
            op, payload = pipe.recv()
            if op == "stop":
                break
            if op == "reset":
                current, advance = start(step, payload, "cpu")
                proposed = None
                result = (current.t, current.profiles)
            elif op == "try":
                try:
                    proposed = advance(current, float(payload))
                except ArithmeticError as exc:
                    proposed = None
                    pipe.send(("failure", str(exc)))
                    continue
                result = (proposed.t, proposed.inner, proposed.outer, proposed.profiles)
            else:
                require(op == "accept" and proposed is not None, "Invalid advance protocol")
                current, proposed = proposed, None
                result = current.t
            pipe.send(("ok", result))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


def receive(pipe):
    require(pipe.poll(480), "No reply from stock solver")
    state, payload = pipe.recv()
    if state == "failure":
        return ArithmeticError(payload)
    if state != "ok":
        raise RuntimeError(payload)
    return payload


@contextlib.contextmanager
def workers(paths):
    ctx = multiprocessing.get_context("spawn")
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) >= 2 and len(paths) == 2, "Reserve two CPUs")
    pipes, children = [], []
    try:
        for i, path in enumerate(paths):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=process, args=(child, path, cpus[i]))
            proc.start()
            child.close()
            pipes.append(parent)
            children.append(proc)
        env = [receive(p) for p in pipes]
        require(env[0] == env[1], "Different software or precision")

        def exchange(op, values):
            for pipe, item in zip(pipes, values, strict=True):
                if item is not None:
                    pipe.send((op, item))
            replies = [
                None if v is None else receive(p) for p, v in zip(pipes, values, strict=True)
            ]
            # Drain both pipes even if just one side failed, so the next reset starts cleanly.
            for reply in replies:
                if isinstance(reply, ArithmeticError):
                    raise reply
            return replies

        yield exchange, env[0]
    finally:
        for p in pipes:
            with contextlib.suppress(OSError):
                p.send(("stop", None))
            p.close()
        for proc in children:
            proc.join(timeout=20)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


class Trace:
    def __init__(self, item):
        t, y = item
        require(t == 0 and y.shape == (25, 3), "Invalid initial state")
        path = EX / "checks/training_windows.json"
        verify_inputs([path])
        cfg = read(path)
        self.weight = np.asarray(cfg["weight"])[:, None]
        self.scales = np.asarray(cfg["scales"])
        self.states = [y]
        self.times = [float(t)]
        self.at = [0]
        self.calls = []
        self.trials = []

    @property
    def t(self):
        return self.times[-1]

    def add(self, cap, trial, accept):
        t, inner, outer, y = trial
        dt = t - self.t
        require(
            0 < dt <= cap + TOL and y.shape == (25, 3) and np.isfinite(y).all() and y.min() > 0,
            "Invalid proposed step",
        )
        self.calls.append([self.t, t, cap, inner, outer, 0])
        delta = np.sqrt((self.weight * ((y - self.states[-1]) / self.scales) ** 2).sum(axis=0))
        self.trials.append([self.t, cap, dt, *delta, accept, 1, int(accept)])
        if accept:
            self.states.append(y)
            self.times.append(t)

    def finish(self):
        return {
            "internal_t": np.asarray(self.times),
            "internal_state": np.stack(self.states),
            "targets": np.asarray(self.at),
            "calls": np.asarray(self.calls),
            "attempts": np.asarray(self.trials),
        }


def solve(exchange, mw, startup, limit):
    """Restart both solvers, independently handle startup, then share every time decision."""
    require(
        len(startup) == 2
        and all(n in STEPS for n in startup)
        and limit in CAPS.values()
        and mw in POWERS,
        "Wrong study settings",
    )
    traces = [Trace(v) for v in exchange("reset", [mw, mw])]
    while min(t.t for t in traces) < 2 - TOL:
        caps = [
            min(2 - t.t, 2 / n) if t.t < 2 - TOL else None
            for n, t in zip(startup, traces, strict=True)
        ]
        values = exchange("try", caps)
        for tr, cap, res in zip(traces, caps, values, strict=True):
            if cap is not None:
                tr.add(cap, res, True)
                require(len(tr.calls) < 24000, "Startup too long")
        exchange("accept", caps)
    for t in traces:
        require(abs(t.t - 2) < TOL, "Wrong startup time")
        t.at.append(len(t.times) - 1)
    for goal in TIMES[2:]:
        while traces[0].t < goal - TOL:
            now = traces[0].t
            require(abs(now - traces[1].t) < TOL, "Clocks not aligned")
            cap = min(limit, goal - now)
            for _ in range(24):
                trials = exchange("try", [cap, cap])
                accept = abs(trials[0][0] - trials[1][0]) < 1e-11
                for t, z in zip(traces, trials, strict=True):
                    t.add(cap, z, accept)
                    require(len(t.calls) < 24000, "Too many trial calls")
                if accept:
                    exchange("accept", [cap, cap])
                    break
                shorter = min(t[0] for t in trials) - now
                if not TMIN <= shorter < cap:
                    raise ArithmeticError("Unable to shorten joint step")
                cap = shorter
            else:
                raise ArithmeticError("Joint timestep retries exhausted")
        for t in traces:
            require(abs(t.t - goal) < TOL, "Output skipped")
            t.at.append(len(t.times) - 1)
    return [t.finish() for t in traces]


def prefix(changed, original, limit):
    # At the old limit both paths must reproduce every independent step before synchronizing.
    j = int(changed["targets"][1])
    n = j
    flags = changed["attempts"][:, 6]
    rejected = np.flatnonzero(flags == 0)
    if limit == 1.0:
        n = int(rejected[0]) if len(rejected) else len(flags)
    require(j == int(original["targets"][1]) and n >= j, "Startup count changed")
    np.testing.assert_allclose(changed["calls"][:n], original["calls"][:n], rtol=0, atol=TOL)
    np.testing.assert_allclose(
        changed["internal_state"][: n + 1],
        original["internal_state"][: n + 1],
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    return n


def verify(a, b, models, original, limit):
    checks = []
    for obs, ref in zip((a, b), original, strict=True):
        checks.append(prefix(obs, ref, limit))
        require(len(obs["calls"]) == len(obs["attempts"]), "Unexpected substep count")
        select = obs["attempts"][:, 6].astype(bool)
        accepted = obs["calls"][select]
        np.testing.assert_allclose(accepted[:, 0], obs["internal_t"][:-1], rtol=0, atol=TOL)
        np.testing.assert_allclose(accepted[:, 1], obs["internal_t"][1:], rtol=0, atol=TOL)
        np.testing.assert_allclose(
            obs["calls"][:, :2],
            np.column_stack([obs["attempts"][:, 0], obs["attempts"][:, 0] + obs["attempts"][:, 2]]),
            rtol=0,
            atol=TOL,
        )
        work(obs)
    x, y = [int(v["targets"][1]) for v in (a, b)]
    i, j = (0, 0) if models[0][1] == models[1][1] else (x, y)
    np.testing.assert_allclose(a["internal_t"][i:], b["internal_t"][j:], rtol=0, atol=1.0e-10)
    left, right = a["calls"][x:], b["calls"][y:]
    np.testing.assert_allclose(left[:, [0, 2]], right[:, [0, 2]], rtol=0, atol=1.0e-10)
    np.testing.assert_array_equal(a["attempts"][x:, 6:], b["attempts"][y:, 6:])
    accepted = a["attempts"][x:, 6] == 1
    require(
        np.array_equal(accepted, abs(left[:, 1] - right[:, 1]) < 1.0e-11),
        "Wrong acceptance decision",
    )
    pending = None
    for ca, cb, ok in zip(left, right, accepted, strict=True):
        t = ca[0]
        target = 2 * (np.floor((t + TOL) / 2) + 1)
        cap = min(limit, target - t) if pending is None else pending
        require(abs(ca[2] - cap) < TOL, "Incorrect retry cap")
        pending = None if ok else min(ca[1], cb[1]) - t
    require(pending is None, "Partial solve")
    return checks


def prepare(base, name):
    models = PAIRS[name]
    verified = [controls(base, *pair) for pair in models]
    spec = {
        "design": name,
        "models": [list(p) for p in models],
        "powers": list(POWERS),
        "inputs": [v[2] for v in verified],
        "caps": CAPS,
        "script": sha(Path(__file__)),
        "protocol": sha(DOC),
    }
    return verified, spec


def run(base, name):
    data, settings = prepare(base, name)
    d = output(base / "paired_clock" / name)
    models = PAIRS[name]
    with exclusive(d), workers([v[0] for v in data]) as (exchange, env):
        seal(d / "setup.json", {**settings, "env": env})
        sig = sha(d / "setup.json")
        results = {}
        for mw in POWERS:
            source = [load_arrays(v[1][mw]) for v in data]
            for tag, limit in CAPS.items():
                stamp = d / f"{mw}-{tag}.json"
                files = [d / f"{mw}-{tag}-{k}.npz" for k in range(2)]
                if not stamp.exists():
                    tic = monotonic()
                    try:
                        pair = solve(exchange, mw, [n for _, n in models], limit)
                    except ArithmeticError as e:
                        seal(stamp, {"setup": sig, "complete": False, "reason": str(e)})
                    else:
                        counts = verify(*pair, models, source, limit)
                        for path, obs in zip(files, pair, strict=True):
                            save_arrays(path, **obs)
                        seal(
                            stamp,
                            {
                                "setup": sig,
                                "complete": True,
                                "prefix": counts,
                                "seconds": monotonic() - tic,
                                "outputs": [sha(p) for p in files],
                            },
                        )
                info = read(stamp)
                require(info["setup"] == sig, "Changed setup")
                if info["complete"]:
                    require([sha(p) for p in files] == info["outputs"], "Changed clock run")
                    pair = [load_arrays(p) for p in files]
                    require(
                        verify(*pair, models, source, limit) == info["prefix"], "Prefix mismatch"
                    )
                    print(
                        "SHARED",
                        name,
                        mw,
                        tag,
                        info["prefix"],
                        [(v["accepted"], v["rejected"]) for v in map(work, pair)],
                        round(info["seconds"], 2),
                        flush=True,
                    )
                else:
                    print("FAILED", name, mw, tag, info["reason"], flush=True)
                results[stamp.name] = sha(stamp)
        seal(d / "done.json", {"setup": sig, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pair", required=True, choices=PAIRS)
    args = parser.parse_args()
    run(args.root.resolve(), args.pair)
