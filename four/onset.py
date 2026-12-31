"""Exploratory short-time step allocations, followed by the original 2 s cap after t=2 s.

The first 24-rule sweep exposed that an accurate startup matters. Compare an increasing
step limit to an observed-velocity controller and to a constant limit, using only 19 MW
for resolving each budget. Score the resulting frozen rules on the three old powers.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.protocol import TEST, VAL, require

from .freeze import dense_table
from .integrators import TMAX, TMIN, TOL, controller
from .metrics import pooled
from .steps import create_step, score

BUDGETS = (58, 75, 100, 120)
METRICS = ("score", "te_keV", "dense_te")
FAMILIES = ("uniform", "growing", "velocity")


@dataclass(frozen=True)
class Startup:
    kind: str
    first: float
    target: float = 0.0

    def propose(self, old, new, w, scales):
        if self.kind == "uniform":
            return self.first
        h = new.t - old.t
        if self.kind == "growing":
            return min(h * self.target, TMAX)
        require(self.kind == "velocity", "Unknown controller")
        rms = np.sqrt(np.sum(w[:, None] * ((new.profiles - old.profiles) / scales) ** 2, axis=0))
        proposal = 0.9 * self.target / (rms.max() / h + 1e-12)
        return float(np.clip(proposal, max(TMIN, h * 0.2), min(TMAX, h * 2)))


def candidates():
    grid = {f"flat{n}": Startup("uniform", 2 / n) for n in (8, 12, 16, 20, 24, 32, 40, 48, 64, 96)}
    for den in (32, 128, 512, 2048):
        for k, g in enumerate((1.12, 1.2, 1.35, 1.6, 2.0)):
            grid[f"grow{den}g{k}"] = Startup("growing", 1 / den, g)
        for k, g in enumerate((1 / 32, 3 / 64, 1 / 16, 3 / 32, 1 / 8, 3 / 16, 1 / 4)):
            grid[f"move{den}v{k}"] = Startup("velocity", 1 / den, g)
    return grid


def integrate(state, advance, rule, w, s):
    # Reuse the same solver-call ledger as the fixed-cap runs. Its cap is now
    # updated by a strictly causal observation on each successful call.
    class Caps:
        family = "fixed"

        def initial(self):
            return rule.first

        def fixed(self, t):
            return suggestion if t < 2 - TOL else TMAX

    suggestion = rule.first

    def update(old, cap):
        nonlocal suggestion
        new = advance(old, cap)
        if new.t < 2 - TOL:
            suggestion = rule.propose(old, new, w, s)
        return new

    return controller(state, update, Caps(), w, s)


def choose_onset(values):
    require(all(v["power"] == VAL for v in values), "Wrong onset split")
    result = []
    for cap in BUDGETS:
        for family in (*FAMILIES, "any"):
            valid = [
                v
                for v in values
                if v["complete"] and v["calls"] <= cap and (family == "any" or family == v["kind"])
            ]
            if not valid:
                continue
            for metric in METRICS:
                item = min(valid, key=lambda v: (v[metric], v["inner"], v["calls"], v["name"]))
                result.append(
                    dict(
                        cap=cap,
                        family=family,
                        measure=metric,
                        name=item["name"],
                        validation=item[metric],
                        calls=item["calls"],
                        inner=item["inner"],
                    )
                )
    return result


def trial(dest, name, rule, source, w, s, sig, power):
    file = dest / f"{name}_{power}.json"
    arr = file.with_suffix(".npz")
    if not file.exists():
        header = dict(name=name, power=power, binding=sig, **asdict(rule))
        start = perf_counter()
        try:
            actual = integrate(*source, rule, w, s)
        except (ValueError, ArithmeticError) as err:
            write(file, dict(**header, complete=False, error=str(err)))
        else:
            elapsed = perf_counter() - start
            stats = score(power, actual)
            save_arrays(arr, **actual)
            write(file, dict(**header, complete=True, seconds=elapsed, array=sha(arr), **stats))
    r = read(file)
    require(r["binding"] == sig and r["power"] == power and r["name"] == name, "Changed case")
    if r["complete"]:
        require(sha(arr) == r["array"], "Changed forecast")
    print("ONSET", name, power, r.get("calls"), r.get("te_keV"), r.get("dense_te"), flush=True)
    return r


def run(model, dest):
    rules = candidates()
    setup = dict(
        model=sha(model),
        rules={k: asdict(v) for k, v in rules.items()},
        budgets=BUDGETS,
        metrics=METRICS,
        sources={
            k: sha(ROOT / "four" / (k + ".py")) for k in ("onset", "metrics", "integrators", "steps")
        },
    )
    seal(dest / "setup.json", setup)
    sig = sha(dest / "setup.json")
    cfg = read(EX / "checks/training_windows.json")
    w = np.asarray(cfg["weight"])
    s = np.asarray(cfg["scales"])
    start = create_step(model)
    source = start(VAL)
    source[1](source[0], np.float64(0.125))
    data = [trial(dest, name, r, source, w, s, sig, VAL) for name, r in rules.items()]
    choices = choose_onset(data)
    dense_table(dest / "validation.csv", data)
    dense_table(dest / "choices.csv", choices)
    cases = sorted({"flat16", "flat64"} | {v["name"] for v in choices})
    seal(
        dest / "lock.json",
        dict(
            setup=sig, val=sha(dest / "validation.csv"), chosen=sha(dest / "choices.csv"), names=cases
        ),
    )
    key = sha(dest / "lock.json")
    records = []
    for power in TEST:
        source = start(power)
        source[1](source[0], np.float64(0.125))
        records.extend(trial(dest, k, rules[k], source, w, s, key, power) for k in cases)
    dense_table(dest / "test.csv", records)
    summary = []
    for k in cases:
        meta = dict(name=k, **asdict(rules[k]))
        rows = [v for v in records if v["name"] == k and v["complete"]]
        if len(rows) == len(TEST):
            ignore = set(meta) | {"array", "power", "binding", "complete"}
            fields = pooled([{a: b for a, b in r.items() if a not in ignore} for r in rows])
            meta.update(complete=True, **fields, peak_calls=max(v["calls"] for v in rows))
        else:
            meta.update(complete=False)
        summary.append(meta)
    dense_table(dest / "summary.csv", summary)
    seal(
        dest / "complete.json",
        dict(
            lock=key,
            test=sha(dest / "test.csv"),
            results=sha(dest / "summary.csv"),
            files={f.name: sha(f) for f in sorted(dest.glob("*_[12][0-9].json"))},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest):
        run(args.model.resolve(), dest)
