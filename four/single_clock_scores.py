"""Contrast independent choices of step cap with the synchronized two-solver experiment."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, VAL, require

from . import paired_clock_scores as paired
from . import single_clock as job
from .audit_transfer import GROUPS
from .freeze import dense_table
from .native_profile import POWERS

MODELS = ("avgA", *GROUPS)
FIELDS = paired.METRICS


def prior(home, old):
    rec = read(home / "proof.json")
    require(
        rec["code"] == sha(Path(paired.__file__))
        and all(sha(home / (k + ".csv")) == v for k, v in rec["files"].items()),
        "Changed paired clock study",
    )
    with (home / "scores.csv").open() as f:
        for row in csv.DictReader(f):
            pair = row["pair"]
            model, n = paired.PAIRS[pair][int(row["side"])]
            key = (pair, int(row["power"]), row["clock"], int(row["side"]))
            require(
                model == row["model"]
                and n == int(row["steps"])
                and row["complete"] == "True"
                and key not in old,
                "Unpaired record",
            )
            old[key] = {k: float(row[k]) for k in FIELDS}
    require(len(old) == 72, "Expected free and synchronized records")
    return sha(home / "proof.json")


def controls(home, weights, name, bank):
    if name == "avgA":
        file = weights / "reference-average.qlknn"
        expected = read(weights / "verified.json")["models"]["reference"]["native"]
    else:
        file = home / "transfer_average/weights" / (name + ".qlknn")
        expected = read(file.parent / "models.json")["models"][name]["native"]
    require(expected == sha(file), "Model mismatch")
    ref = home / "transfer_gpu" / name
    src = home / "single_clock" / name
    header = read(src / "setup.json")
    env = header["env"]
    spec, _ = job.plan(file, ref, env)
    proof = read(src / "done.json")
    require(
        header == spec
        and sha(src / "setup.json") == proof["setup"]
        and sha(src / "scores.csv") == proof["scores"],
        "Changed trajectory plan",
    )
    seen = {}
    for power, n in product(POWERS, job.STARTS):
        before, bind = job.reference(ref, power, n)
        for tag in job.LATER:
            path, item = job.trajectory(
                src, proof["setup"], power, n, tag, before, bind
            )
            seen[path.name] = sha(path)
            values = None
            if item["complete"]:
                z = before if tag == "one" else load_arrays(path.with_suffix(".npz"))
                values = paired.metrics(z, power)
                np.testing.assert_allclose(
                    values["te_keV"], item["te_keV"], atol=1.0e-13
                )
                values["startup_gap"] = item["startup_gap"]
            bank[name, n, power, tag] = values
    require(
        seen == proof["files"]
        and len(seen) == 32
        and sum(v is None for k, v in bank.items() if k[0] == name) == proof["failed"],
        "Lost trials",
    )
    return env, sha(src / "done.json")


def compare(bank, shared):
    expected = set(product(MODELS, job.STARTS, POWERS, job.LATER))
    require(set(bank) == expected, "Independent controls missing")
    rows = []
    groups = []
    aligned = []
    for (model, n, mw, tag), v in bank.items():
        rows.append(
            {
                "model": model,
                "steps": n,
                "power": mw,
                "cap": tag,
                "complete": v is not None,
                **(v or {}),
            }
        )
    for k, n, tag, subset in product(
        MODELS, job.STARTS, job.LATER, ("validation", "repeat")
    ):
        powers = TEST if subset == "repeat" else (VAL,)
        values = [bank[k, n, mw, tag] for mw in powers]
        n_ok = sum(v is not None for v in values)
        averages = (
            {m: float(np.mean([q[m] for q in values])) for m in FIELDS}
            if n_ok == len(powers)
            else {}
        )
        groups.append(
            {
                "model": k,
                "steps": n,
                "cap": tag,
                "subset": subset,
                "count": n_ok,
                "expected": len(powers),
                **averages,
            }
        )
    for pair, tag, sample in product(paired.PAIRS, job.LATER, (*POWERS, "repeat")):
        group = paired.PAIRS[pair]
        powers = TEST if sample == "repeat" else (sample,)
        same = tag in paired.CAPS
        values = [[bank[k, n, mw, tag] for k, n in group] for mw in powers]
        ok = all(v is not None for row in values for v in row)
        for m in FIELDS:
            head = {
                "pair": pair,
                "cap": tag,
                "sample": sample,
                "metric": m,
                "complete": ok,
            }
            if ok:
                l, r = np.mean([[v[m] for v in q] for q in values], axis=0)
                head.update(
                    left=l, right=r, delta=r - l, pct=100 * (r - l) / l if l else None
                )
                if same:
                    a, b = np.mean(
                        [
                            [shared[pair, mw, tag, j][m] for j in (0, 1)]
                            for mw in powers
                        ],
                        axis=0,
                    )
                    head.update(
                        matched_left=a,
                        matched_right=b,
                        matched_delta=b - a,
                        difference=(b - a) - (r - l),
                    )
                if tag == "one":
                    orig = [
                        [shared[pair, mw, "free", j][m] for j in (0, 1)]
                        for mw in powers
                    ]
                    fresh = [[v[m] for v in q] for q in values]
                    head["device_gap"] = float(np.max(abs(np.asarray(orig) - fresh)))
            aligned.append(head)
    return {"scores": rows, "groups": groups, "joint": aligned}


def run(home, weights, clock, dest):
    old = {}
    proof = {"paired": prior(clock, old)}
    bank = {}
    env = None
    for name in MODELS:
        device, proof[name] = controls(home, weights, name, bank)
        if env is None:
            env = device
        require(env == device, "Mismatched devices")
        print("Checked", name, flush=True)
    tables = compare(bank, old)
    for k, rows in tables.items():
        dense_table(dest / (k + ".csv"), rows)
    for r in tables["joint"]:
        if r["sample"] == "repeat" and r["metric"] == "te_keV":
            print(r)
    seal(
        dest / "proof.json",
        {
            "env": env,
            "sources": proof,
            "code": sha(Path(__file__)),
            "files": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "averages", "clock", "dest"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    result = output(a.dest)
    with exclusive(result):
        run(a.home.resolve(), a.averages.resolve(), a.clock.resolve(), result)
