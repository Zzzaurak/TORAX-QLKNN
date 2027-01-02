"""Portable geometry transfer review from the training ledger and scored numerical profiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARMS = ("old", "control", "magnetic", "circle")
STAGES = {
    "restart": (2, 4, 8),
    "displaced": (1, 2),
    **{f"p{x}": (1, 2) for x in (17, 19, 21, 23)},
}
SEEDS = tuple(20261210 + 101 * i for i in range(5))
MEMBERS = tuple(f"{arm}{i}" for arm in ARMS for i in range(5))
MODELS = ("initial", *MEMBERS, *(a + "_avg" for a in ARMS))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def arrays(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def paired(seed):
    def draw(n, count, offset):
        rng = np.random.default_rng(seed + offset)
        return np.concatenate(
            [rng.permutation(n) for _ in range((count + n - 1) // n)]
        )[:count].astype("<i4")

    old = draw(302209, 1200 * 256, 314).reshape(1200, 256)
    other = draw(7871, 1200 * 128, 159).reshape(1200, 128)
    hist = np.bincount(other.ravel(), minlength=7871)
    return {
        "counts": [int(hist.min()), int(hist.max())],
        "draws": int(hist.sum()),
        "unique": len(hist),
        "hashes": [
            hashlib.sha256(x.tobytes()).hexdigest()
            for x in (old[:, :128], old[:, 128:], other)
        ],
    }


def fit(root, proof):
    lock = read(root / "lock.json")
    plan = read(root / "plan.json")
    check(
        proof["lock"] == digest(root / "lock.json")
        and lock["plan"] == digest(root / "plan.json"),
        "Fit binding",
    )
    check(
        plan["configuration"] == digest(root / "GEOMETRY_TRANSFER.zh-CN.md")
        and plan["new"] == digest(root / "input.json"),
        "Plan or input changed",
    )
    check(
        plan["models"] == list(MODELS)
        and plan["seeds"] == list(SEEDS)
        and plan["updates"] == 1200
        and plan["half"] == 128
        and plan["lr"] == 6.0e-6,
        "Unexpected budget",
    )
    check(
        plan["paired"] == {str(k): paired(k) for k in SEEDS},
        "Unmatched training orders",
    )
    check(
        plan["env"]["x64"] and set(plan["power"]) == {"18", "20", "22"},
        "Wrong training power",
    )
    check(
        set(lock["models"]) == set(MODELS)
        and set(lock["native"]) == {x + "_avg" for x in ARMS},
        "Missing checkpoint",
    )
    check(lock["history"] == digest(root / "history.npz"), "History")
    loss = arrays(root / "history.npz")
    check(
        set(loss) == set(MEMBERS)
        and all(
            x.shape == (1200, 3) and np.isfinite(x).all() and x.min() >= 0
            for x in loss.values()
        ),
        "Incomplete optimizer trace",
    )
    for k, r in lock["models"].items():
        check(
            r["file"] == k + ".npz"
            and r["variant"] == "mlp"
            and r["sha256"] == digest(root / "weights" / r["file"]),
            "Unbound parameters",
        )
    for a in ARMS:
        name = a + "_avg"
        check(
            lock["native"][name] == digest(root / "weights" / (name + ".qlknn")),
            "Native digest",
        )
        mean = arrays(root / "weights" / (name + ".npz"))
        members = [arrays(root / "weights" / (a + str(i) + ".npz")) for i in range(5)]
        check(
            len(mean) == 12 and all(set(x) == set(mean) for x in members),
            "Model structure",
        )
        for k, x in mean.items():
            check(x.dtype == np.float64 and np.isfinite(x).all(), "Nonfinite mean")
            np.testing.assert_array_equal(
                x, np.mean(np.stack([z[k] for z in members]), axis=0)
            )
    check(lock["models"]["initial"]["sha256"] == plan["initial"], "Wrong parent model")
    return plan["env"]["device"]


def score(x, y, w):
    check(
        x.shape == y.shape
        and x.shape[:2] == w.shape
        and x.shape[2:] == (3,)
        and x.shape[1] == 16,
        "Wrong cells",
    )
    check(x.min() > 0 and y.min() > 0 and w.min() > 0, "Nonpositive cells or weights")
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(x[0], y[0], atol=1.0e-10, rtol=1.0e-10)
    scalars = np.sqrt(
        np.mean(np.sum(w[1:, :, None] * (x[1:] - y[1:]) ** 2, axis=1), axis=0)
    )
    return dict(zip(("ti", "te", "ne"), scalars, strict=True))


def moves(x, y, w):
    check(len(y) == 2, "Only use change projections on a restart")
    v = x[-1, :, 1] - y[0, :, 1]
    u = y[-1, :, 1] - y[0, :, 1]
    norm2 = w[-1] @ (u**2)
    dot = w[-1] @ (v * u)
    signal = np.sqrt(norm2)
    pred = np.sqrt(w[-1] @ (v**2))
    return {
        "signal": signal,
        "move": pred,
        "projection": dot / norm2,
        "ratio": np.sqrt(w[-1] @ ((u - v) ** 2)) / signal,
    }


def timing(stage, c):
    t0, end, upper = (
        (22, 24, 1 / 32)
        if stage == "restart"
        else (0, 4, 1.0)
        if stage == "displaced"
        else (0, 80, 0.25)
    )
    check(c.ndim == 2 and c.shape[1] == 5 and 0 < len(c) <= 768, "Bad clock")
    t = np.r_[float(t0), c[:, 1]]
    np.testing.assert_allclose(t[:-1], c[:, 0], atol=1.0e-8, rtol=0.0)
    targets = np.arange(t0, end + 1.0, 2.0)
    want = np.minimum(
        np.where(t[:-1] < 2 - 1.0e-8, 1 / 64, upper),
        2 * (1 + np.floor((t[:-1] + 1.0e-8) / 2)) - t[:-1],
    )
    np.testing.assert_allclose(c[:, 2], want, atol=1.0e-8, rtol=0.0)
    check(
        (np.diff(t) > 0).all() and (np.diff(t) <= want + 1.0e-8).all(),
        "Out-of-bounds steps",
    )
    check(
        abs(t[-1] - end) < 1.0e-8
        and (np.min(abs(t[:, None] - targets), axis=0) < 1.0e-8).all(),
        "Missed target",
    )
    return len(targets)


def compute(z, meta):
    ledger = meta["predictions"]
    check(set(ledger) == set(STAGES), "Scope changed")
    check(
        len({ledger[k]["env"]["device"] for k in STAGES if k.startswith("p")}) == 1,
        "Power runs mixed devices",
    )
    check(
        all(np.isfinite(v).all() and v.dtype == np.float64 for v in z.values()),
        "Bad numbers",
    )
    taken = set()

    def take(k):
        taken.add(k)
        return z[k]

    out = []
    calls = []
    for case, levels in STAGES.items():
        record = ledger[case]
        check(
            set(record["models"]) == set(MODELS) and record["env"]["x64"],
            "Incomplete inference",
        )
        rho = take(case + "_rho")
        check(
            rho.shape == (16,)
            and rho.min() >= 0.25
            and rho.max() < 0.9
            and (np.diff(rho) > 0).all(),
            "Wrong radii",
        )
        for model in MODELS:
            k = case + "_" + model
            ok = record["models"][model]["complete"]
            if ok:
                y = take(k)
                steps = take(k + "_steps")
                check(
                    len(y) == timing(case, steps)
                    and len(steps) == record["models"][model]["steps"],
                    "Step ledger",
                )
            calls.append(
                {
                    "case": case,
                    "model": model,
                    "complete": ok,
                    "device": record["env"]["device"],
                    "calls": record["models"][model]["steps"],
                    "inner": int(steps[:, 3].sum()) if ok else None,
                }
            )
            for lev in levels:
                target = case + "_L" + str(lev)
                goal = take(target)
                w = take(target + "_w")
                row = {
                    "case": case,
                    "model": model,
                    "level": lev,
                    "main": lev == max(levels),
                    "complete": ok,
                    "ti": None,
                    "te": None,
                    "ne": None,
                    "signal": None,
                    "move": None,
                    "projection": None,
                    "ratio": None,
                }
                if ok:
                    row.update(score(y, goal, w))
                    if case == "restart":
                        row.update(moves(y, goal, w))
                        np.testing.assert_allclose(
                            row["ratio"] * row["signal"], row["te"], atol=1.0e-11
                        )
                out.append(row)
    check(
        taken == set(z) and len(out) == 325 and len(calls) == 150, "Evidence mismatch"
    )
    return {"scores": out, "work": calls}


def verify(root):
    proof = read(root / "manifest.json")
    check(
        digest(root / "paths.npz") == proof["paths"]
        and digest(Path(__file__)) == proof["audit"],
        "Audit binding changed",
    )
    dev = fit(root, proof)
    tables = compute(arrays(root / "paths.npz"), proof)
    for k, rows in tables.items():
        fp = root / (k + ".csv")
        check(proof["tables"][k] == digest(fp), "Changed scores")
        with fp.open(encoding="utf8", newline="") as stream:
            for actual, prior in zip(rows, csv.DictReader(stream), strict=True):
                check(actual.keys() == prior.keys(), "Fields")
                for key, value in actual.items():
                    if value is None or isinstance(value, (str, int, bool)):
                        check(
                            prior[key] == ("" if value is None else str(value)),
                            "Changed " + key,
                        )
                    else:
                        check(
                            math.isclose(
                                float(prior[key]),
                                value,
                                abs_tol=1.0e-12,
                                rel_tol=1.0e-9,
                            ),
                            "Changed measurement " + key,
                        )
    print(
        "Geometry transfer",
        dev,
        "24000 updates, 25 models,",
        sum(row["complete"] for row in tables["work"]),
        "of 150 complete",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    verify(parser.parse_args().folder)
