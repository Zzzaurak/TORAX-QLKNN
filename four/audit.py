"""Recompute the warm Gram statistics, stochastic trajectories and multi-objective directions.

This verifier and the selection stage only need NumPy. Neither requires unpickling saved
optimizer states. They use the training powers and validation power exclusively.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, sha, table, write
from multistep.protocol import CANDIDATES, TRAIN, VAL, require
from multistep.selection import validate_steps

from .balance import balance, cosine, initial
from .design import (
    ALPHA,
    BUDGET,
    CAP,
    INITIAL,
    MIX,
    SAMPLERS,
    SEEDS,
    STRATEGIES,
    WINDOWS,
    plan,
    sample,
)

PAIRS = {"ie": (0, 1), "in": (0, 2), "en": (1, 2), "il": (0, 3), "el": (1, 3), "nl": (2, 3)}
PARTS = ("full", "trunk", "last")
TASKS = ("ti", "te", "ne", "local")


def matrix(record):
    """Check positivity, including between nested sets of parameters."""
    mag = {}
    last = np.zeros((4, 4))
    for key in reversed(PARTS):
        g = np.array(record[key])
        require(g.shape == (4, 4) and np.isfinite(g).all(), "Invalid Gram")
        limit = 1e-11 * max(np.max(np.abs(g)), 1e-4)
        require(
            np.max(abs(g - g.T)) <= limit and np.linalg.eigvalsh(g - last).min() >= -limit,
            "Invalid subspace",
        )
        last = g
        c = cosine(g)
        mag.update({f"{key}_{k}": float(c[i, j]) for k, (i, j) in PAIRS.items()})
        mag.update({f"{key}_norm_{k}": float(np.sqrt(g[i, i])) for i, k in enumerate(TASKS)})
    return mag


def origin(row, *, cap=CAP):
    t0 = row["start"]
    require(row["power"] in TRAIN and t0 in range(0, 78, 2), "Invalid training origin")
    validate_steps(row["steps"], [t0 + 2, t0 + 4], cap)
    s = row["steps"]
    require(np.isclose(np.mean(row["loss"]), row["objective"], rtol=1e-11, atol=1e-16), "Objective")
    return dict(
        power=row["power"],
        start=t0,
        band=t0 // 10 * 10,
        late=t0 >= 60,
        tail=t0 >= 72,
        ti=row["loss"][0],
        te=row["loss"][1],
        ne=row["loss"][2],
        local=row["auxiliary"],
        seconds=row["seconds"],
        accepted=sum(v["accepted"] for v in s),
        inner=sum(sum(v["inner"]) for v in s),
        outer=sum(sum(v["outer"]) for v in s),
        **matrix(row),
    )


def inputs(src):
    s = read(src / "summary.json")
    c = read(src / "setup.json")
    require(
        s["setup"] == sha(src / "setup.json") and s["tests"] == sha(src / "derivatives.json"),
        "Pilot checksum",
    )
    require(
        c["initial"] == INITIAL and c["cap"] == CAP and c["starts"] == WINDOWS.tolist(),
        "Pilot protocol",
    )
    require(all(sha(ROOT / k) == v for k, v in c["source"].items()), "Changed source")
    require(
        all(v["derivatives"]["passed"] for v in read(src / "derivatives.json").values()),
        "Derivative check",
    )
    rows = []
    for j, pair in enumerate(WINDOWS):
        fp = src / f"case_{j:03}.json"
        require(s["files"][fp.name] == sha(fp), "Pilot origin changed")
        v = read(fp)
        require([v["power"], v["start"]] == pair.tolist() and v["setup"] == s["setup"], "Pilot record")
        rows.append(v)
    loss = np.array([r["loss"] for r in rows])
    np.testing.assert_array_equal(s["means"], loss.mean(0))
    np.testing.assert_array_equal(s["priority"], loss.mean(1).reshape(3, 39))
    return s, rows


def warm(src, dest, replica=None):
    pilot, rows = inputs(src)
    values = [origin(row) for row in rows]
    table(dest / "warm.csv", values)
    sums = []
    for kind, subset in [
        ("all", values),
        ("start<60", [v for v in values if not v["late"]]),
        ("start>=60", [v for v in values if v["late"]]),
        ("start>=72", [v for v in values if v["tail"]]),
    ]:
        for part in PARTS:
            for key in PAIRS:
                x = np.array([v[f"{part}_{key}"] for v in subset])
                sums.append(
                    dict(
                        group=kind,
                        space=part,
                        pair=key,
                        count=len(x),
                        negative=int((x < 0).sum()),
                        fraction=np.mean(x < 0),
                        strong=np.mean(x < -0.5),
                        mean=x.mean(),
                        median=np.median(x),
                        q25=np.quantile(x, 0.25),
                        q75=np.quantile(x, 0.75),
                    )
                )
    table(dest / "warm_summary.csv", sums)
    checks = dict(
        pilot=sha(src / "summary.json"),
        means=pilot["means"],
        max_ti_reconstruction=max(v["ti_reconstruction_gap"] for v in rows),
        seconds=sum(v["seconds"] for v in rows),
    )
    if replica is not None:
        _, more = inputs(replica)
        checks["replica"] = sha(replica / "summary.json")
        for key in [*PARTS, "loss"]:
            a, b = np.array([[v[key] for v in seq] for seq in (rows, more)])
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-11)
            checks["max_abs_" + key] = float(np.max(np.abs(a - b)))
            checks["sign_changes_" + key] = int(np.sum(np.sign(a) != np.sign(b)))
        require(
            all(
                [c["accepted"] for c in v["steps"]] == [c["accepted"] for c in w["steps"]]
                for v, w in zip(rows, more, strict=True)
            ),
            "Restart branch changed",
        )
    write(dest / "warm_checks.json", checks)
    return pilot


def design(base):
    src = base / "train"
    pilot, _ = inputs(base / "pilot")
    v = read(src / "design.json")
    binding = sha(src / "design.json")
    expect = dict(
        initial=INITIAL,
        source=read(base / "pilot/setup.json")["source"],
        trainer=sha(ROOT / "four/train.py"),
        seeds=list(SEEDS),
        samplers=list(SAMPLERS),
        policies=list(STRATEGIES),
        power=list(TRAIN),
        validation=VAL,
        cap=CAP,
        updates=BUDGET,
        candidates=list(CANDIDATES),
        optimizer="Adam",
        rate=1e-6,
        clip=1.0,
        aux=0.1,
        pilot=sha(base / "pilot/summary.json"),
        alpha=ALPHA,
        mix=MIX,
    )
    require(all(v[k] == x for k, x in expect.items()), "Training configuration drift")
    sequences = {}
    for seed in SEEDS:
        fp = src / f"schedule_{seed}.npz"
        require(v["schedule"][str(seed)] == sha(fp), "Schedule changed")
        arrays = load_arrays(fp)
        seq = plan(seed)
        for name, array in seq.items():
            np.testing.assert_array_equal(array, arrays[name])
        sequences[seed] = seq
    return pilot, binding, sequences


def history(pilot, arm, sched, rows, *, cap=CAP):
    require(len(rows) == BUDGET, "Incomplete run")
    current = initial()
    priority = np.array(pilot["priority"])
    base = np.array(pilot["means"])
    out = []
    for i, v in enumerate(rows):
        mw, t, prob = sample(arm.sampler, sched, priority, i)
        pos = TRAIN.index(mw), t // 2
        require(
            (mw, t, i + 1, priority[pos]) == (v["power"], v["start"], v["update"], v["prior"]),
            "Origin sequence",
        )
        if prob is not None:
            require(np.isclose(prob, v["probability"], rtol=1e-12, atol=1e-15), "Selection probability")
        else:
            require(v["probability"] is None, "Unexpected weights")
        priority[pos] = v["objective"]
        g = np.array(v["full"])
        coeff, current, proj = balance(
            arm.strategy, current, g, np.array(v["last"]), np.array(v["loss"]), base, sched["order"][i]
        )
        w = np.r_[coeff, 1.0]
        geom = g @ w
        pc = cosine(proj @ g[:3, :3] @ proj.T)
        actual = np.array(v["descent_dots"]) / np.maximum(v["delta_norm"] * np.sqrt(np.diag(g)), 1e-40)

        def compare(x, y):
            np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-11)

        compare(coeff, v["coef"])
        compare(proj, v["transform"])
        compare(np.sqrt(max(0.0, w @ geom)), v["norm"])
        compare(actual, v["actual_cos"])
        compare(pc, v["post_cos"])
        require(np.isfinite(actual).all() and np.max(np.abs(actual)) <= 1.0000001, "Invalid descent")
        derived = {f"post_{k}": pc[u, j] for k, (u, j) in PAIRS.items() if j < 3}
        for j, k in enumerate(TASKS):
            derived[f"coef_{k}"] = w[j]
            derived[f"raw_{k}"] = geom[j]
            derived[f"adam_{k}"] = actual[j]
        out.append(
            dict(
                update=i + 1,
                probability=prob,
                prior=v["prior"],
                norm=v["norm"],
                delta=v["delta_norm"],
                **origin(v, cap=cap),
                **derived,
            )
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--replica", type=Path)
    args = cli.parse_args()
    warm(args.pilot, output(args.dest), args.replica)
