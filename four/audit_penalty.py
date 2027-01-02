"""Check model averages, sampling order, old-domain penalties and fixed test paths."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_circular as history
else:
    import audit_circular as history

a = history.a
ARMS = {f"{name}{k}": [name, k] for name in ("full", "late") for k in (1, 16, 256)}
MEMBERS = tuple(k + "_" + str(i) for k in ARMS for i in range(5))
MEANS = tuple(k + "_avg" for k in ARMS)
MODELS = ("initial", *MEMBERS, *MEANS)
REPEATS = {
    "initial": "initial",
    **{
        q + "1_" + i: q + "_keep" + ("_avg" if i == "avg" else i)
        for q in ("full", "late")
        for i in (*map(str, range(5)), "avg")
    },
}
DEVICES = ("p19", "p17", "p21", "p23")


def indices(seed, n):
    def draw(size, total, offset):
        rng = np.random.default_rng(seed + offset)
        return np.concatenate(
            [rng.permutation(size) for _ in range((total + size - 1) // size)]
        )[:total]

    old = draw(302209, 307200, 314).reshape(1200, 256)[:, :128]
    new = draw(n, 153600, 159).reshape(1200, 128)
    v = np.concatenate([old, new + 302209], axis=1).astype("<i4")
    return hashlib.sha256(v.tobytes()).hexdigest()


def fit(folder, meta, prior):
    cfg = a.read(folder / "plan.json")
    lock = a.read(folder / "lock.json")
    source = a.read(folder / "input.json")
    a.check(
        meta["lock"] == a.digest(folder / "lock.json")
        and lock["plan"] == a.digest(folder / "plan.json")
        and cfg["protocol"] == a.digest(folder / "CIRCULAR_PENALTY.zh-CN.md")
        and cfg["input"] == a.digest(folder / "input.json")
        and source["counts"] == history.SIZES
        and source["proof"]["count"] == 10,
        "Missing provenance",
    )
    a.check(
        cfg["arms"] == ARMS
        and cfg["steps"] == 1200
        and cfg["half"] == 128
        and cfg["lr"] == 6.0e-6
        and cfg["seeds"] == list(a.SEEDS)
        and cfg["models"] == list(MODELS)
        and cfg["env"]["x64"]
        and set(cfg["power"]) == {"18", "20", "22"},
        "Plan changed",
    )
    expected = {
        k: {str(s): history.order(s, n * 17) for s in a.SEEDS}
        for k, n in history.SIZES.items()
    }
    a.check(cfg["orders"] == expected, "Coverage change")
    ids = {
        (k, i): indices(s, n * 17)
        for k, n in history.SIZES.items()
        if k != "early"
        for i, s in enumerate(a.SEEDS)
    }
    a.check(
        lock["ordered"]
        == {
            arm + "_" + str(i): ids[k, i]
            for arm, (k, _) in ARMS.items()
            for i in range(5)
        },
        "Different order",
    )
    a.check(
        set(lock["models"]) == set(MODELS)
        and set(lock["native"]) == set(MEANS)
        and lock["history"] == a.digest(folder / "history.npz")
        and lock["local"] == a.digest(folder / "local.npz")
        and set(lock["repeat"]) == set(REPEATS) - {"initial"}
        and len(bytes.fromhex(lock["teacher"])) == 32,
        "Incomplete fit",
    )
    values = a.arrays(folder / "history.npz")
    a.check(
        set(values) == set(MEMBERS)
        and all(
            x.shape == (1200, 3) and x.min() >= 0 and np.isfinite(x).all()
            for x in values.values()
        ),
        "Trace",
    )
    scores = a.arrays(folder / "local.npz")
    a.check(
        set(scores) == set(MODELS)
        and all(
            x.shape == (4, 3) and x.min() >= 0 and np.isfinite(x).all()
            for x in scores.values()
        ),
        "Local losses",
    )
    a.check(scores["initial"][0].max() < 1.0e-20, "Unfrozen teacher")

    def weights(key):
        p = folder / "weights" / (key + ".npz")
        a.check(
            lock["models"][key]
            == {"file": p.name, "variant": "mlp", "sha256": a.digest(p)},
            "Weights",
        )
        z = a.arrays(p)
        a.check(
            len(z) == 12
            and all(v.dtype == np.float64 and np.isfinite(v).all() for v in z.values()),
            "Invalid model",
        )
        return z

    weights("initial")
    a.check(lock["models"]["initial"]["sha256"] == cfg["initial"], "Different start")
    for arm in ARMS:
        key = arm + "_avg"
        a.check(
            lock["native"][key] == a.digest(folder / "weights" / (key + ".qlknn")),
            "Native weights",
        )
        members = [weights(f"{arm}_{i}") for i in range(5)]
        avg = weights(key)
        for k, x in avg.items():
            np.testing.assert_array_equal(
                x, np.mean(np.stack([v[k] for v in members]), axis=0)
            )
    if prior:
        before = a.read(prior / "lock.json")
        a.check(
            cfg["history"] == a.digest(prior / "lock.json")
            and cfg["input"] == a.digest(prior / "input.json")
            and lock["teacher"] == before["teacher"]
            and meta["previous"] == a.digest(prior / "manifest.json"),
            "Control changed",
        )
        for k, v in REPEATS.items():
            p = prior / "weights" / (v + ".npz")
            a.check(before["models"][v]["sha256"] == a.digest(p), "Old weight")
            x, y = weights(k), a.arrays(p)
            gap = max(float(abs(x[key] - y[key]).max()) for key in x)
            a.check(gap == (0 if k == "initial" else lock["repeat"][k]), "Replication")
    return cfg["env"]["device"], scores


def decision(values, base):
    keep = (
        values["p19"] <= 1.05 * base["p19"]
        and values["powers"] <= 1.05 * base["powers"]
    )
    late = values["tail"] <= 0.75 * base["tail"]
    restart = values["restart"] <= 0.75 * base["restart"]
    return {
        "old_ok": bool(keep),
        "tail_ok": bool(late),
        "restart_ok": bool(restart),
        "all_ok": bool(keep and late and restart),
        "beats_hold": bool(values["restart"] < values["signal"]),
    }


def combine(rows, local):
    main = {(r["case"], r["model"]): r for r in rows if r["main"]}

    def average(keys):
        def mean(case, k):
            return float(np.mean([main[case, name][k] for name in keys]))

        powers = {s: mean(s, "te") for s in DEVICES}
        result = {
            **powers,
            "powers": float(np.mean([powers[s] for s in DEVICES[1:]])),
            "restart": mean("restart", "te"),
            "signal": mean("restart", "signal"),
            "projection": mean("restart", "projection"),
            "free": mean("free", "te"),
            "tail": mean("free", "late_te"),
            "displaced": mean("displaced", "te"),
        }
        for j, tag in enumerate(("teacher", "old", "full", "late")):
            result["loss_" + tag] = float(np.mean([local[k][j] for k in keys]))
        return result

    init = average(["initial"])
    out = []
    for name in (*MODELS, *ARMS):
        group = [name] if name not in ARMS else [name + "_" + str(i) for i in range(5)]
        row = {
            "key": name,
            "count": len(group),
            "complete": all(
                main[case, w]["complete"] for case in history.LEVELS for w in group
            ),
        }
        if row["complete"]:
            v = average(group)
            row.update(v)
            row.update(decision(v, init))
        else:
            row.update({k: None for k in (*init, *decision(init, init))})
        out.append(row)
    return out


def compute(z, meta, local):
    rec = meta["predictions"]
    a.check(
        set(rec) == set(history.LEVELS)
        and len({rec[k]["env"]["device"] for k in DEVICES}) == 1,
        "Different power devices",
    )
    seen = set()

    def take(key):
        seen.add(key)
        return z[key]

    a.check(
        all(x.dtype == np.float64 and np.isfinite(x).all() for x in z.values()),
        "Invalid path",
    )
    scores = []
    jobs = []
    checks = []
    for case, levels in history.LEVELS.items():
        info = rec[case]
        a.check(
            set(info["models"]) == set(MODELS) and info["env"]["x64"],
            "Case model mismatch",
        )
        np.testing.assert_allclose(
            take(case + "_rho"), 0.04 * np.arange(6, 22) + 0.02, atol=1.0e-10, rtol=0
        )
        for name in MODELS:
            r = info["models"][name]
            base = {"case": case, "model": name, "complete": r["complete"]}
            job = {
                **base,
                "device": info["env"]["device"],
                "calls": r["steps"],
                "inner": None,
            }
            key = f"{case}_{name}"
            if r["complete"]:
                out = take(key)
                c = take(key + "_steps")
                a.check(
                    len(c) == r["steps"] and len(out) == history.timing(case, c),
                    "Invalid solver timing",
                )
                job["inner"] = int(c[:, 3].sum())
            jobs.append(job)
            for lev in levels:
                label = f"{case}_L{lev}"
                y, w = take(label), take(label + "_w")
                row = {**base, "level": lev, "main": lev == max(levels)}
                row.update(
                    {
                        k: None
                        for k in (
                            *history.FIELDS,
                            "signal",
                            "move",
                            "ratio",
                            "projection",
                            "late_te",
                            "late_ne",
                        )
                    }
                )
                if r["complete"]:
                    row.update(a.score(out, y, w))
                    if case == "restart":
                        row.update(a.moves(out, y, w))
                    if case == "free":
                        g = a.score(
                            np.concatenate([out[:1], out[11:]]),
                            np.concatenate([y[:1], y[11:]]),
                            np.concatenate([w[:1], w[11:]]),
                        )
                        row.update(late_te=g["te"], late_ne=g["ne"])
                scores.append(row)
                if name in REPEATS:
                    orig = take("before_" + key)
                    entry = {**base, "level": lev, "te_gap": None, "te_max": None}
                    if r["complete"]:
                        entry.update(
                            te_gap=float(row["te"] - a.score(orig, y, w)["te"]),
                            te_max=float(abs(out[:, :, 1] - orig[:, :, 1]).max()),
                        )
                    checks.append(entry)
    a.check(
        seen == set(z) and (len(scores), len(jobs), len(checks)) == (555, 259, 195),
        "Scope",
    )
    return {
        "scores": scores,
        "work": jobs,
        "repeat": checks,
        "overall": combine(scores, local),
    }


def verify(folder, prior=None):
    m = a.read(folder / "manifest.json")
    a.check(
        m["sources"]
        == {
            p.name: a.digest(p)
            for p in map(Path, (__file__, history.__file__, a.__file__))
        }
        and m["paths"] == a.digest(folder / "paths.npz"),
        "Program or path change",
    )
    device, scores = fit(folder, m, prior)
    z = a.arrays(folder / "paths.npz")
    if prior is not None:
        meta = a.read(prior / "manifest.json")
        a.check(
            meta["paths"] == a.digest(prior / "paths.npz")
            and meta["targets"] == m["targets"],
            "Previous reference",
        )
        p = a.arrays(prior / "paths.npz")
        for case, levels in history.LEVELS.items():
            a.check(
                meta["predictions"][case]["initial"]
                == m["predictions"][case]["initial"],
                "Initial state change",
            )
            for level in levels:
                key = f"{case}_L{level}"
                for k in (case + "_rho", key, key + "_w"):
                    np.testing.assert_array_equal(z[k], p[k])
            for key, old in REPEATS.items():
                np.testing.assert_array_equal(
                    z["before_" + case + "_" + key], p[case + "_" + old]
                )
    tables = compute(z, m, scores)
    a.check(set(m["tables"]) == set(tables), "Table inventory")
    for k, rows in tables.items():
        fp = folder / (k + ".csv")
        a.check(a.digest(fp) == m["tables"][k], "Archive changed")
        with fp.open(newline="", encoding="utf8") as stream:
            for y, v in zip(rows, csv.DictReader(stream), strict=True):
                a.check(list(v) == list(y), "Table columns")
                for key, r in y.items():
                    if r is None or isinstance(r, (int, bool, str)):
                        a.check(
                            v[key] == ("" if r is None else str(r)), "Changed result"
                        )
                    else:
                        a.check(
                            math.isclose(
                                float(v[key]), r, abs_tol=1.0e-12, rel_tol=1.0e-9
                            ),
                            "Changed score",
                        )
    print(
        "Penalty",
        device,
        36000,
        "updates",
        sum(r["complete"] for r in tables["work"]),
        "of 259 complete",
    )
    print(
        "Repeated score delta",
        max(
            (abs(q["te_gap"]) for q in tables["repeat"] if q["complete"]), default=None
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "folder", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    cli.add_argument("--prior", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.prior)
