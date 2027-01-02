"""Recompute coverage, frozen model means, physical distances and old control differences."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_geometry_fit as a
else:
    import audit_geometry_fit as a

SIZES = {"early": 463, "full": 911, "late": 129}
ARMS = tuple(k + s for k in SIZES for s in ("", "_keep"))
MEMBERS = tuple(f"{name}{i}" for name in ARMS for i in range(5))
MODELS = ("initial", *MEMBERS, *(name + "_avg" for name in ARMS))
LEVELS = {**a.STAGES, "free": (1, 2)}
FIELDS = ("ti", "te", "ne")
REPEATS = {
    "initial": "initial",
    **{"early" + k: "circle" + k for k in (*map(str, range(5)), "_avg")},
}


def order(seed, n):
    def take(size, needed, offset):
        generator = np.random.default_rng(seed + offset)
        return np.concatenate(
            [generator.permutation(size) for _ in range((needed + size - 1) // size)]
        )[:needed].astype("<i4")

    old = take(302209, 307200, 314).reshape(1200, 256)
    b = take(n, 153600, 159)
    counts = np.bincount(b, minlength=n)
    return {
        "counts": [int(counts.min()), int(counts.max())],
        "draws": len(b),
        "unique": len(counts),
        "hashes": [
            hashlib.sha256(q.tobytes()).hexdigest()
            for q in (old[:, :128], old[:, 128:], b)
        ],
    }


def verify_fit(home, meta, prior):
    cfg = a.read(home / "plan.json")
    inputs = a.read(home / "input.json")
    lock = a.read(home / "lock.json")
    a.check(
        meta["lock"] == a.digest(home / "lock.json")
        and lock["plan"] == a.digest(home / "plan.json")
        and cfg["protocol"]
        == inputs["doc"]
        == a.digest(home / "GEOMETRY_HISTORY.zh-CN.md")
        and cfg["input"] == a.digest(home / "input.json"),
        "Protocol changed",
    )
    a.check(
        cfg["models"] == list(MODELS)
        and cfg["env"]["x64"]
        and cfg["seeds"] == list(a.SEEDS)
        and cfg["steps"] == 1200
        and cfg["half"] == 128
        and cfg["lr"] == 6.0e-6
        and inputs["counts"] == SIZES
        and inputs["proof"]["count"] == 10
        and set(cfg["power"]) == {"18", "20", "22"},
        "Invalid plan",
    )
    a.check(
        cfg["orders"]
        == {k: {str(s): order(s, n * 17) for s in a.SEEDS} for k, n in SIZES.items()},
        "Wrong paired indices",
    )
    a.check(
        set(lock["models"]) == set(MODELS)
        and set(lock["native"]) == {k + "_avg" for k in ARMS}
        and lock["history"] == a.digest(home / "history.npz")
        and len(bytes.fromhex(lock["teacher"])) == 32,
        "Invalid model set",
    )
    h = a.arrays(home / "history.npz")
    a.check(
        set(h) == set(MEMBERS)
        and all(
            v.shape == (1200, 3) and np.isfinite(v).all() and v.min() >= 0
            for v in h.values()
        ),
        "Missing loss history",
    )

    def weights(k):
        f = home / "weights" / (k + ".npz")
        r = lock["models"][k]
        a.check(
            r == {"file": k + ".npz", "variant": "mlp", "sha256": a.digest(f)},
            "Parameter binding",
        )
        z = a.arrays(f)
        a.check(
            len(z) == 12
            and all(v.dtype == np.float64 and np.isfinite(v).all() for v in z.values()),
            "Invalid net",
        )
        return z

    weights("initial")
    a.check(
        lock["models"]["initial"]["sha256"] == cfg["initial"], "Different warm start"
    )
    for arm in ARMS:
        a.check(
            lock["native"][arm + "_avg"]
            == a.digest(home / "weights" / (arm + "_avg.qlknn")),
            "Different native file",
        )
        group = [weights(arm + str(i)) for i in range(5)]
        mean = weights(arm + "_avg")
        a.check(all(z.keys() == mean.keys() for z in group), "Model structure")
        for k, x in mean.items():
            np.testing.assert_array_equal(
                x, np.mean(np.stack([z[k] for z in group]), axis=0)
            )
    if prior is not None:
        a.check(
            cfg["prior"] == a.digest(prior / "lock.json")
            and inputs["history"] == a.digest(prior / "input.json")
            and meta["previous"] == a.digest(prior / "manifest.json"),
            "Reference training arm changed",
        )
        old = a.read(prior / "lock.json")
        for name, prev in REPEATS.items():
            y = prior / "weights" / (prev + ".npz")
            a.check(
                old["models"][prev]["sha256"] == a.digest(y), "Old parameters changed"
            )
            x, z = weights(name), a.arrays(y)
            diff = max(float(np.max(abs(v - z[k]))) for k, v in x.items())
            a.check(
                diff
                == (
                    0
                    if name == "initial"
                    else lock["repeat"][name.removeprefix("early")]
                ),
                "Repeat parameters",
            )
    return cfg["env"]["device"]


def timing(case, c):
    a.check(
        c.ndim == 2
        and c.shape[1] == 5
        and np.all(c[:, 3:] >= 0)
        and np.array_equal(c[:, 3:], np.rint(c[:, 3:])),
        "Invalid counters",
    )
    if case != "free":
        return a.timing(case, c)
    t = np.r_[0.0, c[:, 1]]
    a.check(
        len(c) <= 768 and np.all(np.diff(t) > 0) and abs(t[-1] - 80) < 1.0e-8,
        "Time bounds",
    )
    np.testing.assert_allclose(c[:, 0], t[:-1], rtol=0, atol=1.0e-8)
    next_t = 2.0 * (1 + np.floor((t[:-1] + 1.0e-8) / 2))
    expected = np.minimum(next_t - t[:-1], np.where(t[:-1] < 2.0 - 1.0e-8, 1 / 64, 1.0))
    np.testing.assert_allclose(c[:, 2], expected, rtol=0, atol=1.0e-8)
    a.check(
        (np.diff(t) <= expected + 1.0e-8).all()
        and np.all(abs(t[:, None] - np.arange(0, 81, 2)).min(axis=0) < 1.0e-8),
        "Skipped output",
    )
    return 41


def compute(z, meta):
    records = meta["predictions"]
    a.check(
        records.keys() == LEVELS.keys()
        and len({records[k]["env"]["device"] for k in LEVELS if k.startswith("p")})
        == 1,
        "Unmatched power series",
    )
    a.check(
        all(v.dtype == np.float64 and np.isfinite(v).all() for v in z.values()),
        "Path finiteness",
    )
    seen = set()

    def take(key):
        seen.add(key)
        return z[key]

    rows = []
    work = []
    differences = []
    for case, levels in LEVELS.items():
        p = records[case]
        a.check(set(p["models"]) == set(MODELS) and p["env"]["x64"], "Missing models")
        np.testing.assert_allclose(
            take(case + "_rho"), np.arange(6, 22) * 0.04 + 0.02, atol=1.0e-10, rtol=0
        )
        for name in MODELS:
            r = p["models"][name]
            key = f"{case}_{name}"
            counts = {
                "case": case,
                "model": name,
                "complete": r["complete"],
                "device": p["env"]["device"],
                "calls": r["steps"],
                "inner": None,
            }
            if r["complete"]:
                x, c = take(key), take(key + "_steps")
                a.check(
                    len(c) == r["steps"] and len(x) == timing(case, c),
                    "Mismatched output",
                )
                counts["inner"] = int(c[:, 3].sum())
            work.append(counts)
            for lev in levels:
                tag = f"{case}_L{lev}"
                y, w = take(tag), take(tag + "_w")
                row = {
                    "case": case,
                    "model": name,
                    "level": lev,
                    "main": lev == max(levels),
                    "complete": r["complete"],
                }
                row.update(
                    {
                        k: None
                        for k in (
                            *FIELDS,
                            "signal",
                            "move",
                            "ratio",
                            "projection",
                            "first_te",
                            "late_te",
                            "late_ne",
                        )
                    }
                )
                if r["complete"]:
                    row.update(a.score(x, y, w))
                    if case == "restart":
                        row.update(a.moves(x, y, w))
                    if case == "free":
                        row["first_te"] = a.score(x[:3], y[:3], w[:3])["te"]
                        late = a.score(
                            np.concatenate([x[:1], x[11:]]),
                            np.concatenate([y[:1], y[11:]]),
                            np.concatenate([w[:1], w[11:]]),
                        )
                        row.update(late_te=late["te"], late_ne=late["ne"])
                rows.append(row)
                if case != "free" and name in REPEATS:
                    old = take("prior_" + key)
                    ref = a.score(old, y, w)
                    q = {
                        "case": case,
                        "model": name,
                        "level": lev,
                        "before": ref["te"],
                        "after": row["te"],
                        "score_delta": None,
                        "profile_delta": None,
                    }
                    if r["complete"]:
                        q.update(
                            score_delta=row["te"] - ref["te"],
                            profile_delta=float(abs(old[:, :, 1] - x[:, :, 1]).max()),
                        )
                    differences.append(q)
    a.check(
        seen == set(z) and (len(rows), len(work), len(differences)) == (555, 259, 91),
        "Scope error",
    )
    return {"scores": rows, "work": work, "replication": differences}


def verify(folder, prior=None):
    m = a.read(folder / "manifest.json")
    a.check(
        m["audit"] == a.digest(Path(__file__))
        and m["library"] == a.digest(Path(a.__file__))
        and m["paths"] == a.digest(folder / "paths.npz"),
        "Audit mismatch",
    )
    device = verify_fit(folder, m, prior)
    z = a.arrays(folder / "paths.npz")
    if prior is not None:
        before = a.read(prior / "manifest.json")
        a.check(
            a.digest(prior / "paths.npz") == before["paths"], "Prior archive mismatch"
        )
        prev = a.arrays(prior / "paths.npz")
        for case, levels in a.STAGES.items():
            for lev in levels:
                k = f"{case}_L{lev}"
                for v in (k, k + "_w", case + "_rho"):
                    np.testing.assert_array_equal(prev[v], z[v])
            for key, old in REPEATS.items():
                np.testing.assert_array_equal(
                    z["prior_" + case + "_" + key], prev[case + "_" + old]
                )
    tables = compute(z, m)
    a.check(m["tables"].keys() == tables.keys(), "Changed tables")
    for k, rows in tables.items():
        f = folder / (k + ".csv")
        a.check(m["tables"][k] == a.digest(f), "Table mismatch")
        with f.open(encoding="utf8", newline="") as stream:
            for y, v in zip(rows, csv.DictReader(stream), strict=True):
                a.check(list(v) == list(y), "Different fields")
                for key, r in y.items():
                    if r is None or isinstance(r, (int, str, bool)):
                        a.check(
                            v[key] == ("" if r is None else str(r)), "Invalid value"
                        )
                    else:
                        a.check(
                            math.isclose(
                                float(v[key]), r, abs_tol=1.0e-12, rel_tol=1.0e-9
                            ),
                            "Score mismatch",
                        )
    print(
        "Circular support",
        device,
        "36000 updates",
        sum(r["complete"] for r in tables["work"]),
        "of 259 completed",
    )
    print(
        "Largest old-Te repeat delta",
        max(
            (
                abs(x["score_delta"])
                for x in tables["replication"]
                if x["score_delta"] is not None
            ),
            default=None,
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
