"""Check timing decisions and the unchanged 40-frame score from numerical arrays only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

LIMITS = {"regular": (0.125, 2.0), "compact": (1 / 64, 0.25)}
MODES = ("free", "shared")
POWERS = (19, 17, 21, 23)
SOURCES = ("basic", "fine")
CLOCKS = tuple(product(range(5), POWERS, LIMITS))
TIMES = np.arange(2.0, 81.0, 2.0)
EPS = 1.0e-8


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(order, mw, scheme, mode):
    return f"o{order}_{mw}_{scheme}_{mode}"


def clock(c, scheme):
    """Validate one trace. A failed attempt must not advance the current state."""
    start, late = LIMITS[scheme]
    require(
        c.ndim == 2 and c.shape[1] == 7 and len(c) > 0 and np.isfinite(c).all(),
        "Bad proposals",
    )
    require(
        np.isin(c[:, 6], [0, 1]).all() and (c[:, 5] == 0).all(), "Invalid decisions"
    )
    require(
        (c[:, 3:5] >= 0).all() and np.equal(c[:, 3:5], np.rint(c[:, 3:5])).all(),
        "Iteration counts",
    )
    t0, t1, cap = c[:, :3].T
    ok = c[:, 6].astype(bool)
    require(
        ok[-1] and np.all(t1 > t0) and np.all(t1 - t0 <= cap + EPS), "Invalid trial"
    )
    np.testing.assert_allclose(
        t0, np.r_[0.0, np.where(ok, t1, t0)[:-1]], atol=EPS, rtol=0
    )
    targets = 2 * (np.floor((t0 + EPS) / 2) + 1)
    upper = np.minimum(np.where(t0 < 2 - EPS, start, late), targets - t0)
    nonretry = np.r_[True, ok[:-1]]
    np.testing.assert_allclose(cap[nonretry], upper[nonretry], atol=EPS, rtol=0)
    ts = t1[ok]
    require(np.all(np.diff(ts) > 0) and abs(ts[-1] - 80) < EPS, "Not a complete clock")
    idx = np.searchsorted(ts, TIMES - EPS)
    require(
        idx.max() < len(ts) and np.all(abs(ts[idx] - TIMES) < EPS), "Skipped output"
    )
    return ok


def check_steps(left, right, scheme, mode):
    a = clock(left, scheme)
    b = clock(right, scheme)
    if mode == "free":
        require(a.all() and b.all(), "Rejects in individual run")
        return None
    require(mode == "shared", "Invalid time mode")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(left[:, [0, 2]], right[:, [0, 2]], rtol=0, atol=EPS)
    np.testing.assert_array_equal(a, abs(left[:, 1] - right[:, 1]) < 1.0e-11)
    idx = np.flatnonzero(~a)
    if len(idx):
        cap = np.minimum(left[idx, 1], right[idx, 1]) - left[idx, 0]
        require((cap >= 1.0e-5).all() and (cap < left[idx, 2]).all(), "Invalid retry")
        np.testing.assert_allclose(cap, left[idx + 1, 2], rtol=0, atol=EPS)
    return idx


def check_prefix(shared, free, rejected):
    """Check the proposal through the first disagreement, including solver work."""
    if not len(rejected):
        np.testing.assert_allclose(shared, free, atol=EPS, rtol=0)
        return
    pos = int(rejected[0])
    require(len(free) > pos, "Missing independent trial")
    np.testing.assert_allclose(shared[:pos], free[:pos], atol=EPS, rtol=0)
    # The solver must return the same proposal. Only the joint decision differs.
    np.testing.assert_allclose(shared[pos, :6], free[pos, :6], atol=EPS, rtol=0)
    require(shared[pos, 6] == 0 and free[pos, 6] == 1, "First disagreement")


def scores(y, ref, w):
    require(
        y.shape == ref.shape == (41, 16, 3) and w.shape == (41, 16),
        "Wrong archived dimensions",
    )
    require(min(y.min(), ref.min(), w.min()) > 0, "Bad unit or nonpositive field")
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(y[0], ref[0], atol=1e-12, rtol=1e-10)
    sq = np.einsum("ij,ijk->ik", w[1:], (y[1:] - ref[1:]) ** 2)
    ti, te, ne = np.sqrt(sq.mean(axis=0))
    return {
        "ti": ti,
        "te": te,
        "ne": ne,
        "omit": np.sqrt(sq[~np.isin(TIMES, [20.0, 22.0]), 1].mean()),
        "ne78": np.sqrt(sq[:-1, 2].mean()),
    }, sq[:, 1]


def frame_gains(a, b):
    before, after = np.sqrt(a.mean()), np.sqrt(b.mean())
    vals = (a - b) / ((before + after) * len(a)) if before + after else np.zeros_like(a)
    np.testing.assert_allclose(vals.sum(), before - after, atol=1e-13, rtol=0)
    return vals


def compute(z, records):
    require(
        set(records) == {key(*c, k) for c, k in product(CLOCKS, MODES)},
        "Incomplete run list",
    )
    require(
        all(v.dtype == np.float64 and np.isfinite(v).all() for v in z.values()),
        "Invalid arrays",
    )
    actual = set()

    def get(k):
        actual.add(k)
        return z[k]

    for mw in POWERS:
        r = get(f"rho_{mw}")
        require(
            r.shape == (16,)
            and np.all(np.diff(r) > 0)
            and r.min() >= 0.25
            and r.max() < 0.90,
            "Radii",
        )
    summary = []
    frames = []
    decisions = []
    for o, mw, scheme in CLOCKS:
        rec = {"order": o, "mw": mw, "schedule": scheme}
        free = None
        for mode in MODES:
            k = key(o, mw, scheme, mode)
            header = {**rec, "mode": mode}
            completed = records[k]["complete"]
            info = {
                **header,
                "complete": completed,
                "retries": None,
                "first": None,
                "a_calls": None,
                "d_calls": None,
                "a_inner": None,
                "d_inner": None,
            }
            if not completed:
                decisions.append(info)
                continue
            ys = [get(k + "_" + side) for side in ("a", "d")]
            calls = [get(k + "_" + side + "_steps") for side in ("a", "d")]
            rejected = check_steps(*calls, scheme, mode)
            info.update(
                a_calls=len(calls[0]),
                d_calls=len(calls[1]),
                a_inner=int(calls[0][:, 3].sum()),
                d_inner=int(calls[1][:, 3].sum()),
            )
            if mode == "free":
                free = (ys, calls)
                info["retries"] = 0
            else:
                info["retries"] = len(rejected)
                if len(rejected):
                    info["first"] = calls[0][rejected[0], 0]
                if free is not None:
                    keep = (
                        TIMES <= info["first"] + EPS
                        if len(rejected)
                        else np.ones(40, bool)
                    )
                    for j in (0, 1):
                        check_prefix(calls[j], free[1][j], rejected)
                        np.testing.assert_allclose(
                            ys[j][1:][keep],
                            free[0][j][1:][keep],
                            atol=1.0e-11,
                            rtol=1.0e-11,
                        )
            decisions.append(info)
            for grid in SOURCES:
                target = f"target_{mw}_{grid}"
                a, b = [scores(y, get(target), get(target + "_weight")) for y in ys]
                gains = frame_gains(a[1], b[1])
                fields = {
                    side + "_" + field: v
                    for side, row in [("a", a[0]), ("d", b[0])]
                    for field, v in row.items()
                }
                values = {**header, "grid": grid}
                summary.append(
                    {
                        **values,
                        **fields,
                        "gain": gains.sum(),
                        "events": gains[9:11].sum(),
                    }
                )
                for t, v in zip(TIMES, gains, strict=True):
                    frames.append({**values, "time": t, "gain": v})
    require(actual == set(z), "Unbound numerical fields")
    return {"results": summary, "calls": decisions, "frames": frames}


def cross_device(z, info, folder):
    """Compare CPU native paths to the matching RTX 4060 controls when both exist."""
    from_root = json.loads((folder / "manifest.json").read_text())
    require(sha(folder / "profiles.npz") == from_root["profiles"], "Bad GPU paths")
    require(
        from_root["env"]["backend"] == "gpu"
        and from_root["env"]["x64"]
        and info["env"]["backend"] == "cpu"
        and info["env"]["x64"],
        "Wrong devices",
    )
    require(
        all(from_root["models"][str(o)] == info["models"][str(o)] for o in range(5)),
        "Unmatched checkpoints",
    )
    with np.load(folder / "profiles.npz", allow_pickle=False) as data:
        for k in z:
            if k.startswith(("target_", "rho_")):
                np.testing.assert_array_equal(z[k], data[k])
        rows = []
        for o, mw, scheme in CLOCKS:
            k = key(o, mw, scheme, "free")
            for side, mask in [("a", "000"), ("d", "111")]:
                name = f"p{o}_{mask}_{mw}_{scheme}"
                r = from_root["records"][name]
                if not (r["complete"] and info["records"][k]["complete"]):
                    continue
                cpu, gpu = z[k + "_" + side], data[name]
                steps = z[k + "_" + side + "_steps"]
                target = f"target_{mw}_fine"
                a, b = [
                    scores(y, z[target], z[target + "_weight"])[0] for y in (cpu, gpu)
                ]
                rows.append(
                    (
                        o,
                        mw,
                        scheme,
                        side,
                        len(steps) - r["calls"],
                        int(steps[:, 3].sum()) - r["inner"],
                        np.max(abs(cpu[:, :, 1] - gpu[:, :, 1])),
                        abs(a["te"] - b["te"]),
                    )
                )
    if rows:
        print(
            "CPU/GPU",
            len(rows),
            "controls, changed calls / inner counts",
            sum(bool(x[4]) for x in rows),
            sum(bool(x[5]) for x in rows),
        )
        print(
            "Max absolute Te and RMSE differences",
            max(x[6] for x in rows),
            max(x[7] for x in rows),
            "keV",
        )
    return rows


def verify(folder, other=None):
    meta = json.loads((folder / "manifest.json").read_text())
    require(
        sha(Path(__file__)) == meta["audit"]
        and sha(folder / "paths.npz") == meta["paths"],
        "Changed inputs",
    )
    with np.load(folder / "paths.npz", allow_pickle=False) as f:
        z = dict(f)
    tables = compute(z, meta["records"])
    require(set(tables) == set(meta["tables"]), "Wrong table names")
    for k, rows in tables.items():
        path = folder / (k + ".csv")
        require(sha(path) == meta["tables"][k], "Changed " + k)
        with path.open(newline="", encoding="utf8") as stream:
            for expected, row in zip(rows, csv.DictReader(stream), strict=True):
                require(list(row) == list(expected), "Wrong columns")
                for name, v in expected.items():
                    if v is None or isinstance(v, (str, int)):
                        require(
                            row[name] == ("" if v is None else str(v)), "Wrong trial"
                        )
                    else:
                        require(
                            math.isclose(
                                float(row[name]), v, abs_tol=1.0e-12, rel_tol=1.0e-9
                            ),
                            "Wrong " + name,
                        )
    print(
        "Main clocks",
        len(tables["calls"]),
        "trials",
        sum(not r["complete"] for r in tables["calls"]),
        "failed",
        len(tables["frames"]),
        "frame comparisons",
    )
    if other is not None:
        cross_device(z, meta, other)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--routing", type=Path)
    args = cli.parse_args()
    verify(args.folder, args.routing)
