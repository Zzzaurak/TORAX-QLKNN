"""Can the five-order mean RMSE ordering change between two time-grid targets?"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import output, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import require

from .design import SEEDS
from .freeze import dense_table
from .grouped_transfer import CONTRASTS
from .joint_steps import RULES
from .local_refine import discrepancy
from .physical_data import ALL
from .portion import verified
from .portion_results import LABELS, catalogue, regime, trials, weights


def mean_distance(x, slope):
    """Mean distance of the rows of x to a moving point u*slope, with a subgradient."""
    size = float(np.linalg.norm(slope))
    unit = slope / size if size else np.zeros_like(slope)
    center = x @ unit
    height = np.linalg.norm(x - center[:, None] * unit, axis=1)

    def point(u):
        d = size * u - center
        y = np.hypot(d, height)
        slope_at = size * np.divide(d, y, out=np.zeros_like(d), where=y > 0)
        return float(y.mean()), float(slope_at.mean())

    return point


def compare(old, new, fine, coarse, limit=512):
    """Arguments are already weighted by sqrt(volume weight / number of frames)."""
    a, b, x, y = (np.asarray(part, dtype=np.float64) for part in (old, new, fine, coarse))
    require(
        a.shape == b.shape
        and a.ndim >= 2
        and len(a) > 0
        and a.shape[1:] == x.shape == y.shape
        and x.size > 0
        and limit > 0
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Invalid profile set",
    )
    vec = (y - x).ravel()
    f, g = [mean_distance((v - x).reshape(len(v), -1), vec) for v in (a, b)]
    memo = {}

    def at(u):
        if u not in memo:
            l, dl = f(u)
            r, dr = g(u)
            memo[u] = (l, r, dl, dr)
        return memo[u]

    base = at(0.0)
    end = at(1.0)
    delta = float(np.linalg.norm(vec))
    tol = 1.0e-12 * max(1.0, delta, *base[:2], *end[:2])
    left_gap = base[1] - base[0]
    right_gap = end[1] - end[0]
    same = bool(min(left_gap, right_gap) > tol or max(left_gap, right_gap) < -tol)
    ans = {
        "a_fine": base[0],
        "b_fine": base[1],
        "a_coarse": end[0],
        "b_coarse": end[1],
        "fine_gap": left_gap,
        "coarse_gap": right_gap,
        "grid": delta,
        "tolerance": tol,
        "endpoints_agree": same,
        "all_directions_sufficient": abs(left_gap) > 2 * delta + tol,
    }
    best = min((left_gap, 0.0), (right_gap, 1.0))
    worst = max((left_gap, 0.0), (right_gap, 1.0))
    status = "unresolved"
    pending = [(0.0, 1.0)]
    bound = np.inf
    while pending and len(memo) - 2 < limit:
        if best[0] < -tol and worst[0] > tol:
            break
        l, r = pending.pop()
        half = (r - l) / 2
        m = l + half
        if half <= 1.0e-12:
            pending.append((l, r))
            break
        a0, b0 = at(l)[:2]
        a1, b1 = at(r)[:2]
        am, bm, da, db = at(m)
        best = min(best, (bm - am, m))
        worst = max(worst, (bm - am, m))
        # Lower bound for B-A = tangent(B) - chord(A). Upper bound reverses the roles.
        lo = min(bm - half * db - a0, bm + half * db - a1)
        hi = max(b0 - am + half * da, b1 - am - half * da)
        if lo > tol or hi < -tol:
            bound = min(bound, max(lo, -hi))
        elif lo >= -tol and hi <= tol:
            pending.append((l, r))
            break
        else:
            pending.extend(((l, m), (m, r)))
    if best[0] < -tol and worst[0] > tol:
        status = "reversal"
    elif not pending and same:
        status = "new" if left_gap < 0 else "old"
    return {
        **ans,
        "status": status,
        "evaluations": len(memo),
        "margin": bound if status in ("old", "new") else None,
        "smallest_observed": best[0],
        "at_min": best[1],
        "largest_observed": worst[0],
        "at_max": worst[1],
    }


def contrasts(extra):
    for rule in RULES:
        yield ("reference", rule), ("primary", rule)
    for name in ("reference", "primary"):
        yield (name, "resolved"), (name, "short")
    if extra:
        for (new, old), rule in product(CONTRASTS[1:], ("resolved", "short")):
            yield (old, rule), (new, rule)


def evaluate(case, levels, bank, stop, extra):
    a, b = levels
    n = stop // 2
    for k in ("t", "volume", "rho"):
        target = b[k] if k == "rho" else b[k][::2]
        np.testing.assert_allclose(a[k], target, rtol=1.0e-11, atol=1.0e-10)
    ix = a["indices"][1 : n + 1]
    iy = b["indices"][1 : n + 1]
    np.testing.assert_array_equal(2 * ix, iy)
    w = weights(b["rho"], b["volume"][iy])
    np.testing.assert_allclose(w, weights(a["rho"], a["volume"][ix]), atol=1e-13, rtol=1e-11)
    coef = np.sqrt(w / n)
    peak = discrepancy(a["y"], b["y"][::2], a["volume"])[a["t"] <= stop].max()

    def forecasts(name, rule):
        result = [bank[case, name + str(i), rule] for i in range(len(SEEDS))]
        if any(r is None for r in result):
            return None
        block = np.stack(result)
        for first in block[:, 0]:
            np.testing.assert_allclose(first, b["y"][0], rtol=1.0e-11, atol=1.0e-10)
        return block[:, 1 : n + 1]

    for left, right in contrasts(extra):
        u, v = forecasts(*left), forecasts(*right)
        for i, k in enumerate(LABELS):
            ok = u is not None and v is not None
            r = {
                "case": case,
                "partition": regime(case),
                "end": stop,
                "old": left[0],
                "old_rule": left[1],
                "new": right[0],
                "new_rule": right[1],
                "metric": k,
                "peak": peak,
                "pass_all": peak < 0.01,
                "complete": ok,
            }
            if ok:
                parts = (q[..., i] / UNITS[i] * coef for q in (u, v, b["y"][iy], a["y"][ix]))
                r.update(compare(*parts))
            else:
                r["status"] = "incomplete"
            yield r


def run(old, base, source, dest, end, cuts, extra):
    require(
        cuts
        and sorted(set(cuts)) == cuts
        and all(2 <= s <= end <= 80 and s % 2 == 0 and end % 2 == 0 for s in cuts),
        "Invalid evaluation horizon",
    )
    folders = [base / k for k in ("locked", "locked_bc", "locked_adaptive")]
    stages = ["main"]
    if extra:
        stages.append("extra")
        folders.extend([base / "mixed", base / "mixed_bc"])
    expected = {}
    for k, (loc, v) in catalogue(old, base, stages).items():
        require(sha(loc / v["file"]) == v["sha256"], "Changed model")
        expected[k] = v["sha256"]
    targets = {}
    observed = {}
    receipts = {}
    for case in ALL:
        cases = [verified(source, case, level, end) for level in (1, 2)]
        targets[case] = cases[1][1]["setup"]
        observed[case] = [d[0] for d in cases]
        receipts[case] = [d[1]["profiles"] for d in cases]
    bank = trials(folders, targets, expected)
    rows = []
    for case, stop in product(ALL, cuts):
        rows.extend(evaluate(case, observed[case], bank, stop, extra))
    dense_table(dest / "order.csv", rows)
    seal(
        dest / "proof.json",
        {
            "source": receipts,
            "forecasts": {k.name: sha(k / "complete.json") for k in folders},
            "program": sha(Path(__file__)),
            "analysis": sha(Path(__file__).with_name("SEGMENT.zh-CN.md")),
            "extra": extra,
            "end": end,
            "cuts": cuts,
            "rows": len(rows),
            "table": sha(dest / "order.csv"),
        },
    )
    print(
        len(rows),
        "comparisons",
        sum(not r["complete"] for r in rows),
        "incomplete",
        sum(r["status"] == "unresolved" for r in rows),
        "unresolved",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "base", "source", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--cut", nargs="+", type=int, required=True)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    run(args.old, args.base, args.source, output(args.dest), args.end, args.cut, args.extra)
