"""Training-only power baselines and an orthogonal decomposition of calibrated predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

FIELDS = ("ti", "te", "ne")
TEST = (17, 21, 23)
POWERS = (19, *TEST)
TIMES = np.arange(0, 81, 2)
GROUPS = tuple(a + b for a, b in product(("None", "Old", "Mix"), ("Old", "Mix")))


def need(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(home):
    manifest = home / "manifest.json"
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]

    def checked(name):
        path = home / name
        need(
            path.resolve() == path and digest(path) == files[name],
            "Wrong archived file " + name,
        )
        return path

    def arrays(name):
        with np.load(checked(name), allow_pickle=False) as z:
            return dict(z)

    return checked, arrays


def grids(q):
    t = q["t"]
    need(t.ndim == 1 and np.all(np.diff(t) > 0), "Increasing times required")
    idx = np.abs(TIMES[:, None] - t).argmin(axis=1)
    np.testing.assert_allclose(t[idx], TIMES, rtol=0, atol=1e-8)
    need(
        q["y"].shape == (len(t), 16, 3) and np.isfinite(q["y"]).all(),
        "Invalid profiles",
    )
    return idx


def controls(y, mw):
    """All five values have the same shape as the central training trajectory."""
    need(len(y) == 3 and mw in POWERS, "Expected the three ordered training powers")
    a, b, c = y
    x = (mw - 20) / 2
    curve = (a + c) / 2 - b
    centered = b + x * (c - a) / 2
    return {
        "fixed20": b.copy(),
        "adjacent": centered + abs(x) * curve,
        "outer": centered + curve,
        "affine": centered + 2 * curve / 3,
        "quadratic": centered + (x * x) * curve,
    }, curve


def project(change, curve, weight):
    """Project per field on the training curvature, without target observations."""
    need(change.shape == curve.shape == (*weight.shape, 3), "Incompatible impulses")
    v = weight[..., None]
    top = (v * change * curve).sum(axis=(0, 1))
    bottom = (v * curve**2).sum(axis=(0, 1))
    slope = np.divide(top, bottom, out=np.zeros(3), where=bottom > 0)
    parallel = curve * slope
    rest = change - parallel
    np.testing.assert_allclose(
        (v * parallel * rest).mean(axis=(0, 1)), 0, atol=1.0e-13, rtol=0
    )
    return parallel, rest, slope


def shrink(a, forecast, power):
    y = forecast["y"][grids(forecast)][1:]
    pred = a["prediction"][:, 1:]
    line = controls(pred, power)[0]["adjacent"]
    return a["fraction"] * (y - line)


def scores(y, truth, weight):
    need(
        y.shape == truth.shape == (40, 16, 3) and np.isfinite(y).all(),
        "Expected complete profiles",
    )
    e = (weight[..., None] * (y - truth) ** 2).sum(axis=1)
    return e, np.sqrt(e.mean(axis=0))


def prepared(archive):
    parent, full = source(archive)
    check, cal = source(archive / "calibration")
    with check("scores.csv").open(encoding="utf8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["case"] in {str(p) for p in POWERS}
            and r["method"] in ("linear", "shrink")
        ]
    old = {
        (r["model"], int(r["case"]), int(r["level"]), r["method"]): [
            float(r[k]) for k in FIELDS
        ]
        for r in rows
    }
    need(len(old) == len(rows) == 96, "Missing published calibration pairs")
    anchors = {k: cal(f"anchors/{k}.npz") for k in GROUPS}
    first = anchors[GROUPS[0]]
    for name, a in anchors.items():
        for k in ("truth", "rho", "weight"):
            np.testing.assert_array_equal(first[k], a[k])
        np.testing.assert_array_equal(a["t"], TIMES)
        np.testing.assert_array_equal(a["powers"], [18, 20, 22])
        need(
            a["truth"].shape == a["prediction"].shape == (3, 41, 16, 3)
            and a["weight"].shape == (41, 16)
            and a["weight"].min() > 0
            and str(a["model"]) == digest(parent(f"weights/{name}.qlknn")),
            "Wrong inputs",
        )
        # Leave-one-out fitting on three equally spaced powers has one contrast.
        x, y = [np.diff(a[k], n=2, axis=0)[0, 1:] for k in ("prediction", "truth")]
        slope = project(y, x, a["weight"][1:])[2]
        small = 2.25 * (a["weight"][1:, :, None] * x * x).sum(axis=(0, 1)) <= 1e-20
        np.testing.assert_allclose(
            a["fraction"],
            np.where(small, 0, np.clip(slope, 0, 1)),
            rtol=1e-11,
            atol=1e-12,
        )
    w = first["weight"][1:]
    np.testing.assert_allclose(w.sum(axis=1), 1, rtol=1.0e-12)
    paths = {}
    for power in POWERS:
        simple, c = controls(first["truth"][:, 1:], power)
        candidate = {}
        for name, a in anchors.items():
            change = shrink(a, full(f"forecasts/{power}-{name}-128.npz"), power)
            parallel, rest, beta = project(change, c, w)
            candidate[name] = (parallel, rest, beta)
        paths[power] = (simple, candidate)
    return old, first["rho"], w, paths, full, cal


def difference(a, b, c, d):
    # Improvements relative to a. The two perturbations are orthogonal.
    denom = a + d

    def delta(z):
        return np.divide(a * a - z * z, denom, out=np.zeros_like(a), where=denom > 0)

    parallel, rest = delta(b), delta(c)
    np.testing.assert_allclose(parallel + rest, a - d, rtol=1e-10, atol=2e-12)
    return parallel, rest


def rate(archive):
    old, rho, w, paths, full, cal = prepared(archive)
    items = []
    parts = []
    sq = {}
    for (power, (simple, candidate)), level in product(paths.items(), (1, 2)):
        ref = (full if level == 2 else cal)(f"reference/{power}-{level}.npz")
        idx = grids(ref)[1:]
        y = ref["y"][idx]
        np.testing.assert_allclose(ref["weight"][idx], w, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(ref["rho"], rho, rtol=0, atol=1e-12)

        def put(k, z, level=level, power=power, y=y):
            e, r = scores(z, y, w)
            sq[level, k, power] = e
            items.append(
                {
                    "level": level,
                    "power": power,
                    "method": k,
                    "positive": bool(z.min() > 0),
                    **dict(zip(FIELDS, r, strict=True)),
                }
            )
            return r

        base = {k: put(k, v) for k, v in simple.items()}["adjacent"]
        for name, (parallel, rest, beta) in candidate.items():
            line = simple["adjacent"]
            q = put(name + "-along", line + parallel)
            r = put(name + "-other", line + rest)
            s = put(name + "-shrink", line + parallel + rest)
            for metric, actual in [("linear", base), ("shrink", s)]:
                np.testing.assert_allclose(
                    old[name, power, level, metric], actual, rtol=1e-10, atol=2e-12
                )
            along, other = difference(base, q, r, s)
            for i, f in enumerate(FIELDS):
                parts.append(
                    {
                        "level": level,
                        "power": power,
                        "model": name,
                        "field": f,
                        "slope": beta[i],
                        "base": base[i],
                        "shrink": s[i],
                        "gain": base[i] - s[i],
                        "along": along[i],
                        "other": other[i],
                    }
                )
    return items, parts, sq


def cuts():
    yield "all", 0, 0, TEST, slice(None)
    for power in TEST:
        yield "power", power, 0, tuple(q for q in TEST if q != power), slice(None)
    for n in range(1, 7):
        for i in range(41 - n):
            yield (
                "frames",
                2 * (i + 1),
                n,
                TEST,
                np.delete(np.arange(40), np.arange(i, i + n)),
            )


def mean_score(sq, level, name, powers, keep):
    return np.mean(
        [np.sqrt(sq[level, name, q][keep].mean(axis=0)) for q in powers], axis=0
    )


def group(items, sq):
    means = []
    review = []
    for level in (1, 2):
        for name in sorted({r["method"] for r in items}):
            for label, powers in (
                ("validation", (19,)),
                ("test", TEST),
                ("outside", (17, 23)),
            ):
                v = mean_score(sq, level, name, powers, slice(None))
                means.append(
                    {
                        "level": level,
                        "method": name,
                        "sample": label,
                        **dict(zip(FIELDS, v, strict=True)),
                    }
                )
            for kind, start, n, powers, idx in cuts():
                b = mean_score(sq, level, "adjacent", powers, idx)[1]
                v = mean_score(sq, level, name, powers, idx)[1]
                review.append(
                    {
                        "level": level,
                        "method": name,
                        "kind": kind,
                        "removed": start,
                        "frames": n,
                        "line": b,
                        "te": v,
                        "gain": b - v,
                    }
                )
    return means, review


def run(archive, dest):
    items, parts, sq = rate(archive)
    means, review = group(items, sq)
    need(
        len(items) == 184
        and len(parts) == 144
        and len(means) == 138
        and len(review) == 10534,
        "Unexpected counts",
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for label, rows in [
        ("powers", items),
        ("split", parts),
        ("groups", means),
        ("deleted", review),
    ]:
        with (dest / (label + ".csv")).open("x", encoding="utf8", newline="") as handle:
            out = csv.DictWriter(handle, list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    proof = {
        "program": digest(Path(__file__)),
        "forecasts": digest(archive / "manifest.json"),
        "anchors": digest(archive / "calibration/manifest.json"),
        "files": {p.name: digest(p) for p in sorted(dest.glob("*.csv"))},
    }
    (dest / "receipt.json").write_text(
        json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    print(
        "Powers",
        len(items),
        "calibration contrasts",
        len(parts),
        "deletion checks with controls",
        len(review),
    )
    for row in means:
        if row["sample"] == "test" and row["level"] == 2:
            print(row["method"], round(row["te"], 7))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.archive.resolve(), args.dest)
