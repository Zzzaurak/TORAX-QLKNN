"""Post hoc additive space-time contributions from the numeric outcomes archive.

This script needs NumPy and the standard library only. The flagged coordinates were
chosen after observing the old test powers. They never change the official score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = ("ti_keV", "te_keV", "ne_1e19_m3")
ENDPOINTS = ("full", "drop_sites_by_frame", "drop_sites_global", "drop_radii", "drop_times")
UNIT = np.array((1.0, 1.0, 1e19))


def require(value, msg):
    if not value:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spatial(before, after, weight, site):
    """Input errors in native reporting units, indexed by order, time, radius, channel."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    w = np.asarray(weight, float)
    mask = np.asarray(site)
    require(
        a.shape == b.shape
        and a.ndim == 4
        and a.shape[1:3] == w.shape == mask.shape
        and mask.dtype == bool
        and a.size > 0
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.isfinite(w).all()
        and np.all(w >= 0)
        and np.any(mask),
        "Invalid input grid",
    )
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-12, rtol=0)
    rest = w * ~mask
    other_radii = w * ~mask.any(0)
    other_times = w * ~mask.any(1)[:, None]
    require(
        np.all(rest.sum(1) > 0) and np.all(other_radii.sum(1) > 0) and other_times.sum() > 0,
        "Omissions must leave a valid scoring region",
    )
    weights = (
        w / len(w),
        (rest / rest.sum(1, keepdims=True)) / len(w),
        rest / rest.sum(),
        (other_radii / other_radii.sum(1, keepdims=True)) / len(w),
        other_times / other_times.sum(),
    )
    result = {}
    for name, v in zip(ENDPOINTS, weights, strict=True):
        np.testing.assert_allclose(v.sum(), 1.0, atol=1e-12, rtol=0)
        result[name] = tuple(
            np.sqrt(np.sum(x * x * v[None, :, :, None], axis=(1, 2))) for x in (a, b)
        )
    baseline, candidate = result["full"]
    denom = (baseline + candidate)[:, None, None, :]
    diff = weights[0][None, :, :, None] * (a - b) * (a + b)
    terms = np.divide(diff, denom, out=np.zeros_like(diff), where=denom > 0)
    np.testing.assert_allclose(terms.sum(axis=(1, 2)), baseline - candidate, rtol=1e-11, atol=1e-14)
    return result, terms


def rows(dest, key, items):
    path = dest / (key + ".csv")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    return digest(path)


def run(folder, dest):
    require(folder.resolve() != dest.resolve(), "Use a different output directory")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name in ("geometry.npz", "evaluation.npz", "evaluation.csv"):
        require(digest(folder / name) == manifest["files"][name], "Modified inputs")
    with (folder / "evaluation.csv").open(newline="", encoding="utf-8") as fp:
        sources = list(csv.DictReader(fp))
    with np.load(folder / "geometry.npz", allow_pickle=False) as g:
        geom = dict(g)
    with np.load(folder / "evaluation.npz", allow_pickle=False) as data:
        predictions = data["prediction"]
    require(
        tuple(geom["fields"]) == ("T_i_keV", "T_e_keV", "n_e_m3")
        and tuple(geom["power"]) == (19, 17, 21, 23)
        and len(sources) == len(predictions) == 1100,
        "Unexpected original evaluation",
    )
    np.testing.assert_array_equal(geom["time_s"], np.arange(0, 82, 2))
    times = geom["time_s"][1:]
    records = []
    allterms = []
    allweights = []
    seeds = [20261210 + 101 * i for i in range(5)]
    for pos, p in enumerate(geom["power"]):
        r = geom["rho"][pos]
        np.testing.assert_array_equal(r, geom["rho"][0])
        region = (0.25 <= r) & (r < 0.90)
        target = np.zeros_like(region)
        target[[6, 7, 8]] = True
        np.testing.assert_allclose(r[target], [0.26, 0.30, 0.34], rtol=0, atol=1e-12)
        marked = np.isin(times, [20, 22])[:, None] & target[None, :]
        require(
            marked.sum() == 6 and region.sum() == 16 and np.all(region[target]), "Unexpected sites"
        )
        v = geom["volume_m3"][pos, 1:] * region
        w = v / v.sum(1, keepdims=True)
        allweights.append(w / len(w))
        errors = []
        expected = []
        for method in ("reference", "primary"):
            a, b, n = manifest[method]
            picked = sorted(
                [
                    x
                    for x in sources
                    if (x["sampler"], x["strategy"], int(x["update"]), int(x["power"]))
                    == (a, b, n, p)
                ],
                key=lambda x: int(x["seed"]),
            )
            require([int(x["seed"]) for x in picked] == seeds, "Missing or duplicated order")
            idx = [int(x["index"]) for x in picked]
            block = predictions[idx] - geom["reference"][pos]
            require(np.all(block[:, 0] == 0), "Unequal initial conditions")
            errors.append(block[:, 1:] / UNIT)
            expected.append([[float(x[k]) for k in NAMES] for x in picked])
        score, terms = spatial(*errors, w, marked)
        allterms.append(terms)
        np.testing.assert_allclose(score["full"], expected, rtol=1e-10, atol=1e-14)
        for j, field in enumerate(NAMES):
            for i, seed in enumerate(seeds):
                part = terms[i, :, :, j]
                for tag, (before, after) in score.items():
                    records.append(
                        dict(
                            power=int(p),
                            seed=seed,
                            metric=field,
                            window=tag,
                            baseline=before[i, j],
                            candidate=after[i, j],
                            gain=before[i, j] - after[i, j],
                            marked_weight=w[marked].sum() / len(w),
                            marked_contribution=part[marked].sum(),
                            other_contribution=part[~marked].sum(),
                        )
                    )
    cells = []
    summary = []
    for name, idx in (("test", [1, 2, 3]), ("validation", [0])):
        m = np.mean(np.stack(allterms)[idx], axis=(0, 1))
        weight = np.mean(np.stack(allweights)[idx], axis=0)
        for it, ir in np.argwhere(weight > 0):
            cells.append(
                dict(
                    subset=name,
                    time_s=times[it],
                    cell=ir,
                    rho=r[ir],
                    marked=marked[it, ir],
                    weight=weight[it, ir],
                    **dict(zip(NAMES, m[it, ir], strict=True)),
                )
            )
        for j, metric in enumerate(NAMES):
            piece = m[:, :, j]
            combined = piece.sum()
            part = piece[marked].sum()
            for tag in ENDPOINTS:
                selected = [
                    x
                    for x in records
                    if x["power"] in geom["power"][idx]
                    and x["metric"] == metric
                    and x["window"] == tag
                ]
                require(len(selected) == len(idx) * len(seeds), "Unmatched subset")
                a, b = [np.mean([x[k] for x in selected]) for k in ("baseline", "candidate")]
                if tag == "full":
                    np.testing.assert_allclose(a - b, combined, rtol=1e-10, atol=1e-14)
                summary.append(
                    dict(
                        subset=name,
                        metric=metric,
                        window=tag,
                        baseline=a,
                        candidate=b,
                        reduction_pct=(1 - b / a) * 100 if a else None,
                        full_gain=combined,
                        marked_weight=weight[marked].sum(),
                        marked_contribution=part,
                        marked_fraction=part / combined if combined else None,
                        positive_cells=piece[piece > 0].sum(),
                        negative_cells=piece[piece < 0].sum(),
                    )
                )
                if name == "test" and metric == "te_keV":
                    print(tag, f"{a:.8f}", f"{b:.8f}", f"{(b / a - 1) * 100:+.4f}%")
    dest.mkdir(parents=True, exist_ok=True)
    proof = dict(
        script=digest(Path(__file__)),
        source=digest(folder / "manifest.json"),
        files={
            k: rows(dest, k, v)
            for k, v in (("individual", records), ("cells", cells), ("summary", summary))
        },
    )
    (dest / "verification.json").write_text(
        json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.outcomes, args.dest)
