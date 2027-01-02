"""Field accuracy and response to controlled changes in the ten physical settings."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha, table
from multistep.protocol import TIMES, require

from .audit_series import FIELDS, MODELS, SCENARIOS, indices
from .audit_transfer import GROUPS
from .fit_contrasts import pairs
from .fit_design import CELLS, label
from .rank_stability import measure

FITTED = tuple(map(label, CELLS))
NAMES = (*MODELS, *GROUPS, *FITTED)
STOPS = (4, 80)
LEVELS = (1, 2)


def comparisons():
    """Keep both other axes fixed for each edge of the training experiment."""
    for key, a, b in pairs():
        yield key, label(a), label(b)
    for suffix in ("Old", "Mix"):
        yield "additional", "None" + suffix, "Old" + suffix
        yield "mixture", "Old" + suffix, "Mix" + suffix
    for prefix in ("None", "Old", "Mix"):
        yield "windows", prefix + "Old", prefix + "Mix"
    for k in ("OldOld", "MixOld"):
        for other in ("avgA", "primary0"):
            yield "previous", other, k
        yield "retrain", k, "original-" + k[:3].lower() + "-mean"


def scenarios():
    for case in SCENARIOS:
        yield case, None
        if case != "control":
            yield case, "control"
    yield "current", "boundary"
    yield "circular", "jprofile"


def response(f, q, alt):
    """Input vectors already include square roots of time and volume weights."""
    require(
        f.shape == q.shape == alt.shape
        and f.size
        and all(np.isfinite(x).all() for x in (f, q, alt)),
        "Incompatible response vectors",
    )
    signal = float(np.linalg.norm(q))
    scale = float(np.linalg.norm(f))
    error = float(np.linalg.norm(f - q))
    delta = float(np.linalg.norm(q - alt))
    out = {
        "signal": signal,
        "prediction": scale,
        "error": error,
        "grid": delta,
        "relative": None,
        "gain": None,
        "orthogonal": None,
        "along": None,
        "grid_ratio": None,
    }
    if signal > 1.0e-12:
        gain = float(np.sum(f * q)) / signal**2
        along = (gain - 1) * signal
        orthogonal = float(np.linalg.norm(f - gain * q))
        np.testing.assert_allclose(error**2, orthogonal**2 + along**2, atol=1.0e-14, rtol=1.0e-10)
        out.update(
            relative=error / signal,
            gain=gain,
            orthogonal=orthogonal,
            along=along,
            grid_ratio=delta / signal,
        )
    return out


def checked(root, files, name):
    p = root / name
    require(
        p.is_file()
        and not p.is_symlink()
        and p.resolve().is_relative_to(root.resolve())
        and files.get(name) == sha(p),
        f"Unbound {name}",
    )
    return p


def load(roots):
    records, peak, snapshots, truth, proof = {}, {}, {}, {}, {}
    for group, (root, models) in enumerate(zip(roots, (MODELS, GROUPS, FITTED), strict=True)):
        manifest = root / "manifest.json"
        proof[("trajectories", "transfer", "matched")[group]] = sha(manifest)
        files = read(manifest)["files"]
        if group == 2:
            meta = read(checked(root, files, "scores.json"))
            require(
                meta["inputs"]["physical"] == proof["transfer"], "Different reference provenance"
            )
        with checked(root, files, "scores.csv").open(newline="", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                case, name = row["case"], row["model"]
                if case not in SCENARIOS or (group != 2 and int(row["steps"]) != 128):
                    continue
                j, n = int(row["level"]), int(row["end"])
                token = (case, name, j, n)
                require(
                    name in models and j in LEVELS and n in STOPS and token not in records,
                    "Unexpected or duplicate score",
                )
                if group == 0:
                    require(
                        row["study"] == "physical" and row["later"] == "1", "Not the matched rule"
                    )
                if group == 2:
                    require(
                        row["kind"] == "mean" and row["complete"] == "True", "Incomplete forecast"
                    )
                if group:
                    distance = float(row["peak" if group == 1 else "mesh_peak"])
                    flag = row["passed" if group == 1 else "mesh_pass"]
                    require(
                        np.isfinite(distance)
                        and distance >= 0
                        and str(distance < 0.01) == flag
                        and peak.setdefault((case, n), distance) == distance,
                        "Inconsistent full-domain mesh check",
                    )
                records[token] = tuple(float(row[k]) for k in FIELDS[:3])
        for case in SCENARIOS:
            for j in LEVELS:
                src = checked(root, files, f"reference/{case}-{j}.npz")
                t = load_arrays(src)
                keep = indices(t["t"], TIMES)
                val = t["y"][keep]
                w = t["weight"][keep]
                require(
                    val.shape == (41, 16, 3)
                    and np.isfinite(val).all()
                    and val.min() > 0
                    and w.shape == (41, 16)
                    and np.min(w) > 0,
                    "Unexpected physical reference",
                )
                np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-13, rtol=0)
                for k, z in [("rho", t["rho"]), ((case, "weight"), w), ((case, j), val)]:
                    np.testing.assert_allclose(
                        truth.setdefault(k, z), z, rtol=1.0e-11, atol=1.0e-13
                    )
            for name in models:
                folder = "physical" if group == 0 else "forecasts"
                key = ("mean-" if group == 2 else "") + name
                z = load_arrays(checked(root, files, f"{folder}/{case}-{key}-128.npz"))
                v = z["y"][indices(z["t"], TIMES)]
                require(
                    v.shape == (41, 16, 3) and np.isfinite(v).all() and v.min() > 0,
                    "Invalid field",
                )
                np.testing.assert_allclose(v[0], truth[case, 2][0], rtol=1.0e-10, atol=1.0e-11)
                snapshots[case, name] = v
    require(set(records) == set(product(SCENARIOS, NAMES, LEVELS, STOPS)), "Missing output")
    return records, peak, snapshots, truth, proof


def weighted(bank, model, case, base, stop, axis, w):
    v = bank[case, model][stop, :, axis]
    if base is not None:
        v = v - bank[base, model][stop, :, axis]
    return v * w


def compute(records, peak, snapshots, truth):
    fields, matches = [], []
    for (case, base), end in product(scenarios(), STOPS):
        stop = slice(1, end // 2 + 1)
        w = np.sqrt(truth[case, "weight"][stop] / (end // 2))
        maximum = peak[case, end] if base is None else max(peak[case, end], peak[base, end])
        for axis, key in enumerate(FIELDS[:3]):
            header = {
                "case": case,
                "baseline": base,
                "end": end,
                "field": key,
                "peak": maximum,
                "passed": maximum < 0.01,
            }
            target = {j: weighted(truth, j, case, base, stop, axis, w) for j in LEVELS}
            signals = {k: weighted(snapshots, k, case, base, stop, axis, w) for k in NAMES}
            for k, f in signals.items():
                for j, q in target.items():
                    v = response(f, q, target[3 - j])
                    if base is None:
                        np.testing.assert_allclose(
                            v["error"], records[case, k, j, end][axis], rtol=1.0e-9, atol=2.0e-12
                        )
                    fields.append(dict(**header, model=k, level=j, **v))
            for factor, a, b in comparisons():
                s = measure(signals[a], signals[b], target[2], target[1])
                matches.append(dict(**header, factor=factor, first=a, second=b, **s))
    require(
        len(fields) == 21 * 2 * 3 * 18 * 2 and len(matches) == 21 * 2 * 3 * 25,
        "Expected complete paired estimates",
    )
    return fields, matches


def run(roots, dest):
    records, peak, predictions, truth, sources = load(roots)
    fields, matches = compute(records, peak, predictions, truth)
    inputs = {"code": sha(Path(__file__)), "manifests": sources}
    seal(dest / "inputs.json", inputs)
    table(dest / "fields.csv", fields)
    table(dest / "pairs.csv", matches)
    result = dict(
        **inputs,
        fields=len(fields),
        pairs=len(matches),
        files={k: sha(dest / k) for k in ("inputs.json", "fields.csv", "pairs.csv")},
    )
    seal(dest / "receipt.json", result)
    print("Scored", len(fields), "fields and", len(matches), "comparisons", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("trajectories", "transfer", "matched", "output"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    folder = output(a.output)
    with exclusive(folder):
        run((a.trajectories, a.transfer, a.matched), folder)
