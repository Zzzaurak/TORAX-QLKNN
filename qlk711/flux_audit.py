"""Offline flux diagnostics on matched reference states. No JAX or pickle required."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, sha, table, write
from multistep.protocol import TEST, TRAIN, VAL, require

from .flux import fit_scales, get_block
from .point import predict

SPLITS = {"train": TRAIN, "val": (VAL,), "test": TEST}
FIELDS = ("Qi", "Qe", "Ge")
METRICS = ("asinh_mse", "mae", "mse", "bias", "target_abs")


def metrics(pred, y, scale, w):
    """One weighted mean per channel. Inputs are (time, radius, 3)."""
    require(
        pred.shape == y.shape and scale.shape == y.shape[1:] and y.shape[2] == 3 and len(w) == len(y),
        "Bad shape",
    )
    require(np.min(w) >= 0 and np.all(scale > 0), "Invalid local weight or scale")
    np.testing.assert_allclose(np.sum(w), 1.0, atol=1e-11)
    mean = lambda x: np.einsum("n,nrc->c", w, x) / y.shape[1]
    diff = pred - y
    return dict(
        asinh_mse=mean((np.arcsinh(pred / scale) - np.arcsinh(y / scale)) ** 2),
        mae=mean(np.abs(diff)),
        mse=mean(diff**2),
        bias=mean(diff),
        target_abs=mean(np.abs(y)),
    )


def grids(yhat, y, scale, w, times, anchors):
    """Keep the archive comparison (positive time, inner 16 faces) separate from training."""
    yield "all17", metrics(yhat, y, scale, w), len(w) * 17
    ids = anchors[1:]
    yield (
        "anchors16",
        metrics(yhat[ids, :16], y[ids, :16], scale[:16], np.full(len(ids), 1 / len(ids))),
        len(ids) * 16,
    )
    # Rebuild trapezoids on each interval. The endpoint at 2 s contributes to both.
    for title, idx, factor in [("onset17", times <= 2, 2.0), ("later17", times >= 2, 78.0)]:
        dt = np.diff(times[idx])
        weights = (np.r_[0.0, dt] + np.r_[dt, 0.0]) / (2 * factor)
        yield title, metrics(yhat[idx], y[idx], scale, weights), np.count_nonzero(idx) * 17


def evaluate(root, package, dest, warm_only=False):
    catalog = root / ("warm/lock.json" if warm_only else "catalog.json")
    manifest = read(package / "manifest.json")
    require(sha(catalog) == manifest["catalog"], "Archive does not match the catalog")
    names = manifest["names"]
    batches = {k: g for k, g in SPLITS.items() if not (warm_only and k == "test")}
    inputs = root / "data"
    scale = fit_scales([get_block(inputs, mw) for mw in TRAIN])
    np.testing.assert_allclose(scale, read(root / "warm/config.json")["scales"], rtol=1e-12)
    warm = read(root / "warm/lock.json")["choices"]
    records = {}
    archive = {}
    for name, digest in names.items():
        if digest not in archive:
            data = manifest["weights"][digest]
            path = package / data["file"]
            require(sha(path) == data["sha256"], "Corrupt portable weights")
            model = load_arrays(path)
            require(str(model["digest"]) == digest, "Wrong original snapshot")
            archive[digest] = model
    for label, powers in batches.items():
        for mw in powers:
            x, y, w = get_block(inputs, mw)
            src = load_arrays(inputs / f"fine_{mw}.npz")
            rows = x.reshape(-1, 10)
            for digest, m in archive.items():
                result = np.concatenate(
                    [predict(m, rows[i : i + 4096])[1] for i in range(0, len(rows), 4096)]
                ).reshape(y.shape)
                for kind, stat, n in grids(result, y, scale, w, src["t"], src["anchors"]):
                    records[digest, mw, kind] = stat, int(n)
            print("FLUX", label, mw, len(rows), len(archive), flush=True)
    by_power = []
    scores = []
    for key, digest in names.items():
        for label, powers in batches.items():
            for grid in ("all17", "anchors16", "onset17", "later17"):
                for j, field in enumerate(FIELDS):
                    base = dict(name=key, split=label, grid=grid, channel=field)
                    rows = []
                    for mw in powers:
                        stat, n = records[digest, mw, grid]
                        item = {k: float(stat[k][j]) for k in METRICS}
                        row = dict(**base, power=mw, n=n, **item, rmse=np.sqrt(item["mse"]))
                        by_power.append(row)
                        rows.append(row)
                    scaled = {k: np.mean([r[k] for r in rows]) for k in METRICS}
                    summary = dict(
                        **base, n=sum(r["n"] for r in rows), **scaled, rmse=np.sqrt(scaled["mse"])
                    )
                    scores.append(summary)
                    if key.startswith("warm.") and grid == "all17" and label in ("train", "val"):
                        rec = read(root / "warm" / (warm[key[5:]] + ".json"))
                        expected = rec[
                            "training_channels" if label == "train" else "validation_channels"
                        ][j]
                        np.testing.assert_allclose(scaled["asinh_mse"], expected, rtol=1e-10, atol=1e-12)
    table(dest / "flux.csv", scores)
    table(dest / "flux_by_power.csv", by_power)
    write(
        dest / "flux.json",
        dict(
            manifest=sha(package / "manifest.json"),
            catalog=sha(catalog),
            source=sha(Path(__file__)),
            models=len(archive),
            names=len(names),
            splits=batches,
            data={str(p): sha(inputs / f"fine_{p}.npz") for powers in batches.values() for p in powers},
            full=sha(dest / "flux_by_power.csv"),
            summary=sha(dest / "flux.csv"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--warm-only", action="store_true")
    args = parser.parse_args()
    evaluate(args.root.resolve(), args.package.resolve(), output(args.out), args.warm_only)
