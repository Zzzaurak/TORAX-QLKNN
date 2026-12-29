"""NumPy-only reference and ensemble checks. Never imported for fitting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .files import (
    EX,
    REF,
    ROOT,
    load_arrays,
    read,
    save_arrays,
    sha,
    table,
    verify_inputs,
    write,
)
from .metrics import FIELDS, Profiles, pooled
from .protocol import TEST, TIMES, require


def reference(power: int, *, coarse: bool = False) -> tuple[dict, np.ndarray]:
    require(power in TEST, "Expected held-out power")
    directory = REF / f"{power}MW"
    path = directory / ("coarse_all_steps.npz" if coarse else "reference_2s.npz")
    verify_inputs([path])
    with np.load(path, allow_pickle=False) as z:
        indices = np.searchsorted(z["t_s"], TIMES)
        np.testing.assert_array_equal(z["t_s"][indices], TIMES)
        grid = dict(t_s=z["t_s"][indices], rho=z["rho"], volume_m3=z["volume_m3"][indices])
        values = np.stack([z[k][indices] for k in FIELDS], axis=-1)
    return grid, values


def cross_check(run: Profiles) -> np.ndarray:
    """Independently compare the new scoring formula to the unmodified release."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from rebuild_tables import profile_stats
    finally:
        sys.path.pop(0)
    mask = (run.rho >= 0.25) & (run.rho < 0.9)
    rmse, expected = profile_stats(run.prediction, run.reference, run.volume_m3, mask, run.scales)
    row, trace = run.score()
    np.testing.assert_allclose(trace, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(list(row.values())[1:4], rmse, rtol=1e-12, atol=1e-15)
    return trace


def archived_ensemble(out: Path) -> None:
    retest = EX / "validation/reselect128_ADYL01/retest"
    scales_path = EX / "checks/training_windows.json"
    verify_inputs([scales_path, retest / "summary.json"])
    scales = np.array(read(scales_path)["scales"])
    records = {(r["mw"], r["path"]): r for r in read(retest / "summary.json")["records"]}
    rows, means = [], []
    for power in TEST:
        grid, truth = reference(power)
        profiles = {}
        for mode in ("single", "multi"):
            name = f"point_{mode}"
            path = retest / f"profiles_{name}_{power}.npz"
            verify_inputs([path])
            record = records[power, name]
            require(
                record["prediction_sha"] == sha(path)
                and record["updated_end_s"] == 80
                and [r["goal"] for r in record["history"]] == TIMES[1:].tolist()
                and all(r["converged"] and abs(r["goal"] - r["stop"]) < 1e-8 for r in record["history"]),
                "Incomplete archived retest",
            )
            pair = load_arrays(path)
            np.testing.assert_array_equal(pair["reference"], truth)
            run = Profiles(power, **grid, scales=scales, **pair)
            np.testing.assert_allclose(run.score()[0]["score"], record["score"], rtol=1e-12)
            profiles[mode] = run
        profiles["ensemble"] = profiles["single"].ensemble(profiles["multi"])
        save_arrays(out / f"archived_ensemble_{power}.npz", **profiles["ensemble"].arrays())
        for name, run in profiles.items():
            cross_check(run)
            rows.append(dict(method=name, power=power, **run.score()[0]))
    for name in ("single", "multi", "ensemble"):
        means.append(dict(method=name, **pooled([r for r in rows if r["method"] == name])))
    table(out / "by_power.csv", rows)
    table(out / "summary.csv", means)
    write(
        out / "audit.json",
        dict(
            source="archived 128-step reselection, no new training",
            summary_sha256=sha(retest / "summary.json"),
            checked_frames=9 * 40,
        ),
    )
    for row in means:
        print(f"archive {row['method']:>8}  {row['score']:.10f}")
