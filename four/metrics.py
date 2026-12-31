"""Physical and normalized errors, always scored on complete trajectories."""

from __future__ import annotations

import numpy as np

from multistep.archive import cross_check
from multistep.files import EX, REF, load_arrays, read, verify_inputs
from multistep.metrics import FIELDS, UNITS, Profiles, volume_weights
from multistep.protocol import require


def original(mw: int, prediction: np.ndarray, truth: np.ndarray | None = None) -> Profiles:
    fp = REF / f"{mw}MW/reference_2s.npz"
    cfg = EX / "checks/training_windows.json"
    verify_inputs([fp, cfg])
    d = load_arrays(fp)
    y = np.stack([d[k] for k in FIELDS], axis=-1)
    if truth is not None:
        np.testing.assert_array_equal(y, truth)
    return Profiles(
        mw, d["t_s"], d["rho"], d["volume_m3"], np.asarray(read(cfg)["scales"]), prediction, y
    )


def trace(pr: Profiles) -> np.ndarray:
    w = volume_weights(pr.rho, pr.volume_m3)[1:]
    return np.sum((pr.prediction[1:] - pr.reference[1:]) ** 2 * w[..., None], axis=1) / UNITS**2


def detail(pr: Profiles) -> dict:
    by = trace(pr)
    expected = cross_check(pr)
    v = pr.score()[0]
    np.testing.assert_allclose(
        np.sqrt(by.mean(axis=0)), [v["ti_keV"], v["te_keV"], v["ne_1e19_m3"]], rtol=1.0e-12
    )
    w = volume_weights(pr.rho, pr.volume_m3)[1:]
    gap = (pr.prediction[1:] - pr.reference[1:]) / UNITS
    band = (pr.rho >= 0.25) & (pr.rho < 0.90)
    e = gap[..., 1]
    n = gap[..., 2]
    v.update(
        ne_2_68=float(np.sqrt(by[:34, 2].mean())),
        ne_70_80=float(np.sqrt(by[34:, 2].mean())),
        ne_76_80=float(np.sqrt(by[37:, 2].mean())),
        ne_80=float(np.sqrt(by[-1, 2])),
        ne_80_bias=float(w[-1] @ n[-1]),
        ne_80_r066=float(n[-1, np.argmin(abs(pr.rho - 0.66))]),
        te_2=float(np.sqrt(by[0, 1])),
        te_4_80=float(np.sqrt(by[1:, 1].mean())),
        te_22_80=float(np.sqrt(by[10:, 1].mean())),
        te_76_80=float(np.sqrt(by[37:, 1].mean())),
        te_24=float(np.sqrt(by[11, 1])),
        te_axis=float(np.sqrt(np.mean(e[:, 0] ** 2))),
        te_peak=float(abs(e[:, band]).max()),
        ne_peak=float(abs(n[:, band]).max()),
        ne_mse=float(by[:, 2].mean()),
        ne_tail_energy=float(by[-3:, 2].sum() / 40),
        ne_last_energy=float(by[-1, 2] / 40),
        te_mse=float(by[:, 1].mean()),
        score_76_80=float(np.mean(expected[-3:])),
        score_2_74=float(np.mean(expected[:-3])),
    )
    return v


def pooled(records: list[dict]) -> dict:
    require(
        len(records) > 0 and all(r.keys() == records[0].keys() for r in records), "Unmatched metrics"
    )
    d = {k: float(np.mean([v[k] for v in records])) for k in records[0]}
    if "ne_mse" in d:
        d["ne_tail_share"] = d["ne_tail_energy"] / d["ne_mse"] if d["ne_mse"] > 0 else 0.0
        d["ne_last_share"] = d["ne_last_energy"] / d["ne_mse"] if d["ne_mse"] > 0 else 0.0
    return d


def dense(time, values, grid, truth, rho, volume):
    """Piecewise linear interpolation between actual accepted solver states."""
    require(
        time[0] == grid[0] == 0 and abs(time[-1] - 80) < 1.0e-8 and grid[-1] == 80,
        "Bad integration interval",
    )
    require(
        np.all(np.diff(time) > 0) and np.all(np.diff(grid) > 0),
        "Expected a strictly increasing time grid",
    )
    idx = np.clip(np.searchsorted(time, grid, side="right"), 1, len(time) - 1)
    f = ((grid - time[idx - 1]) / (time[idx] - time[idx - 1]))[:, None, None]
    estimate = values[idx - 1] * (1.0 - f) + values[idx] * f
    w = volume * ((rho >= 0.25) & (rho < 0.9))
    w /= w.sum(axis=1, keepdims=True)
    mse = np.sum((estimate - truth) ** 2 * w[..., None], axis=1) / UNITS**2
    series = {}
    for name, start, end in (("dense", 0.0, 80.0), ("initial", 0.0, 2.0), ("late", 76.0, 80.0)):
        use = (grid >= start) & (grid <= end)
        require(
            np.isclose(grid[use][0], start) and np.isclose(grid[use][-1], end),
            "Missing integration boundaries",
        )
        val = np.sqrt(np.trapezoid(mse[use], grid[use], axis=0) / (end - start))
        series.update({name + "_" + c: float(x) for c, x in zip(("ti", "te", "ne"), val, strict=True)})
    return series
