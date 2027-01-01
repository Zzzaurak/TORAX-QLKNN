"""Profile-only corrections from three power runs. No solver or held-out labels needed.

Inputs use seconds, keV and 1e19/m^3. Only the 16 scored cells are supported.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TRAIN = (18, 20, 22)
TARGETS = (19, 17, 21, 23)
TIMES = np.arange(0, 81, 2)
SIZE = (41, 16, 3)


def need(ok, name):
    if not ok:
        raise ValueError(name)


def interpolate(power, a, b, x, y):
    """Use the line through x at a and y at b. Outside [a,b] this extrapolates."""
    need(a < b, "A distinct ordered pair is required")
    return x + ((power - a) / (b - a)) * (y - x)


def fraction(truth, prediction, weight):
    """Leave one training power out of the linear interpolation, not out of training.

    There is one curvature direction only. The three residuals at equal spacing
    are proportional, so they cannot supply three independent replications.
    """
    need(truth.shape == prediction.shape == (3, *SIZE), "Wrong anchor dimensions")
    need(weight.shape == SIZE[:2], "Expected spatial weights at 41 output times")
    for z in (truth, prediction, weight):
        need(np.isfinite(z).all() and np.min(z) > 0, "Invalid training values")
    np.testing.assert_allclose(weight.sum(axis=1), 1.0, rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(prediction[:, 0], truth[:, 0])
    top, bottom = np.zeros(3), np.zeros(3)
    w = weight[1:, :, None]
    for i, power in enumerate(TRAIN):
        a, b = [j for j in range(3) if j != i]

        def residual(v, power=power, a=a, b=b, i=i):
            estimate = interpolate(power, TRAIN[a], TRAIN[b], v[a], v[b])
            return (v[i] - estimate)[1:]

        x = residual(prediction)
        y = residual(truth)
        top += (x * y * w).sum(axis=(0, 1))
        bottom += (x**2 * w).sum(axis=(0, 1))
    return np.clip(np.divide(top, bottom, out=np.zeros(3), where=bottom > 1e-20), 0, 1)


def variants(truth, prediction, weight, raw, power=None):
    """Without a legacy power label, only a fixed 20 MW error can be transferred."""
    need(
        raw.shape == SIZE and np.isfinite(raw).all() and np.min(raw) > 0,
        "Invalid target run",
    )
    beta = fraction(truth, prediction, weight)
    result = {"raw": raw.copy(), "offset20": raw + (truth[1] - prediction[1])}
    if power is not None:
        need(power in TARGETS, "Use a distinct validation or comparison power")
        a, b = (0, 1) if power < 20 else (1, 2)
        line = interpolate(power, TRAIN[a], TRAIN[b], truth[a], truth[b])
        baseline = interpolate(power, TRAIN[a], TRAIN[b], prediction[a], prediction[b])
        curvature = raw - baseline
        result.update(linear=line, residual=line + curvature, shrink=line + beta * curvature)
    for y in result.values():
        y[0] = raw[0]
        need(np.isfinite(y).all(), "Non-finite output")
    return result


def read_anchor(path):
    with np.load(path, allow_pickle=False) as data:
        model = {k: data[k] for k in data.files}
    np.testing.assert_array_equal(model["powers"], TRAIN)
    np.testing.assert_array_equal(model["t"], TIMES)
    rho = model["rho"]
    need(
        rho.shape == (16,) and 0.25 <= rho[0] < rho[-1] < 0.9 and np.all(np.diff(rho) > 0),
        "Unexpected cells",
    )
    beta = fraction(model["truth"], model["prediction"], model["weight"])
    np.testing.assert_allclose(beta, model["fraction"], rtol=1.0e-12, atol=1.0e-13)
    return model


def apply(anchor, raw, power=None):
    """Read the 41 actual output nodes from a trajectory-audit trajectory."""
    t, y = raw["t"], raw["y"]
    need(
        t.ndim == 1 and np.all(np.diff(t) > 0) and t[0] == 0 and abs(t[-1] - 80) < 1.0e-8,
        "Incomplete time axis",
    )
    need(y.shape == (len(t), 16, 3), "Wrong scoring domain")
    indices = np.argmin(abs(t[:, None] - TIMES), axis=0)
    np.testing.assert_allclose(t[indices], TIMES, rtol=0, atol=1.0e-8)
    return variants(anchor["truth"], anchor["prediction"], anchor["weight"], y[indices], power)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("anchor", type=Path)
    cli.add_argument("profile", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--power", type=int, choices=TARGETS)
    cli.add_argument("--sha256", required=True, help="Expected SHA-256 of the corresponding .qlknn")
    args = cli.parse_args()
    anchor = read_anchor(args.anchor)
    need(args.sha256 == str(anchor["model"]), "Different model")
    with np.load(args.profile, allow_pickle=False) as raw:
        values = apply(anchor, raw, args.power)
    with args.output.open("xb") as f:
        np.savez_compressed(f, t=TIMES, rho=anchor["rho"], **values)
    print(
        "Output-only profiles",
        list(values),
        "minimum values",
        {k: float(v.min()) for k, v in values.items()},
    )


if __name__ == "__main__":
    main()
