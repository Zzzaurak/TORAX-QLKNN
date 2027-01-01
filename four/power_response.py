"""Prespecified heating histories and diagnostics for paired two-second solver responses."""

from copy import deepcopy

import numpy as np

from multistep.files import ROOT
from multistep.metrics import UNITS
from multistep.protocol import require

from .conditional import endpoint

CASES = ("control", "current")
DRIVES = {"up": 24, "down": 16}
LEVELS = (4, 8)
CAPS = (1.0, 1 / 8, 1 / 32)
START, END = 22, 24
DOC = ROOT / "four/POWER_RESPONSE.zh-CN.md"


def changed(config, drive):
    require(
        drive in DRIVES and config["sources"]["generic_heat"]["P_total"] == 20e6,
        "Only the two preset ramps from 20 MW are allowed",
    )
    cfg = deepcopy(config)
    high = float(DRIVES[drive]) * 1e6
    cfg["sources"]["generic_heat"]["P_total"] = {
        "0": 20e6,
        "22": 20e6,
        "24": high,
        "80": high,
    }
    return cfg


def check_drive(step, drive):
    seq = []
    for time in (0.0, 21.0, 22.0, 22.5, 23.0, 23.5, 24.0, 25.0):
        y = step.runtime_params_provider(time).sources["generic_heat"]
        observed = float(y.P_total)
        expected = (
            20 + (DRIVES[drive] - 20) * np.clip((time - START) / (END - START), 0, 1)
        ) * 1.0e6
        np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1.0e-7)
        seq.append([time, observed])
    return seq


def projection(predicted, source, weight):
    """Resolve error parallel and perpendicular to the reference response."""
    p, r = (v / UNITS for v in (predicted, source))
    den = weight @ (r * r)
    fit = np.divide(weight @ (p * r), den, out=np.zeros_like(den), where=den > 0)
    other = p - r * fit
    unexplained = np.sqrt(weight @ (other * other))
    return fit, unexplained


def result(model, ref, weight):
    """The two forcing states are ordered high, low throughout."""
    for seq in (model, ref):
        require(set(seq) == set(DRIVES), "Both signs required")
        require(
            all(
                v.shape == (25, 3) and np.isfinite(v).all() and v.min() > 0
                for v in seq.values()
            ),
            "Invalid final state",
        )
    x, y = (a["up"] - a["down"] for a in (model, ref))
    common = endpoint(
        (model["up"] + model["down"]) * 0.5, (ref["up"] + ref["down"]) * 0.5, weight
    )
    error = endpoint(x, y, weight)
    signal = endpoint(y, np.zeros_like(y), weight)
    high = endpoint(model["up"], ref["up"], weight)
    low = endpoint(model["down"], ref["down"], weight)
    rms = np.sqrt(0.5 * (high**2 + low**2))
    np.testing.assert_allclose(
        rms**2, common**2 + 0.25 * error**2, rtol=1.0e-10, atol=1.0e-14
    )
    gain, other = projection(x, y, weight)
    np.testing.assert_allclose(
        error**2, ((gain - 1) * signal) ** 2 + other**2, rtol=1.0e-10, atol=1.0e-14
    )
    return {
        "high": high,
        "low": low,
        "rms": rms,
        "common": common,
        "response": error,
        "signal": signal,
        "gain": gain,
        "other": other,
        "observed": weight @ (y / UNITS),
        "predicted": weight @ (x / UNITS),
    }
