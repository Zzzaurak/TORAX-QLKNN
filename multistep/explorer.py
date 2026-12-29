"""Build a portable, network-independent inspector from audited physical profiles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .files import HERE, writer
from .metrics import UNITS, Profiles, volume_weights
from .protocol import TEST, require


def data_for_explorer(outputs: dict, predictions: dict) -> dict:
    """Scores retain full precision. Round only the displayed radial curves."""
    summary = outputs["summary"]
    names = [r["method"] for r in summary]
    candidates = [row for row in summary if row["val_score"] is not None]
    default = min(candidates, key=lambda r: r["val_score"])["method"]
    data = dict(summary=summary, default=default, costs=outputs["costs"], powers={})
    for power in TEST:
        anchor: Profiles = predictions[names[0], power][0]
        group = dict(
            rho=anchor.rho.tolist(), reference=(anchor.reference[1:] / UNITS).round(9).tolist(), methods={}
        )
        for name in names:
            run, seconds, _ = predictions[name, power]
            np.testing.assert_array_equal(run.reference, anchor.reference)
            np.testing.assert_array_equal(run.rho, anchor.rho)
            metrics, trace = run.score()
            require(run.power == power, "Power mismatch")
            delta = (run.prediction[1:] - anchor.reference[1:]) / UNITS
            w = volume_weights(run.rho, run.volume_m3)[1:]
            rms = np.sqrt(np.sum(delta**2 * w[..., None], axis=1))
            group["methods"][name] = dict(
                metrics=metrics,
                trace=trace.tolist(),
                seconds=seconds,
                rmse=rms.tolist(),
                profiles=(run.prediction[1:] / UNITS).round(9).tolist(),
            )
        data["powers"][str(power)] = group
    return data


def render(folder: Path, data: dict) -> None:
    template = (HERE / "explorer.html").read_text(encoding="utf-8")
    token = "__TORAX_AUDITED_DATA__"
    require(template.count(token) == 1, "Explorer template missing data placeholder")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with writer(folder / "index.html") as f:
        f.write(template.replace(token, encoded).encode("utf-8"))
