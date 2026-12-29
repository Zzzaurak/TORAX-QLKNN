"""Score physical profiles, preserving the order of averaging in the paper."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .protocol import TIMES, require

FIELDS = ("T_i_keV", "T_e_keV", "n_e_m3")
RMSE = ("ti_keV", "te_keV", "ne_1e19_m3")
TITLES = ("score", *RMSE, "early_2_20", "late_22_80")
UNITS = np.array([1.0, 1.0, 1e19])


def volume_weights(rho: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    mask = (rho >= 0.25) & (rho < 0.90)
    require(
        rho.shape == (25,) and np.count_nonzero(mask) == 16 and np.all(np.diff(rho) > 0),
        "Unexpected scored region",
    )
    require(volumes.shape == (41, 25) and np.all(np.isfinite(volumes) & (volumes > 0)), "Bad cell volumes")
    weights = volumes * mask
    return weights / weights.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Profiles:
    """Native TORAX units, including the shared, unscored initial frame."""

    power: int
    t_s: np.ndarray
    rho: np.ndarray
    volume_m3: np.ndarray
    scales: np.ndarray
    prediction: np.ndarray
    reference: np.ndarray

    def __post_init__(self) -> None:
        np.testing.assert_array_equal(self.t_s, TIMES)
        volume_weights(self.rho, self.volume_m3)
        require(
            self.scales.shape == (3,) and np.all(np.isfinite(self.scales) & (self.scales > 0)),
            "Invalid train-only scales",
        )
        for block in (self.prediction, self.reference):
            require(
                block.shape == (41, 25, 3) and np.isfinite(block).all() and block.min() > 0,
                "Invalid or incomplete 80 s trajectory",
            )
        np.testing.assert_array_equal(self.prediction[0], self.reference[0])

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> Profiles:
        np.testing.assert_array_equal(arrays["fields"], FIELDS)
        return cls(
            int(arrays["power"]),
            *(arrays[k] for k in ("t_s", "rho", "volume_m3", "scales", "prediction", "reference")),
        )

    def arrays(self) -> dict:
        return dict(vars(self), fields=np.array(FIELDS))

    def ensemble(self, other: Profiles) -> Profiles:
        require(self.power == other.power, "Power mismatch")
        for field in ("t_s", "rho", "volume_m3", "scales", "reference"):
            np.testing.assert_array_equal(getattr(self, field), getattr(other, field), err_msg=field)
        return Profiles(
            self.power,
            self.t_s,
            self.rho,
            self.volume_m3,
            self.scales,
            (self.prediction + other.prediction) / 2,
            self.reference,
        )

    def score(self, reference: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
        if reference is None:
            reference = self.reference
        require(
            reference.shape == self.reference.shape and np.isfinite(reference).all(),
            "Reference shape or finiteness changed",
        )
        np.testing.assert_array_equal(reference[0], self.reference[0])
        weight = volume_weights(self.rho, self.volume_m3)
        return score(self.prediction[1:] - reference[1:], self.scales, weight[1:])


def score(delta: np.ndarray, scales: np.ndarray, weight: np.ndarray) -> tuple[dict, np.ndarray]:
    """Return full and split scores, physical RMSEs and the 40 scored frames."""
    require(
        delta.shape == (40, 25, 3) and weight.shape in ((25,), (40, 25)),
        "Exactly 40 post-initial frames required",
    )
    mse = np.sum(delta**2 * weight[..., None], axis=1)
    trace = (mse / scales**2).mean(axis=1)
    rmse = np.sqrt(mse.mean(axis=0)) / UNITS
    require(np.isfinite(trace).all() and np.isfinite(rmse).all(), "Nonfinite metric")
    values = [trace.mean(), *rmse, trace[:10].mean(), trace[10:].mean()]
    return dict(zip(TITLES, map(float, values), strict=True)), trace


def pooled(rows: list[dict]) -> dict:
    """The paper averages per-power RMSEs, not their squares."""
    return {field: float(np.mean([row[field] for row in rows])) for field in TITLES}
