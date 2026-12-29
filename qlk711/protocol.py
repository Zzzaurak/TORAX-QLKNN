"""Matched rollout experiment. Only 19 MW determines choices and follow-up training."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from multistep.files import EX, load_arrays, verify_inputs
from multistep.protocol import (
    BATCH,
    FULL,
    LR,
    SEED,
    TRAIN,
    UPDATES,
    VAL,
    Method,
    require,
    schedule,
    select,
)

from .network import VARIANTS


@dataclass(frozen=True)
class Arm:
    key: str
    method: Method
    variant: str = "mlp"
    init: str = "B"
    lr: float = LR
    te_weight: float = 1.0
    local: float = 0.1
    start_bias: int = 0
    early_weight: float = 1.0

    def __post_init__(self):
        require(
            self.variant in VARIANTS
            and self.lr > 0
            and self.te_weight > 0
            and self.local >= 0
            and self.early_weight > 0,
            "Invalid training configuration",
        )
        require(
            self.init in ("A", "B", "local", "te") and 0 <= self.start_bias <= UPDATES,
            "Bad sampling or initialization",
        )
        require(self.key.isidentifier(), "Unsafe run name")

    def as_dict(self):
        return asdict(self)


def base_arms():
    return [Arm(m.name, m) for m in FULL]


def method(name):
    choices = {m.name: m for m in FULL}
    require(name in choices, "Not a base method")
    return choices[name]


def structures(policy):
    return [Arm(v, method(policy), v) for v in VARIANTS]


def schedule711(n, seed=SEED):
    """Reuse the paired 99 origins and all masks. Only the flux population changes."""
    path = EX / "checks/paired_schedule.npz"
    verify_inputs([path])
    shared, rng = schedule(load_arrays(path))
    gen = np.random.default_rng(seed + 3)
    if seed != SEED:
        windows = np.random.default_rng(seed)
        masks = np.random.default_rng(seed + 1)
        ids = np.concatenate([windows.permutation(99), windows.permutation(99)])[:UPDATES]
        shared["windows"] = ids
        shared["starts"] = np.asarray([(mw, t) for mw in TRAIN for t in range(0, 66, 2)])[ids]
        shared["uniforms"] = masks.random((UPDATES, 7))
        shared["reset"] = shared["uniforms"] < shared["probability"][:, None]
        rng.update(windows=windows.bit_generator.state, masks=masks.bit_generator.state)
    shared["point"] = gen.integers(n, size=(UPDATES, BATCH), dtype=np.int32)
    # For explicitly labelled early-ramp controls only. Keep the power sequence fixed.
    shared["bias_order"] = gen.permutation(UPDATES)
    rng["points"] = gen.bit_generator.state
    return shared, rng


def draw(arm, arrays, i):
    power, origin = map(int, arrays["starts"][i])
    if arrays["bias_order"][i] < arm.start_bias:
        origin = 0
    return power, origin


def choose(vals):
    best = select(vals)
    eligible = [v for v in vals if v["power"] == VAL and v["end_s"] == 80 and v["complete"]]
    require(
        all(
            np.isfinite(v["metrics"]["te_keV"]) and v["metrics"]["score"] == v["score"] for v in eligible
        ),
        "Invalid validation metrics",
    )
    by_te = min(eligible, key=lambda v: (v["metrics"]["te_keV"], v["score"], v["update"]))

    def summary(v):
        return {k: v[k] for k in ("update", "snapshot", "score", "metrics")}

    return dict(score=summary(best), te=summary(by_te))


def winners(records, threshold):
    def ranking(name, key):
        row = records[name][key]
        return (row["score"], name) if key == "score" else (row["metrics"]["te_keV"], row["score"], name)

    require(bool(records), "No validation records")
    names = list(records)
    guarded = [n for n in names if records[n]["te"]["score"] <= threshold]
    return dict(
        score=min(names, key=lambda n: ranking(n, "score")),
        te=min(names, key=lambda n: ranking(n, "te")),
        te_under_baseline=min(guarded, key=lambda n: ranking(n, "te")) if guarded else None,
    )
