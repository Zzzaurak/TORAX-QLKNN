"""The training and selection design. No solver, held-out data or optimization here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multistep.protocol import SEED, TRAIN, UPDATES, require, starts

SEEDS = tuple(SEED + 101 * i for i in range(5))
SAMPLERS = ("A", "B", "C", "D", "E", "U")
STRATEGIES = ("mean", "pcgrad", "gradnorm", "uncertainty", "shared", "heads", "sparse")
POWERS = np.asarray(TRAIN)
WINDOWS = np.array(starts(2, common=False))
INITIAL = "4f3fdc126f921ccd64e0c5aa6e49070d744d0ef21d6a18c75ffeaa56b3d86507"
CHANNELS = ("Ti", "Te", "ne")
BUDGET = 120
EPS = 1.0e-12
ALPHA = 0.5
MIX = 0.75
LAST = 60
TAIL = np.arange(76, 81, 2)
CAP = 32


@dataclass(frozen=True)
class Arm:
    sampler: str
    strategy: str
    seed: int

    def __post_init__(self):
        require(
            self.sampler in SAMPLERS and self.strategy in STRATEGIES and self.seed in SEEDS,
            "Invalid arm",
        )

    @property
    def label(self) -> str:
        return f"{self.sampler}-{self.strategy}-{self.seed}"

    @property
    def variant(self) -> str:
        return "residual" if self.strategy in ("shared", "heads", "sparse") else "mlp"


def plan(seed: int, rows: int = 302209) -> dict:
    require(seed in SEEDS and BUDGET == UPDATES, "Wrong design")
    common = np.array(starts(2))
    gen = np.random.default_rng(seed)
    order = np.concatenate([gen.permutation(len(common)) for _ in range(2)])[:UPDATES]
    archived = dict(
        starts=common[order],
        point=np.random.default_rng(seed + 3).integers(rows, size=(UPDATES, 256), dtype=np.int32),
    )
    x = WINDOWS
    wind = np.random.default_rng(seed)
    ids = np.concatenate([wind.permutation(len(x)) for _ in range(2)])[:UPDATES]
    b = x[ids]
    strat = np.random.default_rng(seed + 41)
    d = []
    for mw in TRAIN:
        for t in range(0, 80, 10):
            # All 4 possible within-bin starts plus a fifth endpoint draw.
            points = [0, 2, 4, 6, int(strat.choice([0, 6]))]
            strat.shuffle(points)
            d.append([[mw, t + dt] for dt in points])
    d = np.asarray(d)
    # Every group of 24 updates sees each of the 8 time strata once per power.
    d = np.concatenate([strat.permutation(d[:, i]) for i in range(5)])
    uniform = np.random.default_rng(seed + 43).random(UPDATES)
    project = np.random.default_rng(seed + 47).random((UPDATES, 3, 3)).argsort(axis=2)
    return {
        "A": archived["starts"],
        "B": b,
        "D": d,
        "point": archived["point"],
        "uniform": uniform,
        "order": project,
    }


def distribution(kind: str, prior: np.ndarray) -> np.ndarray:
    require(prior.shape == (39,) and np.isfinite(prior).all() and prior.min() >= 0, "Bad priorities")
    if kind == "E":
        z = (prior + EPS) ** ALPHA
        return MIX * z / z.sum() + (1 - MIX) / len(z)
    if kind == "C":
        z = np.where(np.arange(39) * 2 >= LAST, 3.0, 1.0)
        return z / z.sum()
    require(kind == "U", "Not a weighted draw")
    return np.full(39, 1 / 39)


def sample(kind: str, schedule: dict, losses: np.ndarray, step: int) -> tuple[int, int, float | None]:
    require(0 <= step < BUDGET and kind in SAMPLERS, "Unknown update")
    if kind in ("A", "B", "D"):
        mw, t0 = schedule[kind][step]
        return int(mw), int(t0), None
    power = int(schedule["B"][step, 0])
    probabilities = distribution(kind, losses[TRAIN.index(power)])
    ix = min(
        38, int(np.searchsorted(np.cumsum(probabilities), schedule["uniform"][step], side="right"))
    )
    return power, 2 * ix, float(probabilities[ix])


def mask(strategy: str) -> np.ndarray | None:
    """A 32-unit residual adapter. Split only the raw-mode corrections, with fixed sparsity."""
    if strategy not in ("shared", "heads", "sparse"):
        return None
    gate = np.zeros((32, 8))
    for units, outputs in [(range(11), (0, 3)), (range(11, 22), (1, 2, 5)), (range(22, 32), (4, 6))]:
        gate[np.ix_(list(units), list(outputs))] = 1.0
    if strategy == "shared":
        gate[:, :7] = 1
    if strategy == "sparse":
        # Permuting active output memberships preserves each hidden and output degree.
        rng = np.random.default_rng(33249)
        for _ in range(1024):
            i, j = rng.choice(32, 2, replace=False)
            a = np.flatnonzero(gate[i] > gate[j])
            b = np.flatnonzero(gate[j] > gate[i])
            if a.size and b.size:
                c, d = rng.choice(a), rng.choice(b)
                gate[i, c], gate[i, d], gate[j, c], gate[j, d] = 0.0, 1.0, 1.0, 0.0
    return gate
