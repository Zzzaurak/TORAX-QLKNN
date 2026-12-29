"""The experimental design. No solver, checkpoint or test data access here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

TRAIN = (18, 20, 22)
VAL = 19
TEST = (17, 21, 23)
SEED = 20261210
MASK_SEED = SEED + 1
UPDATES = 120
CANDIDATES = tuple(range(0, UPDATES + 1, 20))
BATCH = 256
TICK = 2
END = 80
TIMES = np.arange(0, END + 1, TICK)
LENGTHS = (2, 4, 8)
MODES = ("single", "multi", "scheduled", "equal")
TRAIN_CAP = 16
EVAL_CAP = 128
LR = 1e-6
CLIP = 1.0
FLUX = 0.0875
GAMMA = 0.0125
# (power in MW, absolute start time in s). All probes use training data only.
PROBES = ((18, 18), (20, 38), (22, 56), (18, 10), (22, 2), (20, 4), (18, 0), (22, 64))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def starts(k: int, *, common: bool = True) -> tuple[tuple[int, int], ...]:
    require(k in LENGTHS, f"Unknown rollout length {k}")
    last = END - TICK * (max(LENGTHS) if common else k)
    return tuple((power, t) for power in TRAIN for t in range(0, last + 1, TICK))


class Plan(NamedTuple):
    """Source frame indices, reset flags and contribution of each segment."""

    indices: tuple[int, ...]
    resets: tuple[bool, ...]
    weights: tuple[float, ...]


@dataclass(frozen=True)
class Method:
    mode: str
    k: int

    def __post_init__(self) -> None:
        require(self.mode in MODES and self.k in LENGTHS, f"Invalid method {self.mode}/{self.k}")

    @property
    def name(self) -> str:
        return f"{self.mode}{self.k}"

    @property
    def segments(self) -> int:
        return 2 * self.k - 1 if self.mode == "equal" else self.k

    @property
    def matched_update(self) -> int | None:
        if self.mode == "multi" or self.name == "equal2":
            return 240 // self.segments
        return None

    def plan(self, mask: tuple[bool, ...] = ()) -> Plan:
        """A True flag always replaces both state and post at that exact time."""
        k = self.k
        indices = tuple(range(k))
        if self.mode == "scheduled":
            require(len(mask) == k - 1 and all(type(v) is bool for v in mask), "Bad reset mask")
            resets = (True, *mask)
        else:
            require(not mask, "Only scheduled sampling consumes a mask")
            resets = (True,) + (self.mode == "single",) * (k - 1)
        if self.mode == "equal":
            # Run the free path first. The reset path only needs the remaining
            # K-1 intervals. The common first label therefore has double weight.
            return Plan(
                indices + indices[1:], resets + (True,) * (k - 1), (1 / k,) + (0.5 / k,) * (2 * k - 2)
            )
        return Plan(indices, resets, (1 / k,) * k)


FIRST = tuple(Method(mode, 2) for mode in MODES) + (Method("multi", 4), Method("multi", 8))
EXTRA = tuple(Method(mode, k) for k in (4, 8) for mode in MODES if mode != "multi")
FULL = FIRST + EXTRA


def schedule(archived: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
    """Keep the published 120 x 256 batches. Window and mask streams are independent."""
    replay = np.random.default_rng(SEED)
    order = np.concatenate([replay.permutation(117) for _ in range(2)])[:UPDATES]
    rows = replay.integers(0, 6653, size=(UPDATES, BATCH))
    np.testing.assert_array_equal(archived["windows"], order)
    np.testing.assert_array_equal(archived["point"], rows)
    windows = np.random.default_rng(SEED)
    masks = np.random.default_rng(MASK_SEED)
    common = np.array(starts(2))
    ids = np.concatenate([windows.permutation(len(common)) for _ in range(2)])[:UPDATES]
    p = np.linspace(1.0, 0.0, UPDATES)
    uniforms = masks.random((UPDATES, max(LENGTHS) - 1))
    arrays = dict(
        point=archived["point"],
        windows=ids,
        starts=common[ids],
        probability=p,
        uniforms=uniforms,
        reset=uniforms < p[:, None],
    )
    states = {
        key: gen.bit_generator.state
        for key, gen in (("points", replay), ("windows", windows), ("masks", masks))
    }
    return arrays, states


def plan_at(method: Method, arrays: dict[str, np.ndarray], i: int) -> Plan:
    require(0 <= i < UPDATES, "Schedule exhausted")
    if method.mode == "scheduled":
        return method.plan(tuple(arrays["reset"][i, : method.k - 1].tolist()))
    return method.plan()


def select(candidates: list[dict]) -> dict:
    """Include update zero. A matched-cost extra snapshot is never selectable."""
    require(
        sorted(row["update"] for row in candidates) == list(CANDIDATES),
        "Expected the seven distinct validation candidates",
    )
    require(all(row["power"] == VAL for row in candidates), "Selection is 19 MW only")
    valid = [
        row
        for row in candidates
        if row["complete"]
        and row["end_s"] == END
        and row["score"] is not None
        and np.isfinite(row["score"])
        and row["score"] >= 0
    ]
    require(bool(valid), "No complete 80 s validation run")
    return min(valid, key=lambda row: (row["score"], row["update"]))


def design() -> dict:
    return dict(
        seed=SEED,
        mask_seed=MASK_SEED,
        train=TRAIN,
        validation=VAL,
        test=TEST,
        lr=LR,
        clip=CLIP,
        optimizer="Adam",
        betas=(0.9, 0.999),
        eps=1e-8,
        batch=BATCH,
        updates=UPDATES,
        candidates=CANDIDATES,
        flux=FLUX,
        gamma=GAMMA,
        tick_s=TICK,
        end_s=END,
        train_cap=TRAIN_CAP,
        eval_cap=EVAL_CAP,
        residual_tolerances=[1e-5, 1e-5],
        common_starts=len(starts(2)),
        native_counts={k: len(starts(k, common=False)) for k in LENGTHS},
        mask="p(reference)=(120-update)/119, one PCG64 draw per transition",
        methods={
            m.name: dict(
                k=m.k,
                mode=m.mode,
                segments=m.segments,
                matched=m.matched_update,
                last_label_s=64 + TICK * m.k,
            )
            for m in FULL
        },
        first=[m.name for m in FIRST],
    )
