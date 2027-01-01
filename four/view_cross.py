"""Compile order-matched comparisons for the offline solver and training explorer."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import read, sha
from multistep.protocol import TEST, VAL, require

from .design import SEEDS
from .short_effects import NAMES
from .short_projection import DT, METHODS, SAMPLERS


def pack(raw, methods):
    """The binary address changes exactly one factor when one bit is flipped."""
    slots = {}
    flags = {}
    for r in raw:
        case = r["case"]
        require(case in (*TEST, VAL, *NAMES), "Unknown case")
        if case in NAMES:
            require(
                int(r["level"]) in (1, 2) and int(r["end"]) in (4, 18, 80), "Invalid observation"
            )
            name = f"{case}/{int(r['level'])}/{int(r['end'])}"
            require(
                type(r["pass_all"]) is bool
                and flags.setdefault(name, r["pass_all"]) == r["pass_all"],
                "Grid check mismatch",
            )
        else:
            name = str(int(case))
        require(r["strategy"] in methods, "Unknown method")
        pos = (
            8 * SAMPLERS.index(r["sampler"])
            + 4 * METHODS.index(r["strategy"])
            + 2 * tuple(DT).index(r["training"])
            + tuple(DT).index(r["inference"])
        )
        entry = slots.setdefault(name, {}).setdefault(pos, {})
        idx = SEEDS.index(r["seed"])
        require(idx not in entry, "Repeated order")
        y = None
        if r["complete"]:
            y = [r[k] for k in ("ti", "te", "ne")]
            require(np.isfinite(y).all() and min(y) >= 0, "Invalid errors")
        entry[idx] = y
    expected = {
        8 * i + 4 * METHODS.index(b) + j for i, b, j in product(range(2), methods, range(4))
    }
    packed = {}
    for case, data in slots.items():
        require(set(data) == expected, "Missing configuration")
        require(
            all(set(group) == set(range(len(SEEDS))) for group in data.values()),
            "Missing paired training order",
        )
        packed[case] = {k: [g[i] for i in range(len(SEEDS))] for k, g in data.items()}
    require(all(str(k) in packed for k in (VAL, *TEST)), "Missing power")
    means = {}
    for k in sorted(expected):
        means[k] = []
        for j in range(len(SEEDS)):
            xs = [packed[str(p)][k][j] for p in TEST]
            means[k].append(
                np.mean(xs, axis=0).tolist() if all(x is not None for x in xs) else None
            )
    return dict(scores={**packed, "test": means}, grid=flags, projected="pcgrad" in methods)


def contents(base, folders, reader, selection):
    original = base / "startup_fit"
    evaldir = original / "evaluation"
    if not (evaldir / "done.json").exists() and not folders:
        return None
    proof = read(evaldir / "done.json")
    require(
        proof["setup"] == sha(evaldir / "setup.json")
        and read(evaldir / "setup.json")["source"] == sha(original / "lock.json")
        and read(original / "lock.json")["setup"] == sha(original / "setup.json")
        and read(original / "setup.json")["selection"] == selection
        and proof["powers"] == sha(evaldir / "powers.csv"),
        "Startup validation changed",
    )
    baseline = []
    for r in reader(evaldir / "powers.csv"):
        baseline.append(
            dict(
                **r,
                case=r["power"],
                strategy="mean",
                ti=r.get("ti_keV"),
                te=r.get("te_keV"),
                ne=r.get("ne_1e19_m3"),
            )
        )
    basic = pack(baseline, ("mean",))
    if not folders:
        return basic
    from . import short_effects

    locked = base / "short_projection/lock.json"
    require(
        read(base / "short_projection/setup.json")["source"]["choice"] == selection
        and read(locked)["setup"] == sha(base / "short_projection/setup.json"),
        "Different selection",
    )
    combined = []
    for root in folders:
        info = read(root / "audit.json")
        require(
            info["code"] == sha(Path(short_effects.__file__))
            and info["lock"] == sha(locked)
            and info["tables"]["individual"] == sha(root / "individual.csv"),
            "Cross results changed",
        )
        combined.extend(reader(root / "individual.csv"))
    full = pack(combined, METHODS)
    for tag, by_model in basic["scores"].items():
        for code, values in by_model.items():
            for old, new in zip(values, full["scores"][tag][code], strict=True):
                if old is None:
                    require(new is None, "Different failed run")
                else:
                    np.testing.assert_allclose(old, new, rtol=1e-10, atol=1e-14)
    return full
