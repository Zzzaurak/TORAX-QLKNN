"""Preregistered electron-temperature controls and independent trajectory shuffles."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from multistep.files import exclusive, output, read, seal, sha
from multistep.protocol import SEED
from multistep.resources import monitor

from .fit import freeze, perform
from .protocol import Arm, base_arms, method, structures

SEEDS = (SEED + 101, SEED + 202)


def electron_controls(policy):
    """Change one factor at a time relative to the 19 MW Te-selected policy."""
    m = method(policy)
    return [
        Arm("official_start", m, init="A"),
        Arm("local_start", m, init="local"),
        Arm("te_start", m, init="te"),
        Arm("without_local", m, local=0.0),
        Arm("te4", m, te_weight=4.0),
        Arm("te4_lr", m, te_weight=4.0, lr=1.0e-5),
        Arm("onset", m, start_bias=24),
        Arm("te4_onset", m, te_weight=4.0, start_bias=24),
        Arm("te4_onset_lr", m, te_weight=4.0, start_bias=24, lr=1.0e-5),
        Arm("te4_early", m, te_weight=4.0, early_weight=4.0),
    ]


def plans(root):
    base = base_arms()
    lock = freeze(root, root / "matrix", base, "matrix", True)
    return {
        "matrix": base,
        "structures": structures(lock["winners"]["score"]),
        "focus": electron_controls(lock["winners"]["te"]),
    }


def ranking(root):
    """Compare every completed candidate on validation, including the common starting model."""
    group = plans(root)
    choices = []
    for phase, arms in group.items():
        freeze(root, root / phase, arms, phase, True)
        for arm in arms:
            folder = root / phase / arm.key
            history = read(folder / "result.json")["validation"]
            for idx in history:
                rec = read(folder / f"val_{int(idx):03}.json")
                if rec["complete"]:
                    choices.append(
                        dict(
                            phase=phase,
                            arm=arm.key,
                            update=int(idx),
                            metrics=rec["metrics"],
                            snapshot=rec["snapshot"],
                            directory=str(folder.relative_to(root)),
                        )
                    )
    # The four warm controls are named and locked in advance. No post hoc fit enters here.
    for name in ("A", "B", "local", "te"):
        key = read(root / "warm/lock.json")["choices"][name]
        rec = read(root / "warm" / (key + ".json"))
        choices.append(
            dict(
                phase="warm",
                arm=name,
                update=0,
                metrics=rec["metrics"],
                snapshot=rec["snapshot"],
                directory="warm",
            )
        )
    score_key = lambda r: (
        r["metrics"]["score"],
        r["metrics"]["te_keV"],
        r["update"],
        r["phase"],
        r["arm"],
    )
    te_key = lambda r: (r["metrics"]["te_keV"], r["metrics"]["score"], r["update"], r["phase"], r["arm"])
    limit = next(v["metrics"]["score"] for v in choices if v["phase"] == "warm" and v["arm"] == "B")
    qualified = [v for v in choices if v["metrics"]["score"] <= limit]
    return dict(
        total=min(choices, key=score_key),
        te=min(choices, key=te_key),
        guarded=min(qualified, key=te_key),
        limit=limit,
        count=len(choices),
    )


def repeat_arms(root, rank):
    # Include each matched reset control. The 8-step differences were smaller
    # than a single change in the solver's first-step branch on validation.
    baseline = base_arms()
    for outcome in ("total", "guarded", "te"):
        rec = rank[outcome]
        if rec["phase"] == "warm" or rec["update"] == 0:
            continue
        arm = next(a for a in plans(root)[rec["phase"]] if a.key == rec["arm"])
        if not any(replace(x, key=arm.key) == arm for x in baseline):
            baseline.append(replace(arm, key=rec["phase"] + "_" + arm.key))
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("focus", "repeat"))
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if (args.phase == "repeat") != (args.seed is not None):
        parser.error(
            "Supply --seed once for repeat only. Each seed starts a new isolated TORAX process."
        )
    root = output(args.root)
    matrix = read(root / "matrix/lock.json")
    if args.phase == "focus":
        groups = [
            (
                "focus",
                plans(root)["focus"],
                SEED,
                dict(matrix=sha(root / "matrix/lock.json"), method=matrix["winners"]["te"]),
            )
        ]
    else:
        rank = ranking(root)
        seal(root / "selected.json", rank)
        arms = repeat_arms(root, rank)
        groups = [
            (f"seed_{s}", arms, s, dict(selected=sha(root / "selected.json")))
            for s in SEEDS
            if args.seed in (None, s)
        ]
    for label, arms, seed, parent in groups:
        folder = output(root / label)
        parent["study"] = sha(Path(__file__))
        with exclusive(folder), monitor(root, label, args.backend):
            perform(root, folder, arms, args.phase, args.backend, args.cap, seed, parent=parent)


if __name__ == "__main__":
    main()
