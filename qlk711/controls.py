"""Separate 2-step replication of the original 117-origin versus paired 99-origin comparison.

Only training and 19 MW validation are used. Use the same 7_11 B, auxiliary
batches and 120 updates. Also repeat the paired fits with the original limit
of 16 and the present limit of 32 internal steps per labeled segment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.protocol import CANDIDATES, SEED, UPDATES, require, starts
from multistep.resources import monitor

from .catalog import check_validation, validation_reference
from .checks import acceptance
from .fit import FIT_FILES, Run, inspect_arm
from .flux import training
from .physics import session
from .protocol import Arm, method, schedule711
from .rollout import Simulator
from .warm import code_hashes, frozen


def origins(full):
    data, rng = schedule711(302209)
    if full:
        path = EX / "checks/paired_schedule.npz"
        verify_inputs([path])
        indices = load_arrays(path)["windows"]
        raw = np.random.default_rng(SEED)
        np.testing.assert_array_equal(
            indices, np.concatenate([raw.permutation(117) for _ in range(2)])[:UPDATES]
        )
        data["windows"] = indices
        data["starts"] = np.array(starts(2, common=False))[indices]
        rng["windows"] = raw.bit_generator.state
    return data, rng


def compare(phase, run, other, key):
    new = read(run / "history.json")
    ref = read(other / "history.json")
    require(len(new) == len(ref) == UPDATES, "Missing training updates")
    steps_equal = 0
    for a, b in zip(new, ref, strict=True):
        require(
            (a["start"], a["power"], a["resets"]) == (b["start"], b["power"], b["resets"]),
            "Unpaired starts",
        )
        steps_equal += a["steps"] == b["steps"]
    delta = max(abs(a["total"] - b["total"]) for a, b in zip(new, ref, strict=True))
    gradient = max(abs(a["norm"] - b["norm"]) for a, b in zip(new, ref, strict=True))
    equal = 0
    max_param = 0.0
    max_score = 0.0
    for i in CANDIDATES:
        filename = f"params_{i:03}.npz"
        a, b = [load_arrays(folder / filename) for folder in (run, other)]
        equal += sha(run / filename) == sha(other / filename)
        require(a.keys() == b.keys(), "Mismatched parameters")
        max_param = max(max_param, *[float(np.max(abs(a[k] - b[k]))) for k in a])
        score1, score2 = [read(f / f"val_{i:03}.json")["score"] for f in (run, other)]
        max_score = max(max_score, abs(score1 - score2))
    return dict(
        contrast=phase,
        method=key,
        matching_steps=steps_equal,
        updates=UPDATES,
        equal_params=equal,
        checks=len(CANDIDATES),
        max_param=max_param,
        loss_gap=delta,
        norm_gap=gradient,
        val_gap=max_score,
    )


def run(root, folder):
    target = validation_reference()
    train, val, _ = training(root / "data")
    rows = []
    receipts = {}
    with session(folder, "cpu") as (o, net, env):
        base, b = frozen(root)
        for cap in (16, 32):
            sim = Simulator(o, net, train, val, cap)
            first = True
            for full in (False, True) if cap == 16 else (False,):
                key = f"{117 if full else 99}_cap{cap}"
                work = output(folder / key)
                arrays, rng = origins(full)
                np.testing.assert_array_equal(
                    load_arrays(root / "matrix/schedule.npz")["point"], arrays["point"]
                )
                path = work / "schedule.npz"
                if not path.exists():
                    save_arrays(path, **arrays)
                chk = load_arrays(path)
                for k in arrays:
                    np.testing.assert_array_equal(chk[k], arrays[k])
                seal(
                    work / "design.json",
                    dict(
                        code=code_hashes((*FIT_FILES, "controls")),
                        seed=SEED,
                        schedule=sha(path),
                        cap=cap,
                        full=full,
                        env=env,
                        baseline=b["snapshot"],
                        main=sha(root / "matrix/lock.json"),
                        updates=UPDATES,
                    ),
                )
                binding = sha(work / "design.json")
                for label in ("single2", "multi2"):
                    arm = Arm(label, method(label))
                    task = Run(output(work / label), sim, arm, base, arrays, "controls", binding, rng)
                    proof = task.folder / "check.json"
                    if not proof.exists() or not read(proof).get("passed"):
                        acceptance(task, first, proof)
                    first = False
                    task.train(UPDATES)
                    result = inspect_arm(task.folder, binding, arm, arrays, cap)
                    receipts[key + "/" + label] = sha(task.folder / "result.json")
                    for i in CANDIDATES:
                        v = check_validation(task.folder, f"val_{i:03}", target)
                        rows.append(
                            dict(
                                starts=117 if full else 99,
                                cap=cap,
                                method=label,
                                update=i,
                                selected=result["selected"]["score"]["update"] == i,
                                complete=v["complete"],
                                score=v["score"],
                                te_keV=v["metrics"].get("te_keV"),
                                first=v["steps"][0]["accepted"],
                                steps=sum(s["accepted"] for s in v["steps"]),
                            )
                        )
                    table(folder / "validation.csv", rows)
    diffs = []
    for label in ("single2", "multi2"):
        common = folder / "99_cap32" / label
        diffs.append(compare("cpu16_cpu32", folder / "99_cap16" / label, common, label))
        diffs.append(compare("cpu32_gpu32", common, root / "matrix" / label, label))
    table(folder / "comparisons.csv", diffs)
    seal(
        folder / "done.json",
        dict(
            records=receipts,
            comparisons=sha(folder / "comparisons.csv"),
            validation=sha(folder / "validation.csv"),
        ),
    )
    print("CONTROLS COMPLETE", diffs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    folder = output(root / "controls")
    with exclusive(folder), monitor(root, "controls", "cpu"):
        run(root, folder)
