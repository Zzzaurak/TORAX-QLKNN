"""Reconstruct the 19 MW choices independently of the optimizer and freeze them."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .files import (
    EX,
    HERE,
    ROOT,
    load_arrays,
    method_dir,
    read,
    seal,
    sha,
    training_inputs,
)
from .protocol import (
    CANDIDATES,
    CLIP,
    EVAL_CAP,
    FIRST,
    FLUX,
    FULL,
    GAMMA,
    SEED,
    TIMES,
    TRAIN_CAP,
    UPDATES,
    Method,
    plan_at,
    require,
    schedule,
    select,
)


def validate_steps(steps: list, goals: list, cap: int) -> None:
    require(len(steps) == len(goals), "Wrong segment count")
    for row, goal in zip(steps, goals, strict=True):
        n = row["accepted"]
        require(
            row["ok"]
            and row["goal"] == goal
            and abs(row["stop"] - goal) < 1e-8
            and 1 <= n <= cap
            and len(row["dt"]) == n
            and row["codes"] == [0] * n
            and len(row["inner"]) == len(row["outer"]) == len(row["sawtooth"]) == n
            and np.all(np.asarray(row["dt"]) > 0)
            and abs(sum(row["dt"]) - 2) < 1e-8,
            f"Invalid solver segment at {goal} s",
        )


def snapshot(folder: Path, item: dict) -> Path:
    filename = f"params_{item['update']:03}.pkl"
    meta = item["snapshot"]
    path = folder / filename
    require(
        filename == meta["file"] and path.resolve() == path and sha(path) == meta["sha256"],
        f"Checkpoint changed at {path}",
    )
    return path


def validate_run(out: Path, method: Method, arrays: dict) -> dict:
    folder = method_dir(out, method)
    record = read(folder / "result.json")
    expected = dict(
        binding=sha(out / "binding.json"), method=method.name, seed=SEED, schedule=sha(out / "schedule.npz")
    )
    require(
        record["key"] == expected and record["history"] == sha(folder / "history.json"),
        f"Changed training history for {method.name}",
    )
    history = read(folder / "history.json")
    require(record["updates"] == len(history) == UPDATES, "Incomplete fit")
    for i, row in enumerate(history):
        mw, t0 = map(int, arrays["starts"][i])
        plan = plan_at(method, arrays, i)
        require(
            row["update"] == i + 1
            and row["index"] == int(arrays["windows"][i])
            and row["power"] == mw
            and row["start_s"] == t0
            and row["resets"] == list(plan.resets),
            f"Unpaired training window {method.name}/{i + 1}",
        )
        validate_steps(row["steps"], [t0 + 2 * (j + 1) for j in plan.indices], TRAIN_CAP)
        require(
            row["clipped"] == (row["norm"] > CLIP)
            and row["seconds"] > 0
            and np.isfinite([row[k] for k in ("norm", "flux", "gamma", "trajectory", "total")]).all()
            and abs(row["local"] - (FLUX * row["flux"] + GAMMA * row["gamma"])) < 1e-12
            and abs(row["total"] - (row["local"] + row["trajectory"])) < 1e-12,
            "Inconsistent objective or gradient",
        )
    changes = [
        v for net in record["changes_final"].values() for layer in net.values() for v in layer.values()
    ]
    require(len(changes) == 64 and min(changes) > 0 and np.isfinite(changes).all(), "Incomplete updates")
    candidates = []
    for i in CANDIDATES:
        path = folder / f"val_{i:03}.json"
        require(record["candidate_files"][str(i)] == sha(path), "Changed validation report")
        val = read(path)
        require(val["update"] == i, "Mislabeled validation candidate")
        snapshot(folder, val)
        if val["complete"]:
            validate_steps(val["steps"], TIMES[1:].tolist(), EVAL_CAP)
        else:
            require(val["score"] is None, "Incomplete candidate scored")
        candidates.append(val)
    init = read(EX / "checks/initialization.json")["weights"]["point"]
    require(candidates[0]["snapshot"]["tree"] == init["parameters"], "Initialization changed")
    choice = select(candidates)
    chosen = {k: choice[k] for k in ("score", "update", "snapshot")}
    require(record["selected"] == chosen, "Selected model is not the best complete 19 MW candidate")
    match = record["matched"]
    if method.matched_update is not None:
        require(
            match["update"] == method.matched_update and match["update"] * method.segments == 240,
            "Wrong matched compute checkpoint",
        )
        snapshot(folder, match)
    else:
        require(match is None, "Unexpected extra checkpoint")
    return dict(selected=chosen, matched=match, result=sha(folder / "result.json"))


def lock(out: Path, extend: bool, *, verify_only: bool = False) -> dict:
    """Do not read any test trajectory until this entire lock has been replayed."""
    stage = "full" if extend else "first"
    methods = FULL if extend else FIRST
    path = out / f"lock_{stage}.json"
    if verify_only:
        require(path.is_file(), "Complete and lock all training runs first")
    gate = out / f"gate_{stage}.json"
    binding = read(out / "binding.json")
    require(read(gate)["binding"] == sha(out / "binding.json"), "Changed training binding")
    require(training_inputs() == read(out / "inputs.json"), "Training inputs changed")
    for key, suffix in (("config", ".json"), ("inputs", ".json"), ("rng", ".json"), ("schedule", ".npz")):
        require(sha(out / (key + suffix)) == binding[key], f"Changed {key}")
    for source, digest in binding["source"].items():
        require(sha(ROOT / source) == digest, f"Training source changed {source}")
    checks = read(gate)["checks"]
    required = {"regression", "warmup", "identities2", *(m.name for m in methods)}
    if extend:
        required.update(("identities4", "identities8"))
    require(set(checks) == required, "Incomplete preflight")
    for name, digest in checks.items():
        evidence = out / "checks" / f"{name}.json"
        require(
            sha(evidence) == digest
            and read(evidence)["passed"]
            and read(evidence)["binding"] == sha(out / "binding.json"),
            "Missing check evidence",
        )
    arrays, rng = schedule(load_arrays(EX / "checks/paired_schedule.npz"))
    require(rng == read(out / "rng.json"), "RNG changed")
    saved = load_arrays(out / "schedule.npz")
    for name, values in arrays.items():
        np.testing.assert_array_equal(values, saved[name])
    records = {m.name: validate_run(out, m, arrays) for m in methods}
    if extend:
        first = lock(out, False, verify_only=True)
        require(
            all(first["records"][m.name] == records[m.name] for m in FIRST), "First-stage choices changed"
        )
    result = dict(
        binding=sha(out / "binding.json"),
        gate=sha(gate),
        records=records,
        selection_code=sha(HERE / "selection.py"),
        validation_mw=19,
    )
    seal(path, result)
    print("VERIFIED LOCK" if verify_only else "LOCKED", stage, sha(path), flush=True)
    return result
