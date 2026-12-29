"""Re-score complete 19 MW validation trajectories and freeze the test manifest."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from multistep.archive import cross_check
from multistep.files import EX, REF, load_arrays, read, seal, sha, verify_inputs
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import CANDIDATES, SEED, TIMES, VAL, require
from multistep.selection import validate_steps

from .fit import freeze
from .longfit import RESOLVED
from .longfit import lock as extended_lock
from .resolved import arms as resolved_arms
from .resolved import initializers
from .resolved import ranking as resolved_ranking
from .resolved import repeat_arms as resolved_repeat
from .schemes import SCHEMES, STARTUP
from .startup import arms as startup_arms
from .startup import select_startup
from .study import SEEDS, plans, ranking, repeat_arms
from .warm import DESIGNS, EPOCHS, FILES, code_hashes, pick


def validation_reference():
    f = REF / f"{VAL}MW/reference_2s.npz"
    scalepath = EX / "checks/training_windows.json"
    verify_inputs([f, scalepath])
    data = load_arrays(f)
    np.testing.assert_array_equal(data["t_s"], TIMES)
    return dict(
        power=VAL,
        t_s=TIMES,
        rho=data["rho"],
        volume_m3=data["volume_m3"],
        scales=np.array(read(scalepath)["scales"]),
        reference=np.stack([data[k] for k in FIELDS], axis=-1),
    )


def check_validation(folder, report, target):
    v = read(folder / (report + ".json"))
    require(v["power"] == VAL, "Wrong selection power")
    warm = "epoch" in v
    path = folder / (report + ("_val" if warm else "") + ".npz")
    if not warm:
        require(v["profiles"] == sha(path), "Changed validation arrays")
    case = load_arrays(path)
    np.testing.assert_array_equal(case["reference"], target["reference"])
    require(v["snapshot"]["sha256"] == sha(folder / v["snapshot"]["file"]), "Changed weight file")
    if v["complete"]:
        validate_steps(v["steps"], TIMES[1:], 128)
        pr = Profiles(prediction=case["prediction"], **target)
        cross_check(pr)
        for k, w in pr.score()[0].items():
            np.testing.assert_allclose(w, v["metrics"][k], rtol=1e-11, atol=1e-14)
        require(v["score"] == v["metrics"]["score"] and v["end_s"] == 80, "Bad validation result")
    else:
        require(v["score"] is None and v["end_s"] < 80, "Incomplete validation cannot enter scoring")
    return v


def warm_records(root, target):
    path = root / "warm"
    lock = read(path / "lock.json")
    cfg = read(path / "config.json")
    require(
        sha(path / "config.json") == lock["binding"] and code_hashes(FILES) == cfg["code"],
        "Bad warm binding",
    )
    rows = {}
    for name, h in lock["history"].items():
        require(h == sha(path / (name + ".json")), "Warm scores changed")
        rows[name] = check_validation(path, name, target)
        require(rows[name]["binding"] == lock["binding"], "Mixed warm runs")
    require(
        len(rows) == 1 + len(DESIGNS) * EPOCHS and lock["choices"] == pick(list(rows.values())),
        "Invalid warm selection",
    )
    return {key: rows[name] for key, name in lock["choices"].items()}


def compile_registry(root, include_repeats=True):
    target = validation_reference()
    checked = warm_records(root, target)
    selections = ranking(root)
    require(read(root / "selected.json") == selections, "Overall choices not frozen")
    groups = plans(root)
    groups["startup"] = startup_arms()
    early = select_startup(root)
    require(early == read(root / "startup/selected.json"), "Startup choices not frozen")
    groups["resolved"] = resolved_arms()
    extended = extended_lock(root)
    resolved = resolved_ranking(root)
    require(
        RESOLVED == SCHEMES["resolved"][0] and resolved == read(root / "resolved/selected.json"),
        "Fine startup choices not frozen",
    )
    if include_repeats:
        replicas = repeat_arms(root, selections)
        additional = resolved_repeat(root)
        for seed in SEEDS:
            groups[f"seed_{seed}"] = replicas
            groups[f"resolved_{seed}"] = additional
    entries = {}
    fixed = {}
    receipts = {k: sha(root / k / "lock.json") for k in ["warm", "longfit", *groups]}

    def register(key, folder, row):
        snap = row["snapshot"]
        path = folder / snap["file"]
        require(path.parent == folder and sha(path) == snap["sha256"], "Weights changed")
        entries[key] = dict(
            directory=str(folder.relative_to(root)),
            snapshot=snap,
            update=row.get("update", row.get("updates", 0)),
            metrics=row.get("metrics"),
        )

    for key, row in checked.items():
        register("warm." + key, root / "warm", row)
    pool = {name: check_validation(root / "longfit", name, target) for name in extended["history"]}
    for key in ("point", "guarded", "total"):
        register("longfit." + key, root / "longfit", pool[extended["choices"][key]])
    for prefix in ("fine", "matched", "paired"):
        for focus in (1, 4):
            label = f"{prefix}_q{focus}_e24"
            if pool[label]["complete"]:
                register("longfit." + label, root / "longfit", pool[label])
    for stage, arms in groups.items():
        phase = "repeat" if stage.startswith("seed_") else stage
        if stage.startswith("resolved_"):
            phase = "resolved_repeat"
        folder = root / stage
        cfg = read(folder / "design.json")
        if phase not in ("repeat", "resolved_repeat"):
            require(cfg["seed"] == SEED, "Unexpected primary seed")
        if phase in ("focus", "repeat"):
            require(
                cfg["parent"]["study"] == sha(Path(__file__).with_name("study.py")),
                "Control source changed",
            )
        if phase == "startup":
            require(
                cfg["parent"]["study"] == sha(Path(__file__).with_name("startup.py"))
                and cfg["parent"]["warm"] == receipts["warm"],
                "Startup source changed",
            )
        require(
            cfg["dt"]
            == (RESOLVED if phase.startswith("resolved") else STARTUP if phase == "startup" else 2.0)
            and cfg["eval_cap"] == 128
            and cfg["tolerance"] == 1.0e-5,
            "Solver mismatch",
        )
        if phase == "repeat":
            require(
                cfg["seed"] == int(stage.split("_")[1])
                and cfg["parent"]["selected"] == sha(root / "selected.json"),
                "Wrong replica",
            )
        if phase.startswith("resolved"):
            require(
                cfg["parent"]["extended"] == receipts["longfit"]
                and cfg["parent"]["sources"] == initializers(root)
                and cfg["parent"]["study"] == sha(Path(__file__).with_name("resolved.py")),
                "Wrong local fit for fine startup",
            )
            if phase == "resolved_repeat":
                require(
                    cfg["seed"] == int(stage.split("_")[1])
                    and cfg["parent"]["original"] == sha(root / "resolved/selected.json"),
                    "Wrong fine-start replica",
                )
        if phase in ("structures", "focus"):
            require(
                cfg["parent"]["matrix" if phase == "focus" else "digest"] == receipts["matrix"],
                "Wrong phase parent",
            )
        lock = freeze(root, folder, arms, phase, True)
        for arm in arms:
            directory = folder / arm.key
            for i in CANDIDATES:
                check_validation(directory, f"val_{i:03}", target)
            if phase.startswith("resolved"):
                baseline = pool[cfg["parent"]["sources"][arm.init]]
                start = read(directory / "val_000.json")
                require(
                    start["snapshot"]["sha256"] == baseline["snapshot"]["sha256"],
                    "Unexpected fine-start initialization",
                )
                np.testing.assert_allclose(start["score"], baseline["score"], rtol=1e-8)
            for objective in ("score", "te"):
                register(
                    f"{stage}.{arm.key}.{objective}", directory, lock["records"][arm.key][objective]
                )
            if phase == "matrix" and arm.method.matched_update:
                register(f"matched.{arm.key}", directory, read(directory / "result.json")["matched"])
        if phase in ("repeat", "resolved_repeat"):
            pick = (selections if phase == "repeat" else resolved)["guarded"]
            if pick["phase"] in ("warm", "longfit") or pick["update"] == 0:
                continue
            source = next(a for a in groups[pick["phase"]] if a.key == pick["arm"])
            match = next(a for a in arms if replace(a, key=source.key) == source)
            name = f"{stage}.{match.key}.fixed"
            v = read(folder / match.key / f"val_{pick['update']:03}.json")
            fixed[stage] = dict(key=name, complete=v["complete"], step=pick["update"])
            if v["complete"]:
                register(name, folder / match.key, v)
    for goal in ("guarded", "te", "total"):
        selected = selections[goal]
        register("selected." + goal, root / selected["directory"], selected)
        register("startup." + goal, root / early[goal]["directory"], early[goal])
        register("resolved." + goal, root / resolved[goal]["directory"], resolved[goal])
    return dict(
        schema=1,
        validation=VAL,
        receipts=receipts,
        choices=selections,
        startup=early,
        resolved=resolved,
        longfit=extended["choices"],
        entries=entries,
        selected_sha=sha(root / "selected.json"),
        include_repeats=include_repeats,
        fixed=fixed,
        unique=len({r["snapshot"]["sha256"] for r in entries.values()}),
    )


def lock_catalog(root):
    catalog = compile_registry(root)
    seal(root / "catalog.json", catalog)
    print(
        "CATALOG LOCK",
        len(catalog["entries"]),
        catalog["unique"],
        sha(root / "catalog.json"),
        flush=True,
    )
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    lock_catalog(args.root.resolve())
