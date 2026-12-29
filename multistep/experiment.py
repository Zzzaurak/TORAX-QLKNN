"""Freeze the experiment and require audited physics before each training stage."""

from __future__ import annotations

import os
from pathlib import Path
from time import time

import numpy as np

from .checks import check_method, identities, warmup
from .files import (
    EX,
    HERE,
    MANIFEST_SHA,
    RELEASE,
    ROOT,
    load_arrays,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from .fit import Experiment
from .protocol import EXTRA, FIRST, FULL, design, require, schedule
from .regression import regression
from .solver import Solver

CORE = ("protocol", "files", "metrics", "runtime", "solver", "regression", "checks", "fit", "experiment")


def initialize(out: Path, original, inputs: dict, env: dict) -> Experiment:
    paths = [HERE / f"{name}.py" for name in CORE] + [ROOT / "tools/run_stage.py"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    arrays, rng = schedule(load_arrays(EX / "checks/paired_schedule.npz"))
    schedule_file = out / "schedule.npz"
    if not schedule_file.exists():
        save_arrays(schedule_file, **arrays)
    on_disk = load_arrays(schedule_file)
    require(on_disk.keys() == arrays.keys(), "Unexpected schedule keys")
    for name, expected in arrays.items():
        np.testing.assert_array_equal(on_disk[name], expected, err_msg=name)
    seal(out / "config.json", design())
    seal(out / "rng.json", rng)
    seal(out / "inputs.json", inputs)
    binding = out / "binding.json"
    seal(
        binding,
        dict(
            release=RELEASE,
            manifest=MANIFEST_SHA,
            source=hashes,
            env=env,
            inputs=sha(out / "inputs.json"),
            config=sha(out / "config.json"),
            rng=sha(out / "rng.json"),
            schedule=sha(schedule_file),
        ),
    )
    return Experiment(Solver(original), out, on_disk, rng, sha(binding))


def run_checks(exp: Experiment, extend: bool, only: str | None = None) -> None:
    checks = exp.out / "checks"
    checks.mkdir(exist_ok=True)
    methods = EXTRA if extend else FIRST
    if extend:
        require((exp.out / "lock_first.json").is_file(), "Complete the initial matrix first")
    if only is not None:
        methods = [m for m in methods if m.name == only]
        require(bool(methods), "Method is not in this stage")

    def once(name, calculate):
        path = checks / f"{name}.json"
        if not path.exists():
            started = time()
            info = calculate()
            write(
                path,
                dict(
                    info,
                    binding=exp.binding,
                    start_time=started,
                    finish_time=time(),
                    job=os.getenv("SLURM_JOB_ID"),
                    passed=True,
                ),
            )
        info = read(path)
        require(info["binding"] == exp.binding and info["passed"], "Outdated acceptance check")
        return info

    once("regression", lambda: regression(exp.solver, checks))
    warm = once("warmup", lambda: warmup(exp))
    for method in methods:
        once(method.name, lambda method=method: check_method(exp, method, warm["validation"], checks))
    # Only compile a long dual branch if and when the extension has been requested.
    for k in (4, 8) if extend else (2,):
        if all((checks / f"{name}{k}.json").exists() for name in ("single", "multi", "scheduled", "equal")):
            once(f"identities{k}", lambda k=k: identities(exp, k))
    if only is None:
        keys = ["regression", "warmup"] + [m.name for m in (FULL if extend else FIRST)]
        keys += [f"identities{k}" for k in ((2, 4, 8) if extend else (2,))]
        gate = {name: sha(checks / f"{name}.json") for name in keys}
        stage = "full" if extend else "first"
        seal(exp.out / f"gate_{stage}.json", dict(binding=exp.binding, checks=gate))
        print("GATE PASSED", stage, flush=True)
