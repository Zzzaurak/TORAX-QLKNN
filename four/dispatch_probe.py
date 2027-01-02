"""Run the seven six-rank coverage checks on the verified 20 MW binary snapshots."""

from __future__ import annotations

import argparse
import os
import select
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import require

from . import dispatch_build as build
from . import replay_scheduling as schedule
from .rank_repeat import SAMPLES

STAGES = {
    "stock": ("original", False, False),
    "original": ("trace", False, False),
    "reset": ("trace", True, False),
    "late": ("trace", False, True),
    "late_reset": ("trace", True, True),
    "static": ("trace", False, False),
    "checked": ("checked", True, False),
}
RES = tuple("output/" + k + "_GB.dat" for k in ("efi", "efe", "pfe"))


def parse(lines, stage):
    rows = [v.split() for v in lines if "QLK_COVERAGE" in v]
    variant, reset, delay = STAGES[stage]
    if variant != "trace":
        require(not rows, "Unexpected instrumentation")
        return None
    require(len(rows) == 1 and rows[0][0] == "QLK_COVERAGE", "No task census")
    n, ready, offer, first, init, wait, *counts = map(int, rows[0][1:])
    require(
        n == 272 == len(counts)
        and (init, wait) == (int(reset), int(delay))
        and ready in (0, 1)
        and 0 <= offer <= n
        and 0 <= first <= n
        and min(counts) >= 0,
        "Bad trace",
    )
    return np.array([ready, offer, first, *counts], dtype=np.int64)


def receive(pipe, ticket, stage):
    end = time.monotonic() + 240.0
    lines = []
    while time.monotonic() < end:
        r = select.select([pipe], [], [], max(0.01, end - time.monotonic()))[0]
        if not r:
            break
        line = pipe.readline()
        if not line:
            break
        v = line.decode(errors="replace").strip()
        if v == "QLK_FINISHED_" + str(ticket):
            return parse(lines, stage), sum(s.count("maxM") for s in lines)
        lines.append(v)
    raise RuntimeError("Incomplete calculation " + "\n".join(lines[-8:])[:900])


def placement(exe):
    mask = os.sched_getaffinity(0)
    pid_group = os.getuid()
    ranks = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != pid_group or (path / "exe").resolve() != exe:
                continue
            ids = os.sched_getaffinity(int(path.name))
            require(ids and ids <= mask, "MPI worker escaped allocated cores")
            ranks.append(len(ids))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    require(len(ranks) == 6, "Expected six active solver processes")
    return max(ranks)


def sequence(inputs, expected, exe, stage, here, baseline):
    variant, reset, delay = STAGES[stage]
    mode = "static" if stage == "static" else "dynamic"
    cmd = [
        "mpirun",
        "--bind-to",
        "none",
        "--mca",
        "mpi_yield_when_idle",
        "1",
        "-np",
        "6",
        str(exe),
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "QLK_TRACE_DELAY": str(int(delay)),
        "QLK_TRACE_RESET": str(int(reset)),
    }
    for d in (
        "input",
        "output/primitive",
        "debug",
        "meta",
        "output_qlflux/primitive",
        "debug_qlflux",
    ):
        (here / d).mkdir(parents=True, exist_ok=True)
    series = {}
    log = []
    with subprocess.Popen(
        cmd,
        cwd=here,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    ) as p:
        try:
            for ticket, t in enumerate(SAMPLES, 1):
                for name in expected["dynamic"][str(t)]:
                    require(
                        Path(name).name == name and name.endswith(".bin"),
                        "Unexpected input file",
                    )
                    shutil.copyfile(
                        inputs / str(t) / "input" / name, here / "input" / name
                    )
                schedule.schedule(here, expected["dynamic"][str(t)], mode)
                for name in (*RES, *schedule.FIELDS.values()):
                    (here / name).unlink(missing_ok=True)
                tic = time.monotonic()
                p.stdin.write((str(ticket) + "\n").encode())
                p.stdin.flush()
                census, warnings = receive(p.stdout, ticket, stage)
                elapsed = time.monotonic() - tic
                require(
                    int((here / "runcounter.dat").read_text()) == 1
                    and schedule.fingerprint(here) == expected[mode][str(t)],
                    "Input change or partial solve",
                )
                q = schedule.spectra(here, {})
                fields = [np.loadtxt(here / n) for n in RES]
                y = np.stack([fields[0][:, 0], fields[1], fields[2]])
                require(y.shape == (3, 17) and np.isfinite(y).all(), "Invalid output")
                if variant == "trace":
                    q["counts"] = census
                for k, v in {**q, "flux": y}.items():
                    series[f"{stage}_{t}_{k}"] = v
                log.append(
                    {
                        "time": t,
                        "warnings": warnings,
                        "seconds": elapsed,
                        "cores": placement(exe),
                    }
                )
                missing = (
                    []
                    if census is None
                    else (np.flatnonzero(census[3:] != 1) + 1).tolist()
                )
                print(
                    "CENSUS",
                    stage,
                    t,
                    "entry/assigned/executed",
                    None if census is None else census[:3].tolist(),
                    "not once",
                    missing,
                    "same",
                    int(np.sum(y == baseline[f"old_{t}"])),
                    round(elapsed, 2),
                    flush=True,
                )
        finally:
            if p.poll() is None:
                try:
                    p.stdin.write(b"0\n")
                    p.stdin.flush()
                    p.wait(timeout=20)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    p.terminate()
                    p.wait(timeout=20)
        require(p.returncode == 0, "MPI run failed")
    return series, log


def run(base, work, previous, dest):
    require(
        os.geteuid() != 0 and shutil.which("mpirun"),
        "Use regular user in MPI environment",
    )
    inputs = work / "inputs"
    receipt = read(inputs / "inputs.json")
    old = read(previous / "done.json")
    require(
        read(previous / "manifest.json")["receipt"]
        == receipt["previous"]
        == sha(previous / "done.json")
        and old["arrays"] == sha(previous / "comparisons.npz")
        and receipt["doc"] == sha(build.DOC),
        "Wrong control record",
    )
    baseline = load_arrays(previous / "comparisons.npz")
    binaries = {"original": base / "qlk_repeat"}
    require(
        sha(binaries["original"])
        == read(base / "build.json")["binaries"]["qlk_repeat"],
        "Original executable mismatch",
    )
    for tag in build.VARIANTS:
        cfg = read(work / tag / "coverage.json")
        exe = work / tag / "qlk_repeat"
        require(
            cfg["code"] == sha(Path(build.__file__))
            and cfg["variant"] == tag
            and cfg["binary"] == sha(exe)
            and cfg["base"] == sha(base / "build.json")
            and cfg["copy"] == sha(work / tag / "objects" / build.MODULE),
            "Different variant",
        )
        binaries[tag] = exe
    dest = output(dest)
    with exclusive(dest):
        seal(
            dest / "plan.json",
            {
                "binaries": {t: sha(p) for t, p in binaries.items()},
                "inputs": sha(inputs / "inputs.json"),
                "baseline": sha(previous / "done.json"),
                "reference": sha(base / "build.json"),
                "doc": sha(build.DOC),
                "code": sha(Path(__file__)),
                "build": sha(Path(build.__file__)),
                "ranks": 6,
                "times": list(SAMPLES),
                "stages": STAGES,
            },
        )
        sig = sha(dest / "plan.json")
        logs = {}
        all_arrays = {}
        for tag, (variant, _, _) in STAGES.items():
            record = dest / (tag + ".json")
            fp = record.with_suffix(".npz")
            if not record.exists():
                with TemporaryDirectory(dir=dest) as temp:
                    values, stats = sequence(
                        inputs,
                        old["inputs"],
                        binaries[variant].resolve(),
                        tag,
                        Path(temp),
                        baseline,
                    )
                    save_arrays(fp, **values)
                    seal(
                        record,
                        {"plan": sig, "stage": tag, "data": sha(fp), "info": stats},
                    )
            r = read(record)
            require(
                r["data"] == sha(fp) and r["plan"] == sig and r["stage"] == tag,
                "Changed data",
            )
            logs[tag] = r["info"]
            all_arrays.update(load_arrays(fp))
        for t in SAMPLES:
            for k in ("old", "again"):
                all_arrays[f"{k}_{t}"] = baseline[f"{k}_{t}"]
        save_arrays(dest / "coverage.npz", **all_arrays)
        seal(
            dest / "evidence.json",
            {"plan": sig, "checks": logs, "paths": sha(dest / "coverage.npz")},
        )
    print("Recorded", sum(map(len, logs.values())), "scans", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "work", "previous", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
