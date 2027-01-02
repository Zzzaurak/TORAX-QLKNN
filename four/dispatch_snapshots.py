"""Check the original 287 stored states using the counted, reset MPI driver."""

from __future__ import annotations

import argparse
import os
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import require

from . import dispatch_build as build
from . import dispatch_probe as probe
from .replay_scheduling import fingerprint, permitted

TIMES = tuple(range(0, 81, 2))
MW = tuple(range(17, 24))
DOC = ROOT / "four/SNAPSHOT_COVERAGE.zh-CN.md"
FILES = ROOT / "provenance/independent_flux"
INDEX = REF / "diagnostics/independent_flux_reviews/replay_comparison.csv"


def inputs(base, work, previous):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import TOOLS, engines, require_mpi
    from check_scans import check_plans, spectra
    from check_standalone import replay_index

    require(os.geteuid() != 0, "Use a regular user")
    require_mpi(6)
    engines(base)
    sys.path.insert(0, str(TOOLS))
    from qualikiz_tools.qualikiz_io.inputfiles import QuaLiKizPlan
    from qualikiz_tools.qualikiz_io.qualikizrun import QuaLiKizRun

    done = read(previous / "done.json")
    sample = work / "inputs"
    require(
        read(previous / "manifest.json")["receipt"]
        == sha(previous / "done.json")
        == read(sample / "inputs.json")["previous"]
        and sha(previous / "comparisons.npz") == done["arrays"],
        "Unverified baseline",
    )
    tag = work / "trace"
    cfg = read(tag / "coverage.json")
    exe = tag / "qlk_repeat"
    require(
        cfg["variant"] == "trace"
        and cfg["code"] == sha(Path(build.__file__))
        and cfg["base"] == sha(base / "build.json")
        and cfg["copy"] == sha(tag / "objects" / build.MODULE)
        and sha(exe) == cfg["binary"],
        "Different counted solver",
    )
    paths = [
        INDEX,
        *[
            REF / f"{m}MW" / f
            for m in MW
            for f in ("configuration.json", "physical_fluxes.npz")
        ],
    ]
    source = verify_inputs(paths)
    states = check_plans(FILES)
    require(
        states["checked"] == states["identical_sha256"] == 287,
        "Physical input mismatch",
    )
    earlier, _ = spectra(FILES)
    records = replay_index()
    template = sample / "0/parameters.json"
    plan = QuaLiKizPlan.from_json(str(template))
    plan["xpoint_base"]["meta"].update(simple_mpi_only=False, maxruns=1, verbose=False)
    trusted = done["inputs"]["dynamic"]["0"]
    raw = read(template)["scan_dict"]
    for k, x in raw.items():
        plan["scan_dict"][k] = np.array(x)
    reports = {}
    scan = {}
    first = None
    for mw in MW:
        cfg = read(REF / f"{mw}MW/configuration.json")
        cfg.pop("sources")
        if first is None:
            first = cfg
        require(first == cfg, "Non-source configuration change")
        path = FILES / f"scans_{mw}MW.npz"
        fields = load_arrays(path)
        reports[mw] = {"active": sha(path), "full": sha(FILES / f"inputs_{mw}MW.npz")}
        ids = fields.pop("spectrum_id")
        np.testing.assert_array_equal(fields.pop("t_s"), TIMES)
        results = {"portable": fields.pop("flux_GB"), "ids": ids}
        require(
            fields.keys() == plan["scan_dict"].keys() and len(fields) == 20,
            "Unexpected features",
        )
        with np.load(REF / f"{mw}MW/physical_fluxes.npz", allow_pickle=False) as f:
            idx = np.searchsorted(f["half_t_s"], TIMES)
            np.testing.assert_array_equal(f["half_t_s"][idx], TIMES)
            np.testing.assert_array_equal(f["half_spectrum_id"][idx], ids)
            results["target"] = f["half_flux_GB"][idx]
        results["cloud"] = np.array(
            [
                [
                    float(records[mw, t]["max_abs_" + c + "_GB"])
                    for c in ("efi", "efe", "pfe")
                ]
                for t in TIMES
            ]
        )
        results["exception"] = np.array(
            [records[mw, t]["identical"] == "False" for t in TIMES]
        )
        scan[mw] = fields, results
    meta = {
        "plan": sha(template),
        "source": source,
        "binary": sha(exe),
        "build": sha(tag / "coverage.json"),
        "inputs": reports,
        "driver": sha(Path(probe.__file__)),
        "run": sha(Path(__file__)),
        "protocol": sha(DOC),
        "previous": sha(previous / "done.json"),
        "states": states,
        "scans": earlier["scans"],
        "ranks": 6,
        "times": list(TIMES),
        "powers": list(MW),
    }

    def generate(where, values, name):
        case = deepcopy(plan)
        for k, x in values.items():
            case["scan_dict"][k] = np.array(x, copy=True)
        runner = QuaLiKizRun(
            parent_dir=str(where),
            binaryrelpath=str(base / "QuaLiKiz"),
            name=name,
            qualikiz_plan=case,
            verbose=False,
        )
        runner.prepare()
        runner.generate_input()
        return fingerprint(where / name)

    with TemporaryDirectory() as tmp:
        require(
            generate(Path(tmp), raw, "sample") == trusted,
            "Template does not match the 53 binaries",
        )
    print(
        "Authenticated",
        len(source),
        "files and",
        len(MW) * len(TIMES),
        "archived inputs",
    )
    return exe.resolve(), scan, generate, meta


def picked(data):
    def flagged(values):
        delta = np.linalg.norm(values - data["target"], axis=-1)
        ref = np.maximum(np.linalg.norm(data["target"], axis=-1), 1.0e-30)
        return np.any(delta > 1.0e-4 * ref, axis=1)

    selected = data["exception"] | flagged(data["portable"]) | flagged(data["flux"])
    return tuple(t for i, t in enumerate(TIMES) if selected[i])


def packed(series, stage, times):
    keys = ("gam", "ome", "ITG", "TEM", "ETG", "k", "counts", "flux")
    require(len(series) == len(keys) * len(times), "Incomplete spectra")
    return {k: np.stack([series[f"{stage}_{t}_{k}"] for t in times]) for k in keys}


def compute(exe, scan, generate, mw, stage, times, work, binding, original=None):
    values, reference = scan
    key = f"{mw}-{stage}"
    dest = work / (key + ".npz")
    info = work / (key + ".json")
    state = {"run": binding, "power": mw, "stage": stage, "times": list(times)}
    if not info.exists():
        print("RUN", mw, stage, times, flush=True)
        with TemporaryDirectory(dir=work) as tmp:
            directory = Path(tmp)
            expect = {"dynamic": {}, "static": {}}
            labels = {}
            for t in times:
                files = generate(
                    directory, {k: x[t // 2] for k, x in values.items()}, str(t)
                )
                require(len(files) == 53, "Missing input files")
                if original is not None:
                    require(files == original[str(t)], "Changed binary input")
                expect["dynamic"][str(t)] = files
                expect["static"][str(t)] = permitted(files, "static")
                labels[f"old_{t}"] = reference["target"][t // 2]
            with patch.object(probe, "SAMPLES", times):
                raw, stats = probe.sequence(
                    directory, expect, exe, stage, directory / "runner", labels
                )
            data = packed(raw, stage, times)
            save_arrays(dest, **data)
            seal(
                info,
                {
                    **state,
                    "outputs": sha(dest),
                    "info": stats,
                    "files": expect["dynamic"],
                },
            )
    record = read(info)
    require(
        record["outputs"] == sha(dest)
        and all(record[k] == v for k, v in state.items()),
        "Invalid checkpoint",
    )
    if original is not None:
        require(
            all(record["files"][str(t)] == original[str(t)] for t in times),
            "Different base inputs",
        )
    return load_arrays(dest), record


def run(base, work, previous, scratch, dest, inputs_only=False):
    exe, samples, generate, meta = inputs(base, work, previous)
    if inputs_only:
        return
    scratch = output(scratch)
    dest = output(dest)
    with exclusive(scratch), exclusive(dest):
        seal(dest / "plan.json", meta)
        binding = sha(dest / "plan.json")
        counts = {}
        records = {}
        testing = []
        indices = []
        for mw in MW:
            stage = "reset"
            origin, rec = compute(
                exe, samples[mw], generate, mw, stage, TIMES, scratch, binding
            )
            data = {**origin, **samples[mw][1]}
            counts[mw] = data
            details = {
                "reset": rec["info"],
                "reset_digest": sha(scratch / f"{mw}-{stage}.json"),
            }
            times = picked(data)
            if times:
                static, r = compute(
                    exe,
                    samples[mw],
                    generate,
                    mw,
                    "static",
                    times,
                    scratch,
                    binding,
                    rec["files"],
                )
                details.update(
                    static=r["info"], static_digest=sha(scratch / f"{mw}-static.json")
                )
                indices.extend((mw, t) for t in times)
                testing.append(static)
            records[mw] = details
        whole = {k: np.stack([counts[m][k] for m in MW]) for k in counts[MW[0]]}
        whole.update(
            {
                "static_" + k: np.concatenate([row[k] for row in testing])
                for k in testing[0]
            }
        )
        whole["paired"] = np.array(indices, dtype=np.int64)
        final = dest / "snapshots.npz"
        if final.exists():
            saved = load_arrays(final)
            require(saved.keys() == whole.keys(), "Additional fields")
            for k, v in whole.items():
                np.testing.assert_array_equal(saved[k], v)
        else:
            save_arrays(final, **whole)
        seal(
            dest / "evidence.json",
            {"plan": binding, "arrays": sha(final), "checks": records},
        )
    print(
        "FINISHED",
        len(MW) * len(TIMES),
        "scans and",
        len(indices),
        "paired static controls",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "work", "previous", "scratch", "dest"):
        cli.add_argument(field, type=lambda p: Path(p).resolve())
    cli.add_argument("--inputs-only", action="store_true")
    run(**vars(cli.parse_args()))
