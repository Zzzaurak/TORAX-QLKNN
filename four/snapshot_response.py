"""Paired 80 s integrations with the archived or counted 2 s flux samples."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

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
from multistep.metrics import UNITS
from multistep.protocol import TEST, TIMES, require

DOC = ROOT / "four/SAMPLED_SHIFT.zh-CN.md"
REPLAY = ROOT / "tools/replay_reference.py"


def inputs(results, mw):
    sample = results / "snapshot-coverage"
    data = read(sample / "evidence.json")
    plan = read(sample / "plan.json")
    require(
        data["arrays"] == sha(sample / "snapshots.npz")
        and data["plan"] == sha(sample / "plan.json")
        and read(sample / "manifest.json")["record"] == sha(sample / "evidence.json"),
        "Unverified snapshots",
    )
    require(
        mw in TEST
        and plan["powers"] == list(range(17, 24))
        and plan["times"] == TIMES.tolist(),
        "Different inputs",
    )
    idx = mw - 17
    reference = REF / f"{mw}MW"
    path = reference / "physical_fluxes.npz"
    grid = reference / "fine_all_steps.npz"
    trusted = verify_inputs([grid, path])
    require(
        plan["source"][f"qlk_reference/deliverables/{mw}MW/physical_fluxes.npz"]
        == sha(path),
        "New targets",
    )
    with (
        np.load(sample / "snapshots.npz", allow_pickle=False) as f,
        np.load(path, allow_pickle=False) as old,
    ):
        labels = old["half_t_s"]
        ids = np.searchsorted(labels, TIMES)
        np.testing.assert_array_equal(labels[ids], TIMES)
        np.testing.assert_array_equal(old["half_spectrum_id"][ids], f["ids"][idx])
        np.testing.assert_array_equal(old["half_flux_GB"][ids], f["target"][idx])
        counts = f["counts"][idx, :, 3:]
        np.testing.assert_array_equal(counts, np.ones((41, 272), dtype=np.int64))
        new = f["flux"][idx]
        arrays = {
            "t_s": TIMES,
            "spectrum_id": f["ids"][idx],
            "rho": np.tile(old["rho_face"], (41, 1)),
            "flux_GB": new,
        }
        changed = TIMES[np.any(new != f["target"][idx], axis=(1, 2))].tolist()
    methods = {
        k: sha(ROOT / ("tools/" + k + ".py"))
        for k in (
            "replay_reference",
            "saved_flux",
            "recorded_transport",
            "check_flux_response",
        )
    }
    spec = {
        "power": mw,
        "files": trusted,
        "snapshot": sha(sample / "manifest.json"),
        "doc": sha(DOC),
        "methods": methods,
        "source": sha(Path(__file__)),
        "changed": changed,
    }
    return spec, arrays, grid, path


def trial(folder, grid, path, mw, kind):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_flux_response import read_run

    v, delta = read_run(folder, kind, mw, grid, path)
    meta = read(folder / "comparison.json")
    require(
        meta["mode"] == "sampled flux sensitivity with other coefficients held fixed"
        and meta["transport_inputs"] == meta["integrated_steps"] + 1
        and not meta["live_boundaries"]
        and not meta["replayed_boundaries"]
        and meta["driver_sha256"] is None,
        "Different replay mode",
    )
    with np.load(grid, allow_pickle=False) as f:
        rho = f["rho"]
        keep = (rho >= 0.25) & (rho < 0.90)
        require(keep.shape == (25,) and keep.sum() == 16, "Unexpected score mask")
    return v[:, keep, :] / UNITS, {
        "steps": meta["integrated_steps"],
        "residual": meta["max_residual"],
        "max_relative": float(delta),
        "record": sha(folder / "comparison.json"),
        "states": sha(folder / "states.npz"),
    }


def run(results, work, mw):
    config, arr, grid, old = inputs(results, mw)
    root = output(work / f"{mw}MW")
    with exclusive(root):
        seal(root / "plan.json", config)
        sample = root / "samples.npz"
        if not sample.exists():
            save_arrays(sample, **arr)
        for k, val in load_arrays(sample).items():
            np.testing.assert_array_equal(val, arr[k])
        require(set(load_arrays(sample)) == set(arr), "Incomplete inputs")
        output_meta = {}
        for tag, flux in (("archive", old), ("independent", sample)):
            folder = root / tag
            if not folder.exists():
                with TemporaryDirectory(dir=root) as tmp:
                    target = Path(tmp) / "integration"
                    log = root / (tag + ".log")
                    print("Solving", mw, tag, flush=True)
                    with log.open("wb") as stream:
                        subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                "-u",
                                str(REPLAY),
                                str(target),
                                "--power",
                                str(mw),
                                "--grid",
                                "fine",
                                "--full",
                                "--recorded-transport",
                                "--sampled-flux",
                                "archive" if tag == "archive" else str(flux),
                            ],
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            cwd=ROOT,
                            check=True,
                        )
                    trial(target, grid, flux, mw, tag)
                    target.rename(folder)
            _, rec = trial(folder, grid, flux, mw, tag)
            output_meta[tag] = rec
            print(
                "Paired",
                mw,
                tag,
                rec["steps"],
                rec["residual"],
                rec["max_relative"],
                flush=True,
            )
        seal(
            root / "done.json",
            {
                "setup": sha(root / "plan.json"),
                "sample": sha(sample),
                "runs": output_meta,
            },
        )


def collect(results, work):
    from .audit_sampled import verify

    dest = output(results / "snapshot-effect")
    info = {}
    arrays = {}
    with exclusive(dest):
        for mw in TEST:
            plan, values, grid, old = inputs(results, mw)
            root = work / f"{mw}MW"
            report = read(root / "done.json")
            require(
                read(root / "plan.json") == plan
                and report["setup"] == sha(root / "plan.json")
                and report["sample"] == sha(root / "samples.npz"),
                "Different trial",
            )
            sample = load_arrays(root / "samples.npz")
            for k, v in values.items():
                np.testing.assert_array_equal(v, sample[k])
            for tag, flux in (("archive", old), ("independent", root / "samples.npz")):
                x, rec = trial(root / tag, grid, flux, mw, tag)
                require(report["runs"][tag] == rec, "Recomputed profile changed")
                arrays[f"{tag}_{mw}"] = x
            info[str(mw)] = {
                "plan": plan,
                "done": report,
                "receipt": sha(root / "done.json"),
            }
        p = dest / "profiles.npz"
        if not p.exists():
            save_arrays(p, **arrays)
        saved = load_arrays(p)
        for k, v in arrays.items():
            np.testing.assert_array_equal(saved[k], v)
        seal(
            dest / "evidence.json",
            {
                "versions": info,
                "arrays": sha(p),
                "common": sha(results / "common-clock/manifest.json"),
                "calibration": sha(results / "later_calibration/proof.json"),
                "samples": sha(results / "snapshot-coverage/manifest.json"),
            },
        )
        verify(dest, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    for name in ("run", "collect"):
        cmd = sub.add_parser(name)
        cmd.add_argument("results", type=Path)
        cmd.add_argument("work", type=Path)
        if name == "run":
            cmd.add_argument("mw", type=int, choices=TEST)
    a = cli.parse_args()
    if a.mode == "run":
        run(a.results.resolve(), a.work.resolve(), a.mw)
    else:
        collect(a.results.resolve(), a.work.resolve())
