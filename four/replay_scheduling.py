"""Hold 19 MW binary inputs fixed except for the MPI distribution switch.

Paired diagnostic only. Retain both growth-rate roots and the electron heat
components. No trial can change the reference data or checkpoint selection.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import pickle
import struct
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
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.protocol import require

from .revisit import compare
from .sequence_replay import RANKS, configure, controls

SWITCH = "simple_mpi_only.bin"
MODES = ("dynamic", "static")
RUNS = {
    "forward1": (1, 2, 3, 4, 5, 6),
    "forward2": (1, 2, 3, 4, 5, 6),
    "same": (5,) * 6,
    **{f"fresh{i}": (5,) for i in range(6)},
}
FIELDS = {
    "gam": "output/gam_GB.dat",
    "ome": "output/ome_GB.dat",
    "k": "debug/kthetarhos.dat",
    **{kind: f"output/efe{kind}_GB.dat" for kind in ("ITG", "TEM", "ETG")},
}


def paired_runs():
    """Reverse the order between worker pairs, including fresh starts."""
    for n, (name, sequence) in enumerate(RUNS.items()):
        for mode in MODES[:: 1 if n % 2 == 0 else -1]:
            yield mode, name, sequence


def fingerprint(root):
    return {p.name: sha(p) for p in sorted((root / "input").glob("*.bin"))}


def permitted(expected, mode):
    require(len(expected) == 53 and mode in MODES, "Invalid switch design")
    require(
        expected.get(SWITCH) == hashlib.sha256(struct.pack("d", 0.0)).hexdigest(),
        "Unexpected original schedule",
    )
    flag = struct.pack("d", float(mode == "static"))
    return {**expected, SWITCH: hashlib.sha256(flag).hexdigest()}


def schedule(root, expected, mode):
    """This is called after normal input generation and before the MPI ticket."""
    chosen = permitted(expected, mode)
    require(fingerprint(root) == expected, "Input changed before scheduling")
    if mode == "static":
        path = root / "input" / SWITCH
        require(path.resolve() == path and path.stat().st_nlink == 1, "Expected private switch")
        path.write_bytes(struct.pack("d", 1.0))
    require(fingerprint(root) == chosen, "Extra input changed")


def modes(array):
    # diskio.f90 writevar_3d prints a page of 17 rows per solution, 16 k values per row.
    require(array.shape == (34, 16), "Unexpected spectrum shape")
    return array.reshape(2, 17, 16)


def spectra(root, before):
    trial = {}
    for key, rel in FIELDS.items():
        path = root / rel
        require(path.stat().st_mtime_ns != before.get(key), f"Stale {key}")
        a = np.loadtxt(path)
        require(np.isfinite(a).all(), f"Nonfinite {key}")
        if key in ("gam", "ome"):
            a = modes(a)
        else:
            require(a.shape == ((16,) if key == "k" else (17,)), f"Wrong axis for {key}")
        trial[key] = a
    require(np.all(np.diff(trial["k"]) > 0), "Invalid wavenumbers")
    return trial


def measured(engine, worker, plan, mode, expected):
    cls = engine.rg.qrun.QuaLiKizRun
    generate = cls.generate_input
    before = {
        key: (worker.root / rel).stat().st_mtime_ns
        for key, rel in FIELDS.items()
        if (worker.root / rel).exists()
    }

    def prepare(instance, *args, **kwargs):
        result = generate(instance, *args, **kwargs)
        schedule(worker.root, expected, mode)
        return result

    with patch.object(cls, "generate_input", prepare):
        y = worker.evaluate(plan, maxruns=1)
    require(worker.mode == 1, "Expected full contour")
    require(fingerprint(worker.root) == permitted(expected, mode), "Input changed during call")
    flux = np.stack((y["efi_GB"][:, 0], y["efe_GB"], y["pfe_GB"]))
    return dict(flux=flux, **spectra(worker.root, before))


def binding(args, archive):
    prev = args.previous
    cfg = read(prev / "setup.json")
    meta = read(prev / "done.json")
    require(
        meta["count"] == 30
        and meta["setup"] == sha(prev / "setup.json")
        and meta["results"] == sha(prev / "results.npz")
        and meta["details"] == sha(prev / "details.csv"),
        "Incomplete replay baseline",
    )
    require(
        cfg["driver"] == sha(args.build / "qlk_repeat")
        and cfg["state"] == sha(archive)
        and cfg["local"] == sha(args.local / "19MW/FF-64/done.json")
        and cfg["remote"] == sha(args.remote / "19MW/FF-64/done.json")
        and cfg["ranks"] == RANKS
        and cfg["code"] == sha(Path(__file__).with_name("sequence_replay.py")),
        "Different replay source",
    )
    return cfg, meta["inputs"]


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from recheck_fluxes import get_plan_builder
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    configure(args)
    require_mpi(args.cores)
    archive = REF / "19MW/torax_states_2s.pkl"
    verify_inputs([archive])
    cfg, inputs = binding(args, archive)
    samples = controls(args.local, args.remote, cfg["driver"])
    d = output(args.dest)
    with exclusive(d), TemporaryDirectory(dir=d) as tmp, isolated_torax(Path(tmp), trainable=False):
        require(not (d / "done.json").exists(), "Use a fresh destination")
        setup = prepare_driver(Path(tmp), args, archive.parent)
        import advance_series as engine

        builder = get_plan_builder(engine, setup)
        with archive.open("rb") as stream:
            state = pickle.load(stream)["states"][39]
        require(float(state.t) == 78, "Wrong start")
        initial = builder(state)
        require(set(initial["scan_dict"]) == set(samples[1][0]), "Unexpected fields")
        for key, array in initial["scan_dict"].items():
            np.testing.assert_allclose(array[7:24], samples[1][0][key], rtol=1e-8, atol=1e-9)
        seal(
            d / "setup.json",
            {
                "previous": sha(args.previous / "done.json"),
                "driver": cfg["driver"],
                "code": sha(Path(__file__)),
                "ranks": args.cores,
                "switch": SWITCH,
                "pairs": list(paired_runs()),
            },
        )
        log, arrays = [], {}
        for mode, name, seq in paired_runs():
            worker = engine.Worker(args.cores)
            try:
                for j, i in enumerate(seq, 1):
                    fields, local, server = samples[i]
                    plan = deepcopy(initial)
                    for key, a in fields.items():
                        plan["scan_dict"][key] = a.copy()
                    obs = measured(engine, worker, plan, mode, inputs[str(i)])
                    left, right = (compare(c, obs["flux"]) for c in (local, server))
                    prefix = f"{mode}_{name}_{j}"
                    for key, a in obs.items():
                        arrays[f"{prefix}_{key}"] = a
                    log.append(
                        {
                            "mode": mode,
                            "sequence": name,
                            "step": j,
                            "call": i,
                            "files": len(inputs[str(i)]),
                            "matches_local": left["exact"],
                            "matches_server": right["exact"],
                            "relative_local": left["max_rel"],
                            "relative_server": right["max_rel"],
                            "seconds": worker.elapsed,
                        }
                    )
                    print(
                        prefix,
                        i,
                        left["exact"],
                        right["exact"],
                        round(worker.elapsed, 3),
                        flush=True,
                    )
            finally:
                atexit.unregister(worker.close)
                worker.close()
        table(d / "details.csv", log)
        save_arrays(d / "results.npz", **arrays)
        seal(
            d / "done.json",
            {
                "setup": sha(d / "setup.json"),
                "results": sha(d / "results.npz"),
                "details": sha(d / "details.csv"),
                "inputs": {
                    mode: {idx: permitted(files, mode) for idx, files in inputs.items()}
                    for mode in MODES
                },
                "count": len(log),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("local", "remote", "build", "previous", "dest"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
