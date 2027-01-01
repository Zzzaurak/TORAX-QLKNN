"""Replay two discordant 19 MW spectra with unchanged binary inputs in several call orders.

All runs use the same 17-rank full-contour binary. These are repeatability probes.
Their outcomes never replace or choose a training target.
"""

from __future__ import annotations

import argparse
import atexit
import pickle
import sys
from copy import deepcopy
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
from multistep.protocol import require

from .freeze import dense_table
from .probe_fortran import fluxes
from .revisit import compare

RANKS = 17
RUNS = {
    "forward1": (1, 2, 3, 4, 5, 6),
    "forward2": (1, 2, 3, 4, 5, 6),
    "reverse": (6, 5, 4, 3, 2, 1),
    "toggle": (3, 6, 3, 6, 3, 6),
    **{f"fresh{i}_{j}": (i,) for i in (3, 6) for j in range(3)},
}


def controls(local, remote, driver):
    saved = {}
    a, b = [v / "19MW" for v in (local, remote)]
    require(
        sha(a / "setup.json") == sha(b / "setup.json")
        and read(a / "setup.json")["driver"] == driver
        and read(a / "setup.json")["ranks"] == RANKS,
        "Different source",
    )
    for i in range(1, 7):
        pair = []
        for ref in (a, b):
            folder = ref / "FF-64"
            meta = read(folder / "done.json")
            fp = folder / "spectra" / f"call{i:05}.npz"
            require(
                meta["setup"] == sha(ref / "setup.json")
                and meta["complete"]
                and meta["driver_calls"][fp.name] == sha(fp),
                "Incomplete control",
            )
            pair.append(load_arrays(fp))
        x, y = pair
        fields = set(x) - {"mode", "efi_GB", "efe_GB", "pfe_GB", "elapsed"}
        require(len(fields) == 20, "Incomplete TORAX inputs")
        for f in fields:
            np.testing.assert_array_equal(x[f], y[f])
        saved[i] = ({k: x[k][7:24] for k in fields}, fluxes(x), fluxes(y))
    return saved


def configure(args):
    """Use the same rank count for TORAX input construction and the persistent driver."""
    args.power = 19
    args.cores = RANKS
    args.recorded_transport = args.recorded_flux = args.use_archived = False


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from recheck_fluxes import get_plan_builder
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    configure(args)
    require_mpi(args.cores)
    driver = sha(args.build / "qlk_repeat")
    samples = controls(args.local, args.remote, driver)
    archive = REF / "19MW/torax_states_2s.pkl"
    verify_inputs([archive])
    d = output(args.dest)
    with exclusive(d), TemporaryDirectory(dir=d) as tmp, isolated_torax(Path(tmp), trainable=False):
        cfg = prepare_driver(Path(tmp), args, archive.parent)
        import advance_series as engine

        builder = get_plan_builder(engine, cfg)
        with archive.open("rb") as stream:
            state = pickle.load(stream)["states"][39]
        require(float(state.t) == 78, "Wrong initial frame")
        initial = builder(state)
        require(set(initial["scan_dict"]) == set(samples[1][0]), "Incorrect channels")
        for k, z in initial["scan_dict"].items():
            np.testing.assert_allclose(z[7:24], samples[1][0][k], rtol=1e-8, atol=1e-9)
        seal(
            d / "setup.json",
            dict(
                local=sha(args.local / "19MW/FF-64/done.json"),
                remote=sha(args.remote / "19MW/FF-64/done.json"),
                code=sha(Path(__file__)),
                runs=RUNS,
                ranks=args.cores,
                driver=driver,
                state=sha(archive),
            ),
        )
        log = []
        inputs = {}
        outputs = {}
        for name, sequence in RUNS.items():
            worker = engine.Worker(args.cores)
            try:
                for j, i in enumerate(sequence, 1):
                    plan = deepcopy(initial)
                    seq, old, new = samples[i]
                    for k, v in seq.items():
                        plan["scan_dict"][k] = v.copy()
                    y = worker.evaluate(plan, maxruns=1)
                    require(worker.mode == 1, "Not a full contour")
                    z = np.stack((y["efi_GB"][:, 0], y["efe_GB"], y["pfe_GB"]))
                    sig = {p.name: sha(p) for p in sorted((worker.root / "input").glob("*.bin"))}
                    require(
                        len(sig) >= 20 and inputs.setdefault(str(i), sig) == sig,
                        "Repeated binary inputs changed",
                    )
                    left, right = compare(old, z), compare(new, z)
                    log.append(
                        dict(
                            sequence=name,
                            step=j,
                            call=i,
                            files=len(sig),
                            matches_local=left["exact"],
                            matches_server=right["exact"],
                            relative_local=left["max_rel"],
                            relative_server=right["max_rel"],
                            seconds=worker.elapsed,
                        )
                    )
                    outputs[f"{name}_{j}"] = z
                    print("INPUT", name, j, i, len(sig), left["exact"], right["exact"], flush=True)
            finally:
                atexit.unregister(worker.close)
                worker.close()
        dense_table(d / "details.csv", log)
        save_arrays(d / "results.npz", **outputs)
        seal(
            d / "done.json",
            dict(
                setup=sha(d / "setup.json"),
                results=sha(d / "results.npz"),
                details=sha(d / "details.csv"),
                inputs=inputs,
                count=len(log),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("local", "remote", "build", "dest"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
