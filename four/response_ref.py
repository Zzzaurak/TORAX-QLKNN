"""True QuaLiKiz responses. Only the pre-intervention state and SBDF history are read."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import REF, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.metrics import volume_weights
from multistep.protocol import require

from . import conditional as cond
from . import local_refine
from .continue_ref import change
from .power_response import CASES, DOC, DRIVES, END, LEVELS, START, changed, check_drive
from .regimes import physical, time_grid


def context(reference, case):
    require(case in CASES, "Unplanned initial condition")
    home = reference / (case + "-2")
    fine = local_refine.early(home, START)
    grid = time_grid(2)
    t = grid[(grid >= START) & (grid <= END)]
    v = np.broadcast_to(fine["v"][-1], (len(t), 25))
    rho = np.array(read(home / "geometry.json")["rho"])
    w = volume_weights(rho, np.broadcast_to(v[0], (41, 25)))[0]
    # checked_series only uses the original initial profile and the common time axis.
    return fine, {"t": t, "y": fine["y"][-1:], "volume": v, "weight": w, "rho": rho}


def specification(reference, case, drive, level, cores, fine):
    require(level in LEVELS and drive in DRIVES and case in CASES, "Unexpected forcing")
    fp = REF / "20MW/configuration.json"
    verify_inputs([fp])
    config = change(read(fp), case, 10.0, 5.0)
    require(physical(config) == fine["setup"]["inputs"], "Unmatched initial setup")
    metadata = cond.binding(
        reference, case, START, level, cores, fine["setup"]["driver"], fine
    )
    return {
        **metadata,
        "drive": drive,
        "protocol": sha(DOC),
        "solver": sha(Path(__file__)),
        "change": sha(ROOT / "four/power_response.py"),
        "inputs": physical(changed(config, drive)),
    }


def directory(root, case, drive, level):
    return root / "physical" / f"{case}-{drive}-{level}"


def verified(reference, path, fine, truth, case, drive, level):
    n = read(path / "setup.json")["cores"]
    setup = specification(reference, case, drive, level, n, fine)
    receipt = read(path / "verified.json")
    require(
        receipt["done"] == sha(path / "done.json")
        and receipt["setup"] == sha(path / "setup.json"),
        "Unbound physical series",
    )
    profile = cond.checked_series(reference, path, setup, fine, truth)
    ts, values = np.array(receipt["power"]).T
    np.testing.assert_array_equal(ts, [0, 21, 22, 22.5, 23, 23.5, 24, 25])
    np.testing.assert_allclose(
        values, 1e6 * np.interp(ts, [START, END], [20, DRIVES[drive]]), rtol=1e-12
    )
    return profile


def run(args):
    src = args.base.resolve()
    case, drive, level, n = args.case, args.drive, args.level, args.cores
    fine, truth = context(src, case)
    folder = output(directory(args.dest, case, drive, level))
    sig = specification(src, case, drive, level, n, fine)
    require(sig["driver"] == sha(args.build / "qlk_repeat"), "Unexpected engine")
    if (folder / "verified.json").exists():
        verified(src, folder, fine, truth, case, drive, level)
        return
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(n)
    args.power = 20
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    with (
        exclusive(folder),
        TemporaryDirectory(dir=folder) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        seal(folder / "setup.json", sig)
        require(
            not (folder / "spectra").exists(),
            "Retain interrupted work in a separate directory",
        )
        base = prepare_driver(Path(tmp), args, REF / "20MW")
        cfg = changed(change(base, case, 10.0, 5.0), drive)
        require(physical(cfg) == sig["inputs"], "Only the heating may change")
        import advance_series as engine
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["temperature-response"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        worker = engine.p.w = engine.Worker(n)
        digest = sha(folder / "setup.json")
        try:
            with cond.resolution(level):
                local_refine.execute(
                    engine,
                    src / (case + "-2"),
                    worker,
                    cfg,
                    case,
                    START,
                    fine,
                    folder,
                    digest,
                )
        finally:
            worker.close()
        table = check_drive(engine.step, drive)
        profile = cond.checked_series(src, folder, sig, fine, truth)
        seal(
            folder / "verified.json",
            {"power": table, "setup": digest, "done": sha(folder / "done.json")},
        )
        print("RESPONSE", case, drive, level, profile is not None, table, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "build", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--case", choices=CASES, required=True)
    cli.add_argument("--drive", choices=DRIVES, required=True)
    cli.add_argument("--level", type=int, choices=LEVELS, required=True)
    cli.add_argument("--cores", type=int, required=True)
    run(cli.parse_args())
