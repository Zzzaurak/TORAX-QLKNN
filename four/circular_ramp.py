"""New heating ramps with per-call task checks on the circular geometry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from multistep.files import REF, ROOT, exclusive, output, read, seal, sha
from multistep.protocol import require

from . import conditional as cond
from . import dispatch_build as build
from . import local_refine
from . import response_ref as prior
from .continue_ref import change
from .power_response import DRIVES, END, LEVELS, START, changed, check_drive
from .regimes import physical

CASE = "circular"
CASES = (CASE, "control", "current")
CORES = 12
DOC = ROOT / "four/CIRCULAR_RAMP.zh-CN.md"


def context(src, case):
    require(case in CASES, "Unexpected geometry")
    with patch.object(prior, "CASES", CASES):
        return prior.context(src, case)


def binding(src, base, dest, drive, level, fine):
    with patch.object(prior, "CASES", CASES):
        original = prior.specification(src, CASE, drive, level, CORES, fine)
    d = dest / "checked"
    cfg = read(d / "coverage.json")
    binary = d / "qlk_repeat"
    fp = ROOT / "coursework/vendor/QuaLiKiz/src" / build.MODULE
    require(
        cfg["variant"] == "checked"
        and cfg["code"] == sha(Path(build.__file__))
        and cfg["source"] == sha(fp)
        and cfg["base"] == sha(base / "build.json")
        and cfg["binary"] == sha(binary)
        and cfg["copy"] == sha(d / "objects" / build.MODULE)
        and cfg["driver"] == sha(ROOT / "coursework/qlk_reference/src/qlk_repeat.f90")
        and original["driver"]
        == sha(base / "qlk_repeat")
        == read(base / "build.json")["binaries"]["qlk_repeat"],
        "Unexpected solver",
    )
    require(
        (d / "objects" / build.MODULE).read_text()
        == build.instrument(fp.read_text(), "checked"),
        "Stale patch",
    )
    return {
        **original,
        "protocol": sha(DOC),
        "original": original["driver"],
        "prior": original["solver"],
        "driver": cfg["binary"],
        "build": sha(d / "coverage.json"),
        "solver": sha(Path(__file__)),
    }


def verified(src, base, dest, drive, level, fine, truth):
    folder = prior.directory(dest, CASE, drive, level)
    spec = binding(src, base, dest, drive, level, fine)
    record = read(folder / "verified.json")
    require(
        record["setup"] == sha(folder / "setup.json")
        and record["done"] == sha(folder / "done.json"),
        "Different receipt",
    )
    series = cond.checked_series(src, folder, spec, fine, truth)
    t, y = np.array(record["power"]).T
    np.testing.assert_array_equal(t, [0, 21, 22, 22.5, 23, 23.5, 24, 25])
    np.testing.assert_allclose(
        y, 1.0e6 * np.interp(t, [START, END], [20.0, DRIVES[drive]]), rtol=1.0e-12
    )
    if series is not None:
        require(
            series["diagnostics"][:, 0].max() <= 1.0e-8
            and len(series["t"]) == level * 32 + 1,
            "Solver residual or count",
        )
    return series


def run(args):
    src = args.base.resolve()
    fine, truth = context(src, CASE)
    path = output(prior.directory(args.dest, CASE, args.drive, args.level))
    config = binding(src, args.build, args.dest, args.drive, args.level, fine)
    if (path / "verified.json").exists():
        verified(src, args.build, args.dest, args.drive, args.level, fine, truth)
        return
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import executable, prepare_driver
    from run_stage import isolated_torax

    args.power = 20
    args.cores = CORES
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    require_mpi(CORES)
    with (
        exclusive(path),
        TemporaryDirectory(dir=path) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        seal(path / "setup.json", config)
        require(not (path / "spectra").exists(), "Retain interrupted work")
        base = prepare_driver(Path(tmp), args, REF / "20MW")
        target = Path(tmp) / "qlk_reference/src/qlk_repeat"
        require(
            sha(target) == config["original"]
            and target.is_file()
            and not target.is_symlink()
            and target.stat().st_nlink == 1,
            "Driver must be a private copy",
        )
        executable(args.dest / "checked/qlk_repeat", target)
        require(sha(target) == config["driver"], "Checked binary missing")
        cfg = changed(change(base, CASE, 10.0, 5.0), args.drive)
        require(physical(cfg) == config["inputs"], "Different physical inputs")
        import advance_series as engine
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["circular-ramp"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        worker = engine.p.w = engine.Worker(CORES)
        sig = sha(path / "setup.json")
        try:
            with cond.resolution(args.level):
                local_refine.execute(
                    engine,
                    src / (CASE + "-2"),
                    worker,
                    cfg,
                    CASE,
                    START,
                    fine,
                    path,
                    sig,
                )
        finally:
            worker.close()
        record = {
            "power": check_drive(engine.step, args.drive),
            "setup": sig,
            "done": sha(path / "done.json"),
        }
        seal(path / "verified.json", record)
        result = verified(
            src, args.build, args.dest, args.drive, args.level, fine, truth
        )
        print(
            "Verified",
            CASE,
            args.drive,
            args.level,
            "complete",
            result is not None,
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "build", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("drive", choices=DRIVES)
    cli.add_argument("level", type=int, choices=LEVELS)
    run(cli.parse_args())
