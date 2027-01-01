"""Re-solve two fixed windows from the exact, committed level-2 physical history."""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import REF, ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import require

from . import local_refine
from .continue_ref import change
from .physical_data import EXTERNAL
from .probe_fortran import fluxes
from .regimes import physical, time_grid

CASES = ("control", *EXTERNAL)
STARTS = (22, 78)
FIELDS = ("ti", "te", "ne")


def grid(level):
    require(level in (4, 8, 16), "Unexpected diagnostic resolution")
    if level == 4:
        return time_grid(4)
    t = time_grid(4)
    split = level // 4
    return np.r_[(t[:-1, None] + np.diff(t)[:, None] * (np.arange(split) / split)).ravel(), t[-1]]


@contextmanager
def resolution(level):
    # Reuse the checked restart engine. Only its sequence of requested target
    # times is injected, and only inside this dedicated worker process.
    before = local_refine.time_grid

    def for_worker(request):
        require(request == 4, "Expected a diagnostic grid request")
        return grid(level)

    local_refine.time_grid = for_worker
    try:
        yield
    finally:
        local_refine.time_grid = before


def key(case, start, level):
    require(case in CASES and start in STARTS and level in (4, 8, 16), "Unplanned horizon")
    return f"{case}-{start}-{level}"


def targets(reference, case, start):
    source = reference / f"{case}-2"
    fine = local_refine.early(source, start + 2)
    mask = fine["t"] >= start
    rho = np.array(read(source / "geometry.json")["rho"])
    v = fine["v"][mask]
    w = volume_weights(rho, np.broadcast_to(v[-1], (41, 25)))[0]
    return fine, dict(t=fine["t"][mask], y=fine["y"][mask], volume=v, weight=w, rho=rho)


def binding(reference, case, start, level, cores, driver, fine):
    home = reference / f"{case}-2"
    return dict(
        code=sha(Path(__file__)),
        engine=sha(Path(local_refine.__file__)),
        case=case,
        start=start,
        end=start + 2,
        fine=fine["chain"],
        restart=fine["anchors"][start]["state"],
        level=level,
        cores=cores,
        driver=driver,
        transition=sha(home / "transition.json"),
    )


def verify(reference, folder, case, start, level, fine, truth):
    path = folder / key(case, start, level)
    setup = read(path / "setup.json")
    expected = binding(reference, case, start, level, setup["cores"], fine["setup"]["driver"], fine)
    return checked_series(reference, path, expected, fine, truth)


def checked_series(reference, path, expected, fine, truth):
    """Check the actual trajectory and spectra against the specific experiment manifest."""
    case, start, level = expected["case"], expected["start"], expected["level"]
    meta = read(path / "done.json")
    require(
        read(path / "setup.json") == expected
        and meta["setup"] == sha(path / "setup.json")
        and meta["series"] == sha(path / "series.npz")
        and meta["logs"] == sha(path / "status/step_data.jsonl"),
        "Case or diagnostic ledger mismatch",
    )
    z = load_arrays(path / "series.npz")
    times = grid(level)
    window = times[(times >= start) & (times <= start + 2)]
    np.testing.assert_array_equal(z["t"], window[: len(z["t"])])
    np.testing.assert_array_equal(z["y"][0], truth["y"][0])
    for j, (name, digest) in enumerate(sorted(meta["calls"].items())):
        fp = path / "spectra" / name
        require(name == f"call{j + 1:05}.npz" and sha(fp) == digest, "Changed spectrum")
        v = load_arrays(fp)
        fluxes(v)
        if j < len(z["t"]):
            states = z["y"][j] / UNITS
            faces = np.stack([v[k][7:24] for k in ("Ti0", "Te", "ne")], axis=-1)
            np.testing.assert_allclose(faces, (states[6:23] + states[7:24]) / 2, rtol=1e-9, atol=1e-10)
    if not meta["complete"]:
        return None
    first = read(path / "first.json")
    require(
        first["restart"] == fine["anchors"][start]["state"]
        and max(first["rel"]) <= 1e-4
        and first["spectrum"] == fine["calls"][fine["anchors"][start]["index"]],
        "Wrong starting flux",
    )
    source = reference / f"{case}-2" / "spectra" / ("call%05d.npz" % first["spectrum"])
    x = fluxes(load_arrays(source))
    y = fluxes(load_arrays(path / "spectra/call00001.npz"))
    rel = np.linalg.norm(y - x, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
    np.testing.assert_allclose(rel, first["rel"], atol=1e-14)
    require(
        len(window) == len(meta["calls"]) == len(z["t"])
        and z["diagnostics"].shape == (len(window) - 1, 3),
        "Incomplete diagnostic",
    )
    require(
        np.isfinite(z["y"]).all()
        and np.all(z["y"] > 0)
        and np.isfinite(z["diagnostics"]).all()
        and z["diagnostics"][:, 1].max() <= 0.25,
        "Nonphysical diagnostic",
    )
    np.testing.assert_allclose(truth["t"], z["t"][:: level // 2], rtol=0, atol=1e-10)
    return z


def endpoint(estimate, reference, weight):
    require(estimate.shape == reference.shape == (25, 3) and weight.shape == (25,), "Endpoint shape")
    require(
        np.all(weight >= 0) and np.isclose(weight.sum(), 1.0) and (weight > 0).sum() == 16,
        "Volume mask",
    )
    return np.sqrt(weight @ (((estimate - reference) / UNITS) ** 2))


def refinement(a, b, truth):
    """Return all-common-node relative stability, separately from the endpoint RMSE."""
    np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(a["y"][0], b["y"][0])
    # Compare only on a mesh with constant prescribed cell volumes.
    np.testing.assert_allclose(
        truth["volume"], np.broadcast_to(truth["volume"][-1], truth["volume"].shape), rtol=1e-12
    )
    vol = np.broadcast_to(truth["volume"][-1], a["y"].shape[:2])
    err = local_refine.discrepancy(a["y"], b["y"][::2], vol)
    goal = endpoint(a["y"][-1], b["y"][-1], truth["weight"])
    out = dict(
        passed=bool(err.max() < 0.01),
        peak=float(err.max()),
        when=float(a["t"][err.max(axis=1).argmax()]),
        at_end=float(err[-1].max()),
        n=len(err),
    )
    for j, k in enumerate(FIELDS):
        out["peak_" + k] = float(err[:, j].max())
        out["end_" + k] = float(goal[j])
    return out


def assess(reference, folder, case, start, level):
    root = folder / key(case, start, level)
    fine, truth = targets(reference, case, start)
    z = verify(reference, folder, case, start, level, fine, truth)
    prev = truth if level == 4 else verify(reference, folder, case, start, level // 2, fine, truth)
    done = read(root / "done.json")
    row = dict(
        case=case,
        start=start,
        end=start + 2,
        level=level,
        complete=z is not None,
        reason=done["reason"],
        calls=len(done["calls"]),
        warnings=len(done["warnings"]),
        done=sha(root / "done.json"),
    )
    if z is not None and prev is not None:
        row.update(refinement(prev, z, truth))
        row.update(
            restart_flux=max(read(root / "first.json")["rel"]),
            peak_residual=float(z["diagnostics"][:, 0].max()),
        )
    seal(root / "assessment.json", row)
    return row


def run(args):
    case, start, level = args.case, args.start, args.level
    root = output(args.dest / key(case, start, level))
    fine, _ = targets(args.base, case, start)
    if level > 4:
        prev = assess(args.base, args.dest, case, start, level // 2)
        require(not prev.get("passed", False), "Higher level only for a flagged pair")
    setup = binding(args.base, case, start, level, args.cores, fine["setup"]["driver"], fine)
    execute_checked(args, root, fine, setup)


def execute_checked(args, root, fine, setup):
    """Run the same SBDF2 restart kernel for fixed and first-flagged intervals."""
    case, start, level = setup["case"], setup["start"], setup["level"]
    home = args.base / f"{case}-2"
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    args.power = 20
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    driver = sha(args.build / "qlk_repeat")
    require(
        driver == fine["setup"]["driver"] == setup["driver"]
        and args.cores == setup["cores"]
        and setup["restart"] == fine["anchors"][start]["state"],
        "Wrong solver, ranks, or restart",
    )
    with (
        exclusive(root),
        TemporaryDirectory(dir=root) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        fp = root / "setup.json"
        seal(fp, setup)
        if (root / "done.json").exists():
            return
        require(not (root / "spectra").exists(), "Preserve interrupted workers separately")
        cfg = prepare_driver(Path(tmp), args, REF / "20MW")
        config = change(cfg, case, 10.0, 5.0)
        require(physical(config) == fine["setup"]["inputs"], "Changed physical inputs")
        import advance_series as engine
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["conditional"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        worker = engine.p.w = engine.Worker(args.cores)
        try:
            with resolution(level):
                local_refine.execute(engine, home, worker, config, case, start, fine, root, sha(fp))
        finally:
            worker.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "build", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--case", choices=CASES, required=True)
    cli.add_argument("--start", type=int, choices=STARTS, required=True)
    cli.add_argument("--level", type=int, default=4, choices=(4, 8, 16))
    cli.add_argument("--cores", type=int, required=True)
    args = cli.parse_args()
    run(args)
    print("CHECK", assess(args.base, args.dest, args.case, args.start, args.level), flush=True)
