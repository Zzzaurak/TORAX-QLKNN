"""New 80 s SBDF2 runs using the archived physical model and a locally rebuilt Fortran driver.

Run once per case and time mesh. Only the 20 MW input files and engine source
are needed. Each accepted physical state, including t=0, has a new spectrum.
Continue from a completed block only in a trusted run directory.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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
    writer,
)
from multistep.protocol import require

from .regimes import CASES, physical, settings, time_grid

FIELDS = ("T_i_keV", "T_e_keV", "n_e_m3", "psi_Wb", "q_face", "volume_m3")


def commit(folder, state, frame, history, number, slots, parent):
    """Publish a block only after state, grid, and solve diagnostics are durable."""
    import jax

    data = folder / f"block_{number:05}.npz"
    end = folder / f"state_{number:05}.pkl"
    vals = {k: np.stack([row[k] for row in slots]) for k in slots[0]}
    save_arrays(data, **vals)
    with writer(end) as stream:
        pickle.dump(jax.device_get((state, frame, history)), stream, protocol=5)
    stamp = data.with_suffix(".json")
    seal(
        stamp,
        dict(
            parent=parent,
            state=sha(end),
            data=sha(data),
            index=number,
            t=float(state.t),
            records=len(slots),
            state_file=end.name,
        ),
    )
    return sha(stamp)


def recover(folder, signature, times):
    parent = signature
    resume = None
    index = -1
    for file in sorted(folder.glob("block_*.json")):
        q = read(file)
        resume = folder / q["state_file"]
        index += q["records"]
        require(
            q["index"] == index and q["parent"] == parent and q["t"] == times[index],
            "Broken restart sequence",
        )
        require(
            sha(resume) == q["state"] and sha(file.with_suffix(".npz")) == q["data"],
            "Restart block changed",
        )
        parent = sha(file)
    return resume, index, parent


def run_cli(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax
    from verify import verify_manifest

    require(__debug__ and args.cores > 0, "Run with assertions and a positive rank count")
    require_mpi(args.cores)
    verify_manifest()
    args.power = 20
    args.recorded_transport = args.recorded_flux = args.use_archived = False
    root = output(args.dest)
    times = time_grid(args.level)
    with exclusive(root), TemporaryDirectory(dir=root, prefix=".live-") as temporary:
        work = Path(temporary)
        with isolated_torax(work, trainable=False):
            config = settings(prepare_driver(work, args, REF / "20MW"), args.case)
            import advance_series as engine
            from absl import flags

            if not flags.FLAGS.is_parsed():
                flags.FLAGS(["new-regime"])
            rg = engine.rg
            rg.jax.config.update("jax_disable_jit", False)
            tc = rg.torax.ToraxConfig.from_dict(config)
            engine.root = output(root / "status")
            store = output(root / "spectra")
            engine.alg.outdir = store
            inputs = physical(config)
            binary = args.build / "qlk_repeat"
            plan = dict(
                inputs=inputs,
                case=args.case,
                level=args.level,
                count=len(times),
                grid=time_grid(args.level).tolist(),
                source=sha(Path(__file__)),
                regimes=sha(Path(__file__).with_name("regimes.py")),
                driver=sha(binary),
                build=sha(args.build / "build.json"),
                modules=read(args.build / "build.json")["revision"],
                reference={
                    name: sha(work / "qlk_reference/src" / (name + ".py"))
                    for name in ("worker", "sbdf", "base", "compare_verified", "advance_series")
                },
                implementation="TORAX with stabilized variable-step IMEX BDF2 and QuaLiKiz 2.8.7, full contour",
                cpu=args.cores,
                t_start=0,
                t_end=80,
                version=rg.torax.__version__ if hasattr(rg.torax, "__version__") else "2.0.0",
            )
            seal(root / "setup.json", plan)
            signature = sha(root / "setup.json")
            if (root / "done.json").is_file():
                require(read(root / "done.json")["setup"] == signature, "Reused a different run")
                return
            engine.p.w = engine.Worker(args.cores)
            prior = sorted(store.glob("call*.npz"))
            if prior:
                engine.p.w.count = max(int(p.stem[4:]) for p in prior)
            rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
            try:
                propagate(root, engine, tc, times, signature, args)
            finally:
                engine.p.w.close()


def measure(state, stamp, idx, spectrum):
    from replay_reference import snapshot

    out = dict(zip(FIELDS[:-1], snapshot(state), strict=True))
    volume = np.diff(np.asarray(state.geometry.volume_face))
    require(np.isfinite(volume).all() and np.min(volume) > 0, "Invalid volume")
    require(all(np.isfinite(v).all() for v in out.values()), "Nonfinite state")
    val = {} if stamp is None else stamp
    out.update(
        volume_m3=volume,
        t_s=float(state.t),
        index=idx,
        spectrum=spectrum,
        dt=float(val.get("h", 0.0)),
        residual=max(val.get("res", [0.0])),
        largest_increment=max(val.get("max_relative_increment", [0.0])),
        stabilization=max(val.get("stabilization", [0.0])),
    )
    return out


def propagate(root, engine, tc, times, signature, args):
    rg = engine.rg
    start = perf_counter()
    folder = output(root / "blocks")
    init, post, step = rg.prepare_simulation(tc)
    engine.step = step
    engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
    snap = engine.p.w
    first = measure(init, None, 0, snap.count)
    require(len(first["T_e_keV"]) == 25 and first["t_s"] == 0.0, "Bad initial profile")
    seal(
        root / "geometry.json",
        dict(
            rho=np.asarray(init.geometry.rho_norm).tolist(),
            rho_face=np.asarray(init.geometry.rho_face_norm).tolist(),
        ),
    )
    prior, i, parent = recover(folder, signature, times)
    if prior is None:
        i = 0
        parent = commit(folder, init, post, None, 0, [first], signature)
        state = (init, post, None)
    else:
        with prior.open("rb") as h:
            state = pickle.load(h)
        require(float(state[0].t) == times[i], "Bad restart time")
        state = (*engine.jaxify(state[:2]), state[2])
    print("START", args.case, args.level, "index", i, "of", len(times) - 1, "t", times[i], flush=True)
    buffer = []
    for j in range(i + 1, len(times)):
        target = float(times[j])
        state = engine.one(state, target, "independent", args.case)
        rec = state[3]
        require(snap.count > rec["qlk_begin"], "No new spectrum for a distinct time")
        buffer.append(measure(state[0], rec, j, snap.count))
        if j == 1 or j % args.block == 0 or target % 2 == 0:
            parent = commit(folder, *state[:3], j, buffer, parent)
            buffer.clear()
            print(
                "STEP",
                args.case,
                args.level,
                j,
                round(target, 6),
                "elapsed",
                round(perf_counter() - start, 2),
                "calls",
                snap.count,
                "last",
                round(snap.elapsed, 3),
                "residual",
                max(rec["res"]),
                "axis",
                rec["axis"],
                flush=True,
            )
        if args.stop is not None and j >= args.stop:
            if buffer:
                commit(folder, *state[:3], j, buffer, parent)
            print("Stopped at requested checkpoint", j)
            return
    arrays = assemble(folder, times, signature)
    file = root / "evolution.npz"
    save_arrays(file, **arrays)
    seal(
        root / "done.json",
        dict(
            setup=signature,
            profiles=sha(file),
            last=parent,
            count=len(times),
            full=True,
            calls=snap.count,
            warnings=len(list((root / "spectra").glob("warn*.txt"))),
            peak_residual=float(arrays["residual"].max()),
        ),
    )
    print("REFERENCE COMPLETE", args.case, args.level, len(times), flush=True)


def assemble(folder, times, signature):
    _, i, _ = recover(folder, signature, times)
    require(i == len(times) - 1, "Incomplete integration")
    data = [load_arrays(f.with_suffix(".npz")) for f in sorted(folder.glob("block_*.json"))]
    result = {k: np.concatenate([q[k] for q in data]) for k in data[0]}
    np.testing.assert_allclose(result["t_s"], times, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(result["index"], np.arange(len(times)))
    require(
        np.all(np.diff(result["spectrum"]) > 0) and np.max(result["residual"]) <= 1.0e-8,
        "Incomplete spectra",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("--level", type=int, choices=(1, 2, 4), default=1)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--build", type=Path, required=True)
    cli.add_argument("--block", type=int, default=16)
    cli.add_argument("--stop", type=int)
    run_cli(cli.parse_args())
