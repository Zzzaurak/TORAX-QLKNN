"""Short physical stability checks from archived 20 MW training restarts.

Independent restarts with no BDF history. Both solvers start from the same physical
state, with only stabilization and the number of steps varying. Keep trial failures.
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
    save_arrays,
    seal,
    sha,
    verify_inputs,
    write,
)
from multistep.protocol import TIMES

from .probe_fortran import fluxes
from .scenario import profiles


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    dest = output(args.dest)
    args.power = 20
    args.use_archived = args.recorded_transport = args.recorded_flux = False
    src = REF / "20MW"
    restart = src / "torax_states_2s.pkl"
    grid = src / "physical_fluxes.npz"
    verify_inputs([restart, grid, src / "provenance.json", src / "configuration.json"])
    with (
        exclusive(dest),
        TemporaryDirectory(dir=dest) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        config = prepare_driver(Path(tmp), args, src)
        import advance_series as engine
        from absl import flags
        from torax import experimental

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["short-physical-replay"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        z = load_arrays(grid)
        with restart.open("rb") as f:
            ref = pickle.load(f)
        p = engine.p.w = engine.Worker(args.cores)
        engine.alg.outdir = output(dest / "spectra")
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        seal(
            dest / "setup.json",
            dict(
                source=sha(Path(__file__)),
                archive=sha(restart),
                k=sha(args.build / "qlk_repeat"),
                ranks=args.cores,
                start=args.start,
                settings=args.variants,
            ),
        )

        @rg.jax.jit
        def attempt(step, x, y, h):
            return step(x, y, max_dt=h)

        t0 = args.start
        i = t0 // 2
        start = engine.jaxify((ref["states"][i], ref["posts"][i]))
        target = profiles(ref["states"][i + 1])
        w = np.diff(start[0].geometry.volume_face)[:, None]
        timer = perf_counter()
        try:
            for spec in args.variants:
                chi, d, count = map(int, spec.split("-"))
                folder = output(dest / spec)
                engine.root = folder
                config["solver"].update(chi_pereverzev=float(chi), D_pereverzev=float(d))
                step = experimental.make_step_fn(rg.torax.ToraxConfig.from_dict(config))
                step.runtime_params_provider(0.0)
                engine.step = step
                engine.fn = lambda x, y, h: attempt(step, x, y, h)
                current = (*start, None)
                times = np.linspace(t0, t0 + 2, count + 1)
                data = [profiles(start[0])]
                res = []
                failure = None
                for j, t in enumerate(times[1:], 1):
                    try:
                        current = engine.one(current, float(t), "check", spec)
                    except (ArithmeticError, RuntimeError) as exc:
                        failure = str(exc)
                        break
                    data.append(profiles(current[0]))
                    res.append(
                        [
                            max(current[3]["res"]),
                            max(current[3]["stabilization"]),
                            max(current[3]["max_relative_increment"]),
                        ]
                    )
                    if j == 1:
                        actual = fluxes(load_arrays(engine.alg.outdir / "call00001.npz"))
                        expect = z["half_flux_GB"][np.searchsorted(z["half_t_s"], t0)]
                        print("FIRST", spec, float(np.max(abs(actual - expect))), flush=True)
                        np.testing.assert_allclose(actual, expect, rtol=1e-6, atol=1e-7)
                    if j == 1 or j % 4 == 0:
                        print("TRIAL", spec, j, float(t), p.count, round(p.elapsed, 3), flush=True)
                file = folder / "physics.npz"
                save_arrays(
                    file,
                    t_s=times[: len(data)],
                    prediction=np.stack(data),
                    target=target,
                    diagnostics=np.array(res),
                )
                diff = (
                    None
                    if failure
                    else np.sqrt(
                        (w * (data[-1] - target) ** 2).sum(axis=0) / (w * target**2).sum(axis=0)
                    ).tolist()
                )
                write(
                    folder / "done.json",
                    dict(
                        complete=failure is None,
                        failure=failure,
                        t0=t0,
                        relative=diff,
                        calls=p.count,
                        source=sha(dest / "setup.json"),
                        data=sha(file),
                    ),
                )
                print("PHYSICS", spec, t0, diff, round(perf_counter() - timer, 1), failure, flush=True)
        finally:
            p.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--start", type=int, choices=list(TIMES[:-1]), default=26)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--variants", nargs="+", default=("10-5-32", "30-15-32", "10-5-64"))
    run(cli.parse_args())
