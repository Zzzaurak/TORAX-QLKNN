"""Measure 17-face full-contour work and independently verify spectra on 20 MW restarts."""

from __future__ import annotations

import argparse
import pickle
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
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.protocol import TIMES, require


def fluxes(z):
    require(int(z["mode"]) == 1, "Full contours required")
    mask = (z["rho"] > 0.25) & (z["rho"] <= 0.95)
    flux = np.stack([z["efi_GB"][:, 0], z["efe_GB"], z["pfe_GB"]])[:, mask]
    require(flux.shape == (3, 17) and np.isfinite(flux).all(), "Invalid flux array")
    return flux


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    dest = output(args.dest)
    args.power = 20
    args.use_archived = args.recorded_flux = args.recorded_transport = False
    src = REF / "20MW"
    frames = src / "torax_states_2s.pkl"
    grid = src / "physical_fluxes.npz"
    verify_inputs([frames, grid, src / "provenance.json", src / "configuration.json"])
    saved = load_arrays(grid)
    with (
        exclusive(dest),
        TemporaryDirectory(dir=dest) as temp,
        isolated_torax(Path(temp), trainable=False),
    ):
        config = prepare_driver(Path(temp), args, src)
        import advance_series as engine
        from absl import flags
        from torax import experimental
        from torax._src.internal_boundary_conditions import builder

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["validate-20MW"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        with frames.open("rb") as f:
            restart = pickle.load(f)
        tc = rg.torax.ToraxConfig.from_dict(config)
        step = experimental.make_step_fn(tc)
        step.runtime_params_provider(0.0)
        model = tc.transport.core_transport_models["qlknn"].build_transport_model()
        work = engine.p.w = engine.Worker(args.cores)
        engine.alg.outdir = output(dest / "spectra")
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux

        @rg.jax.jit
        def recompute(s):
            rp = step.runtime_params_provider(s.t)
            ibc = builder.build_internal_boundary_conditions(
                runtime_params=rp,
                geo=s.geometry,
                core_profiles=s.core_profiles,
                pedestal_model_output=s.pedestal_output,
                internal_boundary_condition_model=step.solver.models.internal_boundary_condition_model,
                source_profiles=s.core_sources,
            )
            mask = ibc.get_two_point_face_mask(s.geometry)
            return model.call_implementation(
                rp.transport.core_transport_model_params["qlknn"],
                rp,
                s.geometry,
                s.core_profiles,
                mask,
                None,
            )[0]

        items = []
        try:
            for i in args.indices:
                t = TIMES[i]
                s = restart["states"][i]
                before = work.count
                rg.jax.block_until_ready(recompute(s))
                rg.jax.effects_barrier()
                require(
                    float(s.t) == t and work.count == before + 1, "Expect one physical call per restart"
                )
                file = dest / "spectra" / f"call{work.count:05}.npz"
                calc = fluxes(load_arrays(file))
                pos = int(np.searchsorted(saved["half_t_s"], t))
                require(saved["half_t_s"][pos] == t, "Missing original flux")
                true = saved["half_flux_GB"][pos]
                rel = float(np.linalg.norm(calc - true) / max(np.linalg.norm(true), 1e-15))
                err = float(np.max(np.abs(calc - true)))
                items.append(
                    dict(
                        time_s=int(t),
                        seconds=work.elapsed,
                        relative=rel,
                        max_abs=err,
                        saved=sha(file),
                        warnings=work.output.count(b"maxM"),
                    )
                )
                table(dest / "probe.csv", items)
                print("REEVAL", int(t), work.elapsed, rel, err, flush=True)
        finally:
            work.close()
        seal(
            dest / "done.json",
            dict(
                driver=sha(args.build / "qlk_repeat"),
                profiles=sha(frames),
                fluxes=sha(grid),
                ranks=args.cores,
                table=sha(dest / "probe.csv"),
                n=len(items),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--indices", type=int, nargs="+", default=list(range(41)))
    run(cli.parse_args())
