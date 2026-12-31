"""Re-solve original full input scans at every output in reverse order with a fresh worker.

The original state must reconstruct the scan to tolerance. To distinguish numerical
solver repeatability from tiny changes in TORAX input calculations, the actual
Fortran call uses the original archived floating-point values, not the reconstruction.
It cannot change any training or evaluation target.
"""

from __future__ import annotations

import argparse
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
    seal,
    sha,
    table,
)
from multistep.protocol import TIMES, require

from .continue_ref import change
from .features import trusted_pair
from .local_refine import early
from .physical_data import ALL
from .probe_fortran import fluxes
from .regimes import physical


def compare(a, b):
    require(a.shape == b.shape == (3, 17), "Wrong flux axes")
    err = np.abs(a - b)
    rel = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    idx = np.unravel_index(err.argmax(), err.shape)
    return dict(
        exact=int((err == 0).sum()),
        total=err.size,
        max_abs=float(err.max()),
        max_rel=float(rel.max()),
        strict=bool(np.allclose(a, b, rtol=1e-6, atol=1e-7)),
        flagged=bool(rel.max() > 1e-4),
        channel=("ion", "electron", "particle")[idx[0]],
        face=idx[1] + 7,
        ion_rel=rel[0],
        electron_rel=rel[1],
        particle_rel=rel[2],
    )


def bind(engine, store):
    def exact(component, plan, ranks, verbose=False):
        supplied = plan["scan_dict"]
        raw = store["expected"]
        require(
            set(supplied) == set(raw) - {"mode", "elapsed", "efi_GB", "efe_GB", "pfe_GB"},
            "Input field drift",
        )
        gap = 0.0
        for key, proposed in supplied.items():
            v = raw[key]
            np.testing.assert_allclose(v[7:24], proposed[7:24], rtol=1e-8, atol=1e-9, err_msg=key)
            gap = max(gap, float(abs(v[7:24] - proposed[7:24]).max()))
            supplied[key] = v.copy()
        store["gap"] = gap
        engine.alg.realflux(component, plan, ranks, verbose)

    engine.rg.qtm.QualikizTransportModel._run_qualikiz = exact


def ranks_at(indices, initial, segments):
    """A checkpoint itself retains the spectrum of the worker that wrote it."""
    require(initial > 0 and indices and min(indices) >= 0, "Invalid original rank plan")
    counts = [initial] * len(indices)
    last = -1
    for segment in segments:
        point, ranks = segment["index"], segment["ranks"]
        require(point >= 0 and point >= last and ranks > 0, "Invalid change of worker")
        counts = [ranks if i > point else c for i, c in zip(indices, counts, strict=True)]
        last = point
    return counts


def rank_plan(src, record, times):
    from .resume_pool import verify

    indices = [record["anchors"][t]["index"] for t in times]
    cfg = record["setup"]
    changes = []
    if (src / "done.json").is_file():
        meta = read(src / "done.json")
        fp = src / "evolution.npz"
        require(
            meta["setup"] == sha(src / "setup.json") and meta["profiles"] == sha(fp),
            "Changed original trajectory",
        )
        data = load_arrays(fp)
        np.testing.assert_array_equal(data["spectrum"][: len(record["calls"])], record["calls"])
        changes = verify(src, data)
    elif (src / "allocations").exists():
        for path in (src / "allocations").glob("start_*.json"):
            require(read(path)["index"] >= max(indices), "Wait for the full restart ledger")
    return ranks_at(indices, cfg["cpu"], changes)


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    args.power = 20
    args.recorded_transport = args.recorded_flux = args.use_archived = False
    case, level = args.case, args.level
    label = f"{case}-{level}"
    src = args.reference / label
    record = early(src, args.stop)
    cfg = record["setup"]
    root = output(args.dest / label)
    times = [t for t in TIMES[::-1] if t <= args.stop]
    ranks = rank_plan(src, record, times)
    require(
        max(ranks) == args.cores and cfg["driver"] == sha(args.build / "qlk_repeat"),
        "Original build and ranks required",
    )
    with (
        exclusive(root),
        TemporaryDirectory(dir=root) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        plan = change(prepare_driver(Path(tmp), args, REF / "20MW"), case, 10.0, 5.0)
        require(physical(plan) == cfg["inputs"], "Physical setting mismatch")
        import advance_series as engine
        from absl import flags
        from torax import experimental
        from torax._src.internal_boundary_conditions import builder

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["repeat-scans"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        tc = rg.torax.ToraxConfig.from_dict(plan)
        step = experimental.make_step_fn(tc)
        step.runtime_params_provider(0.0)
        model = tc.transport.core_transport_models["qlknn"].build_transport_model()
        sig = root / "setup.json"
        seal(
            sig,
            dict(
                original=sha(src / "setup.json"),
                chain=record["chain"],
                order=list(map(int, times)),
                driver=cfg["driver"],
                cores=args.cores,
                ranks=ranks,
                code=sha(Path(__file__)),
            ),
        )
        if (root / "done.json").exists():
            require(
                read(root / "done.json")["setup"] == sha(sig)
                and sha(root / "scans.csv") == read(root / "done.json")["summary"],
                "Changed repeat",
            )
            return
        require(not (root / "spectra").exists(), "Use a fresh folder after an interrupted worker")
        engine.alg.outdir = output(root / "spectra")
        store = {}
        bind(engine, store)

        @rg.jax.jit
        def solve(state):
            runtime = step.runtime_params_provider(state.t)
            ibc = builder.build_internal_boundary_conditions(
                runtime_params=runtime,
                geo=state.geometry,
                core_profiles=state.core_profiles,
                pedestal_model_output=state.pedestal_output,
                internal_boundary_condition_model=step.solver.models.internal_boundary_condition_model,
                source_profiles=state.core_sources,
            )
            return model.call_implementation(
                runtime.transport.core_transport_model_params["qlknn"],
                runtime,
                state.geometry,
                state.core_profiles,
                ibc.get_two_point_face_mask(state.geometry),
                None,
            )[0]

        worker = None
        logs = []
        try:
            for j, (t, count) in enumerate(zip(times, ranks, strict=True), 1):
                if worker is None or worker.cores != count:
                    if worker is not None:
                        worker.close()
                    worker = engine.p.w = engine.Worker(count)
                    worker.count = j - 1
                engine.alg.cache.clear()
                entry = record["anchors"][t]
                s, _ = trusted_pair(
                    src / "blocks",
                    dict(index=entry["index"], name=entry["state_file"], sha256=entry["state"]),
                )
                require(float(s.t) == t, "Input time")
                num = record["calls"][entry["index"]]
                fp = src / "spectra" / f"call{num:05}.npz"
                store["expected"] = old = load_arrays(fp)
                rg.jax.block_until_ready(solve(s))
                rg.jax.effects_barrier()
                require(worker.count == j, "No independent spectrum")
                repeat = engine.alg.outdir / f"call{j:05}.npz"
                new = load_arrays(repeat)
                for key in set(old) - {"mode", "elapsed", "efi_GB", "efe_GB", "pfe_GB"}:
                    np.testing.assert_array_equal(new[key], old[key])
                row = compare(fluxes(old), fluxes(new))
                logs.append(
                    dict(
                        case=case,
                        level=level,
                        time_s=t,
                        ranks=count,
                        source_id=num,
                        repeat_id=j,
                        original=sha(fp),
                        replica=sha(repeat),
                        seconds=worker.elapsed,
                        gap=store["gap"],
                        **row,
                    )
                )
                table(root / "scans.csv", logs)
                print("REPLAY", label, t, row["exact"], row["max_abs"], row["max_rel"], flush=True)
        finally:
            if worker is not None:
                worker.close()
        seal(
            root / "done.json",
            dict(
                setup=sha(sig),
                summary=sha(root / "scans.csv"),
                count=len(logs),
                flagged=sum(r["flagged"] for r in logs),
                warnings=[p.name for p in sorted(engine.alg.outdir.glob("warn_*.txt"))],
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "build", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--case", choices=ALL, required=True)
    cli.add_argument("--level", type=int, choices=(1, 2), required=True)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--stop", type=int, choices=TIMES[1:], default=80)
    run(cli.parse_args())
