"""Factorial 78-to-80 s closure interventions in the actual SBDF2 solver.

At every evolving state, use the old 7_11 or a new Fortran call for the two
heat fluxes together, independently of the choice for the particle flux.
No time lookup, retrieval of future fluxes, or splicing of evolved profiles.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import replace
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
    verify_inputs,
)
from multistep.protocol import TEST, VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.point import predict

from .probe_fortran import fluxes
from .scenario import archived, profiles

CELLS = ("NN", "FF", "NF", "FN")
START = 78
STOP = 80


def exchange(key, neural, physical):
    """Inputs are both (17,3) and ordered Qi, Qe, particle."""
    require(key in CELLS and neural.shape == (17, 3) and np.isfinite(neural).all(), "Closure request")
    if key == "NN":
        return neural
    require(physical.shape == neural.shape and np.isfinite(physical).all(), "Missing physical fluxes")
    select = np.array([key[0], key[0], key[1]]) == "F"
    return np.where(select, physical, neural)


def archive(old, params, src, mw):
    from qlk711.flux import get_block

    start = src / "torax_states_2s.pkl"
    verify_inputs(
        [start, src / "physical_fluxes.npz", src / "configuration.json", src / "provenance.json"]
    )
    x, y, _ = get_block(old / "data", mw)
    idx = int(load_arrays(old / f"data/fine_{mw}.npz")["anchors"][START // 2])
    weights = load_arrays(params)
    f, snap = archived(old)["original"]
    expected = load_arrays(f / snap["file"])
    require(
        sha(f / snap["file"]) == str(weights["digest"]) == snap["sha256"]
        and str(weights["base"]) == MODEL_SHA,
        "Historical model mismatch",
    )
    for k in expected:
        if k.startswith("Dense_"):
            np.testing.assert_array_equal(expected[k], weights[k])
    with start.open("rb") as inp:
        ref = pickle.load(inp)
    require(ref["power_MW"] == mw and ref["complete"] and ref["verified"], "Short interval data")
    return ref, weights, x[idx], y[idx]


class Exchange:
    def __init__(self, engine, model, weights, reference_x, reference_y):
        self.engine = engine
        self.model = model
        self.weights = weights
        self.check = (reference_x, reference_y)
        self.calls = []
        self.key = None
        self.prepared = None

    def attach(self, klass):
        store = self

        def dispatch(component, plan, n_processes, verbose=False):
            inside = plan["scan_dict"]["rho"]
            np.testing.assert_array_equal(
                np.flatnonzero((inside > 0.25) & (inside <= 0.95)), np.arange(7, 24)
            )
            store.prepared = None
            if store.key == "NN":
                return
            alg = store.engine.alg
            raw = plan["scan_dict"]
            columns = sorted(raw)
            current = np.stack([raw[k][7:24] for k in columns])
            alg.realflux(component, plan, n_processes, verbose)
            idx = [columns.index(k) for k in ("Te", "Ti0", "q")]
            for i, (x, _) in reversed(alg.cache.items()):
                if np.array_equal(x[idx], current[idx]) and np.allclose(
                    x, current, rtol=1e-13, atol=2e-12
                ):
                    store.prepared = i
                    break
            require(store.prepared is not None, "Unidentified physical evaluation")

        def extract(component, qualikiz_inputs, transport, geo, core_profiles, two_point_mask):
            import jax.numpy as jnp

            k = store.key
            active = qualikiz_inputs
            inputs = replace(active, x=active.x * active.epsilon[-1] / (1 / 3))
            vector = np.asarray(store.model.get_model_inputs_from_qualikiz_inputs(inputs))[7:24]
            nf = predict(store.weights, vector)[1]
            q = None
            if k != "NN":
                path = store.engine.alg.outdir / f"call{store.prepared:05}.npz"
                q = fluxes(load_arrays(path)).T
                # Make sure the in-memory association agrees with the actual driver output.
                root = Path(component._runpath) / "output"
                check = np.stack(
                    [
                        np.loadtxt(root / "efi_GB.dat")[:, 0],
                        np.loadtxt(root / "efe_GB.dat"),
                        np.loadtxt(root / "pfe_GB.dat"),
                    ],
                    axis=-1,
                )
                np.testing.assert_array_equal(q, check[7:24])
            if not store.calls:
                np.testing.assert_allclose(vector, store.check[0], rtol=1e-8, atol=1e-9)
                if q is not None:
                    truth = store.check[1]
                    rel = np.linalg.norm(q - truth, axis=0) / np.maximum(
                        np.linalg.norm(truth, axis=0), 1e-12
                    )
                    print(
                        "PHYSICAL INITIAL",
                        k,
                        rel.tolist(),
                        float(abs(q - truth).max()),
                        np.allclose(q, truth, rtol=1e-6, atol=1e-7),
                        flush=True,
                    )
                    require(float(rel.max()) <= 1e-4, "Excessive channel discrepancy")
            total = exchange(k, nf, q)
            store.calls.append(dict(spectrum=store.prepared or 0, x=vector, network=nf, total=total))
            full = np.zeros((3, 26))
            full[:, 7:24] = total.T
            qi, qe, pfe = map(jnp.asarray, full)
            return component._make_transport_coeffs(
                qi=qi,
                qe=qe,
                pfe=pfe,
                qualikiz_inputs=active,
                transport=transport,
                geo=geo,
                core_profiles=core_profiles,
                two_point_mask=two_point_mask,
            )

        klass._run_qualikiz = dispatch
        klass._extract_run_data = extract


def trial(engine, hook, root, key, n, initial, expected, setup):
    t = perf_counter()
    label = f"{key}-{n}"
    folder = output(root / label)
    stamp = folder / "done.json"
    if stamp.exists():
        require(read(stamp)["setup"] == setup, "Prior interval settings changed")
        return
    require(not (folder / "spectra").exists(), "Use a new trial folder for unfinished attempts")
    engine.alg.outdir = output(folder / "spectra")
    engine.root = folder
    engine.alg.cache.clear()
    hook.calls.clear()
    hook.key = key
    first = engine.p.w.count
    current = (*initial, None)
    grid = np.linspace(START, STOP, n + 1)
    fields = [profiles(initial[0])]
    checks = []
    failure = None
    for i, t1 in enumerate(grid[1:], 1):
        before = len(hook.calls)
        try:
            current = engine.one(current, float(t1), "exchange", label)
        except (ArithmeticError, RuntimeError) as exc:
            if "callback" in str(exc).lower() or not hook.calls:
                raise
            failure = str(exc)
            break
        row = current[3]
        fields.append(profiles(current[0]))
        checks.append(
            [before, len(hook.calls), max(row["res"]), max(row["max_relative_increment"]), row["ratio"]]
        )
        if i == 1 or i % 8 == 0:
            print(
                "ADVANCE",
                label,
                i,
                t1,
                len(hook.calls),
                engine.p.w.count - first,
                round(perf_counter() - t, 1),
                flush=True,
            )
    require(len(hook.calls) > 0, "Closure was never called")
    arrays = {k: np.stack([v[k] for v in hook.calls]) for k in hook.calls[0]}
    fp = folder / "states.npz"
    save_arrays(
        fp,
        t=grid[: len(fields)],
        prediction=np.stack(fields),
        target=expected,
        checks=np.asarray(checks).reshape(-1, 5),
        **arrays,
    )
    seen = sorted(set(int(i) for i in arrays["spectrum"]) - {0})
    ledger = {p.name: sha(p) for p in sorted(engine.alg.outdir.glob("call*.npz"))}
    require(len(seen) == len(ledger) == engine.p.w.count - first, "Unexpected physical calls")
    seal(
        stamp,
        dict(
            setup=setup,
            key=key,
            steps=n,
            complete=failure is None,
            failure=failure,
            elapsed=perf_counter() - t,
            profiles=sha(fp),
            driver_calls=ledger,
            warnings=[v.name for v in sorted(engine.alg.outdir.glob("warn_*.txt"))],
            log=sha(folder / "step_data.jsonl"),
        ),
    )
    print(
        "FINISH",
        engine.power,
        label,
        len(fields),
        len(ledger),
        round(perf_counter() - t, 1),
        failure,
        flush=True,
    )


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from types import SimpleNamespace

    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    args.use_archived = args.recorded_flux = args.recorded_transport = False
    src = REF / f"{args.power}MW"
    dest = output(args.dest / f"{args.power}MW")
    with (
        exclusive(dest),
        TemporaryDirectory(dir=dest) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        cfg = prepare_driver(Path(tmp), args, src)
        import advance_series as engine
        from absl import flags
        from torax import experimental

        from qlk711.network import Network

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["closure-test"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        ref, weights, xx, yy = archive(args.old, args.params, src, args.power)
        net = Network()
        require(tuple(net.wrapper.inputs_and_ranges) == FEATURES, "QLKNN input order")
        cfg["solver"].update(chi_pereverzev=10.0, D_pereverzev=5.0)
        setup = dest / "setup.json"
        seal(
            setup,
            dict(
                start=START,
                end=STOP,
                power=args.power,
                counts=(64, 128),
                cells=CELLS,
                chi=10.0,
                D=5.0,
                archive=sha(src / "torax_states_2s.pkl"),
                params=sha(args.params),
                snapshot=str(weights["digest"]),
                driver=sha(args.build / "qlk_repeat"),
                ranks=args.cores,
                code=sha(Path(__file__)),
                numpy=sha(ROOT / "qlk711/point.py"),
            ),
        )
        hook = Exchange(engine, net.wrapper, weights, xx, yy)
        hook.attach(rg.qtm.QualikizTransportModel)
        initial = engine.jaxify((ref["states"][39], ref["posts"][39]))
        require(float(initial[0].t) == START, "Wrong initial time")
        expected = profiles(ref["states"][40])
        step = engine.step = experimental.make_step_fn(rg.torax.ToraxConfig.from_dict(cfg))
        step.runtime_params_provider(0.0)
        engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
        real = any(k != "NN" for k in args.cells)
        worker = engine.p.w = engine.Worker(args.cores) if real else SimpleNamespace(count=0)
        try:
            for n in args.counts:
                for key in args.cells:
                    trial(engine, hook, dest, key, n, initial, expected, sha(setup))
        finally:
            if real:
                worker.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "params", "build", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--power", type=int, choices=(VAL, *TEST), required=True)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--counts", type=int, nargs="+", choices=(64, 128), default=(64, 128))
    cli.add_argument("--cells", nargs="+", choices=CELLS, default=CELLS)
    run(cli.parse_args())
