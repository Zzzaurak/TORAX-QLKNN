"""Run additional matched closure substitutions under the exact prior build and state.

Always launch a separate process per (power, count, cell). This leaves the first
two levels and their committed code hashes untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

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
    verify_inputs,
)
from multistep.metrics import FIELDS, UNITS, volume_weights
from multistep.protocol import TEST, VAL, require
from qlk711.config import FEATURES
from qlk711.flux import get_block

from . import channels as c
from .channel_results import NAMES, assess, attribution
from .freeze import dense_table
from .local_refine import discrepancy
from .scenario import profiles

POWERS = (VAL, *TEST)
COUNTS = (256, 512, 1024)


def context(prior, mw, params):
    path = prior / f"{mw}MW" / "setup.json"
    meta = read(path)
    src = REF / f"{mw}MW"
    verify_inputs([src / "torax_states_2s.pkl", src / "reference_2s.npz"])
    require(
        meta["code"] == sha(Path(c.__file__))
        and meta["power"] == mw
        and meta["archive"] == sha(src / "torax_states_2s.pkl")
        and meta["params"] == sha(params)
        and meta["numpy"] == sha(ROOT / "qlk711/point.py")
        and (meta["chi"], meta["D"], meta["start"], meta["end"]) == (10.0, 5.0, 78, 80)
        and tuple(meta["cells"]) == c.CELLS
        and meta["counts"] == [64, 128],
        "Original closure experiment mismatch",
    )
    return meta, sha(path)


def binding(meta, proof):
    return {**meta, "counts": list(COUNTS), "prior": proof, "extension": sha(Path(__file__))}


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    args.use_archived = args.recorded_flux = args.recorded_transport = False
    meta, proof = context(args.prior, args.power, args.params)
    require(
        meta["driver"] == sha(args.build / "qlk_repeat") and meta["ranks"] == args.cores,
        "Use same driver and ranks",
    )
    src = REF / f"{args.power}MW"
    root = output(args.dest / f"{args.power}MW")
    with (
        exclusive(root),
        TemporaryDirectory(dir=root) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        cfg = prepare_driver(Path(tmp), args, src)
        import advance_series as engine
        from absl import flags
        from torax import experimental

        from qlk711.network import Network

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["fine-exchange"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        ref, weights, xx, yy = c.archive(args.old, args.params, src, args.power)
        net = Network()
        require(
            tuple(net.wrapper.inputs_and_ranges) == FEATURES
            and str(weights["digest"]) == meta["snapshot"],
            "Wrong frozen closure",
        )
        cfg["solver"].update(chi_pereverzev=meta["chi"], D_pereverzev=meta["D"])
        setup = root / "setup.json"
        seal(setup, binding(meta, proof))
        hook = c.Exchange(engine, net.wrapper, weights, xx, yy)
        hook.attach(rg.qtm.QualikizTransportModel)
        initial = engine.jaxify((ref["states"][39], ref["posts"][39]))
        require(float(initial[0].t) == c.START, "Wrong restart")
        expected = profiles(ref["states"][40])
        step = engine.step = experimental.make_step_fn(rg.torax.ToraxConfig.from_dict(cfg))
        step.runtime_params_provider(0.0)
        engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
        real = args.cell != "NN"
        worker = engine.p.w = engine.Worker(args.cores) if real else SimpleNamespace(count=0)
        try:
            c.trial(engine, hook, root, args.cell, args.count, initial, expected, sha(setup))
        finally:
            if real:
                worker.close()


def adjacent(a, b, rho, volume):
    np.testing.assert_allclose(volume, np.broadcast_to(volume[0], volume.shape), rtol=1e-11)
    require(len(b) == len(a) * 2 - 1 and a.shape[1:] == b.shape[1:] == (25, 3), "Unmatched refinement")
    np.testing.assert_array_equal(a[0], b[0])
    v = np.broadcast_to(volume[0], a.shape[:2])
    q = discrepancy(a, b[::2], v)
    diff = (a - b[::2]) / UNITS
    w = volume_weights(rho, volume)[-1]
    rmse = np.sqrt(np.sum((diff**2) * w[None, :, None], axis=1))
    peak = q.max()
    r = dict(
        passes=bool(peak < 0.01),
        peak=peak,
        when=np.linspace(c.START, c.STOP, len(a))[q.max(axis=1).argmax()],
    )
    for j, k in enumerate(NAMES):
        r[k + "_relative"] = q[:, j].max()
        r[k + "_end"] = rmse[-1, j]
        r[k + "_max"] = rmse[:, j].max()
    return r


def report(args):
    dest = output(args.report)
    levels = (64, 128) + tuple(n for n in COUNTS if n <= args.count)
    weights = load_arrays(args.params)
    proofs = {}
    rows, grids, effects, curves = [], [], [], []
    for mw in args.powers:
        meta, origin = context(args.prior, mw, args.params)
        stored = args.dest / f"{mw}MW" / "setup.json"
        require(read(stored) == binding(meta, origin), "Changed extension setup")
        target = load_arrays(REF / f"{mw}MW/reference_2s.npz")
        ref = np.stack([target[k] for k in FIELDS], axis=-1)
        x, y, _ = get_block(args.old / "data", mw)
        i = int(load_arrays(args.old / f"data/fine_{mw}.npz")["anchors"][-2])
        results = {}
        for k in c.CELLS:
            prev = None
            for n in levels:
                home = (args.prior if n <= 128 else args.dest) / f"{mw}MW"
                a, z = assess(
                    home,
                    k,
                    n,
                    sha(home / "setup.json"),
                    ref,
                    target["rho"],
                    target["volume_m3"],
                    x[i],
                    y[i],
                    weights,
                )
                proofs[f"{mw}_{k}_{n}"] = sha(home / f"{k}-{n}" / "done.json")
                rows.append(dict(mw=mw, **a))
                results[k, n] = a
                if z is not None:
                    j = np.argmin(abs(target["rho"] - 0.66))
                    for t, frame in zip(np.linspace(c.START, c.STOP, n + 1), z, strict=True):
                        curves.append(
                            dict(
                                mw=mw,
                                key=k,
                                n=n,
                                t=t,
                                ti=frame[j, 0],
                                te=frame[j, 1],
                                ne=frame[j, 2] / 1.0e19,
                            )
                        )
                if n > 64:
                    item = dict(
                        mw=mw, key=k, lower=n // 2, upper=n, complete=z is not None and prev is not None
                    )
                    if item["complete"]:
                        item.update(adjacent(prev, z, target["rho"], target["volume_m3"]))
                    grids.append(item)
                prev = z
        for n in levels:
            if not all(results[k, n]["complete"] for k in c.CELLS):
                continue
            for key in NAMES:
                for name in (key, key + "_mse", key + "_r066", key + "_bias"):
                    v = {k: results[k, n][name] for k in c.CELLS}
                    effects.append(dict(mw=mw, n=n, measure=name, **v, **attribution(v)))
    outputs = {}
    for name, values in [("endpoint", rows), ("grids", grids), ("effects", effects), ("r066", curves)]:
        if values:
            fp = dest / (name + ".csv")
            dense_table(fp, values)
            outputs[name] = sha(fp)
    seal(
        dest / "proof.json",
        dict(
            inputs=proofs,
            tables=outputs,
            code=sha(Path(__file__)),
            analysis=sha(ROOT / "four/channel_results.py"),
        ),
    )
    print("REVIEWED", len(rows), len(grids), sum(not r.get("passes", False) for r in grids))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "params", "prior", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--count", type=int, choices=COUNTS, default=256)
    cli.add_argument("--report", type=Path)
    cli.add_argument("--powers", type=int, choices=POWERS, nargs="+", default=POWERS)
    cli.add_argument("--power", type=int, choices=POWERS)
    cli.add_argument("--cell", choices=c.CELLS)
    cli.add_argument("--cores", type=int, default=17)
    cli.add_argument("--build", type=Path)
    args = cli.parse_args()
    if args.report is None:
        require(args.power and args.cell and args.build is not None, "Supply one intervention")
        run(args)
    else:
        report(args)
