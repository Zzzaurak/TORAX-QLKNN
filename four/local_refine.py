"""Conditional temporal refinement for the first flagged 2 s interval of an actual case.

The incoming state and full multistep history are taken from the fine trajectory.
These runs are diagnostic only, never written back to the free 80 s trajectory.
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
    write,
)
from multistep.protocol import require

from .continue_ref import change
from .physical_data import ALL, FIELDS, check_input
from .probe_fortran import fluxes
from .regimes import physical, time_grid
from .scenario import profiles


def early(source, stop):
    cfg = check_input(source)
    times = time_grid(cfg["level"])
    end = int(np.searchsorted(times, stop))
    require(times[end] == stop, "Non-node stop")
    init = read(source / "transition.json")
    prefix = read(source / "prefix.json")
    require(
        init["original"] == sha(source / "prefix.json")
        and init["implementation"] == sha(ROOT / "four/continue_ref.py")
        and init["since"] == prefix["stop"] == 2.0
        and init["after"] == dict(chi=10.0, D=5.0),
        "Invalid numerical branch",
    )
    head = sha(source / "setup.json")
    ys = []
    volumes = []
    calls = []
    count = 0
    ledger = {}
    for file in sorted((source / "blocks").glob("block_*.json")):
        info = read(file)
        j = info["index"]
        fp = file.with_suffix(".npz")
        count += info["records"]
        require(
            info["parent"] == head
            and info["data"] == sha(fp)
            and j == count - 1
            and info["t"] == times[j],
            "Corrupt block",
        )
        head = sha(file)
        if j == prefix["index"]:
            require(prefix["last"] == head, "Altered integration prefix")
        v = load_arrays(fp)
        np.testing.assert_array_equal(v["t_s"], times[count - info["records"] : count])
        ys.append(np.stack([v[k] for k in FIELDS], axis=-1))
        volumes.append(v["volume_m3"])
        calls.extend(v["spectrum"].tolist())
        if times[j] % 2 == 0:
            ledger[int(times[j])] = info
        if j >= end:
            break
    require(count == end + 1 and stop in ledger, "Committed interval unavailable")
    return dict(
        t=times[:count],
        y=np.concatenate(ys),
        v=np.concatenate(volumes),
        calls=calls,
        anchors=ledger,
        chain=head,
        setup=cfg,
    )


def discrepancy(a, b, v):
    require(a.shape == b.shape == (*v.shape, 3), "Unpaired comparisons")
    return np.sqrt(np.sum(v[..., None] * (a - b) ** 2, axis=1) / np.sum(v[..., None] * b**2, axis=1))


def locate(base, case, stop):
    a, b = [early(base / f"{case}-{lv}", stop) for lv in (1, 2)]
    np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1e-9)
    np.testing.assert_allclose(a["v"], b["v"][::2], rtol=1e-12)
    err = discrepancy(a["y"], b["y"][::2], a["v"])
    index = np.flatnonzero(err.max(axis=1) >= 0.01)
    if not len(index):
        return None
    at = float(a["t"][index[0]])
    start = max(0, int(2 * np.ceil(at / 2)) - 2)
    return dict(when=at, start=start, end=start + 2, coarse=a, fine=b)


def execute(engine, home, worker, inputs, case, start, fine, root, sig):
    from torax import experimental

    rg = engine.rg
    setup = fine["anchors"][start]
    restart = home / "blocks" / setup["state_file"]
    require(
        restart.name == f"state_{setup['index']:05}.pkl" and sha(restart) == setup["state"],
        "Unbound restart file",
    )
    with restart.open("rb") as stream:
        raw = pickle.load(stream)
    state = (*engine.jaxify(raw[:2]), raw[2])
    require(
        float(state[0].t) == start and state[2] is not None and float(state[2][-1]) > 0,
        "Missing SBDF history",
    )
    np.testing.assert_array_equal(profiles(state[0]), fine["y"][setup["index"]])
    step = engine.step = experimental.make_step_fn(rg.torax.ToraxConfig.from_dict(inputs))
    step.runtime_params_provider(0.0)
    engine.fn = rg.jax.jit(lambda x, y, h: step(x, y, max_dt=h))
    engine.root = output(root / "status")
    engine.alg.outdir = output(root / "spectra")
    seq = time_grid(4)
    times = seq[(seq >= start) & (seq <= start + 2)]
    fields = [profiles(state[0])]
    info = []
    reason = None
    elapsed = perf_counter()
    for k, t in enumerate(times[1:], 1):
        try:
            state = engine.one(state, float(t), "conditional", case)
        except (ArithmeticError, RuntimeError) as e:
            if "callback" in str(e).lower():
                raise
            reason = str(e)
            break
        fields.append(profiles(state[0]))
        r = state[3]
        require(worker.count == k + 1, "Unexpected spectrum sequence")
        info.append([max(r["res"]), max(r["max_relative_increment"]), r["ratio"]])
        if k == 1:
            actual = fluxes(load_arrays(engine.alg.outdir / "call00001.npz"))
            call = fine["calls"][setup["index"]]
            expected = fluxes(load_arrays(home / "spectra" / f"call{call:05}.npz"))
            gap = np.linalg.norm(actual - expected, axis=1) / np.maximum(
                np.linalg.norm(expected, axis=1), 1e-12
            )
            require(gap.max() <= 1e-4, "Inconsistent restart flux")
            seal(
                root / "first.json",
                dict(
                    restart=setup["state"],
                    spectrum=call,
                    rel=gap.tolist(),
                    abs=float(abs(actual - expected).max()),
                ),
            )
        if k == 1 or k % 8 == 0:
            print(
                "QUARTER",
                case,
                start,
                k,
                len(times) - 1,
                float(t),
                round(perf_counter() - elapsed, 1),
                flush=True,
            )
    fp = root / "series.npz"
    save_arrays(fp, t=times[: len(fields)], y=np.stack(fields), diagnostics=np.array(info))
    spectra = {f.name: sha(f) for f in sorted(engine.alg.outdir.glob("call*.npz"))}
    if reason is None:
        require(len(spectra) == len(times), "Missing physical calls")
    seal(
        root / "done.json",
        dict(
            setup=sig,
            calls=spectra,
            complete=reason is None,
            reason=reason,
            series=sha(fp),
            logs=sha(root / "status/step_data.jsonl"),
            warnings=[p.name for p in engine.alg.outdir.glob("warn_*.txt")],
        ),
    )
    print("CHECKED", case, start, len(spectra), reason, flush=True)


def assess(base, root):
    meta = read(root / "setup.json")
    done = read(root / "done.json")
    require(
        meta["code"] == sha(Path(__file__))
        and done["setup"] == sha(root / "setup.json")
        and done["series"] == sha(root / "series.npz")
        and done["logs"] == sha(root / "status/step_data.jsonl"),
        "Modified interval result",
    )
    case = meta["case"]
    start = meta["start"]
    first = locate(base, case, start + 2)
    require(
        first is not None
        and first["start"] == start
        and first["coarse"]["chain"] == meta["coarse"]
        and first["fine"]["chain"] == meta["fine"],
        "Mismatched diagnostic checkpoint",
    )
    record = dict(
        case=case,
        start=start,
        end=start + 2,
        first=first["when"],
        complete=done["complete"],
        failure=done["reason"],
    )
    z = load_arrays(root / "series.npz")
    for j, (name, digest) in enumerate(sorted(done["calls"].items())):
        path = root / "spectra" / name
        require(sha(path) == digest, "Spectral mismatch")
        v = load_arrays(path)
        fluxes(v)
        if j < len(z["t"]):
            actual = np.stack([v[k][7:24] for k in ("Ti0", "Te", "ne")], axis=-1)
            y = z["y"][j] / np.array([1.0, 1.0, 1e19])
            np.testing.assert_allclose(actual, (y[6:23] + y[7:24]) / 2, rtol=1e-9, atol=1e-10)
    if done["complete"]:
        a, b = first["coarse"], first["fine"]
        k = a["t"] >= start
        j = b["t"] >= start
        np.testing.assert_allclose(b["t"][j], z["t"][::2], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(b["y"][j][0], z["y"][0])
        ref = read(root / "first.json")
        require(
            ref["restart"] == b["anchors"][start]["state"] and len(done["calls"]) == len(z["t"]),
            "Unmatched inputs",
        )
        record.update(
            flux_relative=max(ref["rel"]),
            n=len(z["t"]) - 1,
            calls=len(done["calls"]),
            warnings=len(done["warnings"]),
        )
        for label, times, diff in (
            ("whole12", a["t"][k], discrepancy(a["y"][k], b["y"][j][::2], a["v"][k])),
            ("local24", b["t"][j], discrepancy(b["y"][j], z["y"][::2], b["v"][j])),
        ):
            record.update(
                {
                    label + "_peak": float(diff.max()),
                    label + "_at": float(times[diff.max(axis=1).argmax()]),
                    label + "_end": float(diff[-1].max()),
                    label + "_te": float(diff[:, 1].max()),
                }
            )
    write(root / "assessment.json", dict(**record, done=sha(root / "done.json")))
    print("LOCAL", record, flush=True)


def run(args):
    start = args.start
    case = args.case
    first = locate(args.base, case, start + 2)
    require(
        first and first["start"] == start and start >= 2,
        "Only run the first flagged post-start interval",
    )
    a, b = first["coarse"], first["fine"]
    home = args.base / f"{case}-2"
    root = output(args.dest / f"{case}-{start}")
    if (root / "done.json").exists():
        assess(args.base, root)
        return
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    require_mpi(args.cores)
    require(not (root / "spectra").exists(), "Use a fresh output for interrupted intervals")
    args.power = 20
    args.recorded_flux = args.recorded_transport = args.use_archived = False
    with (
        exclusive(root),
        TemporaryDirectory(dir=root) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        cfg = prepare_driver(Path(tmp), args, REF / "20MW")
        tr = read(home / "transition.json")["after"]
        config = change(cfg, case, tr["chi"], tr["D"])
        require(physical(config) == b["setup"]["inputs"] == a["setup"]["inputs"], "Physical change")
        import advance_series as engine
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["local-refinement"])
        rg = engine.rg
        rg.jax.config.update("jax_disable_jit", False)
        rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
        fp = root / "setup.json"
        seal(
            fp,
            dict(
                code=sha(Path(__file__)),
                case=case,
                start=start,
                end=start + 2,
                coarse=a["chain"],
                fine=b["chain"],
                level=4,
                cores=args.cores,
                driver=sha(args.build / "qlk_repeat"),
                transition=sha(home / "transition.json"),
            ),
        )
        worker = engine.p.w = engine.Worker(args.cores)
        try:
            execute(engine, home, worker, config, case, start, b, root, sha(fp))
        finally:
            worker.close()
    assess(args.base, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "build", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--case", choices=ALL, required=True)
    cli.add_argument("--start", type=int, choices=range(2, 80, 2), required=True)
    cli.add_argument("--cores", type=int, required=True)
    args = cli.parse_args()
    run(args)
