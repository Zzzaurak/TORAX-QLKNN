"""Neural closure advanced on the identical stabilized SBDF2 grids as the Fortran reference.

Run in a fresh process. Reuse the archived, hash-checked advance_series.one and all its
positivity, increment, ratio, residual and time checks. Never read future physical profiles.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from multistep.files import REF, exclusive, output, read, save_arrays, seal, sha, write
from multistep.protocol import TIMES, require

from .forecast import arguments, catalog_for, setup
from .regimes import time_grid
from .scenario import load_catalog, prepare, profiles


def implementation(work, joint):
    import jax
    from replay_reference import prepare_driver

    # prepare_driver stages the verified Python modules. The QLKNN closure is used below,
    # not the MPI launcher or any stored flux/transport providers.
    cli = SimpleNamespace(
        power=20, cores=1, recorded_transport=True, recorded_flux=False, use_archived=False
    )
    prepare_driver(work, cli, REF / "20MW")
    import advance_series as engine
    from absl import flags

    if not flags.FLAGS.is_parsed():
        flags.FLAGS(["check-closure"])
    engine.p.w = SimpleNamespace(count=0)
    engine.rg.jax.config.update("jax_disable_jit", False)

    @jax.jit
    def stepper(step, params, x, y, h):
        provider = joint.tq.provider_with_params(step.runtime_params_provider, params)
        return step(x, y, max_dt=h, runtime_params_overrides=provider)

    return engine, stepper


def run_grid(engine, fn, pair, level, label, dest, sig):
    stamp = dest / (label + ".json")
    raw = dest / (label + ".npz")
    log = dest / label / "step_data.jsonl"
    times = time_grid(level)
    if not stamp.exists():
        if log.exists():
            log.replace(log.with_suffix(f".old-{log.stat().st_mtime_ns}"))
        engine.root = output(log.parent)
        engine.fn = fn
        state = (*pair, None)
        data = [profiles(pair[0])]
        t0 = perf_counter()
        detail = dict(binding=sig, level=level, label=label)
        reason = None
        res = []
        for j, t in enumerate(times[1:], 1):
            try:
                state = engine.one(state, float(t), "network", label)
            except (ArithmeticError, RuntimeError) as err:
                reason = str(err)
                break
            r = state[3]
            data.append(profiles(state[0]))
            res.append(
                [max(r["res"]), max(r["stabilization"]), max(r["max_relative_increment"]), r["ratio"]]
            )
            if j == 1 or j % 500 == 0:
                print("SBDF", label, j, round(float(t), 6), round(perf_counter() - t0, 1), flush=True)
        seconds = perf_counter() - t0
        ts = times[: len(data)]
        targets = np.searchsorted(ts, TIMES[TIMES <= ts[-1]])
        np.testing.assert_array_equal(ts[targets], TIMES[: len(targets)])
        save_arrays(
            raw,
            internal_state=np.stack(data),
            internal_t=ts,
            targets=targets,
            diagnostics=np.array(res),
        )
        write(
            stamp,
            dict(
                **detail,
                complete=reason is None,
                error=reason,
                seconds=seconds,
                end_s=float(ts[-1]),
                accepted=len(data) - 1,
                log=sha(log) if log.exists() else None,
                data=sha(raw),
            ),
        )
    v = read(stamp)
    require(
        v["binding"] == sig and v["data"] == sha(raw) and (not v["log"] or v["log"] == sha(log)),
        "Changed SBDF result",
    )
    print(
        "GRID",
        label,
        v["end_s"],
        v["accepted"],
        round(v["seconds"], 1),
        str(v["error"])[:100],
        flush=True,
    )
    return sha(stamp)


def run(args):
    from qlk711.physics import session

    catalog = catalog_for(args)
    dest = output(args.dest)
    with exclusive(dest), session(dest, "cpu") as (o, net, env), TemporaryDirectory(dir=dest) as temp:
        params = load_catalog(net, catalog)
        engine, fn = implementation(Path(temp), o.j)
        sig = setup(
            catalog, args.cases, args.levels, env, dest, ("matched", "forecast", "scenario", "regimes")
        )
        proofs = {}
        cases = {}
        for case in args.cases:
            step, pair, info = prepare(case, args.reference / (case + "-2"), sbdf=True)
            engine.step = step
            seal(dest / (case + ".json"), dict(plan=sig, **info))
            cases[case] = sha(dest / (case + ".json"))
            for key, p in params.items():

                def single(x, y, h, step=step, p=p):
                    return fn(step, p, x, y, h)

                for level in args.levels:
                    label = case + "_" + key + "_" + str(level)
                    proofs[label] = run_grid(engine, single, pair, level, label, dest, cases[case])
        seal(dest / "complete.json", dict(plan=sig, cases=cases, files=proofs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument("--levels", nargs="+", type=int, choices=(1, 2, 4), default=(1, 2))
    run(cli.parse_args())
