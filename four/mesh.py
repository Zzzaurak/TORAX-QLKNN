"""Low-cost SBDF2 grid/stabilizer sensitivity experiment on the frozen 20 MW training case.

Execute the checked solver in a compiled scan. The ordered history I/O advances its
own cursor per call, in place of the Python time loop. Verify every output against the
independently computed one-step replay at the original stabilization.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from multistep.files import (
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.protocol import TIMES, require

from .matched import implementation
from .metrics import detail, original
from .regimes import time_grid
from .scenario import archived, load_catalog, parameters, prepare, profiles


def compiler(joint, engine):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles as y

    history = [None]

    def push(x, v, f, h):
        old = history[0]
        values = tuple(np.asarray(z).copy() for z in (x, v, f, h))
        history[0] = values
        if old is None:
            return (*values[:-1], np.array(0.0, dtype=np.float64))
        return old

    engine.b.push_history = push

    @jax.jit
    def cycle(step, p, pair, times):
        provider = joint.tq.provider_with_params(step.runtime_params_provider, p)

        def body(source, stop):
            x, ps = step(*source, max_dt=stop - source[0].t, runtime_params_overrides=provider)
            bad = joint.step_function.has_any_step_error(
                x,
                ps,
                provider.numerics.T_min_eV,
                bool(provider.time_step_calculator.allow_backtracking),
            )
            return (x, ps), (x.t, y(x), bad, x.core_profiles.poloidal_flux.q_face.min())

        return jax.lax.scan(body, pair, times)

    def simulate(step, p, start, grid):
        before = perf_counter()
        history[0] = None
        engine.b.metrics.clear()
        outs = []
        state = start
        for i in range(1, len(grid), 1024):
            ts = grid[i : i + 1024]
            state, v = cycle(step, p, state, jnp.asarray(ts))
            outs.append(jax.device_get(v))
            jax.effects_barrier()
        require(len(engine.b.metrics) == len(grid) - 1, "Inconsistent history")
        t, fields, bad, q = [np.concatenate(a) for a in zip(*outs, strict=True)]
        failed = np.flatnonzero(bad | (~np.isfinite(q)) | (q <= 0))
        if len(failed):
            raise ArithmeticError(f"TORAX step failure at {float(t[failed[0]])}")
        np.testing.assert_allclose(t, grid[1:], rtol=0, atol=1e-9)
        u = np.concatenate((profiles(start[0])[None], fields))
        residual, stabil, ratios = map(np.array, zip(*engine.b.metrics, strict=True))
        require(
            np.max(residual) < 1e-8 and np.max(ratios) < 2.1 and u.min() > 0, "Failed physics checks"
        )
        return u, dict(
            residual=float(residual.max()),
            seconds=perf_counter() - before,
            peak=float(stabil.max()),
            jump=float(np.max(abs(u[1:] / u[:-1] - 1))),
        )

    return simulate


def make_step(case, chi, d):
    import torax
    from torax import experimental

    cfg = parameters(case, True)
    cfg["solver"].update(chi_pereverzev=float(chi), D_pereverzev=float(d))
    step = experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
    rp = step.runtime_params_provider(0.0)
    require(rp.solver.chi_pereverzev == chi and rp.solver.D_pereverzev == d, "Stabilization mismatch")
    return step


def run(args):
    from qlk711.physics import session

    case = args.case
    dest = output(args.dest)
    cat = archived(args.old)
    with exclusive(dest), session(dest, "cpu") as (o, net, env), TemporaryDirectory(dir=dest) as work:
        engine, _ = implementation(Path(work), o.j)
        rollout = compiler(o.j, engine)
        p = load_catalog(net, cat)["original"]
        default, pair, info = prepare(case, args.reference / (case + "-2"), True)
        seal(
            dest / "setup.json",
            dict(weight=cat["original"][1], env=env, scenario=info, code=sha(Path(__file__))),
        )
        for chi, d in zip(args.chi, args.diffusion, strict=True):
            step = default if (chi, d) == (30, 15) else make_step(case, chi, d)
            for level in args.levels:
                grid = (
                    time_grid(level)
                    if level != 0
                    else load_arrays(REF / "20MW/fine_all_steps.npz")["t_s"]
                )
                label = f"c{chi}_d{d}_l{level}"
                stamp = dest / (label + ".json")
                if not stamp.exists():
                    print("START", case, label, flush=True)
                    started = perf_counter()
                    try:
                        u, meta = rollout(step, p, pair, grid)
                    except (ValueError, ArithmeticError) as exc:
                        write(
                            stamp,
                            dict(
                                seconds=perf_counter() - started,
                                failure=str(exc),
                                setup=sha(dest / "setup.json"),
                            ),
                        )
                        print("FAILED", label, str(exc), flush=True)
                        continue
                    idx = np.searchsorted(grid, TIMES)
                    np.testing.assert_array_equal(grid[idx], TIMES)
                    fp = dest / (label + ".npz")
                    if (chi, d) == (30, 15) and level in (1, 2):
                        match = args.matched / f"{case}_original_{level}.npz"
                        original_states = load_arrays(match)["internal_state"]
                        meta["relative_delta"] = float(np.max(abs(u / original_states - 1)))
                        np.testing.assert_allclose(u, original_states, rtol=1e-8, atol=1e-10)
                    if case == "control":
                        meta.update(detail(original(20, u[idx])))
                    save_arrays(fp, internal_t=grid, internal_state=u, targets=idx)
                    write(stamp, dict(**meta, data=sha(fp), setup=sha(dest / "setup.json")))
                r = read(stamp)
                print(
                    "MESH",
                    label,
                    r["seconds"],
                    r.get("te_keV"),
                    r.get("ne_1e19_m3"),
                    r.get("jump", r.get("failure")),
                    r.get("relative_delta"),
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "reference", "matched", "dest"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--case", default="control")
    cli.add_argument("--chi", type=int, nargs="+", default=[30])
    cli.add_argument("--diffusion", type=int, nargs="+", default=[15])
    cli.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    run(cli.parse_args())
