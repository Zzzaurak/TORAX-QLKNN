"""Two-second conditional predictions with frozen models, separate from full forecasts.

Only the incoming physical pair is read. The end of each window remains unseen at
prediction time. Production and smoke-test horizons use distinct result folders.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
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

from . import local_head
from .boundary import patch
from .conditional import CASES, STARTS
from .features import trusted_pair
from .local_refine import early
from .scenario import archived, load_catalog, prepare, profiles, selected

CAPS = (2.0, 0.125, 0.03125)
GROUPS = ("old", "head", "locked", "extra")
LIMIT = 256


def catalogue(old, base, group):
    if group == "old":
        return archived(old)
    if group == "head":
        folder = base / "local_head"
        records = local_head.restore(old, folder)
        require(
            read(folder / "lock.json")["choices"]["primary"] == "krtail01", "Expected validation lock"
        )
        return {k: (folder, records[k]) for k in ("kr0", "krtail01")}
    if group == "locked":
        return selected(base, ("reference", "primary"))
    require(group == "extra", "Unknown group")
    src = base / "transfer_test"
    file = src / "catalog.json"
    lock = read(src / "lock.json")
    require(sha(file) == lock["snapshots"] and len(lock["keys"]) == 30, "Incomplete expansion")
    return {k: ((src / rec["folder"]).resolve(), rec["snapshot"]) for k, rec in read(file).items()}


def forecast(joint):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles as on_device

    @jax.jit
    def solve(step, p, initial, end, cap):
        provider = joint.tq.provider_with_params(step.runtime_params_provider, p)
        low = provider.numerics.T_min_eV
        revert = bool(provider.time_step_calculator.allow_backtracking)

        def active(inputs):
            (s, _), i, failed, *_ = inputs
            return (s.t < end - 1e-8) & (i < LIMIT) & (~failed)

        def advance(inputs):
            pair, i, _, values, records = inputs
            t = pair[0].t
            h = jnp.minimum(cap, end - t)
            state, post = step(*pair, max_dt=h, runtime_params_overrides=provider)
            r = state.solver_numeric_outputs
            x = on_device(state)
            failed = joint.step_function.has_any_step_error(state, post, low, revert)
            failed = (
                failed
                | (r.solver_error_state != 0)
                | (state.t <= t)
                | (state.t > t + h + 1e-8)
                | (~jnp.isfinite(x).all())
                | (x.min() <= 0)
            )
            rec = jnp.stack(
                [t, state.t, h, r.inner_solver_iterations, r.outer_solver_iterations, r.sawtooth_crash]
            )
            return (state, post), i + 1, failed, values.at[i].set(x), records.at[i].set(rec)

        record = (
            initial,
            jnp.int32(0),
            jnp.bool_(False),
            jnp.zeros((LIMIT, 25, 3)),
            jnp.zeros((LIMIT, 6)),
        )
        _, i, bad, x, r = jax.lax.while_loop(active, advance, record)
        return i, bad, x, r

    return solve


def label(case, start, model, cap):
    return f"{case}_{start}_{model}_c{CAPS.index(cap)}"


def verify(stamp, record):
    if not record["complete"]:
        return None
    path = stamp.with_suffix(".npz")
    require(record["data"] == sha(path), "Forecast digest")
    z = load_arrays(path)
    t, n, cap = record["start"], record["calls"], record["cap"]
    y, r = z["y"], z["records"]
    require(
        y.shape == (n, 25, 3)
        and r.shape == (n, 6)
        and n > 0
        and np.isfinite(y).all()
        and y.min() > 0
        and np.isfinite(r).all(),
        "Invalid trajectory",
    )
    np.testing.assert_allclose([r[0, 0], r[-1, 1]], [t, t + 2], atol=1e-8, rtol=0)
    np.testing.assert_allclose(r[1:, 0], r[:-1, 1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(r[:, 2], np.minimum(t + 2 - r[:, 0], cap), atol=1e-9, rtol=0)
    require(np.all((r[:, 1] > r[:, 0]) & (r[:, 1] - r[:, 0] <= r[:, 2] + 1e-8)), "Step exceeded bound")
    return y[-1]


def predict(root, solve, step, p, pair, case, start, model, cap, sig):
    import jax

    name = label(case, start, model, cap)
    stamp = root / (name + ".json")
    fixed = dict(case=case, start=start, model=model, cap=cap, inputs=sig)
    if not stamp.exists():
        before = perf_counter()
        n, failed, x, r = jax.device_get(solve(step, p, pair, np.float64(start + 2), np.float64(cap)))
        seconds = perf_counter() - before
        n = int(n)
        valid = bool(n and not failed and abs(float(r[n - 1, 1]) - (start + 2)) < 1e-8)
        path = stamp.with_suffix(".npz")
        save_arrays(path, y=x[:n], records=r[:n])
        write(
            stamp,
            dict(**fixed, complete=valid, calls=n, seconds=seconds, data=sha(path), bad=bool(failed)),
        )
    rec = read(stamp)
    require(
        all(rec[k] == v for k, v in fixed.items()) and sha(stamp.with_suffix(".npz")) == rec["data"],
        "Stale forecast",
    )
    verify(stamp, rec)
    print("PRED", name, rec["complete"], rec["calls"], round(rec["seconds"], 2), flush=True)
    return sha(stamp)


def run(args):
    import jax

    from qlk711.physics import session

    dest = output(args.dest / args.group)
    catalog = catalogue(args.old, args.base, args.group)
    starts = (2,) if args.pilot else STARTS
    with exclusive(dest), session(dest, args.backend) as (o, net, env):
        if args.group == "head":
            p = local_head.fixed(args.old)
            models = {k: local_head.params(f, p, s) for k, (f, s) in catalog.items()}
        else:
            models = load_catalog(net, catalog)
        sources = {
            name: sha(ROOT / "four" / (name + ".py"))
            for name in (
                "conditional",
                "conditional_nn",
                "scenario",
                "local_refine",
                "boundary",
                "local_head",
                "features",
            )
        }
        seal(
            dest / "setup.json",
            dict(
                group=args.group,
                env=env,
                caps=CAPS,
                starts=starts,
                cases=args.cases,
                models={k: v[1] for k, v in catalog.items()},
                sources=sources,
            ),
        )
        done = {}
        entries = {}
        with local_head.attached(net) if args.group == "head" else nullcontext():
            solve = forecast(o.j)
            for case in args.cases:
                src = args.reference / f"{case}-2"
                with patch() if case == "boundary" else nullcontext():
                    step, _, meta = prepare(case, src)
                for t in starts:
                    series = early(src, t)
                    entry = series["anchors"][t]
                    pair = trusted_pair(
                        src / "blocks",
                        dict(index=entry["index"], name=entry["state_file"], sha256=entry["state"]),
                    )
                    require(float(pair[0].t) == t, "Wrong restart")
                    np.testing.assert_array_equal(profiles(pair[0]), series["y"][-1])
                    pair = jax.tree.map(jax.numpy.asarray, pair)
                    key = f"{case}_{t}"
                    fp = dest / (key + ".json")
                    seal(
                        fp,
                        dict(
                            plan=sha(dest / "setup.json"),
                            case=case,
                            start=t,
                            chain=series["chain"],
                            state=entry["state"],
                            solver=meta["solver"],
                            time_step=meta["dt"],
                        ),
                    )
                    sig = entries[key] = sha(fp)
                    for model, p in models.items():
                        for cap in CAPS:
                            tag = label(case, t, model, cap)
                            done[tag] = predict(dest, solve, step, p, pair, case, t, model, cap, sig)
        seal(dest / "complete.json", dict(plan=sha(dest / "setup.json"), starts=entries, records=done))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "base", "reference", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--group", choices=GROUPS, required=True)
    cli.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="cpu")
    cli.add_argument("--pilot", action="store_true")
    run(cli.parse_args())
