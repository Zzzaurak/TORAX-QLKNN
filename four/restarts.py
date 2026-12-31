"""Tail conditional forecasts. A physical restart is not a deployable forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import TEST, VAL, require

from .design import SAMPLERS, SEEDS, Arm
from .freeze import dense_table, read_lock, snapshot
from .metrics import original
from .scenario import archived, load_catalog, selected

STARTS = (60, 68, 70, 72, 74, 76, 78)
LIMIT = 128
KEYS = ("ti", "te", "ne")


def decompose(prediction, restarted, target, weight, rho):
    """Bilinear identity for one scored output, not a causal attribution."""
    a = (prediction - restarted) / UNITS
    b = (restarted - target) / UNITS
    full = (prediction - target) / UNITS
    require(full.shape == a.shape == b.shape == (len(weight), 3), "Incompatible profiles")
    np.testing.assert_allclose(weight.sum(), 1.0, rtol=1e-12)
    require(np.all(weight >= 0), "Negative volume")
    direct = weight @ (full * full)
    carry = weight @ (a * a)
    local = weight @ (b * b)
    cross = 2.0 * (weight @ (a * b))
    np.testing.assert_allclose(carry + local + cross, direct, rtol=1e-10, atol=1e-14)
    i = np.argmin(abs(rho - 0.66))
    ans = {}
    for j, k in enumerate(KEYS):
        ans.update(
            {
                k + "_free": np.sqrt(direct[j]),
                k + "_reset": np.sqrt(local[j]),
                k + "_previous": np.sqrt(carry[j]),
                k + "_cross": cross[j],
                k + "_free_bias": weight @ full[:, j],
                k + "_reset_bias": weight @ b[:, j],
                k + "_free_r066": full[i, j],
                k + "_reset_r066": b[i, j],
            }
        )
    return ans


def kernel(sim):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles

    @jax.jit
    def advance(p, mw, initial, end, cap):
        provider = sim.joint.power_provider(sim.base, p, mw)

        def active(v):
            pair, i, bad, _, _, _ = v
            return (pair[0].t < end - 1e-8) & (i < LIMIT) & (~bad)

        def step(v):
            pair, i, _, inner, outer, crashes = v
            h = jnp.minimum(end - pair[0].t, cap)
            s, post = sim.step(*pair, max_dt=h, runtime_params_overrides=provider)
            r = s.solver_numeric_outputs
            bad = sim.joint.step_function.has_any_step_error(
                s,
                post,
                provider.numerics.T_min_eV,
                bool(provider.time_step_calculator.allow_backtracking),
            )
            state = profiles(s)
            bad = (
                bad
                | (r.solver_error_state != 0)
                | (s.t <= pair[0].t)
                | (s.t > end + 1e-8)
                | (~jnp.isfinite(state).all())
                | (state.min() <= 0)
            )
            return (
                (s, post),
                i + 1,
                bad,
                inner + r.inner_solver_iterations.astype(jnp.int64),
                outer + r.outer_solver_iterations.astype(jnp.int64),
                crashes + r.sawtooth_crash.astype(int),
            )

        pair, i, bad, u, v, k = jax.lax.while_loop(
            active, step, (initial, 0, jnp.bool_(False), 0, 0, 0)
        )
        return pair, profiles(pair[0]), jnp.array([i, u, v, k, bad, pair[0].t])

    return advance


def catalog(root, base):
    from .evaluate import row_key

    if base is None:
        cat = {k: v for k, v in archived(root).items() if k != "base"}
        return cat, {k: root / "test/resolved" / (v[1]["sha256"] + "_") for k, v in cat.items()}, None
    lock, sig = read_lock(base)
    models = selected(base, ("primary",))
    paths = {}
    for i, seed in enumerate(SEEDS):
        for k in (*SAMPLERS, "primary"):
            name = k + str(i)
            setting = lock["choices"]["primary"] if k == "primary" else (k, "mean", 120)
            a, b, n = setting
            if k != "primary":
                models[name] = snapshot(base, lock, Arm(a, b, seed), n)
            paths[name] = base / "evaluation" / row_key(a, b, n, seed)
    return models, paths, sig


def repeat(advance, folder, spec, key, params, mw, start_pairs, truth, w, rho, previous, setup):
    proof = folder / f"{key}_{mw}.json"
    matrix = proof.with_suffix(".npz")
    if not proof.exists():
        evidence = []
        estimates = {}
        for start in (0, *STARTS):
            for cap in (2.0,) if not start else (2.0, 0.125):
                pair = start_pairs[start]
                tag = f"t{start}_{'main' if cap == 2.0 else 'fine'}"
                values = []
                for t in range(start + 2, 81, 2):
                    pair, y, rec = advance(
                        params,
                        np.float64(mw),
                        pair,
                        np.float64(t),
                        np.float64(0.125 if t == 2 else cap),
                    )
                    n, inner, outer, crash, bad, end = np.asarray(rec)
                    require(
                        0 < n <= LIMIT and not bad and abs(end - t) < 1e-8, "Invalid restart advance"
                    )
                    values.append(np.asarray(y))
                    evidence.append(
                        dict(
                            start=start,
                            cap=cap,
                            end=t,
                            tag=tag,
                            count=int(n),
                            inner=int(inner),
                            outer=int(outer),
                            crashes=int(crash),
                        )
                    )
                estimates[tag] = np.stack(values)
        save_arrays(matrix, **estimates)
        seal(
            proof,
            dict(setup=setup, weight=spec["sha256"], power=mw, history=evidence, arrays=sha(matrix)),
        )
    info = read(proof)
    require(
        info["setup"] == setup
        and info["weight"] == spec["sha256"]
        and info["arrays"] == sha(matrix)
        and info["power"] == mw,
        "Stale restart",
    )
    predictions = load_arrays(matrix)
    full = predictions["t0_main"]
    require(full.shape == (40, 25, 3), "Missing frames")
    gap = {}
    if previous is not None:
        stored = load_arrays(previous)["prediction"]
        require(stored.shape == truth.shape, "Incomplete original forecast")
        diff = abs((stored[1:] - full) / UNITS)
        gap = dict(
            original=sha(previous), replay_max=float(diff.max()), replay_ne=float(diff[:, :, 2].max())
        )
    rows = []
    for line in info["history"]:
        first, end = line["start"], line["end"]
        reset = predictions[line["tag"]][(end - first) // 2 - 1]
        scores = decompose(full[end // 2 - 1], reset, truth[end // 2], w[end // 2], rho)
        rows.append(dict(model=key, mw=mw, **line, **scores, **gap))
    return rows, sha(proof)


def run(root, dest, base):
    import jax
    import jax.numpy as jnp

    from multistep.solver import reference_values
    from qlk711.physics import Physics, session

    cat, paths, sig = catalog(root, base)
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        sim = Physics(o, net, dt=2.0)
        advance = kernel(sim)
        params = load_catalog(net, cat)
        seal(
            dest / "setup.json",
            dict(
                lock=sig,
                models={k: v[1]["sha256"] for k, v in cat.items()},
                env=env,
                starts=STARTS,
                code=sha(Path(__file__)),
            ),
        )
        setup = sha(dest / "setup.json")
        folder = output(dest / "paths")
        receipts = {}
        rows = []
        for mw in (VAL, *TEST):
            ref = sim.validation if mw == VAL else sim.test_reference(mw)
            truth = reference_values(ref)
            grid = original(mw, truth)
            w = volume_weights(grid.rho, grid.volume_m3)
            start_pairs = {
                t: jax.tree.map(jnp.asarray, (ref["states"][t // 2], ref["posts"][t // 2]))
                for t in (0, *STARTS)
            }
            for key, p in params.items():
                if base is None:
                    prev = Path(str(paths[key]) + f"{mw}.npz") if mw != VAL else None
                else:
                    prev = paths[key] / f"{mw}.npz"
                data, digest = repeat(
                    advance,
                    folder,
                    cat[key][1],
                    key,
                    p,
                    mw,
                    start_pairs,
                    truth,
                    w,
                    grid.rho,
                    prev,
                    setup,
                )
                receipts[f"{key}_{mw}"] = digest
                rows.extend(data)
                print(
                    "TAIL",
                    key,
                    mw,
                    len(data),
                    data[-1].get("replay_max"),
                    data[-1]["ne_free"],
                    data[-2]["ne_reset"],
                    flush=True,
                )
        dense_table(dest / "epochs.csv", rows)
        seal(dest / "done.json", dict(setup=setup, proof=receipts, results=sha(dest / "epochs.csv")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--new", type=Path)
    args = cli.parse_args()
    run(args.old, output(args.dest), args.new)
