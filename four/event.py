"""Post-selection mechanism check for the previously published 23 MW, t=24 s outlier.

All methods below use the two already known checkpoints. Reference resets are explicit,
separate conditional diagnostics. No fitted parameter, controller choice or validation
ranking uses this file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    save_arrays,
    seal,
    sha,
    table,
    write,
)
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import require

from .scenario import archived, load_catalog, profiles

OPTIONS = ("native", "front", "back", "both", "fine", "refined", "matched")


def make_kernel(sim):
    import jax
    import jax.numpy as jnp

    from multistep.solver import profiles as device_profiles

    @jax.jit
    def solve(p, pair, goal, cap):
        provider = sim.joint.power_provider(sim.base, p, np.float64(23))

        def cond(x):
            return (x[0][0].t < goal - 1e-8) & (x[1] < 256) & (~x[2])

        def update(x):
            pair, k, _, stats = x
            h = jnp.minimum(goal - pair[0].t, cap)
            s, post = sim.step(*pair, max_dt=h, runtime_params_overrides=provider)
            r = s.solver_numeric_outputs
            bad = (r.solver_error_state != 0) | sim.joint.step_function.has_any_step_error(
                s,
                post,
                provider.numerics.T_min_eV,
                bool(provider.time_step_calculator.allow_backtracking),
            )
            info = jnp.stack(
                [
                    s.dt,
                    r.inner_solver_iterations,
                    r.outer_solver_iterations,
                    r.sawtooth_crash.astype(float),
                ]
            )
            return (s, post), k + 1, bad, stats.at[k].set(info)

        result, n, bad, stats = jax.lax.while_loop(
            cond, update, (pair, jnp.int32(0), jnp.bool_(False), jnp.zeros((256, 4)))
        )
        return result, n, bad, stats, device_profiles(result[0])

    def advance(p, pair, goal, cap=2.0):
        new, n, bad, stats, y = solve(p, pair, np.float64(goal), np.float64(cap))
        require(
            0 < int(n) <= 256 and not bool(bad) and abs(float(new[0].t) - goal) < 1e-8,
            "Bad conditional solve",
        )
        a = np.asarray(stats)[: int(n)]
        require(
            np.all(a[:, 0] > 0) and np.isclose(a[:, 0].sum(), goal - float(pair[0].t)),
            "Bad substep times",
        )
        return new, a, np.asarray(y)

    return advance


def policy(key):
    if key == "native" or key == "matched":
        return (2.0, 2.0)
    if key == "front":
        return (0.125, 2.0)
    if key == "back":
        return (2.0, 0.125)
    if key == "both":
        return (0.125, 0.125)
    if key == "fine":
        return (0.03125, 0.03125)
    if key == "refined":
        return (0.015625, 0.015625)
    raise ValueError(key)


def run(o, net, root, dest):
    import jax
    import jax.numpy as jnp

    from multistep.solver import reference_values
    from qlk711.physics import Physics

    from .metrics import original

    cat = archived(root)
    models = load_catalog(net, cat)
    family = {"W": models["warm"], "M": models["original"]}
    sim = Physics(o, net, dt=2.0)
    ref = sim.test_reference(23)
    truth = reference_values(ref)
    grid = original(23, truth)
    w = volume_weights(grid.rho, grid.volume_m3)
    advance = make_kernel(sim)

    def get(t):
        return jax.tree.map(jnp.asarray, (ref["states"][t // 2], ref["posts"][t // 2]))

    def score(y, t):
        dif = (y - truth[t // 2]) / UNITS
        e = np.sqrt(w[t // 2] @ (dif * dif))
        return dict(
            zip(("ti", "te", "ne"), map(float, e), strict=True), te_bias=float(w[t // 2] @ dif[:, 1])
        )

    def section(y, t, rec):
        return {
            **{k + str(t): v for k, v in score(y, t).items()},
            f"steps{t}": len(rec),
            f"inner{t}": int(sum(rec[:, 1])),
            f"outer{t}": int(sum(rec[:, 2])),
            f"crash{t}": int(sum(rec[:, 3])),
        }

    mixed = []
    staged = {"R": get(20)}
    cache = {}
    raw = {}
    traces = {}
    for i in range(17):
        x = i / 16.0
        p = jax.tree.map(lambda a, b: (1.0 - x) * a + x * b, family["W"], family["M"])
        pair = get(0)
        ys = [profiles(pair[0])]
        evidence = {}
        for t in range(2, 27, 2):
            pair, z, y = advance(p, pair, t, 0.125 if t == 2 else 2.0)
            ys.append(y)
            evidence[t] = z
            if t == 20:
                start = pair
            if t == 22:
                mid = pair
        if i in (0, 16):
            k = "W" if i == 0 else "M"
            staged[k] = start
            cache[k] = mid
            stamp = cat["warm" if i == 0 else "original"][1]["sha256"]
            expected = load_arrays(root / "test/resolved" / (stamp + "_23.npz"))["prediction"][:14]
            np.testing.assert_allclose(ys, expected, rtol=1e-7, atol=1e-8)
            if k == "M":
                stops = 20.0 + np.cumsum(evidence[22][:, 0])
                stops[-1] = 22.0
        entry = dict(
            fraction=x,
            **section(ys[10], 20, evidence[20]),
            **section(ys[11], 22, evidence[22]),
            **section(ys[12], 24, evidence[24]),
            **section(ys[13], 26, evidence[26]),
        )
        y0 = start
        for t in (22, 24):
            y0, z, u = advance(p, y0, t, 0.03125)
            entry[f"fine_te{t}"] = score(u, t)["te"]
            entry[f"fine_steps{t}"] = len(z)
        mixed.append(entry)
        raw[f"path{i}"] = np.stack(ys)
        traces[f"path{i}"] = {str(k): v.tolist() for k, v in evidence.items()}
        print("PATH", x, entry["te24"], entry["steps22"], entry["fine_te24"], flush=True)
    rows = []
    for origin, pair in staged.items():
        for k, p in family.items():
            for name in OPTIONS:
                cap1, cap2 = policy(name)
                if name == "matched":
                    u = pair
                    pieces = []
                    for goal in stops:
                        u, a, y22 = advance(p, u, goal, cap1)
                        pieces.append(a)
                    z1 = np.concatenate(pieces)
                else:
                    u, z1, y22 = advance(p, pair, 22, cap1)
                for next_key, current in family.items():
                    _, z2, y24 = advance(current, u, 24, cap2)
                    tag = origin + k + next_key + "_" + name
                    rows.append(
                        dict(
                            origin=origin,
                            first=k,
                            second=next_key,
                            scheme=name,
                            **section(y22, 22, z1),
                            **section(y24, 24, z2),
                        )
                    )
                    raw[tag] = np.stack([y22, y24])
                    traces[tag] = [z1.tolist(), z2.tolist()]
    single = []
    for origin, u in dict(cache, R=get(22)).items():
        for k, p in family.items():
            for dt in (2.0, 0.125, 0.03125, 0.015625):
                _, z2, y24 = advance(p, u, 24, dt)
                single.append(dict(origin=origin, second=k, cap=dt, **section(y24, 24, z2)))
    raw.update(truth=truth[:14], rho=grid.rho, weights=w[:14], stops=stops)
    save_arrays(dest / "profiles.npz", **raw)
    table(dest / "weights.csv", mixed)
    table(dest / "crossover.csv", rows)
    table(dest / "restarts.csv", single)
    write(dest / "traces.json", traces)
    seal(
        dest / "done.json",
        dict(
            setup=sha(dest / "setup.json"),
            files={
                k: sha(dest / k)
                for k in ("profiles.npz", "weights.csv", "crossover.csv", "restarts.csv", "traces.json")
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    from qlk711.physics import session

    dest = output(args.dest)
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        seal(
            dest / "setup.json",
            dict(
                models={k: v[1] for k, v in archived(args.root).items()},
                env=env,
                power=23,
                code=sha(Path(__file__)),
                label="Retrospective outlier study only",
            ),
        )
        run(o, net, args.root, dest)
