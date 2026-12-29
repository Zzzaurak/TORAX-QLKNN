"""Fixed-budget ablation using both archived QuaLiKiz time resolutions.

Synchronized Adam updates on a fine batch (256) and/or a paired batch (128).
Give both grid losses equal weight in the two mixed arms. In the comparison
arm the independent coarse solution is replaced by fine values at the very
same times. All training powers appear once per epoch in each active stream.
These controls are not candidates for the primary selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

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
from multistep.protocol import SEED, TRAIN, require
from multistep.resources import monitor

from .coarse import paired
from .flux import flatten, loss_vector, subset, training
from .network import save
from .physics import Physics, session
from .warm import EPOCHS, frozen, plan_epochs

WEIGHTS = {"repeat": 1.0, "fine_even": 0.0, "coarse": 0.0, "mixed_even": 0.5, "mixed": 0.5}


def paired_order(n):
    g = np.random.default_rng(SEED + 4)
    orders = np.stack([g.permutation(n) for _ in range(EPOCHS)]).astype(np.int32)
    return np.pad(orders, ((0, 0), (0, (-n) % 128)), constant_values=-1).reshape(EPOCHS, -1, 128)


def run(root, dest, backend):
    train, val, scales = training(root / "data")
    blocks = [paired(root / "data", root / "coarse", p) for p in TRAIN]
    even, coarse = [flatten(z, scales) for z in zip(*blocks, strict=True)]
    ids, _ = plan_epochs(len(train.x))
    small = paired_order(len(even.x))
    require(
        len(even.x) == len(coarse.x) == 151130 and small.shape[:2] == ids.shape[:2], "Unequal budgets"
    )
    np.testing.assert_array_equal(even.weight, coarse.weight)
    np.testing.assert_array_equal(ids, load_arrays(root / "warm/order.npz")["ids"])
    extra = dest / "paired.npz"
    if not extra.exists():
        save_arrays(extra, ids=small)
    np.testing.assert_array_equal(load_arrays(extra)["ids"], small)
    with session(dest, backend) as (o, net, env):
        fixed, b = frozen(root)
        cfg = dict(
            snapshot=b["snapshot"],
            lr=b["lr"],
            qe_weight=b["focus"],
            epochs=b["epoch"],
            schedule=sha(extra),
            fine_order=sha(root / "warm/order.npz"),
            init="7_11",
            source=sha(Path(__file__)),
            env=env,
            fine_rows=len(train.x),
            coarse_rows=len(even.x),
            full_batch=256,
            second_batch=128,
            mix=WEIGHTS,
            seed=SEED + 4,
            coarse={str(mw): sha(root / f"coarse/coarse_{mw}.json") for mw in TRAIN},
        )
        seal(dest / "design.json", cfg)
        sim = Physics(o, net)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
        train, even, coarse, val = jax.device_put((train, even, coarse, val))

        @jax.jit
        def epoch(state, full, paired_samples, orders, rate, alpha, focus):
            def part(p, data, idx):
                batch = subset(data, jnp.maximum(idx, 0))
                batch = batch._replace(weight=jnp.where(idx >= 0, batch.weight, 0.0))
                return loss_vector(net, p, batch) @ focus / focus.sum()

            def advance(state, indices):
                p, adam = state
                i, j = indices

                def objective(x):
                    return alpha * part(x, full, i) + (1.0 - alpha) * part(x, paired_samples, j)

                loss, g = jax.value_and_grad(objective)(p)
                updates, adam = tx.update(g, adam, p)
                return (jax.tree.map(lambda x, d: x - rate * d, p, updates), adam), loss

            return jax.lax.scan(advance, state, orders)

        @jax.jit
        def measure(p, batch):
            return loss_vector(net, p, batch)

        rows = []
        for mode, alpha in WEIGHTS.items():
            state = (net.init, tx.init(net.init))
            secondary = coarse if mode in ("coarse", "mixed") else even
            for i in range(cfg["epochs"]):
                state, loss = epoch(
                    state,
                    train,
                    secondary,
                    (ids[i], small[i]),
                    np.float64(cfg["lr"]),
                    np.float64(alpha),
                    np.array([1.0, cfg["qe_weight"], 1.0]),
                )
                require(np.isfinite(np.asarray(loss)).all(), "Non-finite objective")
                print(mode, i, float(loss.mean()), flush=True)
            p, adam = state
            require(int(adam[1].count) == b["updates"], "Unequal update counts")
            gap = max(
                float(abs(x - y).max())
                for x, y in zip(jax.tree.leaves(p), jax.tree.leaves(fixed), strict=True)
            )
            if mode == "repeat":
                require(gap < 1e-8, "Fine repeat changed")
            snap = save(dest / f"{mode}.npz", p, "mlp")
            channels = np.asarray(measure(p, val))
            v, pred, truth = sim.predict(p, sim.validation)
            require(v["complete"], "Control validation incomplete")
            save_arrays(dest / f"{mode}_val.npz", prediction=pred, reference=truth)
            write(dest / f"{mode}.json", dict(v, snapshot=snap, point_channels=channels.tolist()))
            row = dict(
                mode=mode,
                updates=b["updates"],
                point=channels.mean(),
                Qe=channels[1],
                first_accepted=v["steps"][0]["accepted"],
                max_abs_change=gap,
                **v["metrics"],
            )
            rows.append(row)
            print("CONTROL", row, flush=True)
            table(dest / "scores.csv", rows)
        seal(
            dest / "done.json",
            dict(
                design=sha(dest / "design.json"),
                scores=sha(dest / "scores.csv"),
                models={mode: sha(dest / f"{mode}.npz") for mode in WEIGHTS},
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = cli.parse_args()
    root = args.root.resolve()
    dest = output(root / "grids")
    with exclusive(dest), monitor(root, "grids", args.backend):
        run(root, dest, args.backend)
