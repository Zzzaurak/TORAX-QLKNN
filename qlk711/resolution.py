"""Training-side time resolution ablation. Do not use these controls to select a model.

Replay the warm-start recipe at the locked B learning rate, with its exact
batches, exposure count, loss scales, optimizer and random stream. Change one
factor: the time at which the input and its matched label are taken, or the
time weights. Validation always uses the unmodified fine grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.files import (
    load_arrays,
    output,
    save_arrays,
    seal,
    sha,
    table,
    write,
)
from multistep.protocol import TRAIN, require
from multistep.resources import monitor

from .flux import loss_vector, subset, training
from .network import save
from .physics import Physics, session
from .warm import frozen, plan_epochs


def nearest(data):
    ids = []
    offset = 0
    for mw in TRAIN:
        src = load_arrays(data / f"fine_{mw}.npz")
        # Round to nearest 2 s, choosing the earlier instant on exact ties.
        local = src["anchors"][np.searchsorted(np.arange(1.0, 80.0, 2.0), src["t"], side="left")]
        require(np.max(abs(src["t"] - src["t"][local])) <= 1.00000001, "Anchor too distant")
        ids.append((offset + local[:, None] * 17 + np.arange(17)).reshape(-1))
        offset += len(src["t"]) * 17
    out = np.concatenate(ids)
    require(len(out) == 302209 and len(np.unique(out)) == 2091, "Wrong sparse grid")
    return out


def run(root, out, backend):
    train, val, scales = training(root / "data")
    close = nearest(root / "data")
    ids, _ = plan_epochs(len(train.x))
    np.testing.assert_array_equal(ids, load_arrays(root / "warm/order.npz")["ids"])
    with session(out, backend) as (o, net, env):
        original, b = frozen(root)
        cfg = dict(
            env=env,
            snapshot=b["snapshot"],
            lr=b["lr"],
            qe_weight=b["focus"],
            epochs=b["epoch"],
            order=sha(root / "warm/order.npz"),
            scales=scales.tolist(),
            initialization="7_11",
            selection="fixed at B hyperparameters; not used in model selection",
            modes=["repeat", "anchors", "uniform_time_index"],
            program=sha(Path(__file__)),
        )
        seal(out / "design.json", cfg)
        sim = Physics(o, net)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

        @jax.jit
        def epoch(state, data, order, rate, focus):
            def advance(carry, pos):
                p, adam = carry
                batch = subset(data, jnp.maximum(pos, 0))
                batch = batch._replace(weight=jnp.where(pos >= 0, batch.weight, 0.0))

                def objective(params):
                    v = loss_vector(net, params, batch)
                    return jnp.sum(v * focus) / focus.sum()

                value, g = jax.value_and_grad(objective)(p)
                d, adam = tx.update(g, adam, p)
                return (jax.tree.map(lambda x, d: x - rate * d, p, d), adam), value

            return jax.lax.scan(advance, state, order)

        @jax.jit
        def measure(p, data):
            return loss_vector(net, p, data)

        val = jax.device_put(val)
        report = []
        for mode in cfg["modes"]:
            if mode == "anchors":
                block = train._replace(x=train.x[close], y=train.y[close])
            elif mode == "uniform_time_index":
                # Still balance each power. Only within-shot weighting changes.
                weights = np.concatenate(
                    [np.full(n, len(train.x) / (3 * n)) for n in (98957, 105315, 97937)]
                )
                block = train._replace(weight=weights)
            else:
                block = train
            data = jax.device_put(block)
            state = (net.init, tx.init(net.init))
            for j in range(cfg["epochs"]):
                state, loss = epoch(
                    state, data, ids[j], np.float64(b["lr"]), np.array([1.0, b["focus"], 1.0])
                )
                require(np.isfinite(np.asarray(loss)).all(), "Bad point gradients")
                print("ABLATE", mode, j + 1, float(loss.mean()), flush=True)
            p = state[0]
            cv = np.asarray(measure(p, val))
            snap = save(out / f"{mode}.npz", p, "mlp")
            gap = max(
                float(abs(x - y).max())
                for x, y in zip(jax.tree.leaves(p), jax.tree.leaves(original), strict=True)
            )
            v, pred, truth = sim.predict(p, sim.validation)
            require(v["complete"], "Failed control validation")
            save_arrays(out / f"{mode}_val.npz", prediction=pred, reference=truth)
            write(out / f"{mode}.json", dict(v, snapshot=snap, point_channels=cv.tolist()))
            row = dict(
                mode=mode,
                updates=int(state[1][1].count),
                point=float(cv.mean()),
                first_accepted=v["steps"][0]["accepted"],
                max_abs_change=gap,
                **v["metrics"],
            )
            report.append(row)
            print(row, flush=True)
            table(out / "scores.csv", report)
        seal(
            out / "done.json",
            dict(
                design=sha(out / "design.json"),
                scores=sha(out / "scores.csv"),
                models={name: sha(out / f"{name}.npz") for name in cfg["modes"]},
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    folder = output(args.out)
    with monitor(folder, "resolution", args.backend):
        run(args.root.resolve(), folder, args.backend)
