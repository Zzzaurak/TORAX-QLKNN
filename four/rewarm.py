"""Equal-update continuation on the old pool or equal portions of old and expanded regimes."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, output, read, save_arrays, seal, sha, write
from multistep.protocol import TRAIN, VAL, require
from multistep.resources import monitor
from qlk711.coarse import paired
from qlk711.flux import Batch, flatten, loss_vector, subset, training

from .design import INITIAL, SEEDS
from .expansion import EPOCHS, LR, UPDATES, batches
from .features import TRAIN_EXTRA, new_block


def training_data(old, extra, regime):
    raw, val, scale = training(old / "data")
    second = flatten([paired(old / "data", old / "coarse", p)[1] for p in TRAIN], scale)
    added = tuple(len(TRAIN_EXTRA) * 17 * n for n in (3983, 1992))
    old_n = len(raw.x), len(second.x)
    info = dict(
        original={
            f"{k}_{p}": sha(old / k / f"{mode}_{p}.npz")
            for k, mode in (("data", "fine"), ("coarse", "coarse"))
            for p in TRAIN
        },
        old_rows=old_n,
        extra_rows=added if regime == "mix" else (0, 0),
    )
    if regime == "mix":
        sets = []
        for old_batch, level, size in zip((raw, second), (2, 1), added, strict=True):
            b = flatten([new_block(extra, name, level) for name in TRAIN_EXTRA], scale)
            require(len(b.x) == size, "Expansion size")
            sets.append(Batch(*(np.concatenate([u, v]) for u, v in zip(old_batch, b, strict=True))))
        raw, second = sets
        info["extra"] = {f"{k}-{l}": sha(extra / f"{k}-{l}.json") for k in TRAIN_EXTRA for l in (1, 2)}
    else:
        require(regime == "old", "Bad control")
    return (raw, second), val, old_n, added, info


def compile_epoch(net, tx):
    import jax

    @jax.jit
    def epoch(state, data, order):
        def body(pair, idx):
            p, opt = pair

            def objective(a):
                v = loss_vector(net, a, subset(data[0], idx[0]))
                u = loss_vector(net, a, subset(data[1], idx[1]))
                return (v.mean() + u.mean()) * 0.5

            value, g = jax.value_and_grad(objective)(p)
            d, opt = tx.update(g, opt, p)
            return (jax.tree.map(lambda x, change: x - LR * change, p, d), opt), value

        return jax.lax.scan(body, state, order)

    return epoch


def planned(seed, n, m, regime):
    orders = []
    coverage = []
    for old, new, width in zip(n, m, (256, 128), strict=True):
        ids = batches(seed, old, new, width)[int(regime == "mix")]
        orders.append(ids)
        count = np.bincount(ids.ravel(), minlength=old + (new if regime == "mix" else 0))
        require(count.min() > 0, "Not all physical rows used")
        coverage.append(
            dict(
                unique=len(count),
                examples=int(count.sum()),
                smallest=int(count.min()),
                largest=int(count.max()),
                extra_examples=int(count[old:].sum()),
            )
        )
    return tuple(orders), coverage


def fit(args, regime):
    import jax
    import optax

    from qlk711.network import load, save
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    from .pilot import inputs, sources

    dest = output(args.base / "rewarm" / regime)
    raw, val, n, m, info = training_data(args.old, args.base / "features", regime)
    with exclusive(dest), session(dest, args.backend) as (o, net, env):
        cfg = dict(
            initial=INITIAL,
            regime=regime,
            training=info,
            step=UPDATES,
            epochs=EPOCHS,
            validation=VAL,
            rate=LR,
            seeds=SEEDS,
            env=env,
            source=sources(),
            extra_code={
                k: sha(ROOT / k)
                for k in ("four/rewarm.py", "four/expansion.py", "four/features.py", "qlk711/coarse.py")
            },
        )
        seal(dest / "setup.json", cfg)
        sig = sha(dest / "setup.json")
        sim = Physics(o, net, SCHEMES["resolved"][0])
        warm = inputs(args.old)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
        epoch = compile_epoch(net, tx)
        data = jax.device_put(raw)
        val = jax.device_put(val)

        @jax.jit
        def measure(p, b):
            return loss_vector(net, p, b)

        for seed in args.seed:
            name = f"s{seed}"
            file = dest / (name + ".json")
            if file.exists():
                record = read(file)
                require(record["setup"] == sig, "Rewarm run changed")
                load(dest, record["snapshot"])
                continue
            order, cover = planned(seed, n, m, regime)
            start = perf_counter()
            state = (warm, tx.init(warm))
            stages = []
            for i in range(EPOCHS):
                state, values = epoch(state, data, tuple(x[i] for x in order))
                values = np.asarray(values)
                require(values.shape == (UPDATES,) and np.all(np.isfinite(values)), "Invalid epoch")
                count = int(state[1][1].count)
                require(count == (i + 1) * UPDATES, "Adam cursor")
                valid = np.asarray(measure(state[0], val))
                stages.append(
                    dict(
                        epoch=i + 1,
                        mean=float(values.mean()),
                        max=float(values.max()),
                        val=valid.tolist(),
                    )
                )
                print(
                    "REWARM",
                    regime,
                    seed,
                    i + 1,
                    count,
                    float(valid.mean()),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
            p = state[0]
            meta, y, truth = sim.predict(p, sim.validation)
            fp = dest / (name + "_val.npz")
            save_arrays(fp, prediction=y, reference=truth)
            snap = save(dest / (name + ".npz"), p, "mlp")
            write(
                file,
                dict(
                    **meta,
                    snapshot=snap,
                    setup=sig,
                    seed=seed,
                    coverage=cover,
                    epochs=stages,
                    updates=count,
                    profiles=sha(fp),
                    elapsed=perf_counter() - start,
                ),
            )
            print("EXTENDED", regime, seed, meta["score"], meta["metrics"].get("te_keV"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("regime", choices=("old", "mix"))
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    cli.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = cli.parse_args()
    args.base = output(args.base)
    with monitor(args.base, "extra_" + args.regime, args.backend):
        fit(args, args.regime)
