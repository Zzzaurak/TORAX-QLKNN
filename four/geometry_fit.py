"""Frozen-size fine-tuning on three early physical pools and the original power control."""

from __future__ import annotations

import argparse
import hashlib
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
)
from multistep.protocol import TRAIN, require
from qlk711 import flux

from . import geometry_pool as pool
from .design import SEEDS
from .expansion import LR, stream
from .native_profile import device
from .transfer_average import mean_parameters, verified

UPDATES = 1200
HALF = 128
MEMBERS = tuple(f"{a}{i}" for a in pool.ARMS for i in range(len(SEEDS)))
MEANS = tuple(f"{a}_avg" for a in pool.ARMS)
MODELS = ("initial", *MEMBERS, *MEANS)


def order(seed, n, extra):
    require(seed in SEEDS and n > HALF * 2 and extra > HALF, "Invalid pool sizes")
    x = stream(np.random.default_rng(seed + 314), n, UPDATES * 2 * HALF).reshape(
        UPDATES, 2 * HALF
    )
    y = stream(np.random.default_rng(seed + 159), extra, UPDATES * HALF).reshape(
        UPDATES, HALF
    )
    return x[:, :HALF], x[:, HALF:], y


def schedules(n, extra):
    stats = {}
    for seed in SEEDS:
        a, b, c = order(seed, n, extra)
        counts = np.bincount(c.ravel(), minlength=extra)
        require(
            counts.min() > 0 and counts.max() - counts.min() <= 1, "Incomplete coverage"
        )
        stats[str(seed)] = {
            "counts": [int(counts.min()), int(counts.max())],
            "unique": len(counts),
            "draws": int(c.size),
            "hashes": [
                hashlib.sha256(x.astype("<i4", copy=False).tobytes()).hexdigest()
                for x in (a, b, c)
            ],
        }
    return stats


def data(old, root):
    blocks = [flux.get_block(old / "data", mw) for mw in TRAIN]
    scale = flux.fit_scales(blocks)
    base = flux.flatten(blocks, scale)
    require(len(base.x) == 302209, "Wrong power pool")
    new = {k: flux.flatten([pool.get(root, k)], scale) for k in pool.CASES}
    require(
        all(len(b.x) == pool.SAMPLES for b in new.values()), "Invalid extension pool"
    )
    inputs = {str(mw): sha(old / "data" / f"fine_{mw}.npz") for mw in TRAIN}
    return base, new, inputs


def compiler(net):
    import jax
    import jax.numpy as jnp
    import optax

    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(LR))

    @jax.jit
    def run(initial, bank, idx):
        def body(state, i):
            p, opt = state
            batch = flux.subset(bank, i)

            def value(tree):
                loss = flux.loss_vector(net, tree, batch)
                return jnp.mean(loss), loss

            (_, loss), grad = jax.value_and_grad(value, has_aux=True)(p)
            changes, opt = tx.update(grad, opt, p)
            return (optax.apply_updates(p, changes), opt), loss

        return jax.lax.scan(body, (initial, tx.init(initial)), idx)

    return run


def signature(old, base, root, env):
    folder, checkpoint = verified(base)["OldOld"]
    return {
        "configuration": sha(pool.DOC),
        "sources": {
            k: sha(ROOT / k)
            for k in (
                "four/geometry_pool.py",
                "four/geometry_fit.py",
                "four/expansion.py",
                "qlk711/flux.py",
                "qlk711/network.py",
                "four/transfer_average.py",
            )
        },
        "new": sha(root / "data/input.json"),
        "power": {str(mw): sha(old / "data" / f"fine_{mw}.npz") for mw in TRAIN},
        "initial": checkpoint["sha256"],
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "paired": schedules(302209, pool.SAMPLES),
        "updates": UPDATES,
        "half": HALF,
        "lr": LR,
        "env": env,
    }, (folder, checkpoint)


def run(old, base, root, backend):
    import jax

    from qlk711.config import configuration
    from qlk711.network import Network, load, save
    from qlk711.stock import export_plain

    env = device(backend)
    configuration()
    setup, prior = signature(old, base, root, env)
    dest = output(root / "fit")
    with exclusive(dest):
        raw, extra, files = data(old, root)
        require(files == setup["power"], "Changed training inputs")
        seal(dest / "plan.json", setup)
        net = Network()
        initial = load(*prior)
        records = {"initial": save(dest / "initial.npz", initial, "mlp")}
        losses = {}
        step = compiler(net)
        n = len(raw.x)
        for arm in pool.ARMS:
            extension = extra["control" if arm == "old" else arm]
            bank = jax.device_put(
                flux.Batch(
                    *(
                        np.concatenate([a, b])
                        for a, b in zip(raw, extension, strict=True)
                    )
                )
            )
            models = []
            for i, seed in enumerate(SEEDS):
                name = f"{arm}{i}"
                tic = perf_counter()
                first, second, other = order(seed, n, pool.SAMPLES)
                idx = np.concatenate(
                    [first, second if arm == "old" else other + n], axis=1
                )
                require(
                    idx.max() < (n if arm == "old" else len(bank.x)), "Outside batch"
                )
                (end, opt), history = step(initial, bank, idx)
                scores = np.asarray(history)
                require(
                    scores.shape == (UPDATES, 3)
                    and int(opt[1][0].count) == UPDATES
                    and np.isfinite(scores).all(),
                    "Incomplete optimization",
                )
                losses[name] = scores
                records[name] = save(dest / (name + ".npz"), end, "mlp")
                models.append(load_arrays(dest / (name + ".npz")))
                print(
                    "FIT",
                    name,
                    seed,
                    UPDATES,
                    round(scores.mean(), 7),
                    round(perf_counter() - tic, 2),
                    flush=True,
                )
            name = arm + "_avg"
            avg = mean_parameters(models)
            target = dest / (name + ".npz")
            if not target.exists():
                save_arrays(target, **avg)
            existing = load_arrays(target)
            for k, v in avg.items():
                np.testing.assert_array_equal(v, existing[k])
            records[name] = {
                "file": target.name,
                "variant": "mlp",
                "sha256": sha(target),
            }
        require(set(records) == set(MODELS) and len(losses) == 20, "Fit design changed")
        exports = {}
        for name in MEANS:
            path = dest / (name + ".qlknn")
            export_plain(dest, records[name], path)
            exports[name] = sha(path)
        save_arrays(dest / "history.npz", **losses)
        seal(
            dest / "lock.json",
            {
                "plan": sha(dest / "plan.json"),
                "history": sha(dest / "history.npz"),
                "models": records,
                "native": exports,
            },
        )
        print(
            "LOCKED",
            len(losses) * UPDATES,
            "updates",
            len(records),
            "models",
            env["backend"],
            env["device"],
            flush=True,
        )


def catalogue(old, base, root):
    dest = root / "fit"
    setup = read(dest / "plan.json")
    require(
        setup == signature(old, base, root, setup["env"])[0] and setup["env"]["x64"],
        "Changed pairing",
    )
    locked = read(dest / "lock.json")
    records = locked["models"]
    require(
        locked["plan"] == sha(dest / "plan.json")
        and locked["history"] == sha(dest / "history.npz")
        and set(records) == set(MODELS)
        and set(locked["native"]) == set(MEANS),
        "Unbound fit",
    )
    for k in MODELS:
        require(
            records[k]
            == {
                "file": k + ".npz",
                "variant": "mlp",
                "sha256": sha(dest / (k + ".npz")),
            },
            "Invalid fit record",
        )
    for k in MEANS:
        require(
            sha(dest / (k + ".qlknn")) == locked["native"][k], "Changed native model"
        )
    return {k: (dest, records[k]) for k in MODELS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "base", "root"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    run(**vars(cli.parse_args()))
