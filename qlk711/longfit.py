"""Additional local fitting and a more finely resolved start. No held-out data.

Keep the original study fixed. Repeat the two fastest warm fits up to 24 passes
on the training powers, with either of the matched second-stream controls.
Compare weights only at the predeclared epochs, using a common first 2 s grid.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    write,
    writer,
)
from multistep.protocol import SEED, TRAIN, VAL, require
from multistep.resources import monitor

from .coarse import paired
from .flux import flatten, loss_vector, subset, training
from .network import load, save
from .physics import Physics, session
from .warm import FILES, code_hashes, frozen

CHECKS = (3, 6, 12, 24)
RESOLVED = {"0": 0.125, "2": 2.0}
RATE = 3e-5
SETTINGS = [(s, w) for s in ("fine", "matched", "paired") for w in (1, 4)]
PROGRAMS = (*FILES, "coarse", "longfit")


def order(n, batch, seed):
    rng = np.random.default_rng(seed)
    rows = np.stack([rng.permutation(n) for _ in range(max(CHECKS))]).astype(np.int32)
    return np.pad(rows, ((0, 0), (0, (-n) % batch)), constant_values=-1).reshape(len(rows), -1, batch)


def names():
    return ["B", "local", *(f"{name}_q{w}_e{i}" for name, w in SETTINGS for i in CHECKS)]


def select(cases):
    require(
        set(cases) == set(names())
        and all(v["power"] == VAL and v["name"] == k for k, v in cases.items()),
        "Missing extended candidate",
    )
    complete = [v for v in cases.values() if v["complete"] and v["end_s"] == 80]
    candidates = [v for v in complete if v["epoch"] > 0]
    limit = cases["local"]["score"]
    require(limit is not None and candidates, "Missing high-flux-weight reference")
    qualified = [v for v in complete if v["score"] <= limit]

    def te(v):
        return (v["metrics"]["te_keV"], v["score"], v["epoch"], v["name"])

    point = min(candidates, key=lambda v: (v["valid_point"], *te(v)))
    best = min(qualified, key=te)
    joint = min(complete, key=lambda v: (v["score"], *te(v)))
    return dict(
        point=point["name"], guarded=best["name"], total=joint["name"], limit=limit, count=len(complete)
    )


def lock(root, verify=True):
    folder = root / "longfit"
    config = read(folder / "design.json")
    binding = sha(folder / "design.json")
    require(
        config["source"] == code_hashes(PROGRAMS)
        and config["warm"] == sha(root / "warm/lock.json")
        and config["order"] == sha(folder / "order.npz")
        and config["dt"] == RESOLVED
        and config["checks"] == list(CHECKS)
        and config["lr"] == RATE
        and config["settings"] == [list(v) for v in SETTINGS],
        "Extended fit recipe changed",
    )
    for power in TRAIN:
        require(
            config["coarse"][str(power)] == sha(root / f"coarse/coarse_{power}.json"), "Grid changed"
        )
    cases = {}
    history = {}
    for key in names():
        fp = folder / (key + ".json")
        info = read(fp)
        require(
            info["binding"] == binding
            and sha(folder / (key + "_val.npz")) == info["profiles"]
            and info["snapshot"]["sha256"] == sha(folder / info["snapshot"]["file"])
            and info["snapshot"]["file"] == key + ".npz"
            and info["snapshot"]["variant"] == "mlp",
            "Extended candidate changed",
        )
        if key in ("B", "local"):
            src = read(root / "warm/lock.json")["choices"][key]
            require(
                info["epoch"] == 0
                and info["snapshot"]["sha256"]
                == read(root / "warm" / (src + ".json"))["snapshot"]["sha256"],
                "Wrong warm comparator",
            )
        else:
            require(
                info["updates"] == 1181 * info["epoch"]
                and key == f"{info['stream']}_q{info['focus']}_e{info['epoch']}",
                "Wrong checkpoint",
            )
        cases[key] = info
        history[key] = sha(fp)
    data = dict(binding=binding, choices=select(cases), history=history)
    receipt = folder / "lock.json"
    if verify:
        require(read(receipt) == data, "Extended selection changed")
    else:
        seal(receipt, data)
    return data


def run(root, backend):
    dest = output(root / "longfit")
    if (dest / "lock.json").exists():
        print("ALREADY LOCKED", lock(root)["choices"], flush=True)
        return
    train, val, scales = training(root / "data")
    pair = [paired(root / "data", root / "coarse", mw) for mw in TRAIN]
    same, coarse = [flatten(g, scales) for g in zip(*pair, strict=True)]
    np.testing.assert_array_equal(same.weight, coarse.weight)
    big = order(len(train.x), 256, SEED + 2)
    small = order(len(same.x), 128, SEED + 4)
    require(big.shape[:2] == small.shape[:2] == (24, 1181), "Unequal updates")
    np.testing.assert_array_equal(big[:3], load_arrays(root / "warm/order.npz")["ids"])
    np.testing.assert_array_equal(small[:3], load_arrays(root / "grids/paired.npz")["ids"])
    path = dest / "order.npz"
    if not path.exists():
        save_arrays(path, big=big, small=small)
    else:
        arrays = load_arrays(path)
        np.testing.assert_array_equal(big, arrays["big"])
        np.testing.assert_array_equal(small, arrays["small"])
    with session(dest, backend) as (o, net, env):
        seal(
            dest / "design.json",
            dict(
                source=code_hashes(PROGRAMS),
                env=env,
                settings=SETTINGS,
                checks=CHECKS,
                lr=RATE,
                dt=RESOLVED,
                tolerance=1e-5,
                cap=128,
                seed=SEED,
                warm=sha(root / "warm/lock.json"),
                coarse={str(mw): sha(root / f"coarse/coarse_{mw}.json") for mw in TRAIN},
                order=sha(path),
                rows=[len(train.x), len(same.x)],
                batch=[256, 128],
                optimizer="reset Adam per fit, clip global norm to 1",
            ),
        )
        binding = sha(dest / "design.json")
        sim = Physics(o, net, RESOLVED)
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
        train, val, same, coarse = jax.device_put((train, val, same, coarse))

        @jax.jit
        def epoch(pair, full, second, index, alpha, focus):
            def loss(p, data, idx):
                sample = subset(data, jnp.maximum(idx, 0))
                sample = sample._replace(weight=jnp.where(idx >= 0, sample.weight, 0.0))
                return jnp.sum(loss_vector(net, p, sample) * focus) / focus.sum()

            def advance(pair, indices):
                p, adam = pair

                def obj(x):
                    a = loss(x, full, indices[0])
                    b = loss(x, second, indices[1])
                    return alpha * a + (1.0 - alpha) * b

                val, g = jax.value_and_grad(obj)(p)
                d, adam = tx.update(g, adam, p)
                return (jax.tree.map(lambda x, d: x - RATE * d, p, d), adam), (val, optax.global_norm(g))

            return jax.lax.scan(advance, pair, index)

        @jax.jit
        def measure(p, b):
            return loss_vector(net, p, b)

        def evaluate(key, p, i, updates, stream, focus, **extra):
            info, pred, truth = sim.predict(p, sim.validation)
            snap = save(dest / (key + ".npz"), p, "mlp")
            path = dest / (key + "_val.npz")
            save_arrays(path, prediction=pred, reference=truth)
            cv = np.asarray(measure(p, val))
            tv = np.asarray(measure(p, train))
            require(np.isfinite(cv).all() and np.isfinite(tv).all(), "Bad point prediction")
            r = dict(
                **info,
                name=key,
                epoch=i,
                updates=updates,
                focus=focus,
                snapshot=snap,
                stream=stream,
                valid_point=float(cv.mean()),
                validation_channels=cv.tolist(),
                training_channels=tv.tolist(),
                binding=binding,
                profiles=sha(path),
                **extra,
            )
            write(dest / (key + ".json"), r)
            print("EXTENDED", key, r["score"], r["metrics"].get("te_keV"), r["valid_point"], flush=True)

        for name in ("B", "local"):
            p, base = frozen(root, name)
            evaluate(name, p, 0, base["updates"], "baseline", base["focus"])
        for stream, focus in SETTINGS:
            src = coarse if stream == "paired" else same
            alpha = np.float64(1.0 if stream == "fine" else 0.5)
            state = (net.init, tx.init(net.init))
            ck = dest / f"{stream}_q{focus}.pkl"
            cursor = 0
            if ck.exists():
                with ck.open("rb") as h:
                    prev = pickle.load(h)
                cursor = prev["epoch"]
                state = jax.device_put(prev["state"])
                require(
                    prev["key"] == (binding, stream, focus)
                    and cursor in CHECKS
                    and int(state[1][1].count) == 1181 * cursor,
                    "Mismatched extended resume",
                )
            for i in range(cursor + 1, max(CHECKS) + 1):
                state, (v, n) = epoch(
                    state, train, src, (big[i - 1], small[i - 1]), alpha, np.array([1.0, focus, 1.0])
                )
                require(np.isfinite(v).all() and np.isfinite(n).all(), "Bad gradient or loss")
                save_arrays(dest / f"{stream}_q{focus}_e{i}_trace.npz", loss=v, norm=n)
                if i in CHECKS:
                    gap = None
                    if i == 3 and stream == "fine":
                        source = read(
                            root / "warm" / ("fit04_e3.json" if focus == 1 else "fit09_e3.json")
                        )
                        ref = load(root / "warm", source["snapshot"])
                        gap = max(
                            float(abs(x - y).max())
                            for x, y in zip(jax.tree.leaves(state[0]), jax.tree.leaves(ref), strict=True)
                        )
                        require(
                            gap < 1e-7, "Initial three passes do not reproduce the original local fit"
                        )
                    evaluate(
                        f"{stream}_q{focus}_e{i}",
                        state[0],
                        i,
                        int(state[1][1].count),
                        stream,
                        focus,
                        gap=gap,
                    )
                    with writer(ck) as h:
                        pickle.dump(
                            dict(key=(binding, stream, focus), state=jax.device_get(state), epoch=i),
                            h,
                            protocol=5,
                        )
        rows = []
        for key in names():
            r = read(dest / (key + ".json"))
            rows.append(
                dict(
                    name=key,
                    updates=r["updates"],
                    epoch=r["epoch"],
                    stream=r["stream"],
                    weight=r["focus"],
                    local=r["valid_point"],
                    Qe=r["validation_channels"][1],
                    complete=r["complete"],
                    score=r["score"],
                    te_keV=r["metrics"].get("te_keV"),
                    internal=sum(t["accepted"] for t in r["steps"]),
                )
            )
        table(dest / "validation.csv", rows)
        print("LOCKED", lock(root, False)["choices"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    args = cli.parse_args()
    root = args.root.resolve()
    with exclusive(output(root / "longfit")), monitor(root, "longfit", args.backend):
        run(root, args.backend)
