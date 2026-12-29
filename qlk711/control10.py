"""Matched supervision control for the prior 10D family. Fits do not select a 7_11 model.

The label, row order, time weight, scaling and optimizer update are the same as in
the paired 7_11 fits. Keep 10D's native feature mapping, original normalization
and transport defaults. No gamma target is generated.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.archive import cross_check
from multistep.files import (
    EX,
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
from multistep.metrics import Profiles
from multistep.protocol import SEED, TEST, TRAIN, VAL, require
from multistep.replay import SCHEMES as STEP_SETTINGS
from multistep.replay import make_step, replay
from multistep.resources import monitor
from multistep.runtime import isolated
from multistep.solver import host_reference

from .audit import decompose
from .coarse import paired
from .features10 import read_x
from .flux import flatten, loss_vector, subset, training
from .legacy_replay import load_case
from .longfit import order
from .network import combine
from .schemes import SCHEMES
from .warm import code_hashes

# lr, relative Qe weight, epochs, fraction of the loss from the main fine stream.
RECIPES = {
    "warm.B": (3e-6, 1, 3, 1.0),
    "warm.local": (3e-5, 4, 3, 1.0),
    "longfit.fine_q1_e24": (3e-5, 1, 24, 1.0),
    "longfit.paired_q1_e24": (3e-5, 1, 24, 0.5),
}
PROGRAMS = (
    "control10",
    "features10",
    "coarse",
    "dataset",
    "network",
    "flux",
    "warm",
    "longfit",
    "schemes",
)


class Legacy:
    def __init__(self, o):
        self.model, self.initial = o.q.load_model(EX / "weights/A")

    def total(self, p, x):
        return combine(self.model.predict(x, params=p))


def arrays(root):
    train, val, scale = training(root / "data")
    aux = flatten([paired(root / "data", root / "coarse", n)[1] for n in TRAIN], scale)
    fine_x = np.concatenate([read_x(root, n, "fine") for n in TRAIN])
    coarse_x = np.concatenate([read_x(root, n, "coarse") for n in TRAIN])
    train = train._replace(x=fine_x)
    val = val._replace(x=read_x(root, VAL, "fine"))
    aux = aux._replace(x=coarse_x)
    for b, n in ((train, 302209), (val, 102969), (aux, 151130)):
        require(b.x.shape == (n, 9) and b.y.shape == (n, 3) and np.isfinite(b.x).all(), "Unpaired rows")
    a = order(len(train.x), 256, SEED + 2)
    b = order(len(aux.x), 128, SEED + 4)
    np.testing.assert_array_equal(a[:3], load_arrays(root / "warm/order.npz")["ids"])
    np.testing.assert_array_equal(b[:3], load_arrays(root / "grids/paired.npz")["ids"])
    if (root / "longfit/order.npz").exists():
        z = load_arrays(root / "longfit/order.npz")
        np.testing.assert_array_equal(z["big"], a)
        np.testing.assert_array_equal(z["small"], b)
    return train, aux, val, a, b


def fit(root, folder, backend, short=False):
    train, aux, val, a, b = arrays(root)
    schedule = folder / "order.npz"
    if not schedule.exists():
        save_arrays(schedule, big=a, small=b)
    else:
        z = load_arrays(schedule)
        np.testing.assert_array_equal(a, z["big"])
        np.testing.assert_array_equal(b, z["small"])
    with isolated(folder, backend) as (o, _, env):
        model = Legacy(o)
        pre = folder / "design.json"
        seal(
            pre,
            dict(
                env=env,
                recipes=RECIPES,
                programs=code_hashes(PROGRAMS),
                order=sha(schedule),
                warm=sha(root / "warm/lock.json"),
                initial=o.verify_params(model.initial),
                short=short,
                blocks={p.name: sha(p) for p in sorted((root / "features10").glob("*.json"))},
            ),
        )
        binding = sha(pre)
        train, aux, val = jax.device_put((train, aux, val))
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

        @jax.jit
        def epoch(state, fine, coarse, ids, lr, weights, fraction):
            def obj(x, data, index):
                batch = subset(data, jnp.maximum(0, index))
                batch = batch._replace(weight=jnp.where(index >= 0, batch.weight, 0.0))
                return jnp.sum(loss_vector(model, x, batch) * weights) / jnp.sum(weights)

            def update(state, indices):
                p, adam = state

                def loss(x):
                    return fraction * obj(x, fine, indices[0]) + (1.0 - fraction) * obj(
                        x, coarse, indices[1]
                    )

                v, g = jax.value_and_grad(loss)(p)
                dz, adam = tx.update(g, adam, p)
                return (jax.tree.map(lambda x, d: x - lr * d, p, dz), adam), (v, optax.global_norm(g))

            return jax.lax.scan(update, state, ids)

        @jax.jit
        def point(p, batch):
            return loss_vector(model, p, batch)

        def score(p, batch):
            stats = np.zeros(3)
            for i in range(0, len(batch.x), 4096):
                chunk = subset(batch, slice(i, i + 4096))
                stats += np.asarray(point(p, chunk)) * len(chunk.x)
            return stats / len(batch.x)

        # Reconstructed local outputs must match the unmodified network before fitting.
        v = train.x[::128]
        expect = combine(model.model.predict(v))
        np.testing.assert_allclose(expect, model.total(model.initial, v), rtol=1e-12, atol=1e-10)
        rows = {}
        for key, (rate, focus, epochs, frac) in RECIPES.items():
            state = (model.initial, tx.init(model.initial))
            ck = folder / (key + ".pkl")
            cursor = 0
            if ck.exists():
                with ck.open("rb") as h:
                    z = pickle.load(h)
                require(z["binding"] == binding and z["model"] == key, "Control checkpoint changed")
                state = jax.device_put(z["state"])
                cursor = z["epoch"]
                require(int(state[1][1].count) == 1181 * cursor, "Invalid Adam cursor")
            for i in range(cursor, epochs):
                size = 10 if short else 1181
                state, (v, g) = epoch(
                    state,
                    train,
                    aux,
                    (a[i, :size], b[i, :size]),
                    np.float64(rate),
                    np.array([1.0, focus, 1.0]),
                    np.float64(frac),
                )
                require(np.isfinite(g).all() and np.isfinite(v).all(), "10D control diverged")
                print("MATCHED", key, i + 1, float(v.mean()), float(g.mean()), flush=True)
                if short:
                    print("SMOKE", score(state[0], val), flush=True)
                    return
                save_arrays(folder / f"{key}-epoch{i + 1}.npz", loss=v, norm=g)
                if (i + 1) % 3 == 0 or i + 1 == epochs:
                    with writer(ck) as h:
                        pickle.dump(
                            dict(state=jax.device_get(state), epoch=i + 1, model=key, binding=binding),
                            h,
                            protocol=5,
                        )
            p = state[0]
            for x, y in zip(
                jax.tree.leaves(model.initial["net_gamma_max"]),
                jax.tree.leaves(p["net_gamma_max"]),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)
            valid = score(p, val)
            fit_scores = score(p, train)
            row = dict(
                binding=binding,
                model=key,
                checkpoint=sha(ck),
                tree=o.verify_params(p),
                updates=int(state[1][1].count),
                train=fit_scores.tolist(),
                val=valid.tolist(),
            )
            print("VALID LOCAL", key, row["updates"], valid, flush=True)
            rows[key] = row
        seal(folder / "lock.json", dict(binding=binding, models=rows))


def predict(root, folder, eval_dir, testing):
    controls = read(folder / "lock.json")
    config = read(folder / "design.json")
    require(
        controls["binding"] == sha(folder / "design.json")
        and config["programs"] == code_hashes(PROGRAMS)
        and config["warm"] == sha(root / "warm/lock.json")
        and set(controls["models"]) == set(RECIPES)
        and config["order"] == sha(folder / "order.npz")
        and not config["short"],
        "Wrong comparison",
    )
    powers = TEST if testing else (VAL,)
    if testing:
        require(
            read(root / "test/main/done.json")["catalog"] == sha(root / "catalog.json"),
            "Run the locked primary evaluation first",
        )
        proof = read(folder / "validation/done.json")
        require(
            proof["lock"] == sha(folder / "lock.json")
            and proof["scores"] == sha(folder / "validation/by_power.csv"),
            "Validate all controls first",
        )
        stream = load_arrays(root / "longfit/order.npz")
        same = load_arrays(folder / "order.npz")
        for k in stream:
            np.testing.assert_array_equal(stream[k], same[k])
    with isolated(eval_dir, "cpu") as (o, _, env):
        refs = {mw: load_case(mw) for mw in powers}
        histories = {mw: host_reference(o.j, v[0]) for mw, v in refs.items()}
        studies = ("main", "resolved")
        seal(
            eval_dir / "setup.json",
            dict(
                controls=sha(folder / "lock.json"),
                env=env,
                powers=powers,
                catalog=sha(root / "catalog.json") if testing else None,
                schemes={k: SCHEMES[k] for k in studies},
            ),
        )
        rows = []
        for scheme in studies:
            STEP_SETTINGS["match-" + scheme] = SCHEMES[scheme]
            segment = make_step(o, "match-" + scheme)
            dest = output(eval_dir / scheme)
            for key, choice in controls["models"].items():
                ck = folder / (key + ".pkl")
                require(sha(ck) == choice["checkpoint"], "Changed control model")
                with ck.open("rb") as handle:
                    state = pickle.load(handle)
                p = jax.device_put(state["state"][0])
                require(o.verify_params(p) == choice["tree"], "10D control tree mismatch")
                for mw in powers:
                    path = dest / f"{key}_{mw}.npz"
                    if not path.with_suffix(".json").exists():
                        y, info = replay(o, segment, p, histories[mw])
                        save_arrays(path, prediction=y)
                        write(
                            path.with_suffix(".json"),
                            dict(info, hash=sha(path), checkpoint=choice["checkpoint"]),
                        )
                    info = read(path.with_suffix(".json"))
                    require(
                        info["hash"] == sha(path) and info["checkpoint"] == choice["checkpoint"],
                        "Wrong replay",
                    )
                    data = dict(
                        model=key,
                        power=mw,
                        scheme=scheme,
                        updates=choice["updates"],
                        local=np.mean(choice["val"]),
                        Qe=choice["val"][1],
                        complete=info["complete"],
                        end=load_arrays(path)["prediction"].shape[0] * 2 - 2,
                        internal=sum(s["accepted"] for s in info["steps"]),
                        first=info["steps"][0]["accepted"],
                    )
                    if info["complete"]:
                        pair = Profiles(**refs[mw][1], prediction=load_arrays(path)["prediction"])
                        cross_check(pair)
                        data.update(**pair.score()[0], **decompose(pair)[0])
                    print("CONTROL", scheme, key, mw, info["complete"], data.get("te_keV"), flush=True)
                    rows.append(data)
        columns = list(dict.fromkeys(k for row in rows for k in row))
        table(eval_dir / "by_power.csv", [{k: r.get(k) for k in columns} for r in rows])
        seal(
            eval_dir / "done.json",
            dict(
                setup=sha(eval_dir / "setup.json"),
                lock=sha(folder / "lock.json"),
                scores=sha(eval_dir / "by_power.csv"),
                completed=sum(r["complete"] for r in rows),
                total=len(rows),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("phase", choices=("fit", "smoke", "validation", "test"))
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    folder = output(root / ("control10" if args.phase != "smoke" else "control10-smoke"))
    if args.phase in ("fit", "smoke"):
        with exclusive(folder), monitor(root, "control10", args.backend):
            fit(root, folder, args.backend, args.phase == "smoke")
    else:
        dest = output(args.out if args.out else folder / args.phase)
        with exclusive(dest):
            predict(root, folder, dest, args.phase == "test")
