"""Continue two *training-only* 24-pass fits. No new test access or catalog changes.

This is an exploratory follow-up after the primary test. Learning rate decay,
EMA, sampling and validation times are fixed before starting. Keep both Adam
moments from the corresponding archived 24-pass checkpoint.
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from multistep.files import (
    exclusive,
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

from .catalog import check_validation, validation_reference
from .coarse import paired
from .flux import flatten, loss_vector, subset, training
from .longfit import PROGRAMS, RESOLVED, lock
from .network import load, save, validate
from .physics import Physics, session
from .warm import code_hashes

EPOCHS = (24, 36, 48, 72, 96, 144, 192)
STREAMS = ("fine", "paired")
MOMENTUM = 0.999
RATES = (3e-5, 1e-6)
STEPS = 1181
FILES = (*PROGRAMS, "catalog", "anneal")


def rate(epoch):
    require(EPOCHS[0] < epoch <= EPOCHS[-1], "Out-of-range additional epoch")
    r = (epoch - EPOCHS[0] - 1) / (EPOCHS[-1] - EPOCHS[0] - 1)
    return RATES[1] + 0.5 * (RATES[0] - RATES[1]) * (1 + math.cos(math.pi * r))


def indices(epoch, length, width):
    """The fine and second streams shuffle independently. Restarting needs only the epoch."""
    rng = np.random.default_rng([SEED, epoch, width])
    v = rng.permutation(length).astype(np.int32)
    return np.pad(v, (0, (-length) % width), constant_values=-1).reshape(-1, width)


def train_epoch(net):
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

    def loss(p, data, index):
        b = subset(data, jnp.maximum(index, 0))
        b = b._replace(weight=jnp.where(index >= 0, b.weight, 0.0))
        return loss_vector(net, p, b).mean()

    @jax.jit
    def run(state, fine, coarse, plan, alpha, lr):
        def update(state, ids):
            p, opt, ema = state

            def objective(x):
                return alpha * loss(x, fine, ids[0]) + (1 - alpha) * loss(x, coarse, ids[1])

            val, g = jax.value_and_grad(objective)(p)
            change, opt = tx.update(g, opt, p)
            p = jax.tree.map(lambda a, d: a - lr * d, p, change)
            ema = jax.tree.map(lambda a, b: MOMENTUM * a + (1 - MOMENTUM) * b, ema, p)
            return (p, opt, ema), (val, optax.global_norm(g))

        return jax.lax.scan(update, state, plan)

    return run


def restore(root, dest, stream):
    start = root / "longfit"
    resume = dest / (stream + ".pkl")
    initial = not resume.exists()
    path = start / (stream + "_q1.pkl") if initial else resume
    config = start if initial else dest
    binding = sha(config / "design.json")
    with path.open("rb") as h:
        rec = pickle.load(h)
    key = (binding, stream, 1) if initial else (binding, stream)
    require(rec["key"] == key and rec["epoch"] in EPOCHS, "Incorrect saved progress")
    epoch = rec["epoch"]
    if initial:
        require(epoch == 24, "Need the original full 24-pass checkpoint")
        p, opt = rec["state"]
        state = (p, opt, p)
    else:
        state = rec["state"]
    require(int(state[1][1].count) == STEPS * epoch, "Wrong Adam iteration")
    validate(state[0], "mlp")
    validate(state[2], "mlp")
    if initial:
        name = stream + "_q1_e24"
        src = start
    else:
        name = f"{stream}_{epoch}_raw"
        src = dest
    expected = load(src, read(src / (name + ".json"))["snapshot"])
    for a, b in zip(jax.tree.leaves(state[0]), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)
    return epoch, jax.device_put(state)


def record(dest, sim, point, p, train, val, stream, epoch, kind):
    name = f"{stream}_{epoch}_{kind}"
    info, pred, truth = sim.predict(p, sim.validation)
    snap = save(dest / (name + ".npz"), p, "mlp")
    path = dest / (name + "_val.npz")
    save_arrays(path, prediction=pred, reference=truth)
    local, cv = [np.asarray(point(p, b)) for b in (train, val)]
    require(np.isfinite([local, cv]).all(), "Nonfinite local loss")
    row = dict(
        **info,
        name=name,
        epoch=epoch,
        stream=stream,
        kind=kind,
        snapshot=snap,
        updates=epoch * STEPS,
        lr=rate(epoch) if epoch > 24 else RATES[0],
        profiles=sha(path),
        binding=sha(dest / "design.json"),
        train_point=local.tolist(),
        valid_point=cv.tolist(),
    )
    write(dest / (name + ".json"), row)
    print("ANNEAL", name, info["score"], info["metrics"].get("te_keV"), cv.mean(), flush=True)


def choose(rows, limit):
    require(rows and all(r["power"] == VAL for r in rows), "Only validation can select")
    eligible = [r for r in rows if r["complete"] and r["end_s"] == 80 and r["score"] <= limit]
    require(eligible, "No acceptable local fit")
    return min(eligible, key=lambda r: (r["metrics"]["te_keV"], r["score"], r["epoch"], r["name"]))[
        "name"
    ]


def check(root, dest):
    cfg = read(dest / "design.json")
    require(
        cfg["code"] == code_hashes(FILES)
        and cfg["longfit"] == sha(root / "longfit/lock.json")
        and cfg["catalog"] == sha(root / "catalog.json")
        and cfg["dt"] == RESOLVED
        and cfg["epochs"] == list(EPOCHS)
        and cfg["rates"] == list(RATES)
        and cfg["momentum"] == MOMENTUM,
        "The continuation design changed",
    )
    binding = sha(dest / "design.json")
    target = validation_reference()
    records = []
    for stream in STREAMS:
        for epoch in EPOCHS:
            for kind in ("raw",) if epoch == 24 else ("raw", "ema"):
                name = f"{stream}_{epoch}_{kind}"
                r = check_validation(dest, name, target)
                require(
                    r["binding"] == binding
                    and r["name"] == name
                    and r["epoch"] == epoch
                    and r["stream"] == stream
                    and r["kind"] == kind
                    and r["updates"] == STEPS * epoch
                    and r["profiles"] == sha(dest / (name + "_val.npz")),
                    "Invalid extended validation",
                )
                if epoch == 24:
                    base = read(root / "longfit" / (stream + "_q1_e24.json"))
                    require(
                        r["snapshot"]["sha256"] == base["snapshot"]["sha256"], "Changed starting model"
                    )
                    np.testing.assert_allclose(r["score"], base["score"], rtol=1.0e-8, atol=1.0e-12)
                records.append(r)
    results = []
    for stream in STREAMS:
        group = [r for r in records if r["stream"] == stream]
        require(group[0]["complete"], "Incomplete baseline")
        results.append(choose(group, group[0]["score"]))
    best = choose(records, read(dest / "paired_24_raw.json")["score"])
    rows = [
        {
            "name": r["name"],
            "stream": r["stream"],
            "epoch": r["epoch"],
            "kind": r["kind"],
            "lr": r["lr"],
            "train": np.mean(r["train_point"]),
            "local": np.mean(r["valid_point"]),
            "Qe": r["valid_point"][1],
            "complete": r["complete"],
            "te_keV": r["metrics"].get("te_keV"),
            "score": r["score"],
            "updates": r["updates"],
        }
        for r in records
    ]
    table(dest / "validation.csv", rows)
    receipt = {
        "binding": binding,
        "val": sha(dest / "validation.csv"),
        "winners": dict(zip(STREAMS, results, strict=True)),
        "chosen": best,
        "records": {r["name"]: sha(dest / (r["name"] + ".json")) for r in records},
    }
    seal(dest / "lock.json", receipt)
    return receipt


def run(root, dest, backend):
    lock(root)
    if (dest / "lock.json").exists():
        print("ALREADY LOCKED", check(root, dest)["chosen"], flush=True)
        return
    train, val, scales = training(root / "data")
    coarse = flatten([paired(root / "data", root / "coarse", p)[1] for p in TRAIN], scales)
    require(len(coarse.x) == 151130 and len(train.x) == 302209, "Changed point pools")
    with session(dest, backend) as (o, net, env):
        src = root / "longfit"
        cfg = {
            "catalog": sha(root / "catalog.json"),
            "longfit": sha(src / "lock.json"),
            "exploratory": True,
            "code": code_hashes(FILES),
            "env": env,
            "dt": RESOLVED,
            "epochs": EPOCHS,
            "rates": RATES,
            "momentum": MOMENTUM,
            "seed": SEED,
            "streams": STREAMS,
            "initial": {s: sha(src / (s + "_q1.pkl")) for s in STREAMS},
        }
        seal(dest / "design.json", cfg)
        binding = sha(dest / "design.json")
        sim = Physics(o, net, RESOLVED)
        point = jax.jit(lambda p, b: loss_vector(net, p, b))
        train, val, coarse = jax.device_put((train, val, coarse))
        epoch_step = train_epoch(net)
        for stream in STREAMS:
            cursor, state = restore(root, dest, stream)
            if cursor == 24:
                record(dest, sim, point, state[0], train, val, stream, 24, "raw")
            alpha = np.float64(1.0 if stream == "fine" else 0.5)
            for epoch in range(cursor + 1, EPOCHS[-1] + 1):
                ids = (indices(epoch, len(train.x), 256), indices(epoch, len(coarse.x), 128))
                require(len(ids[0]) == len(ids[1]) == STEPS, "Uneven training plan")
                state, (values, norms) = epoch_step(
                    state, train, coarse, ids, alpha, np.float64(rate(epoch))
                )
                require(
                    np.isfinite(values).all()
                    and np.isfinite(norms).all()
                    and int(state[1][1].count) == epoch * STEPS,
                    "Incomplete annealing",
                )
                save_arrays(dest / f"{stream}_{epoch}_trace.npz", loss=values, norm=norms)
                if epoch in EPOCHS:
                    record(dest, sim, point, state[0], train, val, stream, epoch, "raw")
                    record(dest, sim, point, state[2], train, val, stream, epoch, "ema")
                    with writer(dest / (stream + ".pkl")) as h:
                        pickle.dump(
                            {"key": (binding, stream), "epoch": epoch, "state": jax.device_get(state)},
                            h,
                            protocol=5,
                        )
                    print("SAVED", stream, epoch, flush=True)
        receipt = check(root, dest)
        print("ANNEAL LOCKED", receipt["chosen"], receipt["winners"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = cli.parse_args()
    root = args.root.resolve()
    out = output(root / "extended/point")
    with exclusive(out), monitor(root, "extended_point", args.backend):
        run(root, out, args.backend)
