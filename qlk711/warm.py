"""Full-epoch supervised warm starts. The only selection shot is 19 MW."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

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
    writer,
)
from multistep.protocol import SEED, TRAIN, VAL, require
from multistep.resources import monitor

from .config import MODEL_SHA
from .flux import loss_vector, subset, training
from .network import initialize, load, save
from .physics import Physics, session

BATCH = 256
EPOCHS = 3
# A separate branch gives the electron heat flux four times the relative weight.
DESIGNS = [(rate, focus) for focus in (1, 4) for rate in (1e-7, 1e-6, 3e-6, 1e-5, 3e-5)]
FILES = ("config", "dataset", "network", "flux", "physics", "warm")


def plan_epochs(length):
    rng = np.random.default_rng(SEED + 2)
    order = np.stack([rng.permutation(length) for _ in range(EPOCHS)]).astype(np.int32)
    pad = (-length) % BATCH
    return np.pad(order, ((0, 0), (0, pad)), constant_values=-1).reshape(
        EPOCHS, -1, BATCH
    ), rng.bit_generator.state


def code_hashes(names):
    paths = [Path(__file__).with_name(k + ".py") for k in names]
    paths += [
        ROOT / "multistep" / f"{key}.py" for key in ("files", "runtime", "solver", "protocol", "metrics")
    ]
    paths.append(ROOT / "tools/run_stage.py")
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def pick(rows):
    valid = [r for r in rows if r["complete"] and r["end_s"] == 80 and r["epoch"] > 0]
    require(valid and all(r["power"] == VAL for r in rows), "No valid point-warmed start or wrong split")
    best = min(valid, key=lambda r: (r["score"], r["epoch"], r["name"]))
    local = min(valid, key=lambda r: (r["valid_point"], r["epoch"], r["name"]))
    te = min(valid, key=lambda r: (r["metrics"]["te_keV"], r["score"], r["name"]))
    return {"B": best["name"], "local": local["name"], "te": te["name"], "A": "official"}


def warm(root, backend):
    data = root / "data"
    out = output(root / "warm")
    train, val, scales = training(data)
    ids, rng = plan_epochs(len(train.x))
    order = out / "order.npz"
    if not order.exists():
        save_arrays(order, ids=ids)
    np.testing.assert_array_equal(load_arrays(order)["ids"], ids)
    config = dict(
        model=MODEL_SHA,
        loss="Time-weighted per-face asinh squared error of projected GB totals",
        scales=scales.tolist(),
        batch=BATCH,
        epochs=EPOCHS,
        adam="clip 1, b1=.9, b2=.999, eps=1e-8",
        designs=DESIGNS,
        train=list(TRAIN),
        val=VAL,
        rows=len(train.x),
        seed=SEED + 2,
        order=sha(order),
        validation="B minimizes complete 19 MW profile score after at least one epoch. Also freeze the point-loss and Te winners, plus the official control.",
        data={p: sha(data / f"fine_{p}.npz") for p in (*TRAIN, VAL)},
        code=code_hashes(FILES),
    )
    with session(out, backend) as (o, net, env):
        seal(out / "config.json", dict(config, env=env))
        ah = sha(out / "config.json")
        sim = Physics(o, net)
        train, val = jax.device_put((train, val))
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())

        @jax.jit
        def run_epoch(state, inp, order, rate, channel_weights):
            def step(state, index):
                p, adam = state
                batch = subset(inp, jnp.maximum(index, 0))
                batch = batch._replace(weight=jnp.where(index >= 0, batch.weight, 0.0))

                def objective(pars):
                    vec = loss_vector(net, pars, batch)
                    return jnp.sum(vec * channel_weights) / channel_weights.sum()

                loss, grad = jax.value_and_grad(objective)(p)
                change, adam = tx.update(grad, adam, p)
                new = jax.tree.map(lambda x, d: x - rate * d, p, change)
                return (new, adam), (loss, optax.global_norm(grad))

            return jax.lax.scan(step, state, order)

        def score_channels(params, batch):
            return loss_vector(net, params, batch)

        measure = jax.jit(score_channels)

        def evaluate(name, epoch, par, **extra):
            snapshot = save(out / f"{name}.npz", par, "mlp")
            vs = np.asarray(measure(par, val))
            ts = np.asarray(measure(par, train))
            require(np.isfinite(vs).all() and np.isfinite(ts).all(), "Non-finite local evaluation")
            info, yp, yr = sim.predict(par, sim.validation)
            save_arrays(out / f"{name}_val.npz", prediction=yp, reference=yr)
            row = dict(
                name=name,
                epoch=epoch,
                **info,
                snapshot=snapshot,
                training_channels=ts.tolist(),
                validation_channels=vs.tolist(),
                valid_point=float(vs.mean()),
                binding=ah,
                **extra,
            )
            write(out / f"{name}.json", row)
            print(
                "WARM",
                name,
                "val point",
                row["valid_point"],
                "profile",
                row["score"],
                "Te",
                row["metrics"].get("te_keV"),
                flush=True,
            )
            return row

        check = out / "official.json"
        if not check.exists():
            # Check every training input against all eight original readouts.
            @jax.jit
            def discrepancy(x):
                y = net.wrapper.predict(x)

                def diff(p):
                    z = net.modes(p, x)
                    return jnp.stack([jnp.max(jnp.abs(y[k] - z[k])) for k in sorted(y)])

                return diff(net.init), diff(initialize_res)

            initialize_res = initialize(net.init, "residual")
            n = 0
            mx = np.zeros((2, 8))
            for start in range(0, len(train.x), 8192):
                v = train.x[start : start + 8192]
                mx = np.maximum(mx, np.asarray(discrepancy(v)))
                n += len(v)
            require(n == 302209 and mx.max() < 1e-9, "Failed official interface or zero residual check")
            print("ALL MODES MATCH", n, mx.max(), flush=True)
            base = evaluate("official", 0, net.init, interface_max=mx.tolist(), compared=n)
            np.testing.assert_allclose(base["score"], 0.023481250597333227, rtol=1e-7)
        rows = [read(check)]
        require(rows[0]["binding"] == ah and rows[0]["complete"], "Wrong official run")
        np.testing.assert_allclose(rows[0]["score"], 0.023481250597333227, rtol=1e-7)
        for run, (lr, focus) in enumerate(DESIGNS):
            tag = f"fit{run:02d}"
            state = (net.init, tx.init(net.init))
            ckpt = out / f"{tag}_resume.pkl"
            cursor = 0
            if ckpt.exists():
                with ckpt.open("rb") as stream:
                    saved = pickle.load(stream)
                require(
                    saved["binding"] == ah and saved["rng"] == rng and saved["run"] == run,
                    "Wrong resume state",
                )
                state = jax.device_put(saved["state"])
                cursor = saved["epoch"]
                require(int(state[1][1].count) == cursor * ids.shape[1], "Optimizer count changed")
            for epoch in range(1, EPOCHS + 1):
                name = f"{tag}_e{epoch}"
                if epoch > cursor:
                    t = perf_counter()
                    state, (loss, norm) = jax.block_until_ready(
                        run_epoch(
                            state, train, ids[epoch - 1], np.float64(lr), np.array([1.0, focus, 1.0])
                        )
                    )
                    duration = perf_counter() - t
                    require(
                        np.isfinite(loss).all() and np.isfinite(norm).all(), "Non-finite point gradient"
                    )
                    save_arrays(out / f"{name}_trace.npz", loss=loss, norm=norm)
                    evaluate(
                        name,
                        epoch,
                        state[0],
                        lr=lr,
                        focus=focus,
                        updates=epoch * ids.shape[1],
                        fit_seconds=duration,
                        clip_rate=float(np.mean(np.array(norm) > 1)),
                    )
                    with writer(ckpt) as stream:
                        pickle.dump(
                            dict(epoch=epoch, rng=rng, run=run, binding=ah, state=jax.device_get(state)),
                            stream,
                            protocol=5,
                        )
                row = read(out / f"{name}.json")
                require(row["binding"] == ah, "Wrong point-fit history")
                load(out, row["snapshot"])
                rows.append(row)
        choice = pick(rows)
        seal(
            out / "lock.json",
            dict(
                choices=choice,
                binding=ah,
                history={r["name"]: sha(out / (r["name"] + ".json")) for r in rows},
            ),
        )
        print("WARM LOCK", choice, flush=True)


def frozen(root, which="B"):
    folder = root / "warm"
    cfg = read(folder / "config.json")
    lock = read(folder / "lock.json")
    require(
        lock["binding"] == sha(folder / "config.json") and cfg["code"] == code_hashes(FILES),
        "Warm source changed",
    )
    for p in (*TRAIN, VAL):
        require(sha(root / "data" / f"fine_{p}.npz") == cfg["data"][str(p)], "Rebuilt data changed")
    rows = []
    for n, d in lock["history"].items():
        path = folder / (n + ".json")
        require(sha(path) == d, "Changed point validation")
        rows.append(read(path))
    require(pick(rows) == lock["choices"] and len(rows) == 1 + len(DESIGNS) * EPOCHS, "Wrong selection")
    selected = read(folder / (lock["choices"][which] + ".json"))
    return load(folder, selected["snapshot"]), selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    args = cli.parse_args()
    dest = output(args.root)
    with exclusive(dest), monitor(dest, "warm", args.backend):
        warm(dest, args.backend)
