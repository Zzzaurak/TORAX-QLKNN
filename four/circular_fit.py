"""Fine-tune three temporal windows with either physical or frozen old-domain targets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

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

from . import circular_windows as windows
from . import geometry_fit as baseline
from .design import SEEDS
from .native_profile import device
from .transfer_average import mean_parameters, verified

MEMBERS = tuple(f"{a}{i}" for a in windows.ARMS for i in range(5))
MEANS = tuple(a + "_avg" for a in windows.ARMS)
MODELS = ("initial", *MEMBERS, *MEANS)


def configuration(old, base, root, env):
    origin = verified(base)["OldOld"]
    observed = base / "geometry-adaptation/fit"
    previous = read(observed / "lock.json")
    require(
        previous["models"]["initial"]["sha256"] == origin[1]["sha256"],
        "Different initial model",
    )
    return {
        "protocol": sha(windows.DOC),
        "code": sha(Path(__file__)),
        "deps": {
            k: sha(ROOT / k)
            for k in [
                "four/geometry_fit.py",
                "four/circular_windows.py",
                "four/transfer_average.py",
                "qlk711/flux.py",
                "qlk711/network.py",
                "four/expansion.py",
            ]
        },
        "input": sha(root / "data/input.json"),
        "power": {str(p): sha(old / "data" / f"fine_{p}.npz") for p in TRAIN},
        "prior": sha(observed / "lock.json"),
        "initial": origin[1]["sha256"],
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "orders": {
            k: baseline.schedules(302209, n * 17) for k, n in windows.NODES.items()
        },
        "steps": baseline.UPDATES,
        "half": baseline.HALF,
        "lr": baseline.LR,
        "env": env,
    }, origin


def targets(net, initial, old):
    import jax

    @jax.jit
    def predict(x):
        return net.total(initial, x)

    n = 8192

    def batch(i):
        x = old.x[i : i + n]
        pad = np.pad(x, ((0, n - len(x)), (0, 0)), mode="edge")
        return np.asarray(predict(pad))[: len(x)]

    y = np.concatenate([batch(i) for i in range(0, len(old.x), n)])
    require(
        y.shape == old.y.shape and y.dtype == np.float64 and np.isfinite(y).all(),
        "Invalid teacher targets",
    )
    return old._replace(y=y)


def indices(arm, seed):
    require(arm in windows.ARMS, "Invalid comparison")
    size = windows.NODES[arm.removesuffix("_keep")] * 17
    a, _, b = baseline.order(seed, 302209, size)
    return np.concatenate([a, 302209 + b], axis=1)


def run(old, base, root, backend):
    import jax

    from qlk711.config import configuration as setup
    from qlk711.network import Network, load, save
    from qlk711.stock import export_plain

    env = device(backend)
    setup()
    signature, prior = configuration(old, base, root, env)
    dest = output(root / "fit")
    with exclusive(dest):
        blocks = [flux.get_block(old / "data", mw) for mw in TRAIN]
        scales = flux.fit_scales(blocks)
        raw = flux.flatten(blocks, scales)
        require(len(raw.x) == 302209, "Power pool size")
        data = windows.get(root)
        net = Network()
        initial = load(*prior)
        mimicked = targets(net, initial, raw)
        seal(dest / "plan.json", signature)
        runner = baseline.compiler(net)
        records = {"initial": save(dest / "initial.npz", initial, "mlp")}
        losses = {}
        exports = {}
        for arm in windows.ARMS:
            key = arm.removesuffix("_keep")
            old_batch = mimicked if arm.endswith("_keep") else raw
            extra = flux.flatten([data[key]], scales)
            bank = jax.device_put(
                flux.Batch(
                    *(
                        np.concatenate([x, y])
                        for x, y in zip(old_batch, extra, strict=True)
                    )
                )
            )
            members = []
            for i, seed in enumerate(SEEDS):
                name = arm + str(i)
                ids = indices(arm, seed)
                require(
                    ids.max() < len(bank.x) and ids.shape == (1200, 256),
                    "Outside training range",
                )
                (p, state), trace = runner(initial, bank, ids)
                history = np.asarray(trace)
                require(
                    int(state[1][0].count) == 1200
                    and history.shape == (1200, 3)
                    and np.isfinite(history).all(),
                    "Unfinished training",
                )
                records[name] = save(dest / (name + ".npz"), p, "mlp")
                members.append(load_arrays(dest / records[name]["file"]))
                losses[name] = history
                print("FIT", name, seed, history.mean(axis=0).tolist(), flush=True)
            name = arm + "_avg"
            avg = mean_parameters(members)
            path = dest / (name + ".npz")
            if not path.exists():
                save_arrays(path, **avg)
            z = load_arrays(path)
            require(set(avg) == set(z), "Wrong averaged structure")
            for k in avg:
                np.testing.assert_array_equal(z[k], avg[k])
            records[name] = {"file": path.name, "sha256": sha(path), "variant": "mlp"}
            model = dest / (name + ".qlknn")
            export_plain(dest, records[name], model)
            exports[name] = sha(model)
        require(
            set(records) == set(MODELS) and set(losses) == set(MEMBERS),
            "Incomplete fit",
        )
        if not (dest / "history.npz").exists():
            save_arrays(dest / "history.npz", **losses)
        saved = load_arrays(dest / "history.npz")
        for k, v in losses.items():
            np.testing.assert_array_equal(saved[k], v)
        observed = baseline.catalogue(old, base, base / "geometry-adaptation")
        drift = {}
        for suffix in (*map(str, range(5)), "_avg"):
            a = load_arrays(dest / ("early" + suffix + ".npz"))
            directory, record = observed["circle" + suffix]
            b = load_arrays(directory / record["file"])
            require(a.keys() == b.keys(), "Structure mismatch")
            drift[suffix] = max(float(np.max(abs(a[k] - b[k]))) for k in a)
        seal(
            dest / "lock.json",
            {
                "plan": sha(dest / "plan.json"),
                "history": sha(dest / "history.npz"),
                "models": records,
                "native": exports,
                "teacher": hashlib.sha256(
                    mimicked.y.astype("<f8").tobytes()
                ).hexdigest(),
                "repeat": drift,
            },
        )
        print(
            "LOCK",
            len(losses) * 1200,
            "updates",
            env["device"],
            "maximum repeat gap",
            max(drift.values()),
            flush=True,
        )


def catalogue(old, base, root):
    p = root / "fit"
    cfg = read(p / "plan.json")
    require(
        cfg["env"]["x64"] and cfg == configuration(old, base, root, cfg["env"])[0],
        "Training input mismatch",
    )
    rec = read(p / "lock.json")
    require(
        rec["plan"] == sha(p / "plan.json")
        and rec["history"] == sha(p / "history.npz")
        and set(rec["models"]) == set(MODELS)
        and set(rec["native"]) == set(MEANS),
        "Incomplete lock",
    )
    for name, r in rec["models"].items():
        require(
            r
            == {
                "file": name + ".npz",
                "sha256": sha(p / (name + ".npz")),
                "variant": "mlp",
            },
            "Changed network",
        )
    for name, h in rec["native"].items():
        require(h == sha(p / (name + ".qlknn")), "Changed deployment file")
    return {name: (p, r) for name, r in rec["models"].items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "base", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    run(**vars(cli.parse_args()))
