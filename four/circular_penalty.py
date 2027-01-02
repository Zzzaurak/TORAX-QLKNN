"""Controlled loss weights for retaining old power predictions during transfer."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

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

from . import circular_fit as source
from . import circular_predict as forecast
from . import circular_windows as windows
from . import geometry_fit as baseline
from .design import SEEDS
from .native_profile import device
from .transfer_average import mean_parameters

DOC = ROOT / "four/CIRCULAR_PENALTY.zh-CN.md"
STRENGTHS = (1, 16, 256)
ARMS = {f"{k}{n}": (k, n) for k in ("full", "late") for n in STRENGTHS}
MEMBERS = tuple(f"{a}_{i}" for a in ARMS for i in range(5))
MEANS = tuple(a + "_avg" for a in ARMS)
MODELS = ("initial", *MEMBERS, *MEANS)


def configuration(old, runs, env):
    prior = runs / "circular-history"
    base, initial = source.configuration(old, runs, prior, env)
    base.update(
        protocol=sha(DOC),
        code=sha(Path(__file__)),
        history=sha(prior / "fit/lock.json"),
        preparation=sha(Path(source.__file__)),
        forecast=sha(Path(forecast.__file__)),
        models=list(MODELS),
        arms={k: list(v) for k, v in ARMS.items()},
    )
    return base, initial


def bank(old, new, n):
    require(n in STRENGTHS, "Unexpected weight")

    def scale(x, m):
        return x._replace(weight=x.weight * (2.0 * m / (1.0 + n)))

    return flux.Batch(
        *(
            np.concatenate([x, y])
            for x, y in zip(scale(old, n), scale(new, 1), strict=True)
        )
    )


def scorer(net):
    import jax

    @jax.jit
    def loss(p, b):
        return flux.loss_vector(net, p, b)

    def calc(p, data):
        total = np.zeros(3)
        for start in range(0, len(data.x), 8192):
            v = flux.Batch(*(a[start : start + 8192] for a in data))
            total += np.asarray(loss(p, v)) * len(v.x)
        return total / len(data.x)

    return calc


def run(old, runs, root, backend):
    import jax

    from qlk711.config import configuration as setup
    from qlk711.network import Network, load, save
    from qlk711.stock import export_plain

    env = device(backend)
    setup()
    directory = runs / "circular-history"
    previous = source.catalogue(old, runs, directory)
    cfg, prior = configuration(old, runs, env)
    observed = read(directory / "fit/lock.json")
    dest = output(root / "fit")
    with exclusive(dest):
        seal(dest / "plan.json", cfg)
        blocks = [flux.get_block(old / "data", mw) for mw in TRAIN]
        scales = flux.fit_scales(blocks)
        power = flux.flatten(blocks, scales)
        require(len(power.x) == 302209, "Different power pool")
        whole = windows.get(directory)
        net = Network()
        start = load(*prior)
        teacher = source.targets(net, start, power)
        checksum = hashlib.sha256(teacher.y.astype("<f8").tobytes()).hexdigest()
        require(checksum == observed["teacher"], "Use the original frozen outputs")
        pools = {k: flux.flatten([whole[k]], scales) for k in ("full", "late")}
        metrics = scorer(net)

        def local(params):
            return np.stack(
                [
                    metrics(params, g)
                    for g in (teacher, power, pools["full"], pools["late"])
                ]
            )

        local_stats = {"initial": local(start)}
        train = baseline.compiler(net)
        records = {"initial": save(dest / "initial.npz", start, "mlp")}
        reproduced = {}
        exports = {}
        losses = {}
        ordered = {}
        for arm, (k, n) in ARMS.items():
            samples = jax.device_put(bank(teacher, pools[k], n))
            members = []
            for i, seed in enumerate(SEEDS):
                name = f"{arm}_{i}"
                idx = source.indices(k + "_keep", seed)
                require(
                    idx.shape == (1200, 256)
                    and idx.min() >= 0
                    and idx.max() < len(samples.x),
                    "Different batch",
                )
                ordered[name] = hashlib.sha256(idx.astype("<i4").tobytes()).hexdigest()
                (p, opt), hist = train(start, samples, idx)
                hist = np.asarray(hist)
                require(
                    hist.shape == (1200, 3)
                    and np.isfinite(hist).all()
                    and int(opt[1][0].count) == 1200,
                    "Unfinished fit",
                )
                records[name] = save(dest / (name + ".npz"), p, "mlp")
                local_stats[name] = local(p)
                losses[name] = hist
                members.append(load_arrays(dest / records[name]["file"]))
                print(
                    "PENALTY",
                    name,
                    "loss",
                    hist.mean(),
                    "distances",
                    local_stats[name].mean(axis=1).tolist(),
                    flush=True,
                )
            name = arm + "_avg"
            avg = mean_parameters(members)
            path = dest / (name + ".npz")
            if not path.exists():
                save_arrays(path, **avg)
            actual = load_arrays(path)
            require(avg.keys() == actual.keys(), "Mean structure")
            for field, val in actual.items():
                np.testing.assert_array_equal(val, avg[field])
            records[name] = {"file": path.name, "sha256": sha(path), "variant": "mlp"}
            local_stats[name] = local(load(dest, records[name]))
            plain = dest / (name + ".qlknn")
            export_plain(dest, records[name], plain)
            exports[name] = sha(plain)
            if n == 1:
                for i in (*map(str, range(5)), "avg"):
                    key = f"{arm}_{i}"
                    old_key = k + "_keep" + ("_avg" if i == "avg" else i)
                    d, v = previous[old_key]
                    a = load_arrays(dest / records[key]["file"])
                    b = load_arrays(d / v["file"])
                    require(a.keys() == b.keys(), "Prior structure")
                    reproduced[key] = max(float(abs(a[q] - b[q]).max()) for q in a)
        require(
            set(records) == set(local_stats) == set(MODELS)
            and set(losses) == set(MEMBERS)
            and len(reproduced) == 12,
            "Inventory",
        )
        for filename, content in (("history", losses), ("local", local_stats)):
            target = dest / (filename + ".npz")
            if not target.exists():
                save_arrays(target, **content)
            saved = load_arrays(target)
            require(content.keys() == saved.keys(), "Invalid columns")
            for k, v in content.items():
                require(np.isfinite(v).all(), "Nonfinite loss")
                np.testing.assert_array_equal(saved[k], v)
        seal(
            dest / "lock.json",
            {
                "plan": sha(dest / "plan.json"),
                "history": sha(dest / "history.npz"),
                "local": sha(dest / "local.npz"),
                "teacher": checksum,
                "models": records,
                "native": exports,
                "ordered": ordered,
                "repeat": reproduced,
            },
        )
        print(
            "LOCK",
            len(losses) * 1200,
            "updates",
            env["device"],
            "parameter repeat",
            max(reproduced.values()),
            flush=True,
        )


def catalogue(old, base, root):
    p = root / "fit"
    plan = read(p / "plan.json")
    require(
        plan["env"]["x64"] and plan == configuration(old, base, plan["env"])[0],
        "Input change",
    )
    lock = read(p / "lock.json")
    require(
        lock["plan"] == sha(p / "plan.json")
        and lock["history"] == sha(p / "history.npz")
        and lock["local"] == sha(p / "local.npz")
        and set(lock["models"]) == set(MODELS)
        and set(lock["native"]) == set(MEANS),
        "Stale results",
    )
    for k, v in lock["models"].items():
        require(
            v
            == {"file": k + ".npz", "sha256": sha(p / (k + ".npz")), "variant": "mlp"},
            "Model changed",
        )
    for k, h in lock["native"].items():
        require(sha(p / (k + ".qlknn")) == h, "Different export")
    return {k: (p, r) for k, r in lock["models"].items()}


def main(args):
    if args.stage == "fit":
        run(args.old, args.runs, args.root, args.backend)
    else:
        with patch.object(forecast, "fit", sys.modules[__name__]):
            forecast.run(args.old, args.runs, args.root, args.stage, args.backend)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("stage", choices=("fit", *windows.CASES))
    cli.add_argument("--backend", choices=("gpu", "cpu"), required=True)
    main(cli.parse_args())
