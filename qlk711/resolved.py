"""Independent onset experiment at one eighth of a second, with a locked local-fit pool."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import CANDIDATES, SEED, UPDATES, VAL, require
from multistep.resources import monitor

from .checks import acceptance
from .fit import FIT_FILES, Run, freeze
from .flux import training
from .longfit import RESOLVED, lock
from .network import load
from .physics import session
from .protocol import Arm, method, schedule711
from .rollout import Simulator
from .study import SEEDS
from .warm import code_hashes


@dataclass(frozen=True)
class ExtendedArm(Arm):
    """The original rollout arm, with initializers from the long-fit pool."""

    def __post_init__(self):
        require(self.init in ("local", "point", "guarded"), "Unrecognized resolved initializer")
        Arm(**{**vars(self), "init": "local"})


def arms():
    return [
        ExtendedArm("local2", method("multi2"), init="local"),
        ExtendedArm("local8", method("multi8"), init="local"),
        ExtendedArm("point8", method("multi8"), init="point"),
        ExtendedArm("best_reset8", method("single8"), init="guarded"),
        ExtendedArm("best2", method("multi2"), init="guarded"),
        ExtendedArm("best8", method("multi8"), init="guarded"),
        ExtendedArm("best_te2", method("multi2"), init="guarded", lr=1e-5, te_weight=4.0, start_bias=24),
        ExtendedArm("best_te8", method("multi8"), init="guarded", lr=1e-5, te_weight=4.0, start_bias=24),
    ]


def initializers(root):
    settings = lock(root)["choices"]
    return dict(local="local", point=settings["point"], guarded=settings["guarded"])


def ranking(root):
    stage = root / "resolved"
    freeze(root, stage, arms(), "resolved", True)
    warm = lock(root)
    candidates = []
    limit = None
    for name in warm["history"]:
        record = read(root / "longfit" / (name + ".json"))
        if record["complete"]:
            candidates.append(
                dict(
                    phase="longfit",
                    arm=name,
                    update=record["updates"],
                    directory="longfit",
                    metrics=record["metrics"],
                    snapshot=record["snapshot"],
                )
            )
            if name == warm["choices"]["guarded"]:
                limit = record["score"]
    require(limit is not None, "Missing extended baseline")
    for arm in arms():
        path = stage / arm.key
        for i in CANDIDATES:
            v = read(path / f"val_{i:03}.json")
            require(v["power"] == VAL, "Unexpected validation split")
            if v["complete"]:
                candidates.append(
                    dict(
                        phase="resolved",
                        arm=arm.key,
                        update=i,
                        directory=str(path.relative_to(root)),
                        metrics=v["metrics"],
                        snapshot=v["snapshot"],
                    )
                )

    def tie(v):
        return (v["phase"] != "longfit", v["update"], v["arm"])

    def by_te(v):
        return (v["metrics"]["te_keV"], v["metrics"]["score"], *tie(v))

    def by_all(v):
        return (v["metrics"]["score"], v["metrics"]["te_keV"], *tie(v))

    guard = [v for v in candidates if v["metrics"]["score"] <= limit]
    return dict(
        total=min(candidates, key=by_all),
        te=min(candidates, key=by_te),
        guarded=min(guard, key=by_te),
        count=len(candidates),
        limit=limit,
        lock=sha(stage / "lock.json"),
    )


def repeat_arms(root):
    choices = ranking(root)
    require(choices == read(root / "resolved/selected.json"), "Resolved selection changed")
    keys = {"best8"}
    if choices["guarded"]["phase"] == "resolved" and choices["guarded"]["update"] > 0:
        keys.add(choices["guarded"]["arm"])
    return [a for a in arms() if a.key in keys]


def fit(root, backend, cap, seed):
    main = seed == SEED
    phase = "resolved" if main else "resolved_repeat"
    label = "resolved" if main else f"resolved_{seed}"
    group = arms() if main else repeat_arms(root)
    folder = output(root / label)
    init = initializers(root)
    train, val, _ = training(root / "data")
    arrays, rng = schedule711(len(train.x), seed)
    shared = folder / "schedule.npz"
    if not shared.exists():
        save_arrays(shared, **arrays)
    saved = load_arrays(shared)
    for k, v in arrays.items():
        np.testing.assert_array_equal(v, saved[k])
    seal(folder / "rng.json", rng)
    with session(folder, backend) as (o, net, env):
        start_weights = {}
        for key, name in init.items():
            src = root / "longfit"
            start_weights[key] = load(src, read(src / (name + ".json"))["snapshot"])
        design = dict(
            phase=phase,
            seed=seed,
            schedule=sha(shared),
            rng=sha(folder / "rng.json"),
            arms=[a.as_dict() for a in group],
            warm=sha(root / "warm/lock.json"),
            train_cap=cap,
            eval_cap=128,
            tolerance=1e-5,
            dt=RESOLVED,
            env=env,
            code=code_hashes(FIT_FILES),
            parent=dict(
                study=sha(Path(__file__)),
                sources=init,
                extended=sha(root / "longfit/lock.json"),
                original=None if main else sha(root / "resolved/selected.json"),
            ),
            objectives=["minimum 19 MW score", "minimum 19 MW Te RMSE"],
            updates=UPDATES,
            candidates=CANDIDATES,
            batch=256,
            optimizer="reset Adam per arm, clip global norm before Adam (1.0)",
        )
        seal(folder / "design.json", design)
        binding = sha(folder / "design.json")
        sim = Simulator(o, net, train, val, cap, RESOLVED)
        for i, arm in enumerate(group):
            exp = Run(
                output(folder / arm.key), sim, arm, start_weights[arm.init], arrays, phase, binding, rng
            )
            check = exp.folder / "check.json"
            if not check.exists() or not read(check).get("passed"):
                acceptance(exp, i == 0, check)
            proof = read(check)
            require(proof["passed"] and proof["binding"] == exp.key, "Stale acceptance")
            exp.train(UPDATES)
            first = read(exp.folder / "val_000.json")
            src = read(root / "longfit" / (init[arm.init] + ".json"))
            require(first["snapshot"]["sha256"] == src["snapshot"]["sha256"], "Wrong initialization")
            np.testing.assert_allclose(first["score"], src["score"], rtol=1e-8)
        freeze(root, folder, group, phase)
    if main:
        selected = ranking(root)
        seal(folder / "selected.json", selected)
        print("RESOLVED LOCK", selected, flush=True)
    else:
        print("REPLICA LOCK", seed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    cli.add_argument("--seed", type=int, choices=(SEED, *SEEDS), default=SEED)
    cli.add_argument("--cap", type=int, choices=range(16, 129), default=32)
    args = cli.parse_args()
    root = args.root.resolve()
    with exclusive(root), monitor(root, f"resolved_{args.seed}", args.backend):
        fit(root, args.backend, args.cap, args.seed)
