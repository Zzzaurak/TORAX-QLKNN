"""Post-test replication of two already specified fine-start recipes.

This supplemental run deliberately cannot enter the sealed main catalog.
It evaluates two new schedules after seeing the first schedule's test results,
so all outcomes are exploratory. The original 19 MW winners remain unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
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
)
from multistep.metrics import Profiles
from multistep.protocol import CANDIDATES, SEED, TEST, TIMES, UPDATES, require
from multistep.resources import monitor
from multistep.selection import validate_steps

from .audit import decompose
from .catalog import check_validation, validation_reference
from .checks import acceptance
from .fit import FIT_FILES, Run, inspect_arm
from .flux import training
from .longfit import RESOLVED
from .network import load
from .physics import session
from .protocol import schedule711
from .resolved import arms, initializers
from .rollout import Simulator
from .study import SEEDS
from .warm import code_hashes

METHODS = ("best_te2", "best_te8")
RULES = ("fixed", "score", "te")
FILES = (*FIT_FILES, "resolved", "followup", "study", "longfit")


def conduct(root, dest, backend):
    registry = read(root / "catalog.json")
    source = root / "test/resolved/done.json"
    require(
        read(source)["catalog"] == sha(root / "catalog.json") and not read(source)["incomplete"],
        "This is a follow-up to the completed original test only",
    )
    selected = initializers(root)["guarded"]
    warm = read(root / "longfit" / (selected + ".json"))
    chosen = [a for a in arms() if a.key in METHODS]
    require(tuple(a.key for a in chosen) == METHODS, "Unknown replication arm")
    prior = read(root / "resolved/lock.json")
    fixed = {k: prior["records"][k]["score"]["update"] for k in METHODS}
    require(fixed == {"best_te2": 60, "best_te8": 100}, "The original fixed-update question changed")
    target = validation_reference()
    train, val, _ = training(root / "data")
    with session(dest, backend) as (o, net, env):
        base = load(root / "longfit", warm["snapshot"])
        cfg = dict(
            design="Exploratory after inspecting the test split. Reuse the same two independent schedules.",
            before=sha(source),
            catalog=sha(root / "catalog.json"),
            selection=sha(root / "resolved/selected.json"),
            original=sha(root / "resolved/lock.json"),
            fixed=fixed,
            seeds=SEEDS,
            paired_orders={str(s): sha(root / f"resolved_{s}/schedule.npz") for s in SEEDS},
            env=env,
            source=code_hashes(FILES),
            dt=RESOLVED,
            tol=1e-5,
            cap=32,
            eval_cap=128,
            arms=[a.as_dict() for a in chosen],
            warm=warm["snapshot"],
            updates=UPDATES,
        )
        seal(dest / "design.json", cfg)
        binding = sha(dest / "design.json")
        sim = Simulator(o, net, train, val, 32, RESOLVED)
        first = True
        registry2 = {}
        for seed in SEEDS:
            arrays, rng = schedule711(len(train.x), seed)
            expected = load_arrays(root / f"resolved_{seed}/schedule.npz")
            for k in expected:
                np.testing.assert_array_equal(expected[k], arrays[k])
            tag = output(dest / f"seed_{seed}")
            for arm in chosen:
                folder = output(tag / arm.key)
                task = Run(folder, sim, arm, base, arrays, "followup", binding, rng)
                path = folder / "check.json"
                if not path.is_file() or not read(path).get("passed"):
                    acceptance(task, first, path)
                first = False
                task.train(UPDATES)
                result = inspect_arm(folder, binding, arm, arrays, 32)
                vals = {i: check_validation(folder, f"val_{i:03}", target) for i in CANDIDATES}
                require(
                    vals[0]["snapshot"]["sha256"] == warm["snapshot"]["sha256"], "Wrong starting weights"
                )
                for key in RULES:
                    i = fixed[arm.key] if key == "fixed" else result["selected"][key]["update"]
                    v = vals[i]
                    require(v["complete"], "Cannot score an incomplete candidate")
                    registry2[f"{seed}.{arm.key}.{key}"] = dict(
                        update=i,
                        validation=v["metrics"],
                        snapshot=v["snapshot"],
                        folder=str(folder.relative_to(dest)),
                        result=sha(folder / "result.json"),
                    )
        seal(dest / "lock.json", dict(design=binding, records=registry2))
        print("SUPPLEMENT LOCK", sha(dest / "lock.json"), flush=True)
        predictions = output(dest / "profiles")
        known = {}
        rows = []
        for seed in (SEED, *SEEDS):
            for method in METHODS:
                for rule in RULES:
                    if seed == SEED:
                        label = f"resolved.{method}." + ("score" if rule == "fixed" else rule)
                        rec = registry["entries"][label]
                        metrics = rec["metrics"]
                    else:
                        rec = registry2[f"{seed}.{method}.{rule}"]
                        metrics = rec["validation"]
                    snap = rec["snapshot"]
                    digest = snap["sha256"]
                    if seed != SEED and digest not in known:
                        p = load(dest / rec["folder"], snap)
                        v, _, _ = sim.predict(p, sim.validation)
                        require(v["complete"], "Supplement recheck failed")
                        for k, x in metrics.items():
                            np.testing.assert_allclose(x, v["metrics"][k], rtol=1e-8, atol=1e-12)
                        known[digest] = p
                    for mw in TEST:
                        grid, y = reference(mw)
                        where = root / "test/resolved" if seed == SEED else predictions
                        file = where / f"{digest}_{mw}.npz"
                        meta = file.with_suffix(".json")
                        if seed != SEED and not meta.exists():
                            info, pred, truth = sim.predict(known[digest], sim.test_reference(mw))
                            np.testing.assert_array_equal(y, truth)
                            save_arrays(
                                file,
                                **grid,
                                scales=np.asarray(sim.scale),
                                power=mw,
                                fields=np.array(["T_i_keV", "T_e_keV", "n_e_m3"]),
                                prediction=pred,
                                reference=truth,
                            )
                            write(
                                meta,
                                dict(info, model=digest, path=sha(file), lock=sha(dest / "lock.json")),
                            )
                        r = read(meta)
                        require(
                            r["power"] == mw and r["model"] == digest and r["path"] == sha(file),
                            "Wrong prediction",
                        )
                        if seed != SEED:
                            require(r["lock"] == sha(dest / "lock.json"), "Post-test selection changed")
                        row = dict(
                            seed=seed,
                            method=method,
                            rule=rule,
                            power=mw,
                            update=rec["update"],
                            weight=digest,
                            complete=r["complete"],
                            end_s=r["end_s"],
                            val_te=metrics["te_keV"],
                            val_score=metrics["score"],
                        )
                        if r["complete"]:
                            validate_steps(r["steps"], TIMES[1:], 128)
                            pr = Profiles.from_arrays(load_arrays(file))
                            np.testing.assert_array_equal(pr.reference, y)
                            cross_check(pr)
                            row.update(**pr.score()[0], **decompose(pr)[0])
                        rows.append(row)
                        print("FOLLOWUP", seed, method, rule, mw, row.get("te_keV"), flush=True)
        cols = list(dict.fromkeys(k for row in rows for k in row))
        table(dest / "by_power.csv", [{k: r.get(k) for k in cols} for r in rows])
        summary = []
        for seed in (SEED, *SEEDS):
            for method in METHODS:
                for rule in RULES:
                    selected_rows = [
                        r for r in rows if (r["seed"], r["method"], r["rule"]) == (seed, method, rule)
                    ]
                    require([r["power"] for r in selected_rows] == list(TEST), "Missing follow-up power")
                    completed = sum(r["complete"] for r in selected_rows)
                    stats = {
                        k: np.mean([r[k] for r in selected_rows]) if completed == len(TEST) else None
                        for k in (
                            "te_keV",
                            "score",
                            "ti_keV",
                            "ne_1e19_m3",
                            "te_first",
                            "te_after_first",
                            "te_late",
                        )
                    }
                    rec = selected_rows[0]
                    summary.append(
                        dict(
                            seed=seed,
                            method=method,
                            rule=rule,
                            update=rec["update"],
                            weight=rec["weight"],
                            complete=completed,
                            val_te=rec["val_te"],
                            **stats,
                        )
                    )
        table(dest / "summary.csv", summary)
        require(
            cfg["catalog"] == sha(root / "catalog.json")
            and cfg["selection"] == sha(root / "resolved/selected.json"),
            "The original selection changed",
        )
        seal(
            dest / "done.json",
            dict(
                lock=sha(dest / "lock.json"),
                scores=sha(dest / "summary.csv"),
                full=sha(dest / "by_power.csv"),
                count=len(known),
                failed=sum(not r["complete"] for r in rows),
                exploratory=True,
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    args = cli.parse_args()
    root = args.root.resolve()
    out = output(root / "post_test")
    with exclusive(out), monitor(root, "post_test", args.backend):
        conduct(root, out, args.backend)
