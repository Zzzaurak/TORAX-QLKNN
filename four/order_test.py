"""Recompute the published rule with a held-out optimizer order. Choices read only validation."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, output, seal, sha
from multistep.protocol import CANDIDATES, TEST, VAL, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .evidence import comparison, rows
from .freeze import choose, dense_table, read_lock, snapshot

FIELDS = ("score", "te_keV", "ne_1e19_m3", "ti_keV", "te_4_80", "ne_70_80", "ne_76_80", "ne_80")
FULL = ("A", "mean", BUDGET)
ROLES = ("primary", "reference", "native")


def winner(records, nset, seeds):
    """Repeat the guard and the deterministic tie break without reading another order."""
    require(
        len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS) and len(seeds) > 0,
        "Wrong training orders",
    )
    stats = {}
    for row in records:
        require(int(row["power"]) == VAL, "Only 19 MW validation is permitted")
        a, b, n, s = row["sampler"], row["strategy"], int(row["update"]), int(row["seed"])
        if n not in nset or s not in seeds:
            continue
        require((a, b, n, s) not in stats, "Duplicate record")
        stats[a, b, n, s] = row
    grid = []
    for a, b, n in product(SAMPLERS, STRATEGIES, nset):
        group = [stats[a, b, n, s] for s in seeds]
        item = dict(
            sampler=a,
            strategy=b,
            update=n,
            complete=all(str(r["complete"]) == "True" for r in group),
            power=VAL,
        )
        if item["complete"]:
            for field in FIELDS:
                item[field] = float(np.mean([float(v[field]) for v in group]))
        grid.append(item)
    choices, _ = choose(grid)
    key = choices["primary"]
    score = next(r for r in grid if (r["sampler"], r["strategy"], r["update"]) == key)
    return key, score


def select(base, dest):
    lock, digest = read_lock(base)
    v = rows(base / "selection/validation.csv")
    result = {}
    for label, opts in (("all", CANDIDATES), ("fixed", (BUDGET,))):
        main, _ = winner(v, opts, SEEDS)
        if label == "all":
            require(list(main) == lock["choices"]["primary"], "Failed to reproduce five-order decision")
        for hold in SEEDS:
            seeds = [r for r in SEEDS if r != hold]
            selected, score = winner(v, opts, seeds)
            result[f"{label}-{hold}"] = dict(
                fold=label, hold=hold, seeds=seeds, key=selected, main=main, val=score
            )
    seal(dest / "folds.json", dict(lock=digest, code=sha(Path(__file__)), folds=result))
    return lock, result, sha(dest / "folds.json")


def pool(folder, base, lock):
    import jax
    import jax.numpy as jnp

    from qlk711.network import load, save

    catalog = {}
    for label in ROLES:
        a, b, n = lock["choices"][label]
        locations = [snapshot(base, lock, Arm(a, b, s), n) for s in SEEDS]
        ps = [load(src, t) for src, t in locations]
        v = locations[0][1]["variant"]
        require(all(t["variant"] == v for _, t in locations), "Incompatible models")
        p = jax.tree.map(lambda *z: jnp.asarray(np.mean(np.stack(z), axis=0)), *ps)
        target = folder / f"{label}.npz"
        if not target.exists():
            snap = save(target, p, v)
        else:
            snap = dict(file=target.name, variant=v, sha256=sha(target))
        check = load(folder, snap)
        for x, y in zip(jax.tree.leaves(p), jax.tree.leaves(check), strict=True):
            np.testing.assert_array_equal(x, y)
        catalog[label] = dict(
            snapshot=snap, inputs=[t["sha256"] for _, t in locations], choice=(a, b, n)
        )
    seal(folder / "parameters.json", catalog)
    return catalog


def label_pair(entry, score, control):
    a, b, n = entry["key"]
    row = dict(
        fold=entry["fold"],
        held=entry["hold"],
        sampler=a,
        strategy=b,
        update=n,
        same=list(entry["main"]) == [a, b, n],
        training_score=entry["val"]["score"],
        complete=score["complete"] and control["complete"],
    )
    if row["complete"]:
        for k in FIELDS:
            row[k] = score[k]
            row["base_" + k] = control[k]
            row["delta_" + k] = score[k] - control[k]
        row["guard"] = (
            score["te_keV"] <= control["te_keV"] and score["ne_1e19_m3"] <= control["ne_1e19_m3"]
        )
    return row


def evaluate(base, dest, backend):
    from qlk711.network import load
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    from .evaluate import collect, predict

    lock, table, proof = select(base, dest)
    keys = set()
    for entry in table.values():
        keys.add((*entry["key"], entry["hold"]))
        keys.add((*FULL, entry["hold"]))
    with session(dest, backend) as (o, net, env):
        folder = output(dest / "pool")
        cat = pool(folder, base, lock)
        seal(
            dest / "setup.json",
            dict(folds=proof, pool=sha(folder / "parameters.json"), code=sha(Path(__file__)), env=env),
        )
        sig = sha(dest / "setup.json")
        sim = Physics(o, net, SCHEMES["resolved"][0])
        refs = {VAL: sim.validation, **{m: sim.test_reference(m) for m in TEST}}
        bank = {}
        recs = []
        for key in sorted(keys):
            scores, test = collect(sim, base, lock, output(dest / "orders"), sig, refs, key)
            bank[key, "test"] = test
            bank[key, "val"] = scores[0]
            recs.extend(scores)
        averaged = []
        for name, v in cat.items():
            p = load(folder, v["snapshot"])
            for mw, ref in refs.items():
                row, _ = predict(sim, p, ref, folder / f"{name}_{mw}", sig)
                averaged.append(dict(role=name, **row))
    decisions = []
    summary = []
    for group in ("val", "test"):
        for kind in ("fixed", "all"):
            block = []
            for s in SEEDS:
                entry = table[f"{kind}-{s}"]
                score = bank[(*entry["key"], s), group]
                baseline = bank[(*FULL, s), group]
                q = dict(group=group, **label_pair(entry, score, baseline))
                decisions.append(q)
                block.append(q)
            ok = all(r["complete"] for r in block)
            for k in FIELDS:
                record = dict(
                    group=group, fold=kind, metric=k, same=sum(r["same"] for r in block), complete=ok
                )
                if ok:
                    record.update(
                        guard=sum(r["guard"] for r in block),
                        **comparison([(r[k], r["base_" + k]) for r in block]),
                    )
                summary.append(record)
    receipts = {}
    for name, values in (
        ("per_power", recs),
        ("derived", averaged),
        ("decisions", decisions),
        ("effects", summary),
    ):
        fp = dest / (name + ".csv")
        dense_table(fp, values)
        receipts[name] = sha(fp)
    seal(dest / "done.json", dict(setup=sig, files=receipts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--stage", choices=("select", "test"), default="test")
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = cli.parse_args()
    dest = output(args.base / "order_test")
    with exclusive(dest):
        if args.stage == "select":
            select(args.base, dest)
        else:
            evaluate(args.base, dest, args.backend)
