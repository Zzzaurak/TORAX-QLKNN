"""Read only frozen checkpoints. Keep every attempted forecast, including incomplete runs."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.metrics import TITLES
from multistep.protocol import TEST, TIMES, VAL, require
from multistep.selection import validate_steps

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .freeze import dense_table, read_lock, snapshot
from .metrics import detail, original, pooled
from .workers import ownership, subset


def requests(lock):
    values = {(a, b, BUDGET) for a, b in product(SAMPLERS, STRATEGIES)}
    values.update(tuple(t) for t in lock["by_method"].values())
    values.update(tuple(t) for t in lock["choices"].values())
    values.add(("A", "mean", 0))
    return sorted(values)


def row_key(a, b, n, seed):
    return f"{a}-{b}-{n:03}-{seed}"


def predict(sim, p, ref, dest, sig):
    fp = dest.with_suffix(".json")
    array = dest.with_suffix(".npz")
    if not fp.exists():
        meta, y, truth = sim.predict(p, ref)
        save_arrays(array, prediction=y, reference=truth)
        write(fp, dict(**meta, binding=sig, data=sha(array)))
    v = read(fp)
    mw = v["power"]
    require(v["binding"] == sig and v["data"] == sha(array) and mw == ref["power_MW"], "Stale forecast")
    basic = dict(power=mw, complete=v["complete"], end_s=v["end_s"], seconds=v["seconds"])
    if not v["complete"]:
        return basic, None
    validate_steps(v["steps"], TIMES[1:], 128)
    z = load_arrays(array)
    pr = original(mw, z["prediction"], z["reference"])
    stats = detail(pr)
    np.testing.assert_allclose(
        [stats[k] for k in TITLES], [v["metrics"][k] for k in TITLES], rtol=1e-11, atol=1e-15
    )
    return dict(
        **basic,
        **stats,
        accepted=sum(s["accepted"] for s in v["steps"]),
        inner=sum(sum(s["inner"]) for s in v["steps"]),
        outer=sum(sum(s["outer"]) for s in v["steps"]),
    ), pr


def params(base, lock, entry):
    from qlk711.network import load

    return load(*snapshot(base, lock, Arm(entry[0], entry[1], entry[3]), entry[2]))


def collect(sim, base, lock, dest, signature, ref, entry):
    a, b, n, seed = entry
    tag = row_key(a, b, n, seed)
    meta = dict(sampler=a, strategy=b, update=n, seed=seed)
    folder = output(dest / tag)
    arm = Arm(a, b, seed)
    src, snap = snapshot(base, lock, arm, n)
    seal(folder / "model.json", dict(binding=signature, snapshot=snap, **meta))
    sig = sha(folder / "model.json")
    p = params(base, lock, entry)
    stats = []
    figures = []
    for mw in (VAL, *TEST):
        r, pr = predict(sim, p, ref[mw], folder / str(mw), sig)
        if mw == VAL and r["complete"]:
            before = load_arrays(src / f"val_{n:03}.npz")["prediction"]
            np.testing.assert_allclose(pr.prediction, before, rtol=1e-7, atol=1e-8)
        stats.append(dict(**meta, **r))
        if mw in TEST and pr is not None:
            figures.append(detail(pr))
    result = dict(**meta, complete=len(figures) == len(TEST))
    if result["complete"]:
        result.update(pooled(figures))
    seal(
        folder / "complete.json",
        dict(model=sig, records={str(mw): sha(folder / f"{mw}.json") for mw in ref}),
    )
    print("SCORE", tag, result.get("score"), result.get("te_keV"), result.get("ne_1e19_m3"), flush=True)
    return stats, result


def average(rows):
    grid = {}
    for r in rows:
        key = r["sampler"], r["strategy"], r["update"]
        grid.setdefault(key, []).append(r)
    out = []
    for (a, b, n), vs in sorted(grid.items()):
        require(tuple(sorted(r["seed"] for r in vs)) == SEEDS, "Unpaired results")
        count = sum(r["complete"] for r in vs)
        result = dict(sampler=a, strategy=b, update=n, complete=count == len(SEEDS), completed=count)
        if result["complete"]:
            mask = {"sampler", "strategy", "update", "seed", "complete"}
            result.update(pooled([{k: v for k, v in row.items() if k not in mask} for row in vs]))
            for k in (*TITLES, "ne_76_80", "ne_80"):
                result[k + "_sd"] = float(np.std([r[k] for r in vs], ddof=1))
        out.append(result)
    return out


def batch(entries, root, marker, maximum):
    """Return a short batch, or the complete list for the final validation pass."""
    if maximum is None:
        return entries, True
    require(maximum > 0, "Use a positive limit")
    missing = [k for k in entries if not (root / k / marker).exists()]
    if len(missing) <= maximum:
        return entries, True
    return missing[:maximum], False


def run(base, dest, backend, max_new=None, part=None):
    lock, digest = read_lock(base)
    keys = requests(lock)
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    with session(dest, backend) as (o, net, env):
        sim = Physics(o, net, SCHEMES["resolved"][0])
        cfg = dict(
            choices=digest,
            code=sha(Path(__file__)),
            keys=keys,
            seeds=SEEDS,
            env=env,
            tests=TEST,
            replay=VAL,
            dt=SCHEMES["resolved"][0],
            solver="native TORAX step with trained provider",
        )
        seal(dest / "setup.json", cfg)
        sig = sha(dest / "setup.json")
        refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
        items, records = [], []
        proofs = {}
        entries = {row_key(*k, seed): (*k, seed) for k in keys for seed in SEEDS}
        tags, final = batch(subset(list(entries), part), dest, "complete.json", max_new)
        for tag in tags:
            stats, result = collect(sim, base, lock, dest, sig, refs, entries[tag])
            items.extend(stats)
            records.append(result)
            proofs[tag] = sha(dest / tag / "complete.json")
        if part is not None:
            print("Partition committed", part, len(tags), "all in partition", final, flush=True)
            return
        if not final:
            print("Batch committed. Resume with the same arguments.", flush=True)
            return
    for name, data in (("per_power", items), ("per_seed", records), ("results", average(records))):
        dense_table(dest / (name + ".csv"), data)
    seal(
        dest / "done.json",
        dict(
            setup=sig,
            models=proofs,
            runs=len(items),
            files={k: sha(dest / (k + ".csv")) for k in ("per_power", "per_seed", "results")},
            failed=[
                {k: r[k] for k in ("sampler", "strategy", "update", "seed", "power", "end_s")}
                for r in items
                if not r["complete"]
            ],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="cpu")
    cli.add_argument("--max-new", type=int, help="Limit new models in this allocation")
    cli.add_argument(
        "--part",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="Score one disjoint subset. A final, unpartitioned pass builds the summary.",
    )
    args = cli.parse_args()
    dest = output(args.base / "evaluation")
    with ownership(dest, args.part):
        run(args.base.resolve(), dest, args.backend, args.max_new, args.part)
