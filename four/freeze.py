"""Select one common update and method across five paired runs using validation only."""

from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha, table
from multistep.metrics import TITLES
from multistep.protocol import CANDIDATES, TIMES, VAL, require
from multistep.selection import validate_steps

from .audit import design, history, warm
from .cpu_order import execution
from .design import BUDGET, INITIAL, SAMPLERS, SEEDS, STRATEGIES, Arm, mask
from .metrics import detail, original, pooled


def dense_table(fp, records):
    fields = list(dict.fromkeys(k for v in records for k in v))
    table(fp, [{k: v.get(k) for k in fields} for v in records])


def verify_snapshot(src, snap, arm, n, start):
    fp = src / f"params_{n:03}.npz"
    require(snap == dict(file=fp.name, variant=arm.variant, sha256=sha(fp)), "Snapshot binding")
    p = load_arrays(fp)
    gate = mask(arm.strategy)
    for k, x in p.items():
        require(x.dtype == np.float64 and np.isfinite(x).all(), "Invalid weight")
        if n == 0 and k in start:
            np.testing.assert_array_equal(x, start[k])
    if gate is not None:
        require(
            set(p) == set(start) | {"up.kernel", "up.bias", "down.kernel", "down.bias"},
            "Residual network",
        )
        for k, g in (("up.kernel", gate), ("up.bias", gate.max(axis=0))):
            require(np.all(p[k][g == 0] == 0) and (n > 0 or np.all(p[k] == 0)), "Invalid branch mask")
    else:
        require(set(p) == set(start), "Expected plain network")


def check_val(src, arm, n, sig, proof, start):
    stem = f"val_{n:03}"
    fp = src / (stem + ".json")
    require(proof["records"][fp.name] == sha(fp), "Changed validation log")
    v = read(fp)
    verify_snapshot(src, v["snapshot"], arm, n, start)
    arrays = src / (stem + ".npz")
    require(
        (v["power"], v["update"], v["binding"], v["profiles"]) == (VAL, n, sig, sha(arrays)),
        "Bad validation",
    )
    meta = dict(
        **asdict(arm),
        update=n,
        power=VAL,
        complete=v["complete"],
        end_s=v["end_s"],
        seconds=v["seconds"],
    )
    if not v["complete"]:
        return meta
    validate_steps(v["steps"], TIMES[1:], 128)
    z = load_arrays(arrays)
    stats = detail(original(VAL, z["prediction"], z["reference"]))
    require(v["end_s"] == 80 and v["metrics"]["score"] == v["score"], "Incomplete validation")
    np.testing.assert_allclose(
        [stats[k] for k in TITLES], [v["metrics"][k] for k in TITLES], rtol=1e-11, atol=1e-15
    )
    return dict(**meta, **stats)


def coverage(arm, trials):
    t = np.array([v["start"] for v in trials])
    target = (t[:, None] + [2, 4]).ravel()
    counts = np.bincount(target // 2, minlength=41)[1:]
    hist = np.bincount(t // 2, minlength=39)
    require(counts.sum() == 2 * BUDGET and hist.sum() == BUDGET, "Budget")
    bins = counts.reshape(8, 5).sum(axis=1)
    if arm.sampler == "D":
        require(np.all(bins == 30), "Time strata")
    distinct = len({(v["power"], v["start"]) for v in trials})
    if arm.sampler in ("A", "B"):
        require(distinct == (99 if arm.sampler == "A" else 117), "Broken permutation")
    rec = dict(
        **asdict(arm),
        unique_windows=distinct,
        unique_frames=int(np.count_nonzero(counts)),
        starts_60=int((t >= 60).sum()),
        target_70=int(counts[34:].sum()),
        target_76=int(counts[37:].sum()),
        target_80=int(counts[-1]),
        accepted=sum(v["accepted"] for v in trials),
        inner=sum(v["inner"] for v in trials),
        outer=sum(v["outer"] for v in trials),
        seconds=sum(v["seconds"] for v in trials),
        clips=sum(v["norm"] > 1 for v in trials),
    )
    for i, num in enumerate(counts):
        rec[f"target_{2 * i + 2:02}s"] = int(num)
    for i, num in enumerate(hist):
        rec[f"origin_{2 * i:02}s"] = int(num)
    return rec


def checkpoint(root, arm, pilot, seq, design_sha, start, check_state=False):
    src = root / arm.label
    cfg = src / "config.json"
    require(read(cfg) == dict(arm=asdict(arm), design=design_sha, variant=arm.variant), "Invalid arm")
    sig = sha(cfg)
    proof = read(src / "done.json")
    require(
        proof["config"] == sig and proof["history"] == sha(src / "history.json"), "Run summary invalid"
    )
    if check_state:
        require(proof["state"] == sha(src / "state.pkl"), "Saved restart changed")
    if arm.seed == SEEDS[0] and arm.sampler == "A":
        require(
            read(src / "restart.json") == dict(config=sig, optimizer=True, solver=True),
            "Missing restart probe",
        )
    steps = history(pilot, arm, seq, read(src / "history.json"))
    vals = [check_val(src, arm, n, sig, proof, start) for n in CANDIDATES]
    traced = [dict(**asdict(arm), **v) for v in steps]
    return vals, coverage(arm, steps), traced


def aggregate(records):
    require(all(r["power"] == VAL for r in records), "Selection only on 19 MW")
    grid = {(r["sampler"], r["strategy"], r["update"], r["seed"]): r for r in records}
    require(
        len(grid) == len(records) == len(SAMPLERS) * len(STRATEGIES) * len(SEEDS) * len(CANDIDATES),
        "Missing runs",
    )
    results = []
    ignore = set(("sampler", "strategy", "seed", "update", "complete", "power", "end_s", "seconds"))
    for a, b, n in itertools.product(SAMPLERS, STRATEGIES, CANDIDATES):
        group = [grid[a, b, n, seed] for seed in SEEDS]
        ok = sum(r["complete"] for r in group)
        info = dict(sampler=a, strategy=b, update=n, power=VAL, complete=ok == len(SEEDS), completed=ok)
        if info["complete"]:
            info.update(pooled([{k: v for k, v in r.items() if k not in ignore} for r in group]))
            for k in TITLES:
                info[k + "_sd"] = float(np.std([r[k] for r in group], ddof=1))
        results.append(info)
    return results


def key(v):
    return (v["sampler"], v["strategy"], v["update"])


def choose(grid):
    require(all(r["power"] == VAL for r in grid), "Forbidden holdout in model selection")
    good = [r for r in grid if r["complete"]]
    ref = next(v for v in good if key(v) == ("A", "mean", BUDGET))
    guarded = [v for v in good if v["te_keV"] <= ref["te_keV"] and v["ne_1e19_m3"] <= ref["ne_1e19_m3"]]

    def pick(items, field="score"):
        return key(min(items, key=lambda v: (v[field], v["update"], v["sampler"], v["strategy"])))

    choices = dict(
        primary=pick(guarded),
        reference=key(ref),
        fixed_score=pick([r for r in good if r["update"] == BUDGET]),
        unrestricted=pick(good),
        electron=pick(good, "te_keV"),
        density=pick(good, "ne_1e19_m3"),
        native=pick([v for v in guarded if Arm(*key(v)[:2], SEEDS[0]).variant == "mlp"]),
    )
    by_method = {}
    for a, b in itertools.product(SAMPLERS, STRATEGIES):
        bucket = [r for r in good if key(r)[:2] == (a, b)]
        if bucket:
            by_method[a + "-" + b] = pick(bucket)
    return choices, by_method


def run(base, dest, check_state):
    src = base / "train"
    device_record = execution(base)
    pilot, digest, schedules = design(base)
    warm(base / "pilot", dest)
    init = src / Arm("A", "mean", SEEDS[0]).label / "params_000.npz"
    require(sha(init) == INITIAL, "Wrong warm parameters")
    start = load_arrays(init)
    vals, covers, events, proof = [], [], [], {}
    for a, b, seed in itertools.product(SAMPLERS, STRATEGIES, SEEDS):
        arm = Arm(a, b, seed)
        v, c, g = checkpoint(src, arm, pilot, schedules[seed], digest, start, check_state)
        proof[arm.label] = sha(src / arm.label / "done.json")
        vals.extend(v)
        covers.append(c)
        events.extend(g)
        if seed == SEEDS[-1]:
            print("CHECKED", a, b, len(events), flush=True)
    grid = aggregate(vals)
    choices, by_method = choose(grid)
    for name, rows in (
        ("validation", vals),
        ("candidates", grid),
        ("coverage", covers),
        ("updates", events),
    ):
        dense_table(dest / (name + ".csv"), rows)
    seal(
        dest / "lock.json",
        dict(
            design=digest,
            final_order_cpu=device_record,
            code=sha(Path(__file__)),
            runs=proof,
            audit={k: sha(ROOT / "four" / (k + ".py")) for k in ("audit", "metrics")},
            files={
                k: sha(dest / (k + ".csv")) for k in ("validation", "candidates", "coverage", "updates")
            },
            power=VAL,
            choices=choices,
            by_method=by_method,
        ),
    )
    print(choices, flush=True)


def read_lock(base):
    dest = base / "selection"
    fp = dest / "lock.json"
    lock = read(fp)
    require(
        lock["power"] == VAL
        and lock["design"] == sha(base / "train/design.json")
        and lock["code"] == sha(Path(__file__))
        and lock["final_order_cpu"] == execution(base)
        and len(lock["runs"]) == len(SAMPLERS) * len(STRATEGIES) * len(SEEDS)
        and all(sha(dest / (k + ".csv")) == v for k, v in lock["files"].items())
        and all(sha(ROOT / "four" / (k + ".py")) == v for k, v in lock["audit"].items()),
        "Invalid selection",
    )
    return lock, sha(fp)


def snapshot(base, lock, arm, n):
    src = base / "train" / arm.label
    require(
        n in CANDIDATES and lock["runs"][arm.label] == sha(src / "done.json"), "Changed training run"
    )
    name = f"val_{n:03}.json"
    require(read(src / "done.json")["records"][name] == sha(src / name), "Checkpoint record changed")
    snap = read(src / name)["snapshot"]
    require(sha(src / snap["file"]) == snap["sha256"], "Checkpoint changed")
    return src, snap


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--check-state", action="store_true")
    args = cli.parse_args()
    dest = output(args.base / "selection")
    with exclusive(dest):
        run(args.base.resolve(), dest, args.check_state)
