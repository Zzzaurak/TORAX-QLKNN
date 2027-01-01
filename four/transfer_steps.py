"""Check the locked six expansion cells with two inference settings and no re-selection."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import TEST, VAL, require

from .design import SEEDS
from .evidence import comparison
from .expansion import CELLS
from .forecast import setup
from .freeze import dense_table
from .grouped_transfer import CONTRASTS
from .regime_score import cases
from .scenario import load_catalog
from .startup_shape import check, context, power_file, schedules, simulate
from .steps import score
from .transfer_test import check_trajectory, cold, tag

DOC = ROOT / "four/TRANSFER_STEPS.zh-CN.md"
POWERS = (VAL, *TEST)
NAMES = tuple(cold(*c) for c in CELLS)
COUNTS = {"uniform": 64, "twice": 128}
METRICS = (
    "ti_keV",
    "te_keV",
    "ne_1e19_m3",
    "te_2",
    "te_4_80",
    "ne_80",
    "score",
    "dense_te",
    "dense_ne",
    "initial_te",
    "calls",
    "inner",
)


def inputs(base, power):
    require(power in POWERS, "Unregistered power")
    path = base / "transfer_test"
    lock = read(path / "lock.json")
    baseline = read(path / "done.json")
    require(
        lock["snapshots"] == sha(path / "catalog.json")
        and baseline["setup"] == sha(path / "setup.json")
        and read(path / "setup.json")["lock"] == sha(path / "lock.json")
        and baseline["totals"] == 90
        and all(sha(path / (k + ".csv")) == v for k, v in baseline["files"].items()),
        "Missing initial evaluation",
    )
    model = {}
    known = read(path / "catalog.json")
    for (pre, state), s in product(CELLS, SEEDS):
        root, v = check_trajectory(base, pre, state, s)
        name = tag(pre, state, s)
        snap = v["snapshot"]
        require(
            lock["keys"][name] == sha(root / "done.json")
            and known[name]["snapshot"] == snap
            and (path / known[name]["folder"]).resolve() == root,
            "Snapshot mismatch",
        )
        model[name] = (root, snap)
    require(model.keys() == known.keys() and len(model) == 30, "Wrong expansion groups")
    fp = EX / "checks/training_windows.json"
    verify_inputs([power_file(str(power)), fp])
    prior = read(path / "setup.json")["env"]
    rules = {k: schedules(str(power))[k] for k in COUNTS}
    return model, rules, read(fp), prior, sha(path / "lock.json")


def run(base, power):
    from qlk711.physics import session

    models, rules, cfg, prior, lock = inputs(base, power)
    case = str(power)
    dest = output(base / "transfer_steps" / case)
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        require(
            env["versions"] == prior["versions"] and env["x64"] and prior["backend"] == "cpu",
            "Different runtime",
        )
        digest = setup(
            models,
            [case],
            rules,
            env,
            dest,
            (
                "startup_shape",
                "integrators",
                "forecast",
                "scenario",
                "joint_steps",
                "transfer_test",
                "transfer_steps",
            ),
        )
        first, follow, w, meta = context(o.j, case, None, cfg)
        scale = np.asarray(cfg["scales"])
        info = dest / (case + ".json")
        seal(
            info,
            dict(
                **meta,
                plan=digest,
                protocol=sha(DOC),
                lock=lock,
                weight=w.tolist(),
                scale=scale.tolist(),
            ),
        )
        proof = sha(info)
        entries = {}
        for key, p in load_catalog(net, models).items():
            advance = follow(p)
            for method in rules:
                name, record = simulate(dest, case, key, method, first, advance, w, scale, proof)
                entries[name] = record
        seal(dest / "complete.json", dict(plan=digest, files=entries, cases={case: proof}))


def group(values):
    """Average each power's RMSE first. Retain all failed counts."""
    expected = set(product(NAMES, COUNTS.values(), SEEDS, POWERS))
    require(values.keys() == expected, "Incomplete power comparison")
    cells = []
    pairs = []
    for sample in (*POWERS, "test"):
        powers = TEST if sample == "test" else (sample,)
        for count in COUNTS.values():
            cube = {}
            for name in NAMES:
                items = [values[name, count, s, p] for s, p in product(SEEDS, powers)]
                successes = sum(item is not None for item in items)
                row = dict(
                    power=sample,
                    model=name,
                    steps=count,
                    attempted=len(items),
                    completed=successes,
                )
                if successes == len(items):
                    for k in METRICS:
                        a = np.asarray([r[k] for r in items]).reshape(len(SEEDS), -1)
                        require(np.isfinite(a).all(), "Invalid measurements")
                        v = cube[name, k] = a.mean(axis=1)
                        row[k] = float(v.mean())
                cells.append(row)
            for (a, b), k in product(CONTRASTS[1:], METRICS):
                ok = (a, k) in cube and (b, k) in cube
                row = dict(
                    power=sample, steps=count, candidate=a, control=b, metric=k, complete=ok
                )
                if ok:
                    row.update(comparison(list(zip(cube[a, k], cube[b, k], strict=True))))
                pairs.append(row)
    return cells, pairs


def report(base, dest):
    values = {}
    rows = []
    links = {}
    keys = {tag(*c, s): (cold(*c), s) for c, s in product(CELLS, SEEDS)}
    for power in POWERS:
        case = str(power)
        path = base / "transfer_steps" / case
        models, rules, cfg, prior, lock = inputs(base, power)
        info = read(path / (case + ".json"))
        plan = read(path / "plan.json")
        require(
            plan["models"] == {k: q[1] for k, q in models.items()}
            and plan["rules"] == rules
            and plan["cases"] == [case]
            and info["protocol"] == sha(DOC)
            and info["lock"] == lock
            and info["weight"] == cfg["weight"]
            and info["scale"] == cfg["scales"]
            and plan["env"]["backend"] == "cpu"
            and plan["env"]["x64"]
            and plan["env"]["versions"] == prior["versions"],
            "Mixed comparison",
        )
        for rec, z, binding in cases(path):
            k, s = keys[rec["model"]]
            n = COUNTS[rec["method"]]
            require(
                binding == sha(power_file(case)) and (k, n, s, power) not in values,
                "Different initial data",
            )
            row = dict(model=k, power=power, seed=s, steps=n, complete=z is not None)
            stats = None
            if z is not None:
                check(z, rec["method"])
                stats = score(power, z)
                row.update({v: stats[v] for v in METRICS})
            values[k, n, s, power] = stats
            rows.append(row)
        links[case] = sha(path / "complete.json")
    cells, pairs = group(values)
    outputs = {}
    for name, content in (("profiles", rows), ("means", cells), ("paired", pairs)):
        p = dest / (name + ".csv")
        dense_table(p, content)
        outputs[name] = sha(p)
    seal(
        dest / "proof.json",
        dict(
            source=links,
            files=outputs,
            code=sha(Path(__file__)),
            failed=sum(not v["complete"] for v in rows),
        ),
    )
    print("Scored", len(rows), "complete", sum(v["complete"] for v in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--power", type=int, choices=POWERS)
    mode.add_argument("--report", type=Path)
    args = cli.parse_args()
    if args.report is None:
        run(args.base.resolve(), args.power)
    else:
        with exclusive(output(args.report)):
            report(args.base.resolve(), args.report)
