"""Cross startup and later time caps without targeting any observed error interval."""

from __future__ import annotations

import argparse
from itertools import product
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
from multistep.protocol import TEST, require

from .design import SEEDS, Arm
from .evidence import comparison
from .forecast import as_state, file_label
from .freeze import dense_table, snapshot
from .integrators import SCHEMES, TOL, Scheme, controller, work
from .joint_steps import stepper
from .midpoint import RULES
from .steps import score
from .time_sweep import CELLS, POWERS, ROLES, baseline, initial

TAIL = {"one": 1.0, "half": 0.5}
ADAPTIVE = ("speed4", "double3")
METRICS = (
    "ti_keV",
    "te_keV",
    "ne_1e19_m3",
    "score",
    "te_4_80",
    "dense_te",
    "calls",
    "inner",
    "outer",
)


def check(before, after, later):
    first = int(before["targets"][1]) + 1
    require(first == int(after["targets"][1]) + 1, "Startup lengths differ")
    np.testing.assert_allclose(
        before["internal_t"][:first], after["internal_t"][:first], atol=1e-10, rtol=0
    )
    x, y = (d["internal_state"][:first] for d in (before, after))
    gap = float(np.max(abs(x / y - 1)))
    require(gap < 1.0e-10, "Different initial conditions or startup")
    t = after["internal_t"]
    calls = after["calls"]
    require(
        abs(t[first - 1] - 2) < TOL and len(t) == len(calls) + 1 and np.all(np.diff(t) > 0),
        "Invalid accepted path",
    )
    np.testing.assert_allclose(calls[:, 0], t[:-1], atol=TOL, rtol=0)
    np.testing.assert_allclose(calls[:, 1], t[1:], atol=TOL, rtol=0)
    rest = calls[first - 1 :]
    ends = (np.floor((rest[:, 0] + TOL) / 2) + 1) * 2
    np.testing.assert_allclose(rest[:, 2], np.minimum(later, ends - rest[:, 0]), atol=TOL, rtol=0)
    require(
        np.all(np.diff(t) <= calls[:, 2] + TOL) and len(rest) >= 78 / later, "Later cap violated"
    )
    return gap


def source(base):
    lock, proof, _, cfg = initial(base)
    spec = {
        "control": cfg["control"],
        "lock": cfg["choice"],
        "backend": cfg["cpu"],
        "code": sha(Path(__file__)),
        "parent": cfg["code"],
        "caps": TAIL,
        "startup": {k: SCHEMES[k].start for k in RULES},
        "protocol": sha(ROOT / "four/FIXED_GRID.zh-CN.md"),
    }
    return lock, proof, spec


def read_one(root, label, cap, ref, setup, control):
    fp = root / cap / (label + ".json")
    v = read(fp)
    require(
        (v["setup"], v["reference"], v["cap"], v["label"]) == (setup, ref, cap, label),
        "Mismatched fixed-step comparison",
    )
    if not v["complete"]:
        return None, None
    f = fp.with_suffix(".npz")
    require(v["arrays"] == sha(f), "Changed simulation")
    z = load_arrays(f)
    gap = check(control, z, TAIL[cap])
    require(all(v[k] == q for k, q in work(z).items()), "Wrong call accounting")
    return z, gap


def run(base, root, caps):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    lock, proof, spec = source(base)
    seal(root / "setup.json", spec)
    setup = sha(root / "setup.json")
    committed = {k: {} for k in caps}
    with session(root, spec["backend"]["backend"]) as (o, net, env):
        require(env == spec["backend"], "Repeat in the original solver environment")
        sim = Physics(o, net)
        follow = stepper(sim)
        refs = {POWERS[0]: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
        for role, seed in product(ROLES, SEEDS):
            a, b, n = lock["choices"][role]
            params = load(*snapshot(base, lock, Arm(a, b, seed), n))
            for mw, r in refs.items():
                first = as_state((r["states"][0], r["posts"][0]))
                advance = follow(params, mw)
                for rule in RULES:
                    label = file_label(str(mw), role + str(seed), rule)
                    ctrl = baseline(base, label, proof)
                    ref = proof["records"][label]
                    for key in caps:
                        file = output(root / key) / (label + ".json")
                        if not file.exists():
                            info = {"setup": setup, "reference": ref, "cap": key, "label": label}
                            scheme = Scheme("fixed", SCHEMES[rule].start, TAIL[key])
                            try:
                                z = controller(
                                    first,
                                    advance,
                                    scheme,
                                    np.asarray(sim.weight),
                                    np.asarray(sim.scale),
                                )
                            except (ValueError, ArithmeticError) as error:
                                seal(file, {**info, "complete": False, "error": str(error)})
                            else:
                                check(ctrl, z, TAIL[key])
                                save_arrays(file.with_suffix(".npz"), **z)
                                seal(
                                    file,
                                    {
                                        **info,
                                        "complete": True,
                                        "arrays": sha(file.with_suffix(".npz")),
                                        **work(z),
                                    },
                                )
                        x, gap = read_one(root, label, key, ref, setup, ctrl)
                        committed[key][label] = sha(file)
                        print(
                            "CAP",
                            key,
                            len(committed[key]),
                            label,
                            len(x["calls"]) if x else "failure",
                            gap,
                            flush=True,
                        )
    for key, table in committed.items():
        require(len(table) == len(CELLS), "Incomplete fixed grid")
        seal(root / key / "complete.json", {"setup": setup, "cap": key, "records": table})


def paired(bank):
    rows = []
    for role, rule, tail in product(ROLES, RULES, TAIL):
        controls = [
            (bank[role, s, p, rule, tail], bank[role, s, p, rule, "two"])
            for s, p in product(SEEDS, TEST)
        ]
        pairs = sum(bool(a["complete"] and b["complete"]) for a, b in controls)
        for metric in METRICS:
            row = {"role": role, "startup": rule, "later": tail, "metric": metric, "pairs": pairs}
            if pairs == len(controls):
                # Average the three full-trajectory scores first for each paired order.
                q = np.array([(a[metric], b[metric]) for a, b in controls])
                row.update(comparison(q.reshape(len(SEEDS), len(TEST), 2).mean(axis=1)))
            rows.append(row)
    return rows


def report(base, root, dest):
    _, proof, spec = source(base)
    require(read(root / "setup.json") == spec, "Different protocol")
    binding = sha(root / "setup.json")
    receipts = {k: read(root / k / "complete.json") for k in TAIL}
    for k, q in receipts.items():
        require(
            q["setup"] == binding and q["cap"] == k and len(q["records"]) == len(CELLS),
            "Missing grid",
        )
    bank = {}
    for role, seed, mw, rule in product(ROLES, SEEDS, POWERS, (*RULES, *ADAPTIVE)):
        label = file_label(str(mw), role + str(seed), rule)
        ref = baseline(base, label, proof)
        results = {"two" if rule in RULES else "adaptive": (ref, 0.0)}
        if rule in RULES:
            for cap, rc in receipts.items():
                require(
                    sha(root / cap / (label + ".json")) == rc["records"][label],
                    "File receipt changed",
                )
                results[cap] = read_one(root, label, cap, proof["records"][label], binding, ref)
        for later, (z, gap) in results.items():
            r = {
                "role": role,
                "seed": seed,
                "power": mw,
                "startup": rule,
                "later": later,
                "complete": z is not None,
                "prefix_gap": gap,
            }
            if z is not None:
                r.update(score(mw, z))
            bank[role, seed, mw, rule, later] = r
    require(len(bank) == 4 * len(CELLS), "Incomplete comparison")
    dense_table(dest / "forecasts.csv", list(bank.values()))
    dense_table(dest / "paired.csv", paired(bank))
    failed = sum(not r["complete"] for r in bank.values())
    seal(
        dest / "audit.json",
        {
            "setup": binding,
            "paths": len(bank),
            "failed": failed,
            "sources": {k: sha(root / k / "complete.json") for k in TAIL},
            "scores": sha(dest / "forecasts.csv"),
            "pairs": sha(dest / "paired.csv"),
        },
    )
    print("All paths", len(bank), "new", len(CELLS) * len(TAIL), "failed", failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("--caps", choices=tuple(TAIL), nargs="+", default=tuple(TAIL))
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    folder = args.base / "fixed_grid"
    if args.action == "run":
        require(
            len(args.caps) == len(set(args.caps)) and args.dest is None, "Use distinct time caps"
        )
        with exclusive(output(folder)):
            run(args.base, folder, args.caps)
    else:
        require(args.dest is not None, "Supply an output directory")
        report(args.base, folder, output(args.dest))
