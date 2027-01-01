"""Pair the same compiled controller on a second device, with a per-step CPU control."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import TIMES, require

from .cap_cases import METHODS, ROLES
from .design import SEEDS
from .forecast import file_label
from .freeze import dense_table
from .integrators import SCHEMES, work
from .scenario import selected
from .startup_shape import PHYSICAL


def replay(root, case, model, rule, expected, compiled):
    plan = read(root / "plan.json")
    manifest = read(root / "complete.json")
    name = root / (case + ".json")
    inputs = read(name)
    label = file_label(case, model, rule)
    stamp = root / (label + ".json")
    meta = read(stamp)
    require(
        sha(root / "plan.json") == manifest["plan"] == inputs["plan"]
        and sha(name) == manifest["cases"][case] == meta["binding"]
        and sha(stamp) == manifest["files"][label]
        and meta["case"] == case
        and meta["key"] == model
        and meta["scheme"] == rule
        and plan["models"][model] == expected
        and all(
            sha(ROOT / "four" / (k + ".py")) == v for k, v in plan["sources"].items()
        )
        and ("fast" in plan["sources"]) == compiled
        and plan["env"]["x64"],
        "Unmatched controller or weight",
    )
    require(
        plan["rules"][rule]
        == (METHODS["two"] if rule == "two" else asdict(SCHEMES["short"])),
        "Control time steps changed",
    )
    z = None
    if meta["complete"]:
        fp = stamp.with_suffix(".npz")
        require(meta["data"] == sha(fp), "Changed solve path")
        z = load_arrays(fp)
        require(all(meta[k] == v for k, v in work(z).items()), "Wrong step counts")
    return inputs, plan["env"], meta, z


def difference(a, b):
    x, y = (z["internal_state"][z["targets"]] for z in (a, b))
    require(
        x.shape == y.shape == (len(TIMES), 25, 3) and min(x.min(), y.min()) > 0,
        "Unpaired states",
    )
    gaps = np.max(abs((x - y) / UNITS), axis=(0, 1))
    same = len(a["internal_t"]) == len(b["internal_t"]) and np.allclose(
        a["internal_t"], b["internal_t"], rtol=0, atol=1e-10
    )
    return {
        "relative": float(np.max(abs(x / y - 1))),
        "ti_keV": float(gaps[0]),
        "te_keV": float(gaps[1]),
        "ne_1e19_m3": float(gaps[2]),
        "same_grid": bool(same),
        "same_iterations": bool(
            same and np.array_equal(a["calls"][:, 3:5], b["calls"][:, 3:5])
        ),
        "internal_relative": float(
            np.max(abs(a["internal_state"] / b["internal_state"] - 1))
        )
        if same
        else None,
    }


def group(rows):
    """Skip the model called first on each new device instance for timing only."""
    for case in [*dict.fromkeys(r["case"] for r in rows), "all"]:
        block = [r for r in rows if case == "all" or r["case"] == case]
        passed = [r for r in block if r["complete"]]
        timed = [r for r in passed if r["timed"]]
        row = {
            "case": case,
            "expected": len(block),
            "complete": len(passed),
            "timed": len(timed),
        }
        if passed:
            for k in ("same_grid", "same_iterations"):
                row[k] = sum(x[k] for x in passed)
            for k in (
                "ti_keV",
                "te_keV",
                "ne_1e19_m3",
                "relative",
                "stepwise_relative",
            ):
                row["max_" + k] = max(x[k] for x in passed)
        devices = {(r["second_backend"], r["second_device"]) for r in block}
        row["device_count"] = len(devices)
        if timed and len(devices) == 1:
            cpu, gpu = [
                np.array([x[k] for x in timed])
                for k in ("cpu_seconds", "second_seconds")
            ]
            require(np.all(cpu > 0) and np.all(gpu > 0), "Missing timings")
            row.update(
                cpu_median=float(np.median(cpu)),
                second_median=float(np.median(gpu)),
                ratio_median=float(np.median(cpu / gpu)),
                total_ratio=float(cpu.sum() / gpu.sum()),
            )
        yield row


def run(base, dest, n, names):
    expected = selected(base, ROLES)
    proof = {}
    rows = []
    for case in names:
        other = base / "cap_cases" / case
        stepwise = base / ("locked_bc" if case == "boundary" else "locked")
        for i, seed in enumerate(SEEDS[:n]):
            cpu = (
                base
                / "factor"
                / str(seed)
                / ("boundary" if case == "boundary" else "regular")
            )
            for folder in (other, stepwise, cpu):
                proof[str(folder.relative_to(base))] = sha(folder / "complete.json")
            for role in ROLES:
                key = role + str(i)
                snap = expected[key][1]
                official = (
                    "final"
                    + ("Amean" if role == "reference" else "Dpcgrad")
                    + str(seed)
                )
                a, b, c = (
                    replay(cpu, case, official, "short", snap, True),
                    replay(other, case, key, "two", snap, True),
                    replay(stepwise, case, key, "short", snap, False),
                )
                for v in (a, c):
                    require(
                        v[1]["backend"] == "cpu"
                        and v[1]["versions"] == b[1]["versions"]
                        and all(
                            v[0][field] == b[0][field]
                            for field in (
                                "initial",
                                "check",
                                "physical",
                                "solver",
                                "scale",
                            )
                        ),
                        "Different inputs or runtimes",
                    )
                    np.testing.assert_allclose(
                        v[0]["weight"], b[0]["weight"], rtol=1.0e-11, atol=1.0e-13
                    )
                ok = all(v[3] is not None for v in (a, b, c))
                row = {
                    "case": case,
                    "role": role,
                    "seed": seed,
                    "complete": ok,
                    "timed": ok and key != "reference0",
                    "second_backend": b[1]["backend"],
                    "second_device": b[1]["device"],
                    "weight": snap["sha256"],
                }
                if ok:
                    row.update(difference(b[3], a[3]))
                    row.update(
                        cpu_calls=a[2]["calls"],
                        second_calls=b[2]["calls"],
                        cpu_seconds=a[2]["seconds"],
                        second_seconds=b[2]["seconds"],
                        stepwise_relative=difference(a[3], c[3])["relative"],
                    )
                rows.append(row)
    stats = list(group(rows))
    dense_table(dest / "paths.csv", rows)
    dense_table(dest / "summary.csv", stats)
    seal(
        dest / "receipt.json",
        {
            "code": sha(Path(__file__)),
            "n": n,
            "cases": names,
            "controls": proof,
            "tables": {k: sha(dest / k) for k in ("paths.csv", "summary.csv")},
        },
    )
    print(stats[-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--orders", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS)
    )
    cli.add_argument("--cases", nargs="+", choices=PHYSICAL, default=list(PHYSICAL))
    args = cli.parse_args()
    require(len(args.cases) == len(set(args.cases)), "Duplicate case")
    run(args.base, output(args.dest), args.orders, args.cases)
