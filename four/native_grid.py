"""Replay a native 7_11 export with one startup rule and three global step caps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import TEST, require

from . import fixed_grid
from .freeze import dense_table
from .integrators import SCHEMES, Scheme, controller
from .replay import POWERS, settings
from .steps import create_step, score


def policies(rule):
    require(rule in fixed_grid.RULES, "Select resolved or short startup")
    reference = SCHEMES[rule]
    return {
        "two": reference,
        **{k: Scheme("fixed", reference.start, h) for k, h in fixed_grid.TAIL.items()},
    }


def forecast(folder, setup, run, power, rule, weight, scales):
    first, advance = run(power)
    advance(first, np.float64(SCHEMES[rule].start))
    before = None
    products = {}
    rows = []
    for tag, scheme in policies(rule).items():
        stem = f"{power}_{rule}_{tag}"
        record = folder / (stem + ".json")
        f = record.with_suffix(".npz")
        spec = {"setup": setup, "power": power, "startup": rule, "later": tag}
        if not record.exists():
            start = perf_counter()
            try:
                result = controller(first, advance, scheme, weight, scales)
            except (ArithmeticError, ValueError) as exc:
                seal(record, {**spec, "complete": False, "reason": str(exc)})
            else:
                elapsed = perf_counter() - start
                save_arrays(f, **result)
                seal(record, {**spec, "complete": True, "profiles": sha(f), "seconds": elapsed})
        data = read(record)
        require(all(data[k] == v for k, v in spec.items()), "Invalid saved trajectory")
        products[stem] = sha(record)
        row = {**data}
        if data["complete"]:
            require(data["profiles"] == sha(f), "Changed model trajectory")
            z = load_arrays(f)
            if tag == "two":
                before = z
            if before is not None:
                row["prefix_gap"] = fixed_grid.check(before, z, scheme.cap)
            row.update(score(power, z))
        print(stem, row.get("calls"), row.get("te_keV"), row.get("reason", ""), flush=True)
        rows.append(row)
    return products, rows


def run(model, dest, powers, rule):
    plan = settings(model, powers, [rule])
    fp = EX / "checks/training_windows.json"
    verify_inputs([fp])
    cfg = read(fp)
    packages = {k: version(k) for k in ("torax", "fusion_surrogates", "jax", "jaxlib")}
    require(
        packages["torax"] == "2.0.0" and packages["fusion_surrogates"] == "0.4.8",
        "Use the verified release environment",
    )
    specs = {
        "native": plan,
        "caps": {k: asdict(s) for k, s in policies(rule).items()},
        "code": sha(Path(__file__)),
        "check": sha(Path(fixed_grid.__file__)),
        "scale": sha(fp),
        "packages": packages,
    }
    with exclusive(dest):
        seal(dest / "setup.json", specs)
        setup = sha(dest / "setup.json")
        start = create_step(model)
        rows = []
        saved = {}
        for mw in powers:
            files, scores = forecast(
                dest, setup, start, mw, rule, np.asarray(cfg["weight"]), np.asarray(cfg["scales"])
            )
            saved.update(files)
            rows.extend(scores)
        require(sha(model) == plan["model"], "Changed native file")
        dense_table(dest / "scores.csv", rows)
        failures = sum(not v["complete"] for v in rows)
        seal(
            dest / "done.json",
            {
                "files": saved,
                "setup": setup,
                "failures": failures,
                "scores": sha(dest / "scores.csv"),
            },
        )
        require(not failures, "Incomplete rollouts retained")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--powers", type=int, nargs="+", choices=POWERS, default=TEST)
    cli.add_argument("--startup", choices=fixed_grid.RULES, default="short")
    args = cli.parse_args()
    run(args.model.resolve(), output(args.dest), args.powers, args.startup)
