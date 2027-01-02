"""Four-second combinations of a heat-source displacement and a second physical change."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.metrics import FIELDS
from multistep.protocol import require

from . import boundary, reference, scenario
from .physical_data import pack_spectra
from .regimes import physical, settings, time_grid
from .resume_pool import replay_check

DOC = ROOT / "four/HEAT_LOCATION.zh-CN.md"
BACKGROUNDS = ("wave", "width", "current", "boundary", "jprofile", "circular")
CORES = {1: 6, 2: 12}


def combined(config, case, late=False):
    require(case in BACKGROUNDS, "Unplanned combination")
    location = settings(config, "location")["sources"]["generic_heat"]["gaussian_location"]
    cfg = (boundary.alternate if case == "boundary" else settings)(config, case)
    heat = cfg["sources"]["generic_heat"]
    require(location == 0.32 and heat["gaussian_location"] != location, "Displacement changed")
    heat["gaussian_location"] = location
    if late:
        cfg["solver"].update(chi_pereverzev=10.0, D_pereverzev=5.0)
    return cfg


@contextmanager
def configured(module, late=False):
    require(module is scenario or module is reference, "Unsupported solver")
    old = module.settings
    try:
        module.settings = lambda cfg, case: combined(cfg, case, late)
        yield
    finally:
        module.settings = old


def limits(level):
    t = time_grid(level)
    a, b = np.searchsorted(t, [2.0, 4.0])
    require(t[a] == 2 and t[b] == 4 and (a, b) == (191 * level, 231 * level), "Timing")
    return t[: b + 1], int(a)


def contract(case, level, driver, build):
    cfg = REF / "20MW/configuration.json"
    verify_inputs([cfg])
    settings0 = read(cfg)
    require(
        (settings0["solver"]["chi_pereverzev"], settings0["solver"]["D_pereverzev"])
        == (30.0, 15.0),
        "Startup stabilization changed",
    )
    grid, j = limits(level)
    return {
        "protocol": sha(DOC),
        "case": case,
        "level": level,
        "ranks": CORES[level],
        "end": 4.0,
        "change": 2.0,
        "index": j,
        "steps": len(grid) - 1,
        "grid": grid.tolist(),
        "solver_after": [10.0, 5.0],
        "inputs": physical(combined(settings0, case)),
        "sources": {
            k: sha(ROOT / "four" / (k + ".py"))
            for k in (
                "heat_location",
                "reference",
                "regimes",
                "boundary",
                "physical_data",
                "resume_pool",
            )
        },
        "driver": driver,
        "build": build,
    }


def check_setup(p, case, level):
    plan = read(p / "contract.json")
    cfg = read(p / "setup.json")
    require(
        plan == contract(case, level, cfg["driver"], cfg["build"])
        and cfg["case"] == case
        and cfg["level"] == level
        and cfg["cpu"] == plan["ranks"]
        and cfg["inputs"] == plan["inputs"]
        and cfg["source"] == plan["sources"]["reference"]
        and cfg["regimes"] == plan["sources"]["regimes"],
        "Changed configuration",
    )
    np.testing.assert_array_equal(cfg["grid"], time_grid(level))
    return plan


def prefix_binding(p, plan):
    stem = p / "blocks" / f"block_{plan['index']:05d}"
    info = read(stem.with_suffix(".json"))
    require(info["index"] == plan["index"] and info["t"] == 2.0, "Missing numerical transition")
    return {
        "contract": sha(p / "contract.json"),
        "setup": sha(p / "setup.json"),
        "block": sha(stem.with_suffix(".json")),
        "history": info["state"],
        "data": info["data"],
    }


def audit(p, case, level):
    plan = check_setup(p, case, level)
    require(read(p / "branch.json") == prefix_binding(p, plan), "Different SBDF2 history")
    signature = sha(p / "setup.json")
    grid = np.asarray(plan["grid"])
    vals = reference.assemble(p / "blocks", grid, signature)
    spectra, rows, gaps = pack_spectra(p, vals)
    v = vals["volume_m3"]
    profile = np.stack([vals[k] for k in FIELDS], axis=-1)
    require(
        len(rows) == len(grid)
        and all(row["mode"] == 1 for row in rows)
        and np.isfinite(spectra["flux"]).all()
        and np.isfinite(profile).all()
        and np.isfinite(v).all()
        and min(v.min(), profile.min()) > 0,
        "Nonphysical output",
    )
    seq = vals["spectrum"]
    jumps = np.flatnonzero(np.diff(seq) > 1)
    require(plan["index"] in jumps, "Expected a fresh independent restart")
    repeats = [
        dict(index=int(i), **replay_check(p, int(seq[i]), int(seq[i + 1]) - 1)) for i in jumps
    ]
    last = p / "blocks" / f"block_{len(grid) - 1:05d}.json"
    summary = {
        "contract": sha(p / "contract.json"),
        "chain": sha(last),
        "history": sha(p / "branch.json"),
        "alignment": gaps,
        "states": len(grid),
        "max_residual": float(vals["residual"].max()),
        "spectra": [q["sha256"] for q in rows],
        "last_call": int(seq[-1]),
        "repeated": repeats,
        "warnings": {f.name: sha(f) for f in sorted((p / "spectra").glob("warn*.txt"))},
    }
    arrays = {
        "t": grid,
        "y": profile,
        "volume": v,
        "rho": spectra["rho"],
        "flux": spectra["flux"],
        "raw": spectra["raw"],
    }
    return summary, arrays, rows


def verified(p, case, level):
    check_setup(p, case, level)
    record = read(p / "done4.json")
    require(
        record["contract"] == sha(p / "contract.json")
        and record["history"] == sha(p / "branch.json")
        and record["table"] == sha(p / "spectra.csv")
        and record["data"] == sha(p / "first4.npz")
        and record["states"] == 231 * level + 1,
        "Stale result",
    )
    return load_arrays(p / "first4.npz"), record


def run(args):
    root = output(args.home / "physical" / f"{args.case}-{args.level}")
    args.dest = root
    args.cores = CORES[args.level]
    args.block = 16
    plan = contract(
        args.case, args.level, sha(args.build / "qlk_repeat"), sha(args.build / "build.json")
    )
    seal(root / "contract.json", plan)
    if (root / "done4.json").exists():
        verified(root, args.case, args.level)
        return
    late = args.phase == "later"
    change = root / "branch.json"
    args.stop = plan["steps" if late else "index"]
    index = -1
    if (root / "setup.json").exists():
        check_setup(root, args.case, args.level)
        _, index, _ = reference.recover(root / "blocks", sha(root / "setup.json"), plan["grid"])
    if late:
        require(
            index >= plan["index"] and read(change) == prefix_binding(root, plan),
            "Missing committed initial phase",
        )
    elif index > plan["index"]:
        require(read(change) == prefix_binding(root, plan), "Missing transition")
        return
    if index < args.stop:
        with configured(reference, late):
            reference.run_cli(args)
    check_setup(root, args.case, args.level)
    _, index, _ = reference.recover(root / "blocks", sha(root / "setup.json"), plan["grid"])
    require(index == args.stop, "Incomplete physical solution")
    seal(change, prefix_binding(root, plan))
    if not late:
        print("INITIAL COMPLETE", args.case, args.level, index, flush=True)
        return
    meta, arrays, rows = audit(root, args.case, args.level)
    fp = root / "first4.npz"
    table(root / "spectra.csv", rows)
    save_arrays(fp, **arrays)
    seal(root / "done4.json", dict(**meta, table=sha(root / "spectra.csv"), data=sha(fp)))
    verified(root, args.case, args.level)
    print(
        "LOCATION COMPLETE",
        args.case,
        args.level,
        meta["states"],
        meta["max_residual"],
        meta["repeated"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("build", type=Path)
    cli.add_argument("case", choices=BACKGROUNDS)
    cli.add_argument("level", type=int, choices=CORES)
    cli.add_argument("phase", choices=("initial", "later"))
    run(cli.parse_args())
