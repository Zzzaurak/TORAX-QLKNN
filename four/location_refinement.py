"""Third nested time mesh, restricted to the two sensitive displaced configurations."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multistep.files import ROOT, output, read, seal, sha
from multistep.protocol import require

from . import heat_location as heat

CASES = ("current", "boundary")
LEVEL = 4
CORES = 12


def plan(case, coarse):
    require(
        case in CASES and coarse["case"] == case and coarse["level"] == 2,
        "Wrong parent",
    )
    with patch.dict(heat.CORES, {LEVEL: CORES}):
        config = heat.contract(case, LEVEL, coarse["driver"], coarse["build"])
    require(
        config["steps"] == 924
        and config["index"] == 764
        and config["ranks"] == coarse["ranks"] == CORES,
        "Incorrect grid",
    )
    for k in (
        "sources",
        "inputs",
        "solver_after",
        "change",
        "driver",
        "build",
        "protocol",
    ):
        require(config[k] == coarse[k], "Change to " + k)
    np.testing.assert_allclose(
        config["grid"][::2], coarse["grid"], rtol=0, atol=1.0e-11
    )
    return config


def bind(home, case):
    parent = home / "physical" / (case + "-2")
    heat.verified(parent, case, 2)
    config = plan(case, read(parent / "contract.json"))
    return {
        "parent": sha(parent / "done4.json"),
        "definition": sha(ROOT / "four/LOCATION_REFINEMENT.zh-CN.md"),
        "script": sha(Path(__file__)),
        "contract": config,
    }


def verify(home, refined, case):
    record = bind(home, case)
    dest = refined / "physical" / (case + "-4")
    require(
        read(dest / "supplement.json") == record
        and read(dest / "contract.json") == record["contract"],
        "Changed supplement",
    )
    with patch.dict(heat.CORES, {LEVEL: CORES}):
        data, v = heat.verified(dest, case, LEVEL)
        summary, current, _ = heat.audit(dest, case, LEVEL)
    require(all(v[k] == x for k, x in summary.items()), "Changed fine checks")
    for key, x in current.items():
        np.testing.assert_array_equal(data[key], x)
    parent = home / "physical" / (case + "-2")
    a, b = [read(d / "setup.json") for d in (parent, dest)]
    for k in (
        "reference",
        "version",
        "driver",
        "build",
        "inputs",
        "cpu",
        "regimes",
        "modules",
        "source",
        "implementation",
    ):
        require(a[k] == b[k], "Different solver " + k)
    return data, v


def run(args):
    require(args.home.resolve() != args.refined.resolve(), "Dedicated output required")
    record = bind(args.home, args.case)
    require(
        sha(args.build / "qlk_repeat") == record["contract"]["driver"]
        and sha(args.build / "build.json") == record["contract"]["build"],
        "Changed physics binary",
    )
    dest = output(args.refined / "physical" / (args.case + "-4"))
    seal(dest / "supplement.json", record)
    with patch.dict(heat.CORES, {LEVEL: CORES}):
        heat.run(
            argparse.Namespace(
                home=args.refined,
                build=args.build,
                case=args.case,
                level=LEVEL,
                phase=args.phase,
            )
        )
    require(
        read(dest / "contract.json") == record["contract"], "Inconsistent fine grid"
    )
    if args.phase == "later":
        _, v = verify(args.home, args.refined, args.case)
        print(
            "FINE",
            args.case,
            v["states"],
            v["last_call"],
            v["max_residual"],
            len(v["warnings"]),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("refined", type=Path)
    cli.add_argument("build", type=Path)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("phase", choices=("initial", "later"))
    run(cli.parse_args())
