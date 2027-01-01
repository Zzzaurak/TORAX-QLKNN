"""Independent 8x check only where the first flagged interval still fails at 4x."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, output, read, seal, sha
from multistep.protocol import require

from . import conditional as c
from . import local_refine
from .physical_data import ALL


def key(case, start):
    require(case in ALL and start in range(2, 80, 2), "Unknown start or case")
    return f"{case}-{start}"


def previous(reference, original, case, start):
    path = original / key(case, start)
    crossing = local_refine.locate(reference, case, start + 2)
    require(
        crossing and crossing["start"] == start,
        "This is not the first flagged interval",
    )
    fine, truth = c.targets(reference, case, start)
    cfg = read(path / "setup.json")
    expected = {
        "code": sha(Path(local_refine.__file__)),
        "case": case,
        "start": start,
        "end": start + 2,
        "coarse": crossing["coarse"]["chain"],
        "fine": crossing["fine"]["chain"],
        "level": 4,
        "cores": cfg["cores"],
        "driver": fine["setup"]["driver"],
        "transition": sha(reference / f"{case}-2/transition.json"),
    }
    trial = c.checked_series(reference, path, expected, fine, truth)
    require(trial is not None, "Missing complete level-4 forecast")
    stats = c.refinement(truth, trial, truth)
    prior = read(path / "assessment.json")
    require(
        prior["complete"]
        and prior["done"] == sha(path / "done.json")
        and prior["first"] == crossing["when"],
        "Wrong initial threshold check",
    )
    np.testing.assert_allclose(
        [prior["local24_peak"], prior["local24_te"], prior["local24_end"]],
        [stats["peak"], stats["peak_te"], stats["at_end"]],
        rtol=1.0e-12,
        atol=1.0e-15,
    )
    return fine, truth, trial, stats


def eligible(result):
    return result["peak"] >= 0.01 and not result["passed"]


def plan(reference, original, case, start, cores, info):
    fine, _, _, stats = info
    require(eligible(stats), "No extra level for a passing local check")
    return {
        **c.binding(reference, case, start, 8, cores, fine["setup"]["driver"], fine),
        "prior": sha(original / key(case, start) / "assessment.json"),
        "study": sha(Path(__file__)),
        "protocol": sha(ROOT / "four/FIRST_FINER.zh-CN.md"),
    }


def assess(reference, original, dest, case, start):
    info = previous(reference, original, case, start)
    fine, truth, before, stats = info
    home = dest / key(case, start)
    setup = read(home / "setup.json")
    expected = plan(reference, original, case, start, setup["cores"], info)
    trial = c.checked_series(reference, home, expected, fine, truth)
    done = read(home / "done.json")
    row = {
        "case": case,
        "start": start,
        "end": start + 2,
        "prior": setup["prior"],
        "record": sha(home / "done.json"),
        "prior_cores": read(original / key(case, start) / "setup.json")["cores"],
        "cores": setup["cores"],
        "prior_peak": stats["peak"],
        "prior_te": stats["peak_te"],
        "prior_end": stats["at_end"],
        "complete": trial is not None,
        "reason": done["reason"],
        "calls": len(done["calls"]),
        "warnings": len(done["warnings"]),
    }
    if trial is not None:
        row.update(c.refinement(before, trial, truth))
        row.update(
            first_flux=max(read(home / "first.json")["rel"]),
            residual=float(trial["diagnostics"][:, 0].max()),
        )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "original", "build", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--case", required=True, choices=ALL)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--cores", type=int, required=True)
    args = parser.parse_args()
    record = previous(args.base, args.original, args.case, args.start)
    cfg = plan(args.base, args.original, args.case, args.start, args.cores, record)
    root = output(args.dest / key(args.case, args.start))
    c.execute_checked(args, root, record[0], cfg)
    result = assess(args.base, args.original, args.dest, args.case, args.start)
    seal(root / "assessment.json", result)
    print("FIRST", result, flush=True)
