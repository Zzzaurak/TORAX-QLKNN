"""Recheck saved reverse-order spectra against the exact forward inputs and ledger."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha, table
from multistep.protocol import TIMES, require

from .local_refine import early
from .physical_data import ALL
from .probe_fortran import fluxes
from .revisit import compare, rank_plan

# The published seven-scan pilot predates dynamic MPI allocation and has one rank count.
PILOT_CODE = "ce89f68407a5932e7175e399939b1fbac547aefee0ca5b365f09552a6791a3c3"


def inspect(raw, replica, key, stop):
    src, folder = raw / key, replica / key
    case, level = key.split("-")
    meta = read(folder / "done.json")
    spec = read(folder / "setup.json")
    record = early(src, stop)
    cfg = record["setup"]
    times = [int(t) for t in TIMES[::-1] if t <= stop]
    ranks = rank_plan(src, record, times)
    legacy = (
        key == "circular-1"
        and stop == 12
        and spec["code"] == PILOT_CODE
        and ranks == [cfg["cpu"]] * len(times)
        and "ranks" not in spec
    )
    fp = folder / "scans.csv"
    require(
        meta["setup"] == sha(folder / "setup.json")
        and meta["summary"] == sha(fp)
        and meta["count"] == len(times)
        and spec["original"] == sha(src / "setup.json")
        and spec["chain"] == record["chain"]
        and spec["driver"] == cfg["driver"]
        and spec["cores"] == max(ranks)
        and (legacy or (spec["code"] == sha(ROOT / "four/revisit.py") and spec["ranks"] == ranks))
        and spec["order"] == times,
        "Invalid replica",
    )
    with fp.open() as stream:
        rows = list(csv.DictReader(stream))
    warnings = [p.name for p in sorted((folder / "spectra").glob("warn_*.txt"))]
    require(warnings == meta["warnings"], "Warning ledger")
    out = []
    for j, (r, t) in enumerate(zip(rows, times, strict=True), 1):
        index = record["calls"][record["anchors"][t]["index"]]
        a = src / "spectra" / f"call{index:05}.npz"
        b = folder / "spectra" / f"call{j:05}.npz"
        require(
            r["case"] == case
            and int(r["level"]) == int(level)
            and (legacy or int(r["ranks"]) == ranks[j - 1])
            and float(r["time_s"]) == t
            and int(r["source_id"]) == index
            and int(r["repeat_id"]) == j
            and r["original"] == sha(a)
            and r["replica"] == sha(b),
            "Order or scan digest",
        )
        old, new = load_arrays(a), load_arrays(b)
        require(old.keys() == new.keys() and np.isfinite(float(r["gap"])), "Incomplete scan")
        for k in set(old) - {"elapsed", "efi_GB", "efe_GB", "pfe_GB"}:
            np.testing.assert_array_equal(old[k], new[k])
        calc = compare(fluxes(old), fluxes(new))
        for k, v in calc.items():
            if isinstance(v, (float, np.floating)):
                np.testing.assert_allclose(float(r[k]), v, atol=1e-14, rtol=1e-10)
            else:
                require(r[k] == str(v), "Changed classification")
        out.append(
            dict(
                case=case,
                level=int(level),
                time_s=t,
                ranks=ranks[j - 1],
                source_id=index,
                repeat_id=j,
                input_abs=float(r["gap"]),
                original=r["original"],
                replica=r["replica"],
                **calc,
            )
        )
    require(sum(r["flagged"] for r in out) == meta["flagged"], "Flag ledger")
    return out


def summarize(rows):
    worst = max(rows, key=lambda r: r["max_rel"])
    return dict(
        scans=len(rows),
        strict_pass=sum(r["strict"] for r in rows),
        flagged=sum(r["flagged"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        total=sum(r["total"] for r in rows),
        identical_scans=sum(r["exact"] == r["total"] for r in rows),
        worst_relative=worst["max_rel"],
        worst_case=worst["case"],
        worst_level=worst["level"],
        worst_time=worst["time_s"],
        max_abs=max(r["max_abs"] for r in rows),
        max_input_abs=max(r["input_abs"] for r in rows),
    )


def run(args):
    results, summary, files = [], [], {}
    keys = ("circular-1",) if args.pilot else [f"{case}-{level}" for case in ALL for level in (1, 2)]
    for key in keys:
        data = inspect(args.reference, args.replicas, key, 12 if args.pilot else 80)
        results.extend(data)
        meta = args.replicas / key / "done.json"
        files[key] = sha(meta)
        summary.append(dict(key=key, warnings=len(read(meta)["warnings"]), **summarize(data)))
    table(args.dest / "repeat.csv", results)
    table(args.dest / "by_case.csv", summary)
    all_rows = summarize(results)
    seal(
        args.dest / "proof.json",
        dict(
            inputs=files,
            scans=sha(args.dest / "repeat.csv"),
            summary=sha(args.dest / "by_case.csv"),
            code=sha(Path(__file__)),
            totals=all_rows,
        ),
    )
    print("INDEPENDENT REPEAT", all_rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "replicas", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        run(args)
