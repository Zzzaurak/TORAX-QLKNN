"""Verify the fine physical solver and append its arrays to the two frozen inputs."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
)
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_location as prior
from . import audit_refinement as audit
from . import location_refinement as refinement


def collect(home, refined, bundle):
    prior.verify(bundle)
    inputs = read(bundle / "inputs.json")
    require(
        not inputs["pilot"] and inputs["audit"] == sha(Path(prior.__file__)),
        "Wrong prior inventory",
    )
    data = {}
    records = {}
    for case in refinement.CASES:
        parent = inputs["cases"]["displaced-" + case]
        q = load_arrays(bundle / ("displaced-" + case + ".npz"))
        fine, receipt = refinement.verify(home, refined, case)
        root = refined / "physical" / (case + "-4")
        spec = refinement.bind(home, case)
        require(spec["parent"] == parent["2"]["primary"], "Unmatched L2")
        np.testing.assert_array_equal(q["rho"], fine["rho"])
        for k in ("t", "y", "volume", "raw", "flux"):
            q[k + "4"] = fine[k] / UNITS if k == "y" else fine[k]
        data[case] = q
        records[case] = {
            "supplement": sha(root / "supplement.json"),
            "receipt": sha(root / "done4.json"),
            "parent_file": parent["file"],
            "parent_run": spec["parent"],
            "states": receipt["states"],
            "residual": receipt["max_residual"],
            "warnings": len(receipt["warnings"]),
            "calls": receipt["last_call"],
            "restart": max(r["max_rel"] for r in receipt["repeated"]),
        }
    return data, records, inputs["weights"]


def compare(tables, bundle):
    with (bundle / "profiles.csv").open(encoding="utf-8", newline="") as f:
        old = {
            (r["case"], r["model"], int(r["level"])): r
            for r in csv.DictReader(f)
            if r["kind"] == "raw" and r["case"] in refinement.CASES
        }
    require(len(old) == 72, "Unverified controls")
    for r in tables["profiles"]:
        if r["level"] == 4:
            continue
        ref = old.pop((r["case"], r["model"], r["level"]))
        for k in prior.FIELDS:
            for col in (k, "dense_" + k):
                require(
                    math.isclose(
                        r[col], float(ref[col]), rel_tol=1.0e-9, abs_tol=1.0e-13
                    ),
                    "Altered base scores",
                )
    require(not old, "Missing controls")


def run(home, refined, bundle, dest):
    folder = output(dest)
    with exclusive(folder), TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        z, runs, models = collect(home, refined, bundle)
        tables = audit.compute(z)
        compare(tables, bundle)
        for case, q in z.items():
            path = root / (case + ".npz")
            save_arrays(path, **q)
            runs[case]["data"] = sha(path)
        out = {}
        for k, rows in tables.items():
            target = root / (k + ".csv")
            table(target, rows)
            out[k] = sha(target)
        meta = {
            "bundle": sha(bundle / "manifest.json"),
            "runs": runs,
            "tables": out,
            "models": models,
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
            "library": sha(Path(prior.__file__)),
        }
        seal(root / "manifest.json", meta)
        audit.verify(root, bundle)
        require(
            not (folder / "manifest.json").exists()
            or read(folder / "manifest.json") == meta,
            "Inconsistent numerical record",
        )
        for p in sorted(root.iterdir(), key=lambda p: p.name == "manifest.json"):
            p.replace(folder / p.name)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("home", "refined", "bundle", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
