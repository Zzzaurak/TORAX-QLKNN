"""Pair opposing drives and separate the common endpoint error from the response error."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, output, read, save_arrays, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import require

from . import conditional as cond
from . import response_nn as nn
from . import response_ref as ref
from .freeze import dense_table
from .power_response import CAPS, CASES, DOC, DRIVES, LEVELS, START, result


def reference(home, case, fine, truth, root, proof):
    levels = {}
    flags = []
    ranks = set()
    for drive in DRIVES:
        series = {}
        for lv in LEVELS:
            source = ref.directory(root, case, drive, lv)
            proof[source.name] = sha(source / "verified.json")
            ranks.add(read(source / "setup.json")["cores"])
            series[lv] = ref.verified(home, source, fine, truth, case, drive, lv)
            require(series[lv] is not None, "Incomplete physical ramp")
            levels.setdefault(lv, {})[drive] = series[lv]["y"][-1]
        assessment = cond.refinement(series[4], series[8], truth)
        flags.append({"case": case, "drive": drive, **assessment})
    require(len(ranks) == 1, "Inconsistent process count")
    return levels, flags, ranks.pop()


def records(root, case, catalog, record, inputs, proof):
    baseline = None
    for drive in DRIVES:
        folder = root / "predictions" / (case + "-" + drive)
        plan = read(folder / "setup.json")
        require(
            plan == nn.setup(case, drive, record, inputs, catalog, plan["env"])
            and plan["env"]["x64"],
            "Wrong models or solver",
        )
        if baseline is None:
            baseline = plan["env"]
        require(baseline == plan["env"], "Different neural backends")
        done = read(folder / "done.json")
        sig = sha(folder / "setup.json")
        need = {nn.name(k, c) for k, c in product(catalog, CAPS)}
        require(
            done["files"].keys() == need and sig == done["setup"],
            "Incomplete ramp sweep",
        )
        for lv in LEVELS:
            spec = ref.directory(root, case, drive, lv)
            require(
                read(spec / "setup.json")["inputs"] == plan["inputs"],
                "Different prescribed physics",
            )
            np.testing.assert_allclose(
                done["power"],
                read(spec / "verified.json")["power"],
                rtol=1.0e-12,
                atol=1.0e-10,
            )
        proof["models-" + folder.name] = sha(folder / "done.json")
        for k, c in product(catalog, CAPS):
            z, h = nn.check(folder, case, k, c, sig)
            require(done["files"][nn.name(k, c)] == h, "Neural trajectory hash")
            yield (k, c, drive), z


def compare(case, levels, model, k, cap, weight, passed):
    diff = {lv: v["up"] - v["down"] for lv, v in levels.items()}
    gap = cond.endpoint(diff[4], diff[8], weight)
    ok = all(item is not None for item in model.values())
    rows = []
    for lv in LEVELS:
        signal = cond.endpoint(diff[lv], np.zeros_like(diff[lv]), weight)
        if ok:
            endpoints = {drive: record["y"][-1] for drive, record in model.items()}
            values = result(endpoints, levels[lv], weight)
            np.testing.assert_allclose(values["signal"], signal, rtol=1.0e-12)
        for i, field in enumerate(cond.FIELDS):
            row = {
                "case": case,
                "model": k,
                "cap": cap,
                "level": lv,
                "field": field,
                "complete": ok,
                "mesh_pass": passed,
                "mesh_response": float(gap[i]),
                "signal": float(signal[i]),
                "mesh_over_signal": float(gap[i] / signal[i]) if signal[i] else None,
            }
            if ok:
                row.update({f: float(v[i]) for f, v in values.items()})
                row.update(
                    response_over_signal=float(row["response"] / signal[i])
                    if signal[i]
                    else None,
                    calls=sum(len(e["y"]) for e in model.values()),
                    inner=sum(int(e["records"][:, 3].sum()) for e in model.values()),
                )
            rows.append(row)
    return rows


def run(base, study, root, dest):
    catalogue = nn.models(base, study)
    proof = {}
    scores = []
    checks = []
    radii = []
    ranks = set()
    for case in CASES:
        home = base / "revised"
        fine, truth = ref.context(home, case)
        levels, flags, n = reference(home, case, fine, truth, root, proof)
        ranks.add(n)
        checks.extend(flags)
        passed = all(q["passed"] for q in flags)
        bank = dict(
            records(
                root,
                case,
                catalogue,
                fine["anchors"][START],
                fine["setup"]["inputs"],
                proof,
            )
        )
        arr = {
            "start": truth["y"][0] / UNITS,
            "rho": truth["rho"],
            "weight": truth["weight"],
        }
        for lv, drive in product(LEVELS, DRIVES):
            arr[f"L{lv}_{drive}"] = levels[lv][drive] / UNITS
        for k, cap in product(catalogue, CAPS):
            model = {drive: bank[k, cap, drive] for drive in DRIVES}
            scores.extend(compare(case, levels, model, k, cap, truth["weight"], passed))
            for mode, z in model.items():
                if z is not None:
                    arr[f"{k}_c{CAPS.index(cap)}_{mode}"] = z["y"][-1] / UNITS
        output_file = dest / (case + ".npz")
        save_arrays(output_file, **arr)
        radii.append(output_file)
        print("CHECK", case, flags, flush=True)
    require(
        len(scores) == 576 and len(checks) == 4 and len(ranks) == 1,
        "Unexpected coverage",
    )
    for name, rows in (("scores", scores), ("grids", checks)):
        p = dest / (name + ".csv")
        dense_table(p, rows)
        radii.append(p)
    seal(
        dest / "proof.json",
        {
            "inputs": proof,
            "models": {k: item[1]["sha256"] for k, item in catalogue.items()},
            "protocol": sha(DOC),
            "code": sha(Path(__file__)),
            "ranks": ranks.pop(),
            "files": {p.name: sha(p) for p in radii},
        },
    )
    for r in scores:
        if r["level"] == 8 and r["cap"] == 1 and r["field"] == "te":
            print(
                "HEAT",
                r["case"],
                r["model"],
                r["mesh_pass"],
                r.get("signal"),
                r.get("response"),
                r.get("rms"),
                r.get("mesh_response"),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "study", "root"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    target = output(a.root / "summary")
    with exclusive(target):
        run(a.base.resolve(), a.study.resolve(), a.root.resolve(), target)
