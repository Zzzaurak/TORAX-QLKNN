"""Collect numeric profiles without solver states, weight pickles, or user paths."""

from __future__ import annotations

import argparse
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
    writer,
)
from multistep.metrics import FIELDS, UNITS
from multistep.protocol import require

from . import audit_location as audit
from . import geometry_solver, heat_location, location_nn, physical_data
from .external_contrasts import NAMES
from .regime_score import cases
from .startup_shape import check
from .transfer_average_scores import copy


def inputs(base, case, level, displaced):
    if displaced:
        p = base / "heat-location/physical" / f"{case}-{level}"
        q, meta = heat_location.verified(p, case, level)
        live, arrays, _ = heat_location.audit(p, case, level)
        require(all(meta[k] == v for k, v in live.items()), "Modified physical checks")
        for k, x in arrays.items():
            np.testing.assert_array_equal(x, q[k])
        proof = {
            "primary": sha(p / "done4.json"),
            "warnings": len(meta["warnings"]),
            "residual": meta["max_residual"],
            "extra_calls": meta["last_call"] - meta["states"],
            "restart": max(row["max_rel"] for row in meta["repeated"]),
        }
    else:
        p = base / "revised" / f"{case}-{level}"
        v, meta = physical_data.verified(base / "physical", case, level)
        require(
            meta["source"] == sha(p / "done.json") and meta["setup"] == sha(p / "setup.json"),
            "Wrong control",
        )
        ix = v["t_s"] <= 4.0
        q = {
            "t": v["t_s"][ix],
            "y": np.stack([v[k][ix] for k in FIELDS], axis=-1),
            "volume": v["volume_m3"][ix],
            "rho": v["rho"],
            "flux": v["flux"][ix],
            "raw": v["raw"][ix],
        }
        proof = {"primary": meta["data"], "residual": float(v["residual"][ix].max())}
    np.testing.assert_array_equal(q["t"], heat_location.limits(level)[0])
    proof["setup"] = sha(p / "setup.json")
    return q, proof


def implicit(base, study, case, displaced, binding, catalog):
    if displaced:
        sources = [base / "heat-location/forecast" / case]
    else:
        sources = [
            base / "profile_matched" / case,
            base / "transfer_average/cases" / case,
            study / "forecast" / case,
        ]
    data = {}
    proof = []
    for p in sources:
        plan = read(p / "plan.json")
        require(
            plan["env"]["backend"] == "cpu"
            and plan["env"]["x64"]
            and plan["cases"] == [case]
            and plan["rules"]["twice"] == {"cap": 1.0, "start": 1 / 64},
            "Different device or timestep",
        )
        for h, z, src in cases(p):
            if h["method"] != "twice":
                continue
            name = h["model"]
            require(
                src == binding
                and h["case"] == case
                and name not in data
                and h["weight"] == catalog[name],
                "Mismatched snapshot or initial specification",
            )
            data[name] = None
            if z is not None:
                check(z, "twice")
                stop = z["targets"][2] + 1
                data[name] = (z["internal_t"][:stop], z["internal_state"][:stop] / UNITS)
        proof.append(sha(p / "complete.json"))
    require(set(data) == set(NAMES), "Missing native result")
    return data, proof


def stabilized(base, case, place, catalog, binding):
    root = base / "geometry" / place / case
    proof = read(root / "complete.json")
    plan = read(root / "plan.json")
    f = root / (case + ".json")
    info = read(f)
    require(
        proof["plan"] == sha(root / "plan.json") == info["plan"]
        and proof["cases"] == {case: sha(f)}
        and info["place"] == place
        and info["protocol"] == sha(geometry_solver.DOC)
        and info["check"] == binding
        and plan["rules"] == [1, 2]
        and plan["env"]["backend"] == "cpu"
        and plan["env"]["x64"]
        and plan["sources"]
        == {k: sha(ROOT / "four" / (k + ".py")) for k in geometry_solver.SOURCES}
        and all(plan["models"][k]["sha256"] == v for k, v in catalog.items()),
        "Unbound geometry comparison",
    )
    if place == "standard":
        for level in (1, 2):
            replay = geometry_solver.compare_existing(
                base, root, case, level, plan["models"]["original"]
            )
            require(proof["replay"][f"{case}_original_{level}"] == replay, "Old replay changed")
    data = {}
    for k in NAMES:
        for j in (1, 2):
            label = f"{case}_{k}_{j}"
            stamp = root / (label + ".json")
            rec = read(stamp)
            require(
                proof["files"][label] == sha(stamp)
                and rec["binding"] == sha(f)
                and rec["level"] == j
                and rec["label"] == label
                and rec["data"] == sha(stamp.with_suffix(".npz")),
                "Changed SBDF2 trajectory",
            )
            data[k, j] = None
            if rec["complete"]:
                require(
                    rec["log"] == sha(root / label / "step_data.jsonl"),
                    "Invalid SBDF2 diagnostics",
                )
                z = load_arrays(stamp.with_suffix(".npz"))
                np.testing.assert_array_equal(z["internal_t"], heat_location.limits(j)[0])
                require(
                    np.max(z["diagnostics"][:, 0]) <= 1.0e-8
                    and np.max(z["diagnostics"][:, 2]) <= 0.25,
                    "SBDF2 residual or increment",
                )
                data[k, j] = z["internal_state"] / UNITS
    return data, {"chain": sha(root / "complete.json"), "replay": proof["replay"]}


def collect(base, study, catalog, case, place):
    displaced = place == "displaced" and case != "control"
    name = "location" if place == "displaced" and case == "control" else case
    arrays = {}
    proof = {}
    failures = []
    for j in (1, 2):
        q, meta = inputs(base, name, j, displaced)
        proof[str(j)] = meta
        np.testing.assert_array_equal(arrays.setdefault("rho", q["rho"]), q["rho"])
        for k in ("t", "y", "volume", "flux", "raw"):
            arrays[k + str(j)] = q[k] / UNITS if k == "y" else q[k]
    binding = proof["2"]["setup"]
    data, proof["implicit"] = implicit(base, study, name, displaced, binding, catalog)
    mask = audit.active(arrays["rho"])
    for i, k in enumerate(NAMES):
        if data[k] is None:
            failures.append("i" + str(i))
        else:
            t, y = data[k]
            arrays["clock" + str(i)] = t
            arrays["i" + str(i)] = y[:, mask]
    if case in geometry_solver.CASES:
        block, proof["sbdf"] = stabilized(base, name, place, catalog, binding)
        for i, k in enumerate(NAMES):
            for j in (1, 2):
                tag = f"s{j}_{i}"
                if block[k, j] is None:
                    failures.append(tag)
                else:
                    arrays[tag] = block[k, j][:, mask]
    return arrays, {**proof, "failed": failures}


def run(base, study, folder, pilot):
    models = {k: q["sha256"] for k, (_, q) in location_nn.catalog(base, study).items()}
    require(tuple(models) == NAMES == audit.MODELS, "Disagreement in the model index")
    proofs = {}
    for place, case in audit.sets(pilot):
        key = place + "-" + case
        values, proofs[key] = collect(base, study, models, case, place)
        fp = folder / (key + ".npz")
        save_arrays(fp, **values)
        proofs[key]["file"] = sha(fp)
        print(key, len(values), "arrays, incomplete", proofs[key]["failed"], flush=True)
    copy(ROOT / "four/audit_location.py", folder / "audit_location.py")
    copy(ROOT / "four/LOCATION_BUNDLE.zh-CN.md", folder / "README.md")
    for doc in (heat_location.DOC, geometry_solver.DOC):
        copy(doc, folder / doc.name)
    plan = {
        "pilot": pilot,
        "names": list(NAMES),
        "weights": models,
        "cases": proofs,
        "code": sha(Path(__file__)),
        "audit": sha(folder / "audit_location.py"),
    }
    seal(folder / "inputs.json", plan)
    tables = audit.compute(folder, plan)
    for k, values in tables.items():
        audit.write_table(folder / (k + ".csv"), values)
    seal(
        folder / "manifest.json",
        {
            "inputs": sha(folder / "inputs.json"),
            "tables": {k: sha(folder / (k + ".csv")) for k in tables},
        },
    )
    audit.verify(folder)
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.name != "SHA256SUMS"
    )
    with writer(folder / "SHA256SUMS") as f:
        f.write("".join(sha(k) + "  " + k.name + "\n" for k in files).encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "study", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument(
        "--pilot", action="store_true", help="Original position, magnetic pair only"
    )
    a = cli.parse_args()
    dest = output(a.dest)
    with exclusive(dest):
        run(a.base.resolve(), a.study.resolve(), dest, a.pilot)
