"""Score all retrained models before comparing paired factor changes. No checkpoint selection."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.metrics import FIELDS
from multistep.protocol import TIMES, require

from . import fit_contrasts, native_profile, startup_shape
from . import fit_forecast as job
from .audit_series import errors, indices
from .design import SEEDS
from .device_paths import difference
from .fit_design import CELLS, label
from .fit_export import KEYS, verified
from .freeze import dense_table
from .paired_clock_scores import metrics
from .regime_score import cases
from .transfer_average_scores import copy, profile, reference

NAMES = {label(c, s): (c, s) for c, s in product(CELLS, (*SEEDS, None))}


def series(study, reference_dir, key, bank, means, lock):
    path = study / "forecast" / key
    plan = read(path / "plan.json")
    info = read(path / (key + ".json"))
    models = job.arguments(key, bank, means)
    env = plan["env"]
    require(
        plan["cases"] == [key]
        and plan["rules"] == job.LIMITS
        and set(plan["sources"]) == set(job.SOURCES)
        and plan["models"] == {k: s for k, (_, s) in models.items()}
        and info["protocol"] == sha(job.DOC)
        and info["models"] == lock
        and env["x64"],
        "Unbound forecast",
    )
    if key in startup_shape.POWERS:
        initial = startup_shape.power_file(key)
        verify_inputs([initial])
        binding = sha(initial)
    else:
        src = reference_dir / (key + "-2")
        binding = sha(src / "setup.json")
        require(
            info["initial"] == sha(src / "blocks/block_00000.npz"),
            "Different prescribed state",
        )
    result = {}
    for h, z, check in cases(path):
        name = h["model"]
        require(
            name not in result
            and check == binding
            and h["method"] == job.METHOD
            and h["weight"] == models[name][1]["sha256"],
            "Invalid model identity",
        )
        if z is not None:
            startup_shape.check(z, job.METHOD)
        result[name] = z
    require(set(result) == set(models), "Missing forecast")
    return result, env, sha(path / "complete.json")


def native(study, name, mw, env):
    path = study / "native" / name
    weights = study / "export/weights" / (name + ".qlknn")
    spec = read(path / "setup.json")
    done = read(path / "done.json")
    platform = spec.pop("env")
    expected, _ = native_profile.inputs(weights, list(native_profile.POWERS), [128])
    require(
        spec == expected
        and all(platform[k] == env[k] for k in ("backend", "device", "x64"))
        and all(
            platform["versions"][k] == env["versions"][k]
            for k in ("jax", "jaxlib", "numpy", "torax")
        )
        and done["setup"] == sha(path / "setup.json")
        and done["scores"] == sha(path / "scores.csv")
        and set(done["files"]) == {f"{m}_128.json" for m in native_profile.POWERS},
        "Native execution mismatch",
    )
    file = path / f"{mw}_128.json"
    row = read(file)
    require(
        done["files"][file.name] == sha(file)
        and row["setup"] == done["setup"]
        and row["nominal"] == 128
        and row["power"] == mw,
        "Unexpected native settings",
    )
    if not row["complete"]:
        return None
    fp = file.with_suffix(".npz")
    require(sha(fp) == row["data"], "Native profiles changed")
    z = load_arrays(fp)
    startup_shape.check(z, job.METHOD)
    return z


def identity(name):
    cell, s = NAMES[name]
    return {
        "model": name,
        "training": cell[0],
        "pre": cell[1],
        "method": cell[2],
        "seed": s,
        "group": label(cell),
    }


def original(dest, c, proof):
    values = {}
    for j, kind in enumerate(("coarse", "fine"), 1):
        fp = REF / (c + "MW") / (kind + "_all_steps.npz")
        verify_inputs([fp])
        z = load_arrays(fp)
        y = np.stack([z[k] for k in FIELDS], axis=-1)
        values[j], mask = reference(dest, c, j, z["t_s"], z["rho"], y, z["volume_m3"])
        proof[f"reference-{c}-{j}"] = sha(fp)
    return values, mask


def source(physical, case, reference_dir, dest, proof):
    meta = read(physical / "manifest.json")
    require(
        meta["physical"]
        and sha(physical / "scores.csv") == meta["files"]["scores.csv"],
        "Missing independent mesh checks",
    )
    with (physical / "scores.csv").open() as f:
        source = [r for r in csv.DictReader(f) if r["case"] == case]
    require(len(source) == 24, "Missing two-level comparisons")
    limits = {}
    for stop in (4, 80):
        levels = {float(r["peak"]) for r in source if int(r["end"]) == stop}
        require(len(levels) == 1, "Inconsistent mesh quality")
        limits[stop] = levels.pop()
    raw = np.array(read(reference_dir / (case + "-2") / "geometry.json")["rho"])
    mask = (raw >= 0.25) & (raw < 0.9)
    values = {}
    for j in (1, 2):
        path = f"reference/{case}-{j}.npz"
        fp = physical / path
        require(sha(fp) == meta["files"][path], "Changed physical reference")
        copy(fp, dest / path)
        z = values[j] = load_arrays(fp)
        np.testing.assert_allclose(z["rho"], raw[mask], atol=1e-12, rtol=0)
        proof[path] = sha(fp)
    np.testing.assert_allclose(values[1]["t"], values[2]["t"][::2], atol=1e-9, rtol=0)
    return values, mask, limits


def collect(dest, c, name, z, truth, mask, limits, role):
    tag = role + "-" + name
    values = {"case": c, "kind": role, "complete": z is not None, **identity(name)}
    estimates = None
    if z is not None:
        profile(dest, c, tag, 128, z, mask)
        estimates = load_arrays(dest / "forecasts" / f"{c}-{tag}-128.npz")
        values.update(
            calls=len(z["calls"]),
            inner=int(z["calls"][:, 3].sum()),
            outer=int(z["calls"][:, 4].sum()),
        )
    rows = []
    checks = None
    if estimates is not None and c in startup_shape.POWERS:
        checks = metrics(z, int(c))
    for t, peak in limits.items():
        for j, v in truth.items():
            row = {
                **values,
                "level": j,
                "end": t,
                "mesh_peak": peak,
                "mesh_pass": None if peak is None else peak < 0.01,
            }
            if estimates is not None:
                q = errors(v, estimates, t, True)
                y = estimates["y"][indices(estimates["t"], TIMES)]
                idx = indices(v["t"], TIMES)
                costs = np.sum(
                    (y[:, :, 1] - v["y"][idx, :, 1]) ** 2 * v["weight"][idx], axis=1
                )
                keep = (TIMES > 0) & (TIMES <= t)
                np.testing.assert_allclose(
                    q["te"], np.sqrt(costs[keep].mean()), rtol=1.0e-10, atol=2.0e-12
                )
                row.update(q)
                row["te_2"] = float(np.sqrt(costs[1]))
                if checks:
                    target = checks["coarse_te" if j == 1 else "te_keV"]
                    np.testing.assert_allclose(
                        q["te"], target, rtol=1.0e-10, atol=2.0e-12
                    )
                    if j == 2:
                        for m, n in (
                            ("ti", "ti_keV"),
                            ("ne", "ne_1e19_m3"),
                            ("dense_te", "dense_te"),
                        ):
                            np.testing.assert_allclose(
                                q[m], checks[n], rtol=1.0e-10, atol=2.0e-12
                            )
                    row.update(
                        te_drop_2_20_22=float(
                            np.sqrt(costs[keep & ~np.isin(TIMES, [2, 20, 22])].mean())
                        ),
                        te_drop_14_16_18=float(
                            np.sqrt(costs[keep & ~np.isin(TIMES, [14, 16, 18])].mean())
                        ),
                    )
            rows.append(row)
    return rows


def effects(rows):
    values = []
    paired = []
    impacts = []
    for j in (1, 2):
        bank = {}
        for row in rows:
            c = row["case"]
            if (
                c not in startup_shape.POWERS
                or row["level"] != j
                or row["kind"] == "mean"
            ):
                continue
            cell, s = NAMES[row["model"]]
            key = (cell, "native" if s is None else s, int(c))
            require(key not in bank, "Repeated forecast")
            bank[key] = row if row["complete"] else None
        lists = fit_contrasts.summarize(bank)
        for group, data in zip((values, paired, impacts), lists, strict=True):
            group.extend({"level": j, **d} for d in data)
    return {"groups": values, "pairs": paired, "effects": impacts}


def run(study, reference_dir, physical, dest):
    bank, means, lock = verified(study)
    proof = {"models": lock, "training": sha(study / "verified/audit.json")}
    if physical:
        proof["physical"] = sha(physical / "manifest.json")
    envs = {}
    rows = []
    matches = []
    for case in job.CASES if physical else startup_shape.POWERS:
        series_data, env, sig = series(study, reference_dir, case, bank, means, lock)
        legacy = case in startup_shape.POWERS
        prior = envs.setdefault("power" if legacy else "additional", env)
        require(env == prior, "Inconsistent forecast devices")
        proof["forecasts-" + case] = sig
        if legacy:
            truth, mask = original(dest, case, proof)
            limits = {80: None}
        else:
            truth, mask, limits = source(physical, case, reference_dir, dest, proof)
        for key, z in series_data.items():
            kind = "mean" if key in means else "member"
            rows.extend(collect(dest, case, key, z, truth, mask, limits, kind))
        if legacy:
            for key in KEYS:
                tested = native(study, key, int(case), env)
                proof["native-" + key] = sha(study / "native" / key / "done.json")
                rows.extend(
                    collect(dest, case, key, tested, truth, mask, limits, "native")
                )
                base = series_data[key]
                meta = {
                    "case": case,
                    "model": key,
                    "complete": tested is not None and base is not None,
                }
                if meta["complete"]:
                    meta.update(difference(base, tested))
                matches.append(meta)
        print("SCORED", case, len(rows), flush=True)
    require(
        len(rows) == 448 + (320 if physical else 0) and len(matches) == 32,
        "Wrong comparison count",
    )
    tables = {"scores": rows, "native_checks": matches, **effects(rows)}
    for key, data in tables.items():
        if data:
            dense_table(dest / (key + ".csv"), data)
    receipt = {
        "files": {k + ".csv": sha(dest / (k + ".csv")) for k, r in tables.items() if r},
        "inputs": proof,
        "runtime": envs,
        "physical": physical is not None,
        "code": sha(Path(__file__)),
        "comparisons": sha(Path(fit_contrasts.__file__)),
        "rows": len(rows),
        "failed": sum(not row["complete"] for row in rows),
    }
    seal(dest / "scores.json", receipt)
    for r in tables["groups"]:
        if r["level"] == 2 and r["sample"] in (19, "repeat"):
            print(
                r["model"],
                r["sample"],
                r["mode"],
                r["complete"],
                r.get("te"),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--physical", type=Path)
    cli.add_argument("--reference", type=Path)
    a = cli.parse_args()
    require(
        bool(a.physical) == bool(a.reference),
        "Specify both the reference and its checked archive",
    )
    folder = output(a.dest)
    with exclusive(folder):
        run(a.study.resolve(), a.reference, a.physical, folder)
