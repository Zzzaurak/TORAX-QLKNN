"""Check staged trajectories, match uniform controls, and report per-order changes."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, output, read, seal, sha, verify_inputs
from multistep.metrics import UNITS
from multistep.protocol import TEST, require

from .design import SEEDS
from .evidence import comparison
from .fixed_grid import read_one, source
from .forecast import file_label
from .freeze import dense_table
from .local_refine import discrepancy
from .portion import verified
from .portion_results import accuracy, weights
from .regime_score import cases
from .scenario import selected
from .segment import compare
from .startup_shape import (
    PHYSICAL,
    POWERS,
    PROTOCOL,
    ROLES,
    check,
    power_file,
    schedules,
)
from .steps import score
from .time_sweep import baseline

FIELDS = (
    "te",
    "ti",
    "ne",
    "te_2",
    "te_after_2",
    "score",
    "calls80",
    "inner80",
    "startup_calls",
    "startup_inner",
)
POWER_FIELDS = FIELDS + ("dense_te", "initial_te")


def uniform(base, case, key, proof):
    label = file_label(case, key, "short")
    orig = baseline(base, label, proof)
    root = base / "fixed_grid"
    data = read(root / "one/complete.json")
    signature = sha(root / "setup.json")
    require(
        data["setup"] == signature
        and sha(root / "one" / (label + ".json")) == data["records"][label],
        "Invalid control",
    )
    z, _ = read_one(root, label, "one", proof["records"][label], signature, orig)
    return z["internal_state"][z["targets"]]


def controls(base, case, catalogue, binding):
    if case in POWERS:
        _, proof, spec = source(base)
        require(
            spec == read(base / "fixed_grid/setup.json")
            and binding == sha(power_file(case)),
            "Different inputs",
        )
        return {
            role + str(i): uniform(base, case, role + str(seed), proof)
            for role in ROLES
            for i, seed in enumerate(SEEDS)
        }
    results = {}
    root = base / "cap_cases" / case
    require(read(root / "plan.json")["models"] == catalogue, "Wrong weights in control")
    for rec, z, link in cases(root):
        if rec["method"] == "one":
            require(rec["case"] == case and link == binding, "Wrong physical start")
            results[rec["model"]] = (
                None if z is None else z["internal_state"][z["targets"]]
            )
    require(set(results) == set(catalogue), "Missing uniform baseline")
    return results


def predictions(base, case, catalogue, binding):
    root = base / "startup_shape" / case
    plan = read(root / "plan.json")
    details = read(root / (case + ".json"))
    require(
        plan["cases"] == [case]
        and plan["rules"] == schedules(case)
        and plan["models"] == catalogue
        and details["protocol"] == sha(PROTOCOL),
        "Changed plan",
    )
    matched = controls(base, case, catalogue, binding)
    models = {
        role + str(i): (role, seed) for role in ROLES for i, seed in enumerate(SEEDS)
    }
    seen = set()
    for rec, z, link in cases(root):
        key = rec["model"]
        name = rec["method"]
        label = file_label(case, key, name)
        meta = read(root / (label + ".json"))
        require(
            link == binding
            and (key, name) not in seen
            and meta["case"] == case
            and meta["key"] == key
            and meta["scheme"] == name,
            "Different trajectory",
        )
        seen.add((key, name))
        role, seed = models[key]
        row = {
            "case": case,
            "role": role,
            "seed": seed,
            "method": name,
            "backend": plan["env"]["backend"],
            "complete": rec["complete"],
            "seconds": rec["seconds"],
        }
        if z is not None:
            stats = check(z, name)
            row.update(
                calls80=stats["calls"],
                inner80=stats["inner"],
                shortened=stats["shortened"],
                startup_calls=stats["first_calls"],
                startup_inner=int(z["calls"][: stats["first_calls"], 3].sum()),
            )
            if name == "uniform" and matched[key] is not None:
                x = z["internal_state"][z["targets"]]
                y = matched[key]
                row.update(
                    replay_relative=float(np.max(abs(x / y - 1))),
                    replay_te_keV=float(np.max(abs(x[..., 1] - y[..., 1]))),
                )
        yield row, z
    require(seen == set(product(catalogue, schedules(case))), "Incomplete schedule")


def effects(rows, physical):
    bank = {
        (r["case"], r["role"], r["seed"], r["method"], r["level"], r["end"]): r
        for r in rows
    }
    require(len(rows) == len(bank), "Repeated row")
    sets = [(c, [c]) for c in (PHYSICAL if physical else POWERS)]
    if not physical:
        sets.append(("test", list(map(str, TEST))))
    details = []
    for label, group in sets:
        methods = [k for k in schedules(group[0]) if k != "uniform"]
        for role, method, (lv, end) in product(
            ROLES, methods, sorted({(q["level"], q["end"]) for q in rows})
        ):
            ok = all(
                bank[c, role, s, n, lv, end]["complete"]
                for c, s, n in product(group, SEEDS, ("uniform", method))
            )
            for metric in FIELDS if physical else POWER_FIELDS:
                header = {
                    "case": label,
                    "role": role,
                    "method": method,
                    "level": lv,
                    "end": end,
                    "metric": metric,
                    "complete": ok,
                }
                if ok:
                    pairs = [
                        [
                            np.mean(
                                [bank[c, role, s, n, lv, end][metric] for c in group]
                            )
                            for n in (method, "uniform")
                        ]
                        for s in SEEDS
                    ]
                    header.update(comparison(pairs))
                details.append(header)
    return details


def physical_scores(physical, arrays, cut, scales):
    a, b = physical
    np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1.0e-11)
    diff = discrepancy(a["y"], b["y"][::2], a["volume"])
    peak = float(diff[a["t"] <= cut].max())
    n = cut // 2 + 1
    rows = []
    ref = []
    wts = []
    forecasts = {}
    for lv, d in enumerate(physical, 1):
        idx = d["indices"][:n]
        w = weights(d["rho"], d["volume"][idx])
        y = d["y"][idx]
        np.testing.assert_allclose(d["t"][idx], np.arange(n) * 2, rtol=0, atol=1.0e-8)
        ref.append(y)
        wts.append(w)
        for meta, z in arrays:
            row = {
                **meta,
                "level": lv,
                "end": cut,
                "peak": peak,
                "pass_all": peak < 0.01,
            }
            if z is not None:
                x = z["internal_state"][z["targets"][:n]]
                np.testing.assert_allclose(x[0], y[0], rtol=1.0e-11, atol=1.0e-10)
                row.update(
                    accuracy(x, y, w, scales),
                    te_2=accuracy(x[:2], y[:2], w[:2], scales)["te"],
                )
                forecasts[meta["role"], meta["seed"], meta["method"]] = x
            rows.append(row)
    np.testing.assert_allclose(*wts, rtol=1e-11, atol=1e-13)
    stability = []
    for role, method in product(ROLES, ("early", "late")):
        ok = all(
            (role, s, k) in forecasts for s, k in product(SEEDS, ("uniform", method))
        )
        entry = {
            "case": rows[0]["case"],
            "end": cut,
            "role": role,
            "method": method,
            "complete": ok,
            "peak": peak,
        }
        if ok:
            before, after = [
                np.stack([forecasts[role, s, m] for s in SEEDS])
                for m in ("uniform", method)
            ]
            use = np.sqrt(wts[1][1:] / (n - 1)) / UNITS[1]
            entry.update(
                compare(
                    *(z[..., 1:, :, 1] * use for z in (before, after, ref[1], ref[0]))
                )
            )
        stability.append(entry)
    return rows, stability


def run(base, dest, observed, end):
    physical = observed is not None
    require(
        (not physical and end == 80) or (physical and end in (18, 80)),
        "Unexpected horizon",
    )
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    catalogue = {k: v for k, (_, v) in selected(base, ROLES).items()}
    paths = []
    summary = []
    guard = []
    proofs = {}
    for case in PHYSICAL if physical else POWERS:
        proof = {"models": sha(base / "startup_shape" / case / "complete.json")}
        if physical:
            ref = [verified(observed, case, lv, end) for lv in (1, 2)]
            binding = ref[1][1]["setup"]
            proof.update(
                grids=[v["profiles"] for z, v in ref],
                baseline=sha(base / "cap_cases" / case / "complete.json"),
            )
        else:
            binding = sha(power_file(case))
            proof.update(baseline=sha(base / "fixed_grid/one/complete.json"))
        proofs[case] = proof
        arrays = list(predictions(base, case, catalogue, binding))
        paths.extend(k for k, z in arrays)
        if physical:
            for cut in (4, 18) if end == 18 else (80,):
                rows, stability = physical_scores(
                    [z for z, v in ref], arrays, cut, scale
                )
                summary.extend(rows)
                guard.extend(stability)
        else:
            for meta, z in arrays:
                row = {**meta, "end": 80, "level": 2}
                if z is not None:
                    m = score(int(case), z)
                    row.update(
                        ti=m["ti_keV"],
                        te=m["te_keV"],
                        ne=m["ne_1e19_m3"],
                        te_2=m["te_2"],
                        te_after_2=m["te_4_80"],
                        score=m["score"],
                        dense_te=m["dense_te"],
                        initial_te=m["initial_te"],
                    )
                summary.append(row)
    tables = {"paths": paths, "scores": summary, "effects": effects(summary, physical)}
    if physical:
        tables["sensitivity"] = guard
    for name, rows in tables.items():
        dense_table(dest / (name + ".csv"), rows)
    seal(
        dest / "receipt.json",
        {
            "code": sha(Path(__file__)),
            "inputs": proofs,
            "tables": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )
    print("paths", len(paths), "failed", sum(not r["complete"] for r in paths))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("base", type=Path)
    cmd.add_argument("dest", type=Path)
    cmd.add_argument("--observed", type=Path)
    cmd.add_argument("--end", type=int, default=80)
    args = cmd.parse_args()
    run(args.base, output(args.dest), args.observed, args.end)
