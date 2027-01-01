"""Check post-startup time caps against both physical grids, preserving order pairing."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.metrics import UNITS
from multistep.protocol import require

from .cap_cases import ALL, LATER, METHODS, ROLES
from .design import SEEDS
from .evidence import comparison
from .fixed_grid import check
from .freeze import dense_table
from .local_refine import discrepancy
from .portion import verified
from .portion_results import LABELS, accuracy, regime, weights
from .regime_score import cases
from .scenario import selected
from .segment import compare

FIELDS = ("te", "te_after_2", "ti", "ne", "score", "calls80", "inner80")


def predictions(base, name, binding, catalogue, previous):
    root = base / "cap_cases" / name
    settings = read(root / "plan.json")
    config = read(root / (name + ".json"))
    require(
        settings["cases"] == [name]
        and settings["models"] == catalogue
        and settings["rules"] == METHODS
        and config["protocol"] == sha(ROOT / "four/CAP_CASES.zh-CN.md"),
        "Grid or weight change",
    )
    data = {}
    for info, z, parent in cases(root):
        require(parent == binding and info["case"] == name, "Different physical input")
        key = info["model"], info["method"]
        require(key not in data, "Repeated fixed-grid forecast")
        data[key] = (info, z)
    wanted = set(product(catalogue, LATER))
    require(set(data) == wanted, "Missing trial")
    checks = []
    y = {}
    for k, method in sorted(data):
        v, z = data[k, method]
        original = data[k, "two"][1]
        link = previous.get((name, k))
        require(
            link is not None and link[0] == binding and link[1] == v["weight"], "Wrong CPU pairing"
        )
        row = {
            "case": name,
            "model": k,
            "later": method,
            "complete": z is not None,
            "calls80": v["calls"],
            "inner80": v["inner"],
            "seconds": v["seconds"],
            "backend": settings["env"]["backend"],
            "device": settings["env"]["device"],
        }
        if z is not None:
            q = z["internal_state"][z["targets"]]
            if original is not None:
                row["startup_relative"] = check(original, z, LATER[method])
            if method == "two" and link[2] is not None:
                x = link[2]
                row["replay_relative"] = np.max(abs(q / x - 1))
                row["replay_te_keV"] = np.max(abs(q[..., 1] - x[..., 1]))
            y[k, method] = (q, v)
        checks.append(row)
    return y, checks


def grade(name, levels, estimates, stop, scales):
    a, b = levels
    np.testing.assert_allclose(a["t"], b["t"][::2], atol=1.0e-9, rtol=0)
    np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1.0e-11)
    peak = float(discrepancy(a["y"], b["y"][::2], a["volume"])[a["t"] <= stop].max())
    n = stop // 2 + 1
    header = {
        "case": name,
        "partition": regime(name),
        "end": stop,
        "peak": peak,
        "pass_all": peak < 0.01,
    }
    cube = {}
    truth = []
    allw = []
    detail = []
    for level, z in enumerate(levels, 1):
        idx = z["indices"][:n]
        w = weights(z["rho"], z["volume"][idx])
        allw.append(w)
        ref = z["y"][idx]
        truth.append(ref)
        for role, method, i in product(ROLES, LATER, range(len(SEEDS))):
            item = estimates.get((role + str(i), method))
            record = {
                **header,
                "level": level,
                "role": role,
                "later": method,
                "seed": SEEDS[i],
                "complete": item is not None,
            }
            if item is not None:
                y, v = item
                np.testing.assert_allclose(y[0], ref[0], rtol=1.0e-11, atol=1.0e-10)
                record.update(
                    accuracy(y[:n], ref, w, scales), calls80=v["calls"], inner80=v["inner"]
                )
                cube[level, role, method, i] = record
            detail.append(record)
    np.testing.assert_allclose(*allw, rtol=1.0e-11, atol=1.0e-13)
    effects = []
    stability = []
    for role, method in product(ROLES, ("one", "half")):
        meta = {**header, "role": role, "later": method}
        ok = all(
            (level, role, k, i) in cube
            for level, k, i in product((1, 2), ("two", method), range(len(SEEDS)))
        )
        for level, field in product((1, 2), FIELDS):
            pairs = [
                (cube.get((level, role, method, i)), cube.get((level, role, "two", i)))
                for i in range(len(SEEDS))
            ]
            values = comparison([(x[field], y[field]) for x, y in pairs]) if ok else {}
            effects.append({**meta, "level": level, "metric": field, "complete": ok, **values})
        for j, field in enumerate(LABELS):
            r = {**meta, "metric": field, "complete": ok}
            if ok:
                ref, new = [
                    np.stack([estimates[role + str(i), k][0][:n] for i in range(len(SEEDS))])
                    for k in ("two", method)
                ]
                coarse, fine = truth
                factors = np.sqrt(allw[1][1:] / (n - 1)) / UNITS[j]
                obs = compare(*(x[..., 1:, :, j] * factors for x in (ref, new, fine, coarse)))
                r.update(obs)
            stability.append(r)
    return detail, effects, stability


def run(base, observed, dest, end, cuts, names):
    require(
        cuts
        and sorted(set(cuts)) == cuts
        and all(4 <= s <= end <= 80 and s % 2 == end % 2 == 0 for s in cuts)
        and names
        and len(names) == len(set(names)),
        "Incomplete time or case specification",
    )
    file = EX / "checks/training_windows.json"
    verify_inputs([file])
    scales = np.asarray(read(file)["scales"])
    models = {k: v for k, (_, v) in selected(base, ROLES).items()}
    controls = [base / k for k in ("locked", "locked_bc")]
    past = {}
    for folder in controls:
        for info, z, h in cases(folder):
            if info["method"] != "short" or info["case"] not in names:
                continue
            key = info["case"], info["model"]
            require(key not in past, "Duplicate original trajectory")
            past[key] = (
                h,
                info["weight"],
                None if z is None else z["internal_state"][z["targets"]],
            )
    results = {k: [] for k in ("runs", "scores", "effects", "sensitivity")}
    proofs = {}
    for name in names:
        source = [verified(observed, name, level, end) for level in (1, 2)]
        proofs[name] = {
            "models": sha(base / "cap_cases" / name / "complete.json"),
            "grids": [v["profiles"] for z, v in source],
        }
        estimates, checks = predictions(base, name, source[1][1]["setup"], models, past)
        results["runs"].extend(checks)
        for cut in cuts:
            arrays = grade(name, [z for z, v in source], estimates, cut, scales)
            for key, rows in zip(("scores", "effects", "sensitivity"), arrays, strict=True):
                results[key].extend(rows)
    for k, rows in results.items():
        dense_table(dest / (k + ".csv"), rows)
    seal(
        dest / "receipt.json",
        {
            "code": sha(Path(__file__)),
            "cases": names,
            "end": end,
            "cuts": cuts,
            "control": [sha(p / "complete.json") for p in controls],
            "inputs": proofs,
            "tables": {k: sha(dest / (k + ".csv")) for k in results},
        },
    )
    print(
        "forecasts", len(results["runs"]), "failed", sum(not r["complete"] for r in results["runs"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "observed", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--cut", type=int, nargs="+", required=True)
    parser.add_argument("--cases", choices=ALL, nargs="+", default=ALL)
    args = parser.parse_args()
    run(args.base, args.observed, output(args.dest), args.end, args.cut, args.cases)
