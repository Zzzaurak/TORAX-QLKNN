"""Check the two deployable parameter averages under the same post-startup cap grid."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import require

from .boundary import patch
from .cap_cases import LATER, METHODS, ROLES, forecast
from .design import SEEDS
from .fast import compile_path
from .fixed_grid import check
from .forecast import setup
from .freeze import dense_table
from .local_refine import discrepancy
from .order_cases import PAIRS, catalog, compare
from .physical_data import ALL
from .portion import verified
from .portion_results import regime, weights
from .regime_score import cases
from .scenario import load_catalog, prepare, profiles, selected

ARCHIVE = ROOT / "four/POOLED_GRID.zh-CN.md"


def pooled(base):
    root = base / "pooled_cases"
    proof = catalog(base, root)
    records = read(root / "catalog.json")
    models = {}
    for key, ref in records.items():
        require(proof[key] == ref["snapshot"]["sha256"], "Wrong pooled model")
        models[key] = ((root / ref["folder"]).resolve(), ref["snapshot"])
    return models


def run(base, reference, dest, case, backend):
    import jax

    from qlk711.physics import session

    models = pooled(base)
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    with exclusive(dest), session(dest, backend) as (o, net, env):
        sources = (
            "pooled_grid",
            "cap_cases",
            "fast",
            "fixed_grid",
            "forecast",
            "scenario",
            "boundary",
            "regimes",
            "integrators",
            "order_cases",
            "pooled_weights",
        )
        sig = setup(models, [case], METHODS, env, dest, sources)
        params = load_catalog(net, models)
        step, pair, info = prepare(case, reference / (case + "-2"))
        initial = profiles(pair[0])
        geo = pair[0].geometry
        w = weights(np.asarray(geo.rho_norm), np.diff(geo.volume_face)[None])[0]
        inputs = dest / (case + ".json")
        seal(
            inputs,
            {
                **info,
                "plan": sig,
                "weight": w.tolist(),
                "scale": scale.tolist(),
                "protocol": sha(ARCHIVE),
            },
        )
        binding = sha(inputs)
        solve = compile_path(o.j)
        files = {}
        for k, p in params.items():

            def apply(first, later, parameters=p):
                return jax.device_get(
                    solve(step, parameters, pair, np.float64(first), np.float64(later))
                )

            before = None
            for rule, h in LATER.items():
                label, digest, z = forecast(
                    dest, k, case, rule, binding, apply, initial, w, scale
                )
                files[label] = digest
                if rule == "two":
                    before = z
                if before is not None and z is not None:
                    check(before, z, h)
        seal(
            dest / "complete.json",
            {"plan": sig, "files": files, "cases": {case: binding}},
        )


def paths(root, case, binding, catalogue, document):
    v = read(root / "plan.json")
    require(
        v["models"] == catalogue
        and v["cases"] == [case]
        and v["rules"] == METHODS
        and read(root / (case + ".json"))["protocol"] == sha(document),
        "Stale experiment",
    )
    bank = {}
    for rec, z, link in cases(root):
        key = rec["model"], rec["method"]
        require(
            key not in bank and link == binding and rec["case"] == case,
            "Different trajectory",
        )
        bank[key] = z
    require(set(bank) == set(product(catalogue, LATER)), "Missing comparison")
    values = {}
    for (model, rule), z in bank.items():
        before = bank[model, "two"]
        if before is not None and z is not None:
            check(before, z, LATER[rule])
        values[model, rule] = None if z is None else z["internal_state"][z["targets"]]
    return values, v["env"]


def paired(case, grids, stop, base, pooled_paths, scale):
    a, b = grids
    np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1.0e-9)
    np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1.0e-11)
    peak = discrepancy(a["y"], b["y"][::2], a["volume"])[a["t"] <= stop].max()
    n = stop // 2 + 1
    rows = []
    for lv, d in enumerate(grids, 1):
        idx = d["indices"][:n]
        np.testing.assert_allclose(d["t"][idx], np.arange(n) * 2, rtol=0, atol=1.0e-8)
        w = weights(d["rho"], d["volume"][idx])
        truth = d["y"][idx]
        for role, k in product(ROLES, LATER):
            inputs = [base[role + str(i), k] for i in range(len(SEEDS))]
            exported = pooled_paths[PAIRS[role], k]
            valid = exported is not None and all(x is not None for x in inputs)
            meta = {
                "case": case,
                "partition": regime(case),
                "level": lv,
                "end": stop,
                "peak": float(peak),
                "pass_all": bool(peak < 0.01),
                "role": role,
                "later": k,
                "complete": valid,
            }
            if valid:
                metrics = compare(
                    [x[:n] for x in inputs], exported[:n], truth, w, scale
                )
            else:
                metrics = [{"metric": m} for m in ("te", "ti", "ne", "score")]
            rows.extend({**meta, **m} for m in metrics)
    return rows


def score(base, reference, dest, end, names):
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scales = np.asarray(read(cfg)["scales"])
    avg = {k: s for k, (_, s) in pooled(base).items()}
    single = {k: s for k, (_, s) in selected(base, ROLES).items()}
    controls = {}
    ledger = []
    rows = []
    fingerprints = {}
    for src in (base / "avgfree", base / "avgbc"):
        for meta, z, key in cases(src):
            case = meta["case"]
            if meta["method"] != "short" or case not in names:
                continue
            model = meta["model"]
            require(
                (case, model) not in controls
                and avg[model]["sha256"] == meta["weight"],
                "Wrong archived forecast",
            )
            controls[case, model] = (
                key,
                None if z is None else z["internal_state"][z["targets"]],
            )
    for case in names:
        observations = [verified(reference, case, lv, end) for lv in (1, 2)]
        binding = observations[1][1]["setup"]
        one = base / "cap_cases" / case
        multiple = base / "pooled_grid" / case
        x, device = paths(one, case, binding, single, ROOT / "four/CAP_CASES.zh-CN.md")
        y, env = paths(multiple, case, binding, avg, ARCHIVE)
        require(
            device["versions"] == env["versions"] and device["x64"] and env["x64"],
            "Version mismatch",
        )
        for model in avg:
            full = y[model, "two"]
            identity, hist = controls[case, model]
            require(binding == identity, "Different pooled control input")
            header = {
                "model": model,
                "case": case,
                "members": device["device"],
                "pooled": env["device"],
                "complete": full is not None and hist is not None,
            }
            if header["complete"]:
                header.update(
                    relative=float(np.max(abs(full / hist - 1))),
                    te_keV=float(np.max(abs(full[..., 1] - hist[..., 1]))),
                )
            ledger.append(header)
        for t in (4, 18) if end == 18 else (80,):
            rows.extend(paired(case, [g for g, _ in observations], t, x, y, scales))
        fingerprints[case] = {
            "inputs": [r["profiles"] for _, r in observations],
            "solo": sha(one / "complete.json"),
            "average": sha(multiple / "complete.json"),
        }
    dense_table(dest / "paired.csv", rows)
    dense_table(dest / "control.csv", ledger)
    seal(
        dest / "check.json",
        {
            "code": sha(Path(__file__)),
            "cases": names,
            "scores": sha(dest / "paired.csv"),
            "inputs": fingerprints,
            "control": sha(dest / "control.csv"),
            "previous": [sha(base / k / "complete.json") for k in ("avgfree", "avgbc")],
        },
    )
    print(
        "rows",
        len(rows),
        "missing",
        sum(not v["complete"] for v in rows),
        "repeated",
        len(ledger),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(required=True, dest="action")
    for action in ("run", "score"):
        sub = cmd.add_parser(action)
        sub.add_argument("base", type=Path)
        sub.add_argument("reference", type=Path)
        if action == "run":
            sub.add_argument("--case", choices=ALL, required=True)
            sub.add_argument("--backend", choices=("gpu", "cpu"), required=True)
        else:
            sub.add_argument("dest", type=Path)
            sub.add_argument("--cases", nargs="+", choices=ALL, default=list(ALL))
            sub.add_argument("--end", type=int, choices=(18, 80), required=True)
    args = cli.parse_args()
    if args.action == "run":
        with patch() if args.case == "boundary" else nullcontext():
            run(
                args.base,
                args.reference,
                output(args.base / "pooled_grid" / args.case),
                args.case,
                args.backend,
            )
    else:
        require(len(args.cases) == len(set(args.cases)), "Duplicate settings")
        score(args.base, args.reference, output(args.dest), args.end, args.cases)
