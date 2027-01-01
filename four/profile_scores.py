"""Score deployable startup profiles on identical physical inputs and both reference grids."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import require

from .cap_cases import METHODS
from .freeze import dense_table
from .integrators import work
from .local_refine import discrepancy
from .metrics import dense
from .native_profile import STEPS
from .physical_data import ALL
from .portion import verified
from .portion_results import accuracy, regime, weights
from .profile_cases import CAPS, CONTROLS, DOC, MATCHED, models
from .regime_score import cases
from .startup_shape import check
from .startup_trace import MARKS, evaluate

DOCUMENTS = {
    "profile_cases": DOC,
    "pooled_grid": ROOT / "four/POOLED_GRID.zh-CN.md",
    "cap_cases": ROOT / "four/CAP_CASES.zh-CN.md",
}


def bank(base, case, catalog, expected, matched=False):
    records = {}
    control = None
    sources = {}
    shards = {"profile_matched": DOC} if matched else DOCUMENTS
    for folder, protocol in shards.items():
        root = base / folder / case
        plan = read(root / "plan.json")
        env = plan["env"]
        info = read(root / (case + ".json"))
        fine = matched or folder == "profile_cases"
        limits = MATCHED if matched else (CAPS if fine else METHODS)
        require(
            plan["cases"] == [case]
            and info["check"] == expected
            and info.pop("protocol") == sha(protocol)
            and plan["rules"] == limits,
            "Different inputs or time steps",
        )
        del info["plan"]
        require(env["x64"], "Double precision required")
        design = info, env["versions"], env["device"], env["backend"]
        if control is None:
            control = design
        require(control == design, "Models need the same backend and physical input")
        for h, z, binding in cases(root):
            name = h["model"]
            if not fine and (CONTROLS.get(name) != folder or h["method"] != "one"):
                continue
            label = h["method"] if fine else "uniform"
            count = {v: k for k, v in STEPS.items()}[label]
            require(
                (name, count) not in records
                and plan["models"][name] == catalog[name][1]
                and binding == expected,
                "Changed model or duplicate path",
            )
            if z is not None:
                check(z, label)
            records[name, count] = z
        sources[folder] = sha(root / "complete.json")
    require(set(records) == set(product(CONTROLS, STEPS)), "Incomplete model comparison")
    return records, sources


def evaluate_one(trial, ref, stop, scales):
    m = stop // 2
    idx = ref["indices"][: m + 1]
    pred = trial["internal_state"][trial["targets"][: m + 1]]
    w = weights(ref["rho"], ref["volume"][idx])
    np.testing.assert_allclose(ref["y"][0], pred[0], rtol=1.0e-11, atol=1.0e-10)
    result = accuracy(pred, ref["y"][idx], w, scales)
    if stop == 4:
        t = ref["t"] <= 4.0
        n = trial["targets"][2] + 1
        dt = trial["internal_t"][:n]
        y = trial["internal_state"][:n, :, 1]
        q, obs, _ = evaluate(
            ref["t"][t], ref["y"][t, :, 1], weights(ref["rho"], ref["volume"][t]), dt, y
        )
        np.testing.assert_allclose(q["frames"], result["te"], atol=1.0e-12, rtol=1.0e-10)
        result.update(
            first_te=q["first"], second_te=q["second"], dense_te=q["dense"], te_2=obs[-2]
        )
        return result, obs
    if stop == 80:
        result.update(
            dense(
                trial["internal_t"],
                trial["internal_state"],
                ref["t"],
                ref["y"],
                ref["rho"],
                ref["volume"],
            )
        )
    return result, None


def compare(results):
    rows = []
    for key in CONTROLS:
        for a, b in [(128, 64), (256, 128)]:
            rows.append((key, a, key, b))
    for n in STEPS:
        rows.extend(
            (v, n, w, n)
            for v, w in [
                ("avgA", "primary0"),
                ("avgA", "reference0"),
                ("avgD", "primary0"),
                ("avgD", "avgA"),
            ]
        )
    effects = []
    for a, i, b, j in rows:
        new, old = results[a, i], results[b, j]
        v = dict(
            candidate=a, n=i, baseline=b, prior_n=j, complete=new is not None and old is not None
        )
        if v["complete"]:
            require(new.keys() == old.keys(), "Missing scores")
            for metric in new:
                v[metric] = new[metric] - old[metric]
        effects.append(v)
    return effects


def report(base, reference, dest, names, end, matched=False):
    require(len(names) == len(set(names)) > 0 and set(names) <= set(ALL), "Choose distinct cases")
    catalog = models(base)
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scales = np.asarray(read(cfg)["scales"])
    source = {}
    scores = []
    costs = []
    effects = []
    for case in names:
        levels = [verified(reference, case, j, end) for j in (1, 2)]
        c, f = (v for v, _ in levels)
        np.testing.assert_allclose(c["t"], f["t"][::2], atol=1.0e-9, rtol=0)
        np.testing.assert_allclose(c["volume"], f["volume"][::2], rtol=1.0e-11)
        np.testing.assert_array_equal(c["rho"], f["rho"])
        err = discrepancy(c["y"], f["y"][::2], c["volume"])
        trials, proof = bank(base, case, catalog, levels[1][1]["setup"], matched)
        source[case] = dict(cases=proof, references=[m["profiles"] for _, m in levels])
        info = dict(case=case, partition=regime(case))
        for (name, n), z in trials.items():
            costs.append(
                dict(
                    **info,
                    model=name,
                    steps=n,
                    complete=z is not None,
                    **(work(z) if z is not None else {}),
                )
            )
        for stop in (4, 18) if end == 18 else (4, 18, 80):
            peak = float(err[c["t"] <= stop].max())
            for level, (v, _) in enumerate(levels, 1):
                tag = dict(**info, end=stop, level=level, peak=peak, passed=peak < 0.01)
                cube = {}
                dots = {}
                for k, z in trials.items():
                    cube[k] = None
                    if z is not None:
                        cube[k], obs = evaluate_one(z, v, stop, scales)
                        if obs is not None:
                            dots[k] = obs
                if dots:
                    keep = np.all(np.isfinite(list(dots.values())), axis=0) & (
                        np.asarray(MARKS) <= 2.0
                    )
                    require(keep.sum() >= 2, "Missing shared startup nodes")
                    for k, x in dots.items():
                        cube[k]["common_te"] = float(np.sqrt(np.mean(x[keep] ** 2)))
                    tag["nodes"] = int(keep.sum())
                for (name, n), stat in cube.items():
                    scores.append(
                        dict(
                            **tag, model=name, steps=n, complete=stat is not None, **(stat or {})
                        )
                    )
                effects.extend(dict(**tag, **r) for r in compare(cube))
    files = {}
    for name, rows in (("scores", scores), ("costs", costs), ("effects", effects)):
        fp = dest / (name + ".csv")
        dense_table(fp, rows)
        files[name] = sha(fp)
    failures = sum(not p["complete"] for p in costs)
    seal(
        dest / "proof.json",
        dict(sources=source, end=end, files=files, code=sha(Path(__file__)), failed=failures),
    )
    print("trajectories", len(costs), "scores", len(scores), "failed", failures)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reference", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--cases", choices=ALL, nargs="+", default=ALL)
    cli.add_argument("--end", type=int, choices=(18, 80), required=True)
    cli.add_argument("--matched", action="store_true", help="Use the three-cap rerun")
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        report(args.base, args.reference, args.dest, args.cases, args.end, args.matched)
