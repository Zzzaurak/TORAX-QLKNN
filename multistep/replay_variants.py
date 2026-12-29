"""Independently replay locked architecture predictions with the release CPU stepper."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .architecture import freeze, parent_choice, summary, variant_folder
from .archive import cross_check
from .files import (
    EX,
    HERE,
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
)
from .metrics import TITLES, Profiles, pooled
from .protocol import EVAL_CAP, TEST, require
from .replay import SCHEMES, make_step, replay
from .runtime import isolated
from .selection import snapshot
from .variants import VARIANTS, VariantWeights, hidden_layers


def summarize(rows: list[dict]) -> list[dict]:
    totals = []
    for variant in VARIANTS:
        group = [row for row in rows if row["model"] == variant.name]
        require(sorted(row["power"] for row in group) == list(TEST), "Missing or duplicate CPU case")
        completed = [row for row in group if row["complete"]]
        metrics = pooled(group) if len(completed) == len(TEST) else dict.fromkeys(TITLES)
        totals.append(
            dict(
                model=variant.name,
                complete=len(completed),
                **metrics,
                max_scaled_gap=max((r["max_scaled_gap"] for r in completed), default=None),
                close_cases=sum(r["same_profiles"] for r in completed),
            )
        )
    return totals


def run(parent: Path, out: Path, method, records: dict, scheme: str) -> None:
    work = output(out / "cpu" / scheme)
    rows = []
    with isolated(work, "cpu") as (original, _, env), hidden_layers(original):
        dt, tol = SCHEMES[scheme]
        seal(
            work / "config.json",
            dict(
                lock=sha(out / "lock.json"),
                config=sha(out / "config.json"),
                source={key: sha(HERE / key) for key in ("replay.py", "replay_variants.py")},
                env=env,
                cap=EVAL_CAP,
                dt=dt,
                tolerance=tol,
            ),
        )
        step = make_step(original, scheme)
        initial = original.load_params(EX / "weights/B.pkl")
        weights = {}
        for v in VARIANTS:
            chosen = records[v.name]["selected"]
            params = original.load_params(snapshot(variant_folder(parent, out, v, method), chosen))
            tree = VariantWeights(original, v.initialize(initial)).verify_params(params)
            require(tree == chosen["snapshot"]["tree"], "Wrong selected architecture")
            weights[v.name] = params
        for power in TEST:
            src = REF / f"{power}MW/torax_states_2s.pkl"
            verify_inputs([src])
            ref = original.j.load_reference(src)
            require(ref["power_MW"] == power, "Wrong restart")
            for v in VARIANTS:
                key = f"{v.name}_{power}"
                source = out / "predictions" / f"{key}.npz"
                given = read(source.with_suffix(".json"))
                require(given["complete"] and given["profiles"] == sha(source), "Incomplete primary run")
                target = Profiles.from_arrays(load_arrays(source))
                path = work / source.name
                meta = path.with_suffix(".json")
                binding = dict(config=sha(work / "config.json"), primary=sha(source), key=key)
                if meta.exists():
                    evidence = read(meta)
                    require(evidence["binding"] == binding, "CPU case changed")
                else:
                    prediction, info = replay(original, step, weights[v.name], ref)
                    digest = None
                    if info["complete"]:
                        saved = replace(target, prediction=prediction)
                        cross_check(saved)
                        save_arrays(path, **saved.arrays())
                        digest = sha(path)
                    evidence = dict(info, binding=binding, profiles=digest)
                    write(meta, evidence)
                metrics = dict.fromkeys(TITLES)
                same, gap = False, None
                if evidence["complete"]:
                    require(evidence["profiles"] == sha(path), "Changed CPU profiles")
                    case = Profiles.from_arrays(load_arrays(path))
                    require(case.power == power and len(evidence["steps"]) == 40, "Mislabeled replay")
                    for field in ("reference", "t_s", "rho", "volume_m3", "scales"):
                        np.testing.assert_array_equal(getattr(target, field), getattr(case, field))
                    metrics = case.score()[0]
                    same = bool(np.allclose(case.prediction, target.prediction, rtol=1e-7, atol=1e-9))
                    gap = float(np.max(np.abs(case.prediction - target.prediction) / target.scales))
                rows.append(
                    dict(
                        model=v.name,
                        power=power,
                        complete=evidence["complete"],
                        **metrics,
                        primary=given["score"],
                        max_scaled_gap=gap,
                        same_profiles=same,
                    )
                )
                print(scheme, key, metrics["score"], gap, flush=True)
    table(work / "by_power.csv", rows)
    table(work / "summary.csv", summarize(rows))
    if scheme == "nominal":
        require(all(r["same_profiles"] for r in rows), "Nominal CPU replay differs from primary predictions")
    print("COMPLETE", scheme, sum(r["complete"] for r in rows), len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scheme", choices=SCHEMES, default="nominal")
    args = parser.parse_args()
    parent = args.parent.resolve(strict=True)
    out = output(args.output)
    method, base = parent_choice(parent)
    with exclusive(out):
        records = freeze(parent, out, method, base, verify_only=True)
        summary(parent, out, method, records)
        run(parent, out, method, records, args.scheme)


if __name__ == "__main__":
    main()
