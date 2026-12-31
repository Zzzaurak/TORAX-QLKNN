"""Report per-scenario comparisons with matched optimization orders; never pool these as iid trials."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import output, read, sha, write
from multistep.protocol import require

from .design import SEEDS
from .evidence import comparison, rows
from .expansion import CELLS
from .freeze import dense_table
from .physical_data import ALL, EXTERNAL, TRAIN_EXTRA

GROUPS = ("primary", "reference", *(a.title() + b.title() for a, b in CELLS))
GROUP_KEYS = {k + str(i): (k, i) for k in GROUPS for i in range(len(SEEDS))}
CONTRASTS = (
    ("primary", "reference"),
    ("NoneMix", "NoneOld"),
    ("OldMix", "OldOld"),
    ("MixMix", "MixOld"),
    ("MixOld", "OldOld"),
    ("MixMix", "OldMix"),
    ("MixMix", "OldOld"),
    ("OldOld", "NoneOld"),
    ("MixMix", "NoneOld"),
)
PROFILE = (
    "score",
    "te_keV",
    "ti_keV",
    "ne_1e19_m3",
    "te_4_80",
    "ne_76_80",
    "ne_80",
    "dense_te",
    "dense_ne",
)
LOCAL = (
    "transformed_mse",
    "ion_asinh",
    "electron_asinh",
    "particle_asinh",
    "particle_tail_asinh",
    "ion_rmse",
    "electron_rmse",
    "particle_rmse",
    "particle_relative",
)
RESPONSE = tuple(
    f"{m}_{k}" for m in ("signal", "response_error", "relative") for k in ("ti", "te", "ne")
)


def classify(model):
    return GROUP_KEYS[model] if model in GROUP_KEYS else (model, 0)


def grouped(items, fields, *, labels=GROUP_KEYS, contrasts=CONTRASTS):
    replicated = {key for key, _ in labels.values()}
    bank = {}
    constants = {}
    for r in items:
        # Groups that do not have five replicates are enumerated, not inferred from numeric suffixes.
        name, idx = labels.get(r["model"], (r["model"], 0))
        case = r["case"]
        subgroup = (case, int(r["grid"]), r.get("method", "local"), r.get("baseline", ""))
        if subgroup not in constants:
            constants[subgroup] = r["reliable"] == "True"
        require(constants[subgroup] == (r["reliable"] == "True"), "Inconsistent grid eligibility")
        sub = bank.setdefault(subgroup, {}).setdefault(name, {})
        require(idx not in sub, "Repeated scenario result")
        sub[idx] = r
    cells = []
    pairs = []
    for (case, level, rule, baseline), by_model in bank.items():
        released = "held" if case in EXTERNAL else "added" if case in TRAIN_EXTRA else "control"
        common = dict(
            case=case,
            grid=level,
            method=rule,
            baseline_case=baseline,
            reliable=constants[case, level, rule, baseline],
            partition=released,
        )
        vectors = {}
        for key, g in by_model.items():
            count = len(SEEDS) if key in replicated else 1
            require(set(g) == set(range(count)), f"Missing optimizer order for {key}")
            done = [r for r in g.values() if r.get("complete", "True") == "True"]
            summary = dict(**common, model=key, total=count, completed=len(done))
            if len(done) == count:
                for field in fields:
                    if any(not g[i].get(field) for i in g):
                        continue
                    z = np.asarray([float(g[i][field]) for i in range(count)])
                    require(np.isfinite(z).all(), "Nonfinite scenario scores")
                    summary[field] = float(z.mean())
                    if count > 1:
                        vectors[key, field] = z
                        summary[field + "_sd"] = float(z.std(ddof=1))
            cells.append(summary)
        for a, b in contrasts:
            if a not in by_model or b not in by_model:
                continue
            for field in fields:
                v = dict(**common, challenger=a, reference=b, metric=field)
                ok = (a, field) in vectors and (b, field) in vectors
                if ok:
                    v.update(comparison(list(zip(vectors[a, field], vectors[b, field], strict=True))))
                pairs.append(dict(**v, complete=ok))
    return cells, pairs


def run(regimes, flux, dest):
    record = read(regimes / "regime_checks.json")
    for name, digest in record["proof"].items():
        require(digest == sha(regimes / (name + ".csv")), "Changed forecast summary")
    source = read(flux / "done.json")
    require(source["summary"] == sha(flux / "flux.csv"), "Changed local flux summary")
    valid = record["pairs"]
    require(set(valid) == set(ALL), "Missing reference quality")
    inputs = rows(flux / "flux.csv")
    for r in inputs:
        r["grid"] = r["level"]
        r["reliable"] = str(valid[r["case"]])
    logs = {}
    for name, items, fields in (
        ("profiles", rows(regimes / "regimes.csv"), PROFILE),
        ("response", rows(regimes / "response.csv"), RESPONSE),
        ("flux", inputs, LOCAL),
    ):
        means, compared = grouped(items, fields)
        for suffix, data in (("summary", means), ("paired", compared)):
            fp = dest / f"{name}-{suffix}.csv"
            dense_table(fp, data)
            logs[fp.name] = sha(fp)
        if name == "profiles":
            keys = {(r["case"], r["method"], r["grid"], r["model"]) for r in means}
            require(
                all(k in keys for k in product(ALL, ("resolved", "short"), (1, 2), GROUPS)),
                "Missing transfer cell",
            )
    write(
        dest / "receipt.json",
        dict(
            files=logs,
            regimes=sha(regimes / "regime_checks.json"),
            flux=sha(flux / "done.json"),
            code=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("regimes", "flux", "dest"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    run(args.regimes, args.flux, output(args.dest))
