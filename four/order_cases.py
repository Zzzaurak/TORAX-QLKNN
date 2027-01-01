"""Trace the two existing parameter averages through held physical experiments.

Compare them with the arithmetic mean of five losses and the loss of the mean
output profile. Never feed averaged states back into a transport solve.
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, output, read, seal, sha, verify_inputs
from multistep.metrics import UNITS
from multistep.protocol import require

from .design import SEEDS
from .freeze import dense_table, read_lock
from .joint_steps import RULES
from .local_refine import discrepancy
from .order_spread import subset_errors
from .physical_data import ALL
from .pooled_weights import average
from .portion import verified
from .portion_results import accuracy, regime, trials, weights
from .scenario import selected

PAIRS = {"reference": "avgA", "primary": "avgD"}


def catalog(base, folder):
    lock, digest = read_lock(base)
    root = base / "order_test"
    pool = root / "pool"
    saved = read(pool / "parameters.json")
    require(
        read(root / "done.json")["setup"] == sha(root / "setup.json")
        and read(root / "setup.json")["pool"] == sha(pool / "parameters.json"),
        "Changed parameter pooling",
    )
    spec = {}
    for role, name in PAIRS.items():
        snap = average(base, lock, saved[role], pool, role)
        spec[name] = dict(folder=os.path.relpath(pool, folder), snapshot=snap)
    seal(folder / "catalog.json", spec)
    seal(
        folder / "source.json",
        dict(
            selection=digest,
            checkpoint=sha(pool / "parameters.json"),
            catalog=sha(folder / "catalog.json"),
            code=sha(Path(__file__)),
        ),
    )
    return {k: v["snapshot"]["sha256"] for k, v in spec.items()}


def compare(predictions, pooled_model, truth, w, scales):
    """Complete runs only, preserving one common starting state."""
    x = np.stack(predictions)
    require(
        x.shape == (len(SEEDS), *truth.shape) and pooled_model.shape == truth.shape,
        "Incomplete forecast",
    )
    for y in [*x, pooled_model]:
        np.testing.assert_allclose(y[0], truth[0], atol=1e-10, rtol=1e-11)
    members = [accuracy(v, truth, w, scales) for v in x]
    single = {k: np.mean([r[k] for r in members]) for k in members[0]}
    profile = accuracy(x.mean(axis=0), truth, w, scales)
    param = accuracy(pooled_model, truth, w, scales)
    groups, center, disp = subset_errors((x[:, 1:] - truth[1:]) / UNITS, w[1:])
    values = []
    for j, k in enumerate(("ti", "te", "ne")):
        np.testing.assert_allclose(
            [single[k], profile[k]],
            [groups[0][1][:, j].mean(), groups[-1][1][0, j]],
            atol=1e-13,
            rtol=1e-10,
        )
        values.append(
            dict(
                metric=k,
                single=single[k],
                profile=profile[k],
                params=param[k],
                dispersion=disp[:, j].mean(),
                mean_profile_mse=center[:, j].mean(),
            )
        )
    values.append(
        dict(
            metric="score", single=single["score"], profile=profile["score"], params=param["score"]
        )
    )
    return values


def run(base, targets, dest, folders, end, cuts):
    require(
        cuts and sorted(set(cuts)) == cuts and all(2 <= k <= end and k % 2 == 0 for k in cuts),
        "Invalid endpoints",
    )
    models = catalog(base, output(base / "pooled_cases"))
    models.update({k: v["sha256"] for k, (_, v) in selected(base, PAIRS).items()})
    config = EX / "checks/training_windows.json"
    verify_inputs([config])
    scales = np.asarray(read(config)["scales"])
    observed = {}
    bindings = {}
    for case in ALL:
        for level in (1, 2):
            z, meta = verified(targets, case, level, end)
            observed[case, level] = z
            if level == 2:
                bindings[case] = meta["setup"]
    forecasts = trials(folders, bindings, models)
    result = []
    for case in ALL:
        a, b = (observed[case, i] for i in (1, 2))
        np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1e-9)
        np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1e-11)
        error = discrepancy(a["y"], b["y"][::2], a["volume"])
        for stop, level, rule, role in product(cuts, (1, 2), RULES, PAIRS):
            z = observed[case, level]
            count = stop // 2 + 1
            idx = z["indices"][:count]
            truth = z["y"][idx]
            w = weights(z["rho"], z["volume"][idx])
            peak = error[a["t"] <= stop].max()
            labels = [*(role + str(i) for i in range(len(SEEDS))), PAIRS[role]]
            values = [forecasts[case, k, rule] for k in labels]
            ok = all(q is not None for q in values)
            head = dict(
                case=case,
                partition=regime(case),
                level=level,
                end=stop,
                rule=rule,
                role=role,
                complete=ok,
                peak=peak,
                pass_all=bool(peak < 0.01),
            )
            if not ok:
                result.extend(dict(**head, metric=k) for k in ("ti", "te", "ne", "score"))
                continue
            for record in compare(
                [y[:count] for y in values[:-1]], values[-1][:count], truth, w, scales
            ):
                result.append(dict(**head, **record))
    dense_table(dest / "paired.csv", result)
    seal(
        dest / "proof.json",
        dict(
            catalog=sha(base / "pooled_cases/source.json"),
            inputs=[sha(k / "complete.json") for k in folders],
            end=end,
            cuts=cuts,
            rows=len(result),
            table=sha(dest / "paired.csv"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--forecasts", type=Path, nargs="+")
    parser.add_argument("--end", type=int, default=80)
    parser.add_argument("--cuts", type=int, nargs="+", default=[4, 18, 80])
    opt = parser.parse_args()
    if opt.observed is None:
        catalog(opt.base, output(opt.base / "pooled_cases"))
    else:
        require(bool(opt.forecasts) and opt.dest is not None, "Missing forecasts or output")
        run(opt.base, opt.observed, output(opt.dest), opt.forecasts, opt.end, opt.cuts)
