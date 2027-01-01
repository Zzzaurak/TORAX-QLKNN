"""Audit the complete short-start factorial and matched effects. No solver imports."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, load_arrays, output, read, seal, sha, verify_inputs
from multistep.metrics import UNITS
from multistep.protocol import TEST, TIMES, require
from multistep.selection import validate_steps

from .design import BUDGET, SEEDS, Arm
from .evaluate import row_key
from .evidence import comparison, rows
from .freeze import dense_table
from .local_refine import discrepancy
from .metrics import original
from .physical_data import EXTERNAL
from .portion import verified
from .portion_results import accuracy, trials, weights
from .short_projection import DT, METHODS, POWERS, SAMPLERS, catalogue, label

METRICS = ("score", "ti", "te", "ne", "te_2", "te_after_2", "ne_end")
NAMES = ("control", *EXTERNAL)
CELLS = tuple(product(SAMPLERS, METHODS, DT, DT))


def contrasts(cube):
    """Each entry is a vector in training-order coordinates, sorted by the same seeds."""
    require(set(cube) == set(CELLS), "Incomplete startup cross")
    effects = []
    for group in (
        ("projection", 1, "pcgrad"),
        ("training", 2, "short"),
        ("inference", 3, "short"),
        ("sampling", 0, "D"),
    ):
        name, index, candidate = group
        for key in CELLS:
            if key[index] != candidate:
                continue
            peer = list(key)
            peer[index] = ("A", "mean", "resolved", "resolved")[index]
            peer = tuple(peer)
            a, b = cube[key], cube[peer]
            effects.append(
                dict(
                    factor=name,
                    case_key="-".join(key),
                    peer="-".join(peer),
                    **comparison(np.stack([a, b], axis=-1)),
                )
            )
    for a, infer in product(SAMPLERS, DT):

        def displacement(fit):
            return cube[a, "pcgrad", fit, infer] - cube[a, "mean", fit, infer]

        item = comparison(np.stack([displacement(fit) for fit in ("short", "resolved")], axis=-1))
        item.pop("reduction_pct")
        effects.append(
            dict(
                factor="projection_x_training",
                case_key=f"{a}-short-{infer}",
                peer=f"{a}-resolved-{infer}",
                **item,
            )
        )
    return effects


def aggregate(sites, table, cells, effects):
    require(set(sites) == set(product(CELLS, SEEDS)), "Incomplete pairing")
    for m in METRICS:
        vals = {}
        for key in CELLS:
            points = [sites[key, s] for s in SEEDS]
            present = all(m in r for r in points)
            stats = {}
            if present:
                values = vals[key] = np.array([r[m] for r in points])
                stats = dict(value=values.mean(), sd=values.std(ddof=1))
            cells.append(
                dict(
                    **table,
                    sampler=key[0],
                    strategy=key[1],
                    training=key[2],
                    inference=key[3],
                    metric=m,
                    complete=present,
                    **stats,
                )
            )
        if len(vals) == len(CELLS):
            effects.extend(dict(**table, metric=m, **q) for q in contrasts(vals))


def evaluate(z, x, w, scales):
    r = accuracy(z, x, w, scales)
    r["te_2"] = float(np.sqrt(np.sum((z[1, :, 1] - x[1, :, 1]) ** 2 * w[1])) / UNITS[1])
    return {k: r[k] for k in METRICS}


def training_cases(base, catalog):
    records = {}
    tables = {}
    for method, home in zip(METHODS, ("startup_fit", "short_projection"), strict=True):
        folder = base / home
        out = folder / "evaluation"
        proof = read(out / "done.json")
        require(
            proof["setup"] == sha(out / "setup.json")
            and proof["powers"] == sha(out / "powers.csv")
            and read(out / "setup.json")["source"] == sha(folder / "lock.json"),
            "Unmatched evaluation",
        )
        tables[method] = sha(out / "done.json")
        count = 0
        failed = 0
        for r in rows(out / "powers.csv"):
            a, s, fit, infer, power = (
                r["sampler"],
                int(r["seed"]),
                r["training"],
                r["inference"],
                int(r["power"]),
            )
            key = a, method, fit, infer
            require(
                key in CELLS and power in POWERS and s in SEEDS and (key, s, power) not in records,
                "Unexpected run",
            )
            tag = label(a, method, fit, s)
            root = out / f"{Arm(a, method, s).label}-{fit}-{infer}"
            run = root / "run.json"
            file = root / f"{power}.json"
            v = read(file)
            require(
                read(run) == dict(setup=proof["setup"], snapshot=catalog[tag]["snapshot"])
                and v["binding"] == sha(run)
                and v["power"] == power
                and r["complete"] == str(v["complete"])
                and v["data"] == sha(file.with_suffix(".npz")),
                "Changed rollout",
            )
            fields = {}
            count += 1
            if v["complete"]:
                validate_steps(v["steps"], TIMES[1:], 128)
                require(
                    max(v["steps"][0]["dt"]) <= DT[infer]["0"] + 1e-10, "Wrong prediction startup"
                )
                z = load_arrays(file.with_suffix(".npz"))
                pr = original(power, z["prediction"], z["reference"])
                fields = evaluate(
                    pr.prediction, pr.reference, weights(pr.rho, pr.volume_m3), pr.scales
                )
                names = ("score", "ti_keV", "te_keV", "ne_1e19_m3", "te_2", "te_4_80", "ne_80")
                np.testing.assert_allclose(
                    [fields[k] for k in METRICS],
                    [float(r[k]) for k in names],
                    rtol=1e-10,
                    atol=1e-14,
                )
                fields.update(calls=sum(q["accepted"] for q in v["steps"]))
                if fit == infer == "resolved":
                    orig = base / "evaluation" / row_key(a, method, BUDGET, s) / f"{power}.npz"
                    require(
                        sha(orig) == read(orig.with_suffix(".json"))["data"],
                        "Main trajectory changed",
                    )
                    fields["replay_gap"] = float(
                        np.max(np.abs(pr.prediction / load_arrays(orig)["prediction"] - 1))
                    )
            else:
                failed += 1
            records[key, s, power] = fields
        require(count == 160 and proof["failures"] == failed, "Missing evaluations")
    return records, tables


def old_powers(base, catalog):
    values, source = training_cases(base, catalog)
    output_rows = []
    cells = []
    effects = []
    for power in (*POWERS, "test"):
        sites = {}
        for k, s in product(CELLS, SEEDS):
            if power == "test":
                v = [values[k, s, p] for p in TEST]
                obs = {m: np.mean([x[m] for x in v]) for m in METRICS} if all(v) else {}
            else:
                obs = values[k, s, power]
                output_rows.append(
                    dict(
                        case=power,
                        sampler=k[0],
                        strategy=k[1],
                        training=k[2],
                        inference=k[3],
                        seed=s,
                        complete=bool(obs),
                        **obs,
                    )
                )
            sites[k, s] = obs
        aggregate(sites, dict(case=power), cells, effects)
    return (output_rows, cells, effects), source


def physical(catalog, folder, inputs, end, cuts):
    require(
        cuts and len(cuts) == len(set(cuts)) and all(4 <= c <= end and not c % 2 for c in cuts),
        "Bad time cut",
    )
    fp = EX / "checks/training_windows.json"
    verify_inputs([fp])
    scale = np.asarray(read(fp)["scales"])
    labels = {k: v["snapshot"]["sha256"] for k, v in catalog.items()}
    refs = {(case, i): verified(folder, case, i, end) for case, i in product(NAMES, (1, 2))}
    spec = {case: refs[case, 2][1]["setup"] for case in NAMES}
    bank = trials(inputs, spec, labels)
    require(
        set(bank)
        == set(product(NAMES, labels, DT)) | {(case, "power", "linear") for case in NAMES},
        "Mismatched physical predictions",
    )
    records = []
    cells = []
    effects = []
    for case in NAMES:
        a, b = (refs[case, i][0] for i in (1, 2))
        np.testing.assert_allclose(a["t"], b["t"][::2], rtol=0, atol=1.0e-9)
        np.testing.assert_allclose(a["volume"], b["volume"][::2], rtol=1e-11)
        err = discrepancy(a["y"], b["y"][::2], a["volume"])
        for level, stop in product((1, 2), cuts):
            z = refs[case, level][0]
            indices = z["indices"][: stop // 2 + 1]
            truth = z["y"][indices]
            w = weights(z["rho"], z["volume"][indices])
            peak = float(err[a["t"] <= stop].max())
            columns = dict(case=case, level=level, end=stop, pass_all=peak < 0.01, peak=peak)
            sites = {}
            for key, s in product(CELLS, SEEDS):
                sampler, method, fit, rule = key
                pred = bank[case, label(sampler, method, fit, s), rule]
                v = {}
                if pred is not None:
                    np.testing.assert_allclose(pred[0], truth[0], rtol=1e-11, atol=1e-10)
                    v = evaluate(pred[: len(indices)], truth, w, scale)
                sites[key, s] = v
                records.append(
                    dict(
                        **columns,
                        sampler=sampler,
                        strategy=method,
                        training=fit,
                        inference=rule,
                        seed=s,
                        complete=bool(v),
                        **v,
                    )
                )
            aggregate(sites, columns, cells, effects)
    return (records, cells, effects), dict(
        inputs=[sha(d / "complete.json") for d in inputs],
        source={f"{case}-{i}": m["profiles"] for (case, i), (_, m) in refs.items()},
        cuts=cuts,
        end=end,
    )


def run(args):
    root = args.base / "short_projection"
    catalog, proof = catalogue(args.base, root)
    require(
        read(root / "catalog.json") == catalog
        and read(root / "lock.json") == dict(**proof, catalog=sha(root / "catalog.json")),
        "Unmatched startup catalogue",
    )
    if args.reference is None:
        tables, source = old_powers(args.base, catalog)
    else:
        require(bool(args.forecasts), "Need all forecast folders")
        tables, source = physical(catalog, args.reference, args.forecasts, args.end, args.cuts)
    dest = output(args.dest)
    files = {}
    for name, items in zip(("individual", "summary", "effects"), tables, strict=True):
        f = dest / (name + ".csv")
        if items:
            dense_table(f, items)
            files[name] = sha(f)
        print(name, len(items))
    seal(
        dest / "audit.json",
        dict(lock=sha(root / "lock.json"), source=source, tables=files, code=sha(Path(__file__))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--forecasts", type=Path, nargs="+")
    parser.add_argument("--end", type=int, default=80)
    parser.add_argument("--cuts", type=int, nargs="+", default=[4, 18, 80])
    run(parser.parse_args())
