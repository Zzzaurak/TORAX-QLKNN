"""NumPy-only re-scoring, ensemble construction and fine-grained temperature accounting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
from multistep.files import (
    EX,
    load_arrays,
    output,
    read,
    save_arrays,
    sha,
    table,
    verify_inputs,
    write,
)
from multistep.metrics import Profiles, volume_weights
from multistep.protocol import TEST, TIMES, require
from multistep.selection import validate_steps

from .schemes import SCHEMES, SELECTION_SCHEMES, own_setting, requested


def decompose(pair):
    """Retain squared errors until the final RMSE in each power."""
    w = volume_weights(pair.rho, pair.volume_m3)[1:]
    diff = pair.prediction[1:] - pair.reference[1:]
    fields = np.sum(w[..., None] * diff**2, axis=1)
    trace = (fields / pair.scales**2) / 3
    np.testing.assert_allclose(trace.sum(1), cross_check(pair), rtol=1e-12)
    raw = fields[:, 1]
    a = raw.sum()
    detail = {
        "te_first": np.sqrt(raw[0]),
        "te_after_first": np.sqrt(raw[1:].mean()),
        "te_early": np.sqrt(raw[:10].mean()),
        "te_late": np.sqrt(raw[10:].mean()),
        "te_first_share": raw[0] / a if a else 0.0,
        "te_halfway": np.sqrt(raw[10:20].mean()),
        "te_bias": (w * diff[:, :, 1]).sum(axis=1).mean(),
        "te_core": np.sqrt((w[:, :13] * diff[:, :13, 1] ** 2).sum(1).mean() / w[:, :13].sum(1).mean()),
        "te_outer": np.sqrt((w[:, 13:] * diff[:, 13:, 1] ** 2).sum(1).mean() / w[:, 13:].sum(1).mean()),
        **dict(zip(("Ti_contrib", "Te_contrib", "ne_contrib"), trace.mean(0), strict=True)),
    }
    by_time = [
        dict(
            time_s=int(t),
            score=trace[i].sum(),
            te_keV=np.sqrt(raw[i]),
            te_bias=(w[i] * diff[i, :, 1]).sum(),
            ti_keV=np.sqrt(fields[i, 0]),
            ne_1e19_m3=np.sqrt(fields[i, 2]) / 1e19,
        )
        for i, t in enumerate(TIMES[1:])
    ]
    return detail, by_time


def checked(root, scheme):
    registry = read(root / "catalog.json")
    folder = root / "test" / scheme
    setup = read(folder / "setup.json")
    done = read(folder / "done.json")
    require(
        done["catalog"] == setup["catalog"] == sha(root / "catalog.json")
        and done["setup"] == sha(folder / "setup.json")
        and scheme == setup["scheme"]
        and setup["cap"] == 128,
        "Changed test batch",
    )
    require(
        read(root / "selected.json") == registry["choices"]
        and sha(root / "selected.json") == registry["selected_sha"],
        "Catalog selection changed",
    )
    for stage, h in registry["receipts"].items():
        require(h == sha(root / stage / "lock.json"), "Training selection changed")
    included = set(requested(registry, scheme))
    require(
        set(setup["models"]) == {registry["entries"][n]["snapshot"]["sha256"] for n in included},
        "Missing entry",
    )
    require((setup["dt"], setup["tolerance"]) == SCHEMES[scheme], "Wrong numerical settings")
    if scheme in SELECTION_SCHEMES:
        require(read(folder / "validation.json")["setup"] == done["setup"], "Missing validation replay")
    scale_src = EX / "checks/training_windows.json"
    verify_inputs([scale_src])
    scales = np.array(read(scale_src)["scales"])
    store = {}
    missed = []
    for mw in TEST:
        grid, truth = reference(mw)
        for digest, key in setup["models"].items():
            prefix = f"{digest}_{mw}"
            receipt = folder / (prefix + ".json")
            path = folder / (prefix + ".npz")
            require(sha(receipt) == done["files"][receipt.name], "Changed test record")
            info = read(receipt)
            require(
                info["power"] == mw
                and info["model"] == digest
                and info["name"] == key
                and info["setup"] == done["setup"]
                and sha(path) == info["path"],
                "Wrong trial",
            )
            z = load_arrays(path)
            np.testing.assert_array_equal(z["reference"], truth)
            for k, v in grid.items():
                np.testing.assert_array_equal(z[k], v)
            np.testing.assert_array_equal(z["scales"], scales)
            require(z["power"] == mw, "Power mismatch")
            if not info["complete"]:
                require(info["end_s"] < 80 and info["score"] is None, "Bad partial trial")
                missed.append(dict(name=key, power=mw, end=info["end_s"]))
                continue
            validate_steps(info["steps"], TIMES[1:], 128)
            pair = Profiles.from_arrays(z)
            cross_check(pair)
            values = pair.score()[0]
            for k, v in values.items():
                np.testing.assert_allclose(v, info["metrics"][k], rtol=1e-11, atol=1e-14)
            store[digest, mw] = (
                pair,
                info["seconds"],
                sum(s["accepted"] for s in info["steps"]),
                info["steps"][0]["accepted"],
            )
    require(
        len(store) + len(missed) == len(done["files"]) == len(setup["models"]) * len(TEST)
        and len(missed) == done["incomplete"],
        "Incorrect number of forecasts",
    )
    preds = {}
    records = {}
    for name, entry in registry["entries"].items():
        snapshot = entry["snapshot"]
        require(
            sha(root / entry["directory"] / snapshot["file"]) == snapshot["sha256"], "Changed weights"
        )
        digest = snapshot["sha256"]
        if name not in included:
            continue
        records[name] = entry if own_setting(name, scheme) else dict(entry, metrics=None)
        for mw in TEST:
            if (digest, mw) in store:
                preds[name, mw] = store[digest, mw]
    return records, preds, missed


def training_summary(root):
    catalog = read(root / "catalog.json")
    rows = []
    choices = []
    values = []
    for stage in catalog["receipts"]:
        if stage in ("warm", "longfit"):
            continue
        folder = root / stage
        cfg = read(folder / "design.json")
        lock = read(folder / "lock.json")
        for arm in cfg["arms"]:
            name = arm["key"]
            work = folder / name
            result = read(work / "result.json")
            require(
                sha(work / "result.json") == lock["hashes"][name]
                and result["history"] == sha(work / "history.json")
                and result["checks"] == sha(work / "check.json"),
                "Changed training record",
            )
            evidence = read(work / "check.json")
            require(
                evidence["passed"] and evidence["restart_equal"] and evidence["derivatives"]["passed"],
                "Failed checks",
            )
            sel = result["selected"]
            history = read(work / "history.json")
            require([r["update"] for r in history] == list(range(1, 121)), "Wrong training length")
            vals = [read(work / f"val_{i:03}.json") for i in range(0, 121, 20)]
            for v in vals:
                i = v["update"]
                require(
                    sha(work / f"val_{i:03}.json") == result["validation"][str(i)]
                    and v["power"] == 19
                    and sha(work / f"val_{i:03}.npz") == v["profiles"]
                    and sha(work / v["snapshot"]["file"]) == v["snapshot"]["sha256"],
                    "Validation changed",
                )
                values.append(
                    dict(
                        stage=stage,
                        name=name,
                        update=i,
                        complete=v["complete"],
                        first_steps=v["steps"][0]["accepted"],
                        end_s=v["end_s"],
                        score=v["score"],
                        te_keV=v["metrics"].get("te_keV"),
                        local=sum(v["point"]) / 3,
                    )
                )
            for key in ("score", "te"):
                i = sel[key]["update"]
                choices.append(dict(stage=stage, name=name, rule=key, step=i, **sel[key]["metrics"]))
            segments = [s for r in history for s in r["steps"]]
            require(all(s["ok"] for s in segments), "Invalid training segment")
            timing = sum(r["seconds"] for r in history)
            peak = max(s["accepted"] for s in segments)
            rows.append(
                dict(
                    stage=stage,
                    seed=cfg["seed"],
                    name=name,
                    **arm["method"],
                    variant=arm["variant"],
                    warm=arm["init"],
                    lr=arm["lr"],
                    te_weight=arm["te_weight"],
                    local_weight=arm["local"],
                    early_weight=arm["early_weight"],
                    sample_start0=sum(int(r["start"] == 0) for r in history),
                    segments=len(segments),
                    internal=sum(s["accepted"] for s in segments),
                    peak=peak,
                    train_cap=cfg["train_cap"],
                    above16=sum(s["accepted"] > 16 for s in segments),
                    clip_rate=sum(r["clipped"] for r in history) / 120,
                    train_s=timing,
                    valid_s=sum(v["seconds"] for v in vals),
                    compile_s=sum(
                        evidence.get(k, {}).get("compile_or_cache_s", 0.0) for k in ("gradient", "value")
                    ),
                    valid_completed=sum(v["complete"] for v in vals),
                    max_derivative_gap=max(evidence["derivatives"]["verified"].values()),
                    resume_equal=evidence["restart_equal"],
                    selected_score=sel["score"]["update"],
                    selected_te=sel["te"]["update"],
                )
            )
    return rows, choices, values


def report(root, scheme, dest):
    records, preds, failed = checked(root, scheme)
    if scheme == "main":
        for objective in ("score", "te"):
            for k in (2, 4, 8):
                name = f"ensemble.{k}.{objective}"
                records[name] = dict(metrics=None, update=None)
                for power in TEST:
                    a, b = [(f"matrix.{m}{k}.{objective}", power) for m in ("single", "multi")]
                    if a not in preds or b not in preds:
                        continue
                    first, second = preds[a], preds[b]
                    avg = first[0].ensemble(second[0])
                    save_arrays(dest / f"{name}_{power}.npz", **avg.arrays())
                    preds[name, power] = (
                        avg,
                        *(x + y for x, y in zip(first[1:], second[1:], strict=True)),
                    )
    summary = []
    by_power = []
    frames = []
    coarse = {mw: reference(mw, coarse=True)[1] for mw in TEST}
    for name, meta in records.items():
        completed = []
        for mw in TEST:
            if (name, mw) not in preds:
                continue
            pr, seconds, steps, first = preds[name, mw]
            metrics = pr.score()[0]
            parts, times = decompose(pr)
            row = dict(
                name=name,
                power=mw,
                **metrics,
                **parts,
                coarse=pr.score(coarse[mw])[0]["score"],
                seconds=seconds,
                internal=steps,
                first_steps=first,
            )
            by_power.append(row)
            completed.append(row)
            for r in times:
                frames.append(dict(name=name, power=mw, **r))
        val = meta["metrics"] or {}
        row = dict(
            name=name,
            update=meta["update"],
            val_score=val.get("score"),
            val_te=val.get("te_keV"),
            complete=len(completed),
        )
        if len(completed) == 3:
            avg = {
                k: float(np.mean([x[k] for x in completed]))
                for k in completed[0]
                if k not in ("name", "power")
            }
            row.update(avg)
            np.testing.assert_allclose(
                sum(row[k] for k in ("Ti_contrib", "Te_contrib", "ne_contrib")), row["score"], rtol=1e-11
            )
        summary.append(row)
    columns = list(dict.fromkeys(k for row in summary for k in row))

    def comp(r):
        return {k: r.get(k) for k in columns}

    def dump(key, records):
        table(dest / (key + ".csv"), records)

    dump("summary", list(map(comp, summary)))
    dump("by_power", by_power)
    dump("frames", frames)
    if scheme == "main":
        costs, choices, vals = training_summary(root)
        dump("training", costs)
        dump("selections", choices)
        dump("validation", vals)
        dump(
            "matrix",
            [
                comp(r)
                for r in summary
                if r["name"].startswith(("matrix.", "ensemble.")) and r["name"].endswith(".score")
            ],
        )
        dump("matched", [comp(r) for r in summary if r["name"].startswith("matched.")])
        require(sum(r["segments"] for r in costs if r["stage"] == "matrix") == 8040, "Wrong policy cost")
    proof = dict(
        complete=sum(r["complete"] == 3 for r in summary),
        rows=len(summary),
        failures=failed,
        distinct_integrations=len(read(root / "test" / scheme / "done.json")["files"]),
        test_hash=sha(root / "test" / scheme / "done.json"),
        catalog=sha(root / "catalog.json"),
        csv={p.name: sha(p) for p in sorted(dest.glob("*.csv"))},
    )
    write(dest / "verified.json", proof)
    for r in summary:
        if r["name"].startswith(("warm.", "selected.")):
            print(scheme, r["name"], r.get("score"), r.get("te_keV"), r["complete"])
    print(
        "AUDITED",
        scheme,
        proof["distinct_integrations"],
        "complete rows",
        proof["complete"],
        "failed",
        failed,
    )
    return summary, preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scheme", choices=tuple(SCHEMES), default="main")
    args = parser.parse_args()
    root = args.root.resolve()
    report(root, args.scheme, output(root / "report" / args.scheme))


if __name__ == "__main__":
    main()
