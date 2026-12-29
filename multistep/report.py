"""Independent NumPy audit, including common-work and coarse-reference comparisons."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .archive import cross_check, reference
from .files import (
    EX,
    HERE,
    REF,
    load_arrays,
    method_dir,
    read,
    save_arrays,
    sha,
    table,
    write,
)
from .metrics import RMSE, UNITS, Profiles, pooled, volume_weights
from .protocol import (
    CANDIDATES,
    EVAL_CAP,
    FIRST,
    FULL,
    TEST,
    TIMES,
    TRAIN,
    Method,
    require,
    starts,
)
from .selection import lock, validate_steps


def measured_peak(out: Path, start: float, end: float) -> int | None:
    samples = []
    for log in (out / "resources").glob("*.csv"):
        with log.open() as handle:
            for row in csv.DictReader(handle):
                if start <= float(row["timestamp"]) <= end:
                    samples.append(int(row["gpu_mib"]))
    return max(samples, default=None)


def cost_rows(out: Path, methods: tuple[Method, ...]) -> tuple[list, list, list]:
    costs, validations, updates = [], [], []
    for m in methods:
        folder = method_dir(out, m)
        result = read(folder / "result.json")
        history = read(folder / "history.json")
        vals = [read(folder / f"val_{i:03}.json") for i in CANDIDATES]
        check = read(out / "checks" / f"{m.name}.json")
        for v in vals:
            validations.append(
                dict(
                    method=m.name,
                    update=v["update"],
                    score=v["score"],
                    selected=v["update"] == result["selected"]["update"],
                    complete=v["complete"],
                    end_s=v["end_s"],
                    seconds=v["seconds"],
                    internal=sum(r["accepted"] for r in v["steps"]),
                    point_val=v["point_val"]["loss"],
                )
            )
        for r in history:
            updates.append(
                dict(
                    method=m.name,
                    **{
                        k: r[k]
                        for k in (
                            "update",
                            "index",
                            "power",
                            "start_s",
                            "trajectory",
                            "local",
                            "total",
                            "norm",
                            "clipped",
                            "seconds",
                        )
                    },
                    resets="".join(str(int(x)) for x in r["resets"]),
                    internal=sum(row["accepted"] for row in r["steps"]),
                )
            )
        steps = [step for row in history for step in row["steps"]]
        seconds = [r["seconds"] for r in history]
        costs.append(
            dict(
                method=m.name,
                labels=m.k * len(history),
                segments=len(steps),
                internal=sum(step["accepted"] for step in steps),
                peak_internal=max(r["accepted"] for r in steps),
                split_segments=sum(step["accepted"] > 1 for step in steps),
                rejected_attempts=sum(v - 1 for r in steps for v in r["outer"]),
                failed_train=sum(not step["ok"] for step in steps),
                failed_validation=sum(not v["complete"] for v in vals),
                clipped=sum(r["clipped"] for r in history),
                clip_fraction=float(np.mean([r["clipped"] for r in history])),
                max_grad=max(r["norm"] for r in history),
                train_s=sum(seconds),
                warm_update_s=float(np.median(seconds[4:])),
                validation_s=sum(v["seconds"] for v in vals),
                warm_validation_s=float(np.median([v["seconds"] for v in vals])),
                wall_s=result["finished"] - result["first_start"],
                gpu_mib=measured_peak(out, result["first_start"], result["finished"]),
                check_gpu_mib=measured_peak(out, check["start_time"], check["finish_time"]),
                compiled_temp_mib=check["compiled"]["gradient"]["temp_bytes"] / 2**20,
                trace_s=check["compiled"]["gradient"]["trace_s"],
                compile_or_cache_s=check["compiled"]["gradient"]["compile_or_cache_s"],
                last_label_s=max(r["start_s"] for r in history) + 2 * m.k,
            )
        )
    return costs, validations, updates


def checked_predictions(out: Path, extend: bool, choices: dict) -> dict:
    folder = out / "predictions"
    results = {}
    for stage in ("first", "full") if extend else ("first",):
        receipt = read(folder / f"completed_{stage}.json")
        bound = dict(
            lock=sha(out / f"lock_{stage}.json"),
            source=sha(HERE / "evaluate.py"),
            binding=sha(out / "binding.json"),
        )
        require(
            read(folder / f"bound_{stage}.json") == bound and {k: receipt[k] for k in bound} == bound,
            "Wrong inference binding",
        )
        for key, digest in receipt["records"].items():
            path = folder / f"{key}.npz"
            meta = folder / f"{key}.json"
            require(sha(meta) == digest, "Changed test metadata")
            info = read(meta)
            name, power_raw = key.rsplit("_", 1)
            power = int(power_raw)
            require(
                power in TEST and info["power"] == power and info["end_s"] == 80 and info["complete"],
                "Missing or mislabeled test case",
            )
            item = choices[name.removesuffix("_240")]["matched" if name.endswith("_240") else "selected"]
            expected = dict(
                bound,
                method=name,
                restart=sha(REF / f"{power}MW/torax_states_2s.pkl"),
                update=item["update"],
                snapshot=item["snapshot"],
            )
            require(info["key"] == expected and info["profiles"] == sha(path), "Prediction binding changed")
            validate_steps(info["steps"], TIMES[1:].tolist(), EVAL_CAP)
            run = Profiles.from_arrays(load_arrays(path))
            require(run.power == power and (name, power) not in results, "Duplicate prediction")
            np.testing.assert_allclose(cross_check(run).mean(), info["score"], rtol=1e-12, atol=1e-14)
            results[name, power] = (run, info["seconds"], sum(r["accepted"] for r in info["steps"]))
    expected = {(name, power) for name in choices for power in TEST}
    matched = {
        (name + "_240", power)
        for name, row in choices.items()
        for power in TEST
        if row["matched"] and row["matched"]["update"] != row["selected"]["update"]
    }
    require(set(results) == expected | matched, "Unexpected number of held-out runs")
    return results


def contrasts(rows: list[dict], base: str, other: str) -> dict:
    a, b = (next(row for row in rows if row["method"] == name) for name in (base, other))
    gain = a["score"] - b["score"]
    coarse_gain = a["coarse_score"] - b["coarse_score"]
    return dict(
        baseline=base,
        method=other,
        delta=gain,
        reduction_pct=100 * gain / a["score"],
        early_delta=a["early_2_20"] - b["early_2_20"],
        late_delta=a["late_22_80"] - b["late_22_80"],
        coarse_delta=coarse_gain,
        coarse_reduction_pct=100 * coarse_gain / a["coarse_score"],
        sign_change=bool(np.sign(gain) != np.sign(coarse_gain)),
    )


def coverage(arrays: dict) -> list[dict]:
    """Count labels, including the 21 revisited origins, independent of model scores."""
    released = load_arrays(EX / "checks/paired_schedule.npz")
    old = np.array(starts(2, common=False))[released["windows"]]
    rows = []
    for name, k, origins in [
        ("published117", 2, old),
        *(("common99", k, arrays["starts"]) for k in (2, 4, 8)),
    ]:
        stamps = origins[:, 1:] + 2 * np.arange(1, k + 1)
        counts = np.histogram(stamps, [1, 21, 41, 61, 81])[0].tolist()
        rows.append(
            dict(
                protocol=name,
                k=k,
                origins=len(set(map(tuple, origins))),
                **{f"windows_{p}MW": int((origins[:, 0] == p).sum()) for p in TRAIN},
                mean_start_s=float(origins[:, 1].mean()),
                last_label_s=int(stamps.max()),
                labels_2_20=counts[0],
                labels_22_40=counts[1],
                labels_42_60=counts[2],
                labels_62_80=counts[3],
                early_fraction=counts[0] / stamps.size,
                scheduled_resets=int(arrays["reset"][:, : k - 1].sum()) if name == "common99" else None,
            )
        )
    return rows


def decompose(contrast: dict, by_power: list[dict], frames: list[dict], scales: np.ndarray) -> dict:
    """Two exact additive decompositions of a score improvement, no independence assumption."""
    keys = (contrast["baseline"], contrast["method"])
    terms = []
    traces = []
    for name in keys:
        # Square each power's RMSE before averaging across powers.
        group = [next(r for r in by_power if r["power"] == mw and r["method"] == name) for mw in TEST]
        rms = np.array([[r[k] for k in RMSE] for r in group])
        terms.append(((rms * UNITS / scales) ** 2).mean(axis=0) / 3)
        values = {(r["power"], r["time_s"]): r["score"] for r in frames if r["method"] == name}
        traces.append(np.array([[values[p, t] for t in TIMES[1:]] for p in TEST]))
    channels = terms[0] - terms[1]
    delta = traces[0] - traces[1]
    early = contrast["early_delta"] / 4
    late = 3 * contrast["late_delta"] / 4
    np.testing.assert_allclose([channels.sum(), early + late, delta.mean()], contrast["delta"], atol=1e-13)
    return dict(
        baseline=keys[0],
        method=keys[1],
        delta=contrast["delta"],
        ion=float(channels[0]),
        electron=float(channels[1]),
        density=float(channels[2]),
        early=early,
        late=late,
        lower_score_powers=int(np.sum(delta.mean(axis=1) > 0)),
        lower_score_frames=int(np.sum(delta > 0)),
        equal_frames=int(np.sum(delta == 0)),
    )


def summarize(out: Path, extend: bool, *, plot: bool) -> dict:
    stage = "full" if extend else "first"
    choices = lock(out, extend, verify_only=True)["records"]
    methods = FULL if extend else FIRST
    models = [m.name for m in methods]
    ensembles = [f"ensemble{k}" for k in ((2, 4, 8) if extend else (2,))]
    report = out / f"report_{stage}"
    report.mkdir(exist_ok=True)
    runs = checked_predictions(out, extend, choices)
    costs, validations, updates = cost_rows(out, methods)
    by_power, frames, matched, decomposed = [], [], [], []
    rules = read(EX / "checks/training_windows.json")
    for power in TEST:
        grid, truth = reference(power)
        low_grid, coarse = reference(power, coarse=True)
        for key, x in grid.items():
            np.testing.assert_allclose(low_grid[key], x, rtol=1e-12, atol=1e-14)
        for name in ensembles:
            k = int(name[-1])
            a, b = (runs[f"{mode}{k}", power] for mode in ("single", "multi"))
            mean = a[0].ensemble(b[0])
            save_arrays(report / f"{name}_{power}.npz", **mean.arrays())
            cross_check(mean)
            runs[name, power] = (mean, a[1] + b[1], a[2] + b[2])
            avg = (a[0].score()[1] + b[0].score()[1]) * 0.5
            separation = (a[0].prediction - b[0].prediction)[1:] / mean.scales
            w = volume_weights(mean.rho, mean.volume_m3)[1:]
            bonus = (w[..., None] * separation**2).sum(1).mean(1) * 0.25
            np.testing.assert_allclose(avg - mean.score()[1], bonus, rtol=1e-8, atol=1e-14)
            decomposed.append(
                dict(
                    method=name,
                    power=power,
                    average_of_scores=float(avg.mean()),
                    score_of_average=float(mean.score()[1].mean()),
                    variance_credit=float(bonus.mean()),
                )
            )
        for name in models + ensembles:
            run, cost, count = runs[name, power]
            for key, x in grid.items():
                np.testing.assert_array_equal(getattr(run, key), x)
            np.testing.assert_array_equal(run.reference, truth)
            np.testing.assert_allclose(run.scales, rules["scales"], rtol=1e-12)
            fine, trace = run.score()
            low, low_trace = run.score(coarse)
            by_power.append(
                dict(
                    method=name,
                    power=power,
                    **fine,
                    coarse_score=low["score"],
                    inference_s=cost,
                    internal=count,
                )
            )
            frames.extend(
                dict(method=name, power=power, time_s=int(t), score=float(s), coarse_score=float(c))
                for t, s, c in zip(TIMES[1:], trace, low_trace, strict=True)
            )
        for m in FIRST:
            item = choices[m.name]["matched"]
            if not item:
                continue
            key = m.name if item["update"] == choices[m.name]["selected"]["update"] else m.name + "_240"
            run = runs[key, power][0]
            np.testing.assert_array_equal(run.reference, truth)
            np.testing.assert_allclose(run.scales, rules["scales"], rtol=1e-12)
            val = read(out / "predictions" / f"validation_{key}.json")
            require(val["update"] == item["update"] and val["power"] == 19, "Wrong matched snapshot")
            matched.append(
                dict(
                    method=m.name,
                    power=power,
                    update=item["update"],
                    segments=240,
                    val_score=val["score"],
                    **run.score()[0],
                    coarse_score=run.score(coarse)[0]["score"],
                )
            )
    summary = []
    for name in models + ensembles:
        subset = [r for r in by_power if r["method"] == name]
        selected = choices.get(name, {}).get("selected", {})
        summary.append(
            dict(
                method=name,
                update=selected.get("update"),
                val_score=selected.get("score"),
                **pooled(subset),
                coarse_score=float(np.mean([r["coarse_score"] for r in subset])),
                inference_s=float(np.mean([r["inference_s"] for r in subset])),
                internal=sum(r["internal"] for r in subset),
            )
        )
    combined = []
    for m in FIRST:
        subset = [r for r in matched if r["method"] == m.name]
        if subset:
            combined.append(
                dict(
                    method=m.name,
                    update=m.matched_update,
                    segments=240,
                    val_score=subset[0]["val_score"],
                    **pooled(subset),
                    coarse_score=float(np.mean([r["coarse_score"] for r in subset])),
                )
            )
    pairs = [
        (base, row["method"]) for base in ("single2", "multi2") for row in summary if row["method"] != base
    ]
    if extend:
        pairs.extend(
            (f"multi{k}", f"{mode}{k}")
            for k in (4, 8)
            for mode in ("single", "scheduled", "equal", "ensemble")
        )
    differences = [contrasts(summary, *pair) for pair in pairs]
    per_power = [
        dict(power=p, **contrasts([r for r in by_power if r["power"] == p], *pair))
        for pair in pairs
        for p in TEST
    ]
    require(len(frames) == len(summary) * 3 * 40 and len(combined) == 4, "Missing traces")
    outputs = dict(
        summary=summary,
        by_power=by_power,
        per_frame=frames,
        costs=costs,
        validation=validations,
        training=updates,
        matched=combined,
        matched_by_power=matched,
        contrasts=differences,
        contrasts_by_power=per_power,
        ensemble=decomposed,
        coverage=coverage(load_arrays(out / "schedule.npz")),
        contributions=[decompose(row, by_power, frames, np.asarray(rules["scales"])) for row in differences],
    )
    for name, rows in outputs.items():
        table(report / f"{name}.csv", rows)
    proof = dict(
        lock=sha(out / f"lock_{stage}.json"),
        models=len(methods),
        predictions=len(models) * 3,
        ensembles=len(ensembles) * 3,
        test_frames=len(frames),
        updates=len(updates),
        segments=sum(r["segments"] for r in costs),
        heldout_failures=0,
        table_sha256={name: sha(report / f"{name}.csv") for name in outputs},
    )
    write(report / "audit.json", proof)
    if plot:
        from .explorer import data_for_explorer, render
        from .plot import draw

        draw(report, outputs)
        render(report, data_for_explorer(outputs, runs))
    for row in summary:
        print(f"{row['method']:>12} {row['score']:.9f}  coarse {row['coarse_score']:.9f}")
    print("VERIFIED", {k: v for k, v in proof.items() if k != "table_sha256"})
    return proof
