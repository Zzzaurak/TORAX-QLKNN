"""Assemble a standalone, offline comparison of the actual frozen experiment records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, sha, write, writer
from multistep.metrics import UNITS
from multistep.protocol import TEST, require

from . import view_fit, view_later, view_location, view_neural
from .contributions import breakdown
from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES
from .evaluate import row_key
from .freeze import read_lock
from .local_refine import discrepancy
from .metrics import original, trace
from .portion import verified
from .view_adam import contents as adam_contents
from .view_cross import contents
from .view_native import contents as native_contents
from .view_offset import offsets
from .view_transfer import contents as transfer_contents


def parse(x):
    if x == "True":
        return True
    if x == "False":
        return False
    if x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return x


def table(path):
    with path.open() as f:
        return [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


def reduce_numbers(v, precision=6):
    return np.round(np.asarray(v, dtype=float), precision).tolist()


def primary(base):
    lock, digest = read_lock(base)
    dest = base / "evaluation"
    done = read(dest / "done.json")
    require(
        read(dest / "setup.json")["choices"] == digest
        and done["setup"] == sha(dest / "setup.json")
        and all(sha(dest / (k + ".csv")) == v for k, v in done["files"].items()),
        "Model selection changed",
    )
    exposures = table(base / "selection/coverage.csv")
    candidates = table(dest / "results.csv")
    items = {}
    refs = {}
    mse = {}
    choices = lock["choices"]
    for sampler in SAMPLERS:
        for method in STRATEGIES:
            row = next(
                r
                for r in candidates
                if (r["sampler"], r["strategy"], r["update"]) == (sampler, method, BUDGET)
            )
            use = [r for r in exposures if r["sampler"] == sampler and r["strategy"] == method]
            require(len(use) == 5, "Coverage data")
            coverage = np.mean(
                [[r[f"target_{t:02}s"] for t in range(2, 81, 2)] for r in use], axis=0
            )
            item = dict(
                complete=row["complete"],
                n=row["completed"],
                coverage=reduce_numbers(coverage, 1),
                windows=sum(r["unique_windows"] for r in use) / 5,
                score=row.get("score"),
            )
            items[sampler + "/" + method] = item
            if not row["complete"]:
                continue
            item["average"] = [row[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3")]
            for mw in TEST:
                predictions = []
                curves = []
                for seed in SEEDS:
                    tag = row_key(sampler, method, BUDGET, seed)
                    path = dest / tag
                    require(
                        done["models"][tag] == sha(path / "complete.json")
                        and read(path / "complete.json")["records"][str(mw)]
                        == sha(path / f"{mw}.json")
                        and read(path / f"{mw}.json")["data"] == sha(path / f"{mw}.npz"),
                        "Unverified curve",
                    )
                    z = load_arrays(path / f"{mw}.npz")
                    pr = original(mw, z["prediction"], z["reference"])
                    if str(mw) not in refs:
                        refs[str(mw)] = reduce_numbers(pr.reference[1:] / UNITS)
                    predictions.append(pr.prediction[1:] / UNITS)
                    curves.append(np.sqrt(trace(pr)))
                curves = np.array(curves)
                all_rmse = np.sqrt((curves**2).mean(axis=1))
                mse[sampler + "/" + method, mw] = curves**2
                item[str(mw)] = dict(
                    profiles=reduce_numbers(np.mean(predictions, axis=0)),
                    error=reduce_numbers(curves.mean(axis=0), 7),
                    low=reduce_numbers(curves.min(axis=0), 7),
                    high=reduce_numbers(curves.max(axis=0), 7),
                    rmse=all_rmse.mean(axis=0).tolist(),
                    bySeed=all_rmse.tolist(),
                    density=[
                        float(np.mean(np.sqrt(np.mean(curves[:, :n, 2] ** 2, axis=1))))
                        for n in (34, 37, 39, 40)
                    ],
                )
            np.testing.assert_allclose(
                np.mean([item[str(mw)]["rmse"] for mw in TEST], axis=0), item["average"], rtol=1e-10
            )
    reference = items["A/mean"]
    require(reference["complete"], "The common reference must be available")
    for (key, mw), squared in mse.items():
        x, y, parts, omitted = breakdown(mse["A/mean", mw], squared)
        sample = items[key][str(mw)]
        np.testing.assert_allclose(y, sample["bySeed"], rtol=1e-11)
        np.testing.assert_allclose(x.mean(axis=0), reference[str(mw)]["rmse"], rtol=1e-11)
        sample.update(
            gains=reduce_numbers(parts.mean(axis=0), 10),
            omitted=reduce_numbers(omitted.mean(axis=0), 10),
        )
    chosen = next(
        r for r in candidates if [r["sampler"], r["strategy"], r["update"]] == choices["primary"]
    )
    selected = [chosen.get(k) for k in ("ti_keV", "te_keV", "ne_1e19_m3")]
    return dict(
        keys=list(SAMPLERS),
        methods=list(STRATEGIES),
        models=items,
        true=refs,
        selection=choices,
        selected=selected,
        rho=reduce_numbers(pr.rho, 2),
    )


def moments(base, stats, post):
    warm = table(base / "selection/warm.csv")
    records = table(stats / "gradients.csv")
    result = {}
    for a in SAMPLERS:
        for m in STRATEGIES:
            picks = [
                v
                for v in records
                if v["sampler"] == a and v["strategy"] == m and v["band"] == "all"
            ]
            require(len(picks) == 5, "Missing gradients")
            fields = [
                "full_ie_neg",
                "full_en_neg",
                "full_in_neg",
                "post_ie_neg",
                "post_en_neg",
                "post_in_neg",
                "ti_adam_opposed",
                "te_adam_opposed",
                "ne_adam_opposed",
            ]
            result[a + "/" + m] = {k: float(np.mean([r[k] for r in picks])) for k in fields}
    raw = [
        dict(t=r["start"], mw=r["power"], **{k: r[k] for k in ("full_ie", "full_en", "full_in")})
        for r in warm
    ]
    require(len(raw) == 117 and len({(r["mw"], r["t"]) for r in raw}) == 117, "Incomplete windows")
    projection = table(post / "instant.csv") if post else []
    if post:
        require(len(projection) == 21, "Unfinished displacement controls")
    return dict(
        arms=result, warm=sorted(raw, key=lambda r: (r["mw"], r["t"])), projection=projection
    )


def timing(folder):
    rows = table(folder / "integration.csv")
    frames = table(folder / "integration_frames.csv")
    for row in rows:
        if not row["complete"]:
            continue
        row["traces"] = {}
        for mw in TEST:
            z = sorted(
                (r for r in frames if r["name"] == row["name"] and r["power"] == mw),
                key=lambda r: r["t"],
            )
            require([r["t"] for r in z] == list(range(2, 81, 2)), "Missing integration frames")
            row["traces"][str(mw)] = reduce_numbers(
                [[v["ti"], v["te"], v["ne"], v["calls"]] for v in z], 7
            )
    return rows


def locked_steps(base, digest):
    """Keep the five-order comparison separate from the original single-model sweep."""
    folder = base / "joint_steps"
    if not (folder / "complete.json").is_file():
        return []
    proof = read(folder / "complete.json")
    require(
        proof["setup"] == sha(folder / "setup.json")
        and read(folder / "setup.json")["lock"] == digest
        and proof["tables"]["per_power"] == sha(folder / "per_power.csv"),
        "Changed paired integration controls",
    )
    raw = table(folder / "per_power.csv")
    result = []
    for mw in TEST:
        for rule in ("resolved", "short", "speed4", "double3"):
            for role in ("reference", "primary"):
                group = [r for r in raw if (r["power"], r["scheme"], r["role"]) == (mw, rule, role)]
                require(
                    len(group) == len(SEEDS) and {r["seed"] for r in group} == set(SEEDS),
                    "Missing paired order",
                )
                row = dict(power=mw, role=role, scheme=rule, n=sum(r["complete"] for r in group))
                if row["n"] == len(SEEDS):
                    for k in ("ti_keV", "te_keV", "ne_1e19_m3", "calls", "inner"):
                        row[k] = float(np.mean([r[k] for r in group]))
                result.append(row)
    return result


def conditions(panels):
    """Merge only the numerically available horizons. A single grid can never earn a pass."""
    result = {}
    models = (
        "power",
        "base",
        "warm",
        "original",
        "reference",
        "primary",
        "avgA",
        "avgD",
        "NoneOld",
        "NoneMix",
        "OldOld",
        "OldMix",
        "MixOld",
        "MixMix",
        "krtail01",
    )
    for folder, raw in panels:
        proof = read(folder / "proof.json")
        path = folder / "summary"
        stats = read(path / "receipt.json")
        require(
            stats["source"] == sha(folder / "proof.json")
            and all(sha(folder / (k + ".csv")) == v for k, v in proof["tables"].items())
            and all(sha(path / k) == v for k, v in stats["files"].items()),
            "Changed physical comparison",
        )
        fits = table(path / "forecast-means.csv")
        flux = table(path / "flux-means.csv")
        paired = set(proof["levels"]) == {1, 2}
        quality = table(folder / "grid.csv") if paired else []
        stop = proof["end"]
        for name in proof["scenarios"]:
            grids = {}
            for level in proof["levels"]:
                grids[level], info = verified(raw, name, level, stop)
                require(
                    proof["physical"][f"{name}-{level}"] == info["profiles"],
                    "Different physical inputs",
                )
            if paired:
                c, y = grids[1], grids[2]
                e = discrepancy(c["y"], y["y"][::2], c["volume"]).max(axis=1)
                indices = c["indices"]
                intervals = [
                    float(e[a : b + 1].max())
                    for a, b in zip(indices[:-1], indices[1:], strict=True)
                ]
            for end in proof["cut"]:
                point = dict(
                    case=name, end=end, levels=proof["levels"], scores={}, flux={}, grid=[]
                )
                if paired:
                    q = next(r for r in quality if r["case"] == name and r["end"] == end)
                    step = intervals[: end // 2]
                    np.testing.assert_allclose(max(step), q["mesh_peak"], atol=1e-13)
                    require((max(step) < 0.01) == q["pass_all"], "Wrong reference classification")
                    point.update(
                        peak=q["mesh_peak"],
                        pass_all=q["pass_all"],
                        at_s=q["peak_at"],
                        peak_output=q["peak_output"],
                        grid=step,
                        diff=[q[k] for k in ("ti", "te", "ne")],
                    )
                for src, kind, fields in (
                    (fits, "scores", ("ti", "te", "ne")),
                    (flux, "flux", ("ion_asinh", "electron_asinh", "particle_asinh")),
                ):
                    for r in src:
                        m, rule = r["model"], r["method"]
                        if (
                            r["case"] != name
                            or r["end"] != end
                            or m not in models
                            or rule
                            not in ("linear", "resolved", "short", "speed4", "double3", "local")
                        ):
                            continue
                        k = f"{m}/{rule}/{int(r['grid'])}"
                        require(k not in point[kind], "Duplicate regime estimate")
                        point[kind][k] = dict(
                            count=r["completed"],
                            total=r["total"],
                            y=[r.get(k) for k in fields] if r["completed"] == r["total"] else None,
                        )
                key = (end, name)
                prior = result.get(key)
                if not prior or len(point["levels"]) > len(prior["levels"]):
                    result[key] = point
                elif len(point["levels"]) == len(prior["levels"]):
                    require(prior == point, "Conflicting results at a shared endpoint")
    return sorted(result.values(), key=lambda r: r["end"])


def particles(base, dest):
    proof = read(dest / "done.json")
    lock, _ = read_lock(base)
    require(
        proof["curves"] == sha(dest / "curves.csv")
        and proof["parts"] == sha(dest / "parts.csv")
        and proof["selection"] == sha(base / "selection/lock.json")
        and lock["power"] == 19,
        "Mismatched head trials",
    )
    out = {}
    for field in ("curves", "parts"):
        out[field] = [
            v
            for v in table(dest / (field + ".csv"))
            if v["channel"] == "ne" and v["subset"] in ("test", "val") and v["branch"] == "tail"
        ]
    extra = base / "particle_gain"
    receipt = read(extra / "release.json")
    require(
        receipt["effects"] == sha(extra / "effects.csv") and receipt["lock"] == proof["selection"],
        "Mismatched gain series",
    )
    out["gains"] = [
        r
        for r in table(extra / "effects.csv")
        if r["subset"] in ("test", "val") and r["metric"] in ("ne_1e19_m3", "ne_to_78", "ne_to_74")
    ]
    return out


def run(args):
    require(not args.file_scores or args.native_files, "Enable native-file comparisons")
    data = primary(args.base)
    evidence = read(args.stats / "evidence.json")
    require(
        evidence["lock"] == sha(args.base / "selection/lock.json")
        and evidence["gradients"] == sha(args.stats / "gradients.csv"),
        "Mismatched gradients",
    )
    data.update(
        grad=moments(args.base, args.stats, args.post),
        displacement=adam_contents(args.base, args.post, table),
        timing=[timing(args.steps), timing(args.warm)],
        lockedSteps=locked_steps(args.base, evidence["lock"]),
        cross=contents(args.base, args.cross, table, evidence["lock"]),
        regimes=conditions(args.panel),
        native=native_contents(args.base, args.file_scores, table) if args.native_files else None,
        particles=particles(args.base, args.particles) if args.particles else None,
        event=table(args.event / "weights.csv"),
    )
    data["offsets"] = offsets(
        args.base, args.offset_scores, args.file_scores, data["native"], table
    )
    data["transfer"] = transfer_contents(args.base, args.transfer_averages, data["native"])
    data["fit"] = view_fit.training(args.matched_fit)
    data["response"] = view_fit.forced(args.base, args.matched_fit, args.response)
    data["later"] = view_later.contents(args.later_calibration, data["offsets"], data["transfer"])
    data["routing"] = view_neural.contents(args.base, args.neural_channels)
    data["location"] = view_location.contents(args.base, args.matched_fit, args.location_study)
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    require(template.count("EXPERIMENT_DATA_HERE") == 1, "Bad viewer template")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    text = template.replace("EXPERIMENT_DATA_HERE", payload)
    with writer(output(args.dest) / "explore.html") as fp:
        fp.write(text.encode("utf-8"))
    write(
        args.dest / "explore.json",
        dict(
            source=sha(Path(__file__)),
            template=sha(Path(__file__).with_name("explorer.html")),
            views={
                name: sha(Path(__file__).with_name(name))
                for name in (
                    "view_cross.py",
                    "view_adam.py",
                    "view_native.py",
                    "view_offset.py",
                    "view_transfer.py",
                    "view_fit.py",
                    "view_later.py",
                    "view_location.py",
                    "view_neural.py",
                )
            },
            output=sha(args.dest / "explore.html"),
            native=data["native"]["receipts"] if data["native"] else None,
            offsets=data["offsets"]["receipt"] if data["offsets"] else None,
            fit=data["fit"]["receipt"] if data["fit"] else None,
            response=data["response"]["receipt"] if data["response"] else None,
            transfer=data["transfer"]["receipt"] if data["transfer"] else None,
            later=data["later"]["receipt"] if data["later"] else None,
            routing=data["routing"]["receipt"] if data["routing"] else None,
            location=data["location"]["receipt"] if data["location"] else None,
            selection=evidence["lock"],
            evaluation=evidence["evaluation"],
            panels=[sha(p / "proof.json") for p, _ in args.panel],
            cross=[sha(p / "audit.json") for p in args.cross],
            displacement=data["displacement"]["receipts"] if data["displacement"] else [],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "stats", "steps", "warm", "event", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--native-files", action="store_true")
    cli.add_argument("--file-scores", type=Path)
    cli.add_argument("--offset-scores", type=Path)
    cli.add_argument("--transfer-averages", type=Path)
    cli.add_argument("--matched-fit", type=Path)
    cli.add_argument("--response", type=Path)
    cli.add_argument("--later-calibration", type=Path)
    cli.add_argument("--location-study", type=Path)
    cli.add_argument("--neural-channels", type=Path)
    cli.add_argument("--post", type=Path)
    cli.add_argument("--particles", type=Path)
    cli.add_argument("--cross", type=Path, action="append", default=[])
    cli.add_argument(
        "--panel",
        type=Path,
        action="append",
        nargs=2,
        required=True,
        metavar=("SCORES", "TRAJECTORIES"),
    )
    run(cli.parse_args())
