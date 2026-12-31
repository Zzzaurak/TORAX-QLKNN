"""Disjoint reporting of verified prefixes, longer sensitive windows and full cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import EX, load_arrays, output, read, sha, write
from multistep.metrics import UNITS
from multistep.protocol import TIMES, TRAIN, require
from qlk711.config import MODEL_SHA
from qlk711.flux import fit_scales, get_block
from qlk711.point import predict

from .freeze import dense_table
from .local_head import correction, restore
from .local_refine import discrepancy
from .physical_data import ALL, EXTERNAL
from .portion import verified
from .regime_score import cases, changes, heuristic, response
from .scenario import archived, selected

LABELS = ("ti", "te", "ne")


def weights(rho, volume):
    mask = (rho >= 0.25) & (rho < 0.90)
    require(
        len(rho) == 25 and mask.sum() == 16 and volume.shape[1] == 25 and np.all(volume > 0),
        "Scoring geometry",
    )
    v = volume * mask
    return v / v.sum(axis=-1, keepdims=True)


def accuracy(pred, truth, w, scales):
    require(len(pred) == len(w) == len(truth) >= 2, "Window dimensions")
    y = changes(pred[1:], truth[1:], w[1:])
    score = np.mean((y * UNITS / scales) ** 2)
    result = dict(score=float(score))
    for j, name in enumerate(LABELS):
        result[name] = float(np.sqrt(np.mean(y[:, j] ** 2)))
        result[name + "_end"] = float(y[-1, j])
    if len(y) > 1:
        result["te_after_2"] = float(np.sqrt(np.mean(y[1:, 1] ** 2)))
    if len(y) == 40:
        result["ne_76_80"] = float(np.sqrt(np.mean(y[-3:, 2] ** 2)))
        result["ne_70_80"] = float(np.sqrt(np.mean(y[-6:, 2] ** 2)))
        result["te_24"] = float(y[11, 1])
    return result


def regime(case):
    return "control" if case == "control" else "held" if case in EXTERNAL else "added"


def catalogue(old, base, stages):
    cat = archived(old)
    del cat["base"]
    if "main" in stages:
        cat.update(selected(base, ("reference", "primary")))
    if "extra" in stages:
        location = base / "transfer_test"
        fp = location / "catalog.json"
        lock = read(location / "lock.json")
        require(sha(fp) == lock["snapshots"] and len(lock["keys"]) == 30, "Missing experiment lock")
        cat.update(
            {k: ((location / v["folder"]).resolve(), v["snapshot"]) for k, v in read(fp).items()}
        )
    return cat


def portable(file, catalog):
    ref = load_arrays(file)
    d, s = catalog["original"]
    require(
        str(ref["base"]) == MODEL_SHA and str(ref["digest"]) == s["sha256"] == sha(d / s["file"]),
        "Wrong export",
    )
    orig = load_arrays(d / s["file"])
    for k, t in orig.items():
        np.testing.assert_array_equal(t, ref[k])
    common = {k: t for k, t in ref.items() if k not in orig}
    controls = {}
    for key, (d, s) in catalog.items():
        fp = d / s["file"]
        require(sha(fp) == s["sha256"], "Weight digest")
        controls[key] = {
            **common,
            **load_arrays(fp),
            "variant": np.array(s["variant"]),
            "digest": np.array(s["sha256"]),
        }
    return controls


def local_scores(target, f, scale):
    require(f.shape == target.shape and len(f) > 0 and np.isfinite(f).all(), "Local closure shape")
    residual = f - target
    require(len(f) % 17 == 0 and scale.shape == (17, 3), "Missing radial planes")
    per_row = np.tile(scale, (len(f) // 17, 1))
    transformed = np.arcsinh(f / per_row) - np.arcsinh(target / per_row)
    out = dict(rows=int(len(f)), loss=float(np.mean(transformed**2)))
    for i, key in enumerate(("ion", "electron", "particle")):
        out[key + "_rmse"] = float(np.sqrt(np.mean(residual[:, i] ** 2)))
        out[key + "_asinh"] = float(np.sqrt(np.mean(transformed[:, i] ** 2)))
    return out


def support(controls, branch, x):
    result = {}
    for k, p in controls.items():
        m, result[k] = predict(p, x)
        if k == "original":
            result["krtail01"] = result[k].copy()
            result["krtail01"][:, 2] += (m[:, 0] + m[:, 3]) * correction(x, branch).ravel()
    return result


def trials(folders, targets, expected):
    bank = {}
    for folder in folders:
        for info, z, parent in cases(folder):
            name = info["case"]
            if name not in targets:
                continue
            require(parent == targets[name], "Case configuration drift")
            if info["model"] in expected:
                require(info["weight"] == expected[info["model"]], "Forecast and local weights differ")
            key = name, info["model"], info["method"]
            require(key not in bank, "Duplicate forecast")
            bank[key] = None if z is None else z["internal_state"][z["targets"]]
    simple = heuristic()
    for name in targets:
        bank[name, "power", "linear"] = simple(name)
    return bank


def score(args):
    stages = args.include or []
    conditions = args.cases
    require(
        all(len(x) == len(set(x)) for x in (conditions, args.cut, args.levels, args.forecasts)),
        "Repeated case, endpoint, grid or forecast folder",
    )
    controls = portable(args.weights, catalogue(args.old, args.base, stages))
    folder = args.base / "local_head"
    locked = restore(args.old, folder)["krtail01"]
    fp = folder / locked["file"]
    require(sha(fp) == locked["sha256"], "Different local correction")
    head = load_arrays(fp)
    scale = fit_scales([get_block(args.old / "data", m) for m in TRAIN])
    config = np.asarray(read(EX / "checks/training_windows.json")["scales"])
    sources = {}
    references = {}
    for name in conditions:
        for level in args.levels:
            z, meta = verified(args.input, name, level, args.end)
            sources[name, level] = meta
            references[name, level] = z
    snapshots = {k: str(p["digest"]) for k, p in controls.items()}
    forecasts = trials(
        args.forecasts,
        {k: sources[k, 2]["setup"] for k in conditions},
        {**snapshots, "base": MODEL_SHA, "krtail01": locked["sha256"]},
    )
    differences = []
    per_method = []
    response_rows = []
    direct = []
    grid_error = {}
    for name in conditions:
        y = references[name, 2]
        if 1 in args.levels:
            c = references[name, 1]
            np.testing.assert_allclose(c["t"], y["t"][::2], atol=1e-9, rtol=0)
            np.testing.assert_allclose(c["volume"], y["volume"][::2], rtol=1e-11)
            grid_error[name] = discrepancy(c["y"], y["y"][::2], c["volume"])
    for name in conditions:
        e = grid_error.get(name)
        if e is not None:
            c = references[name, 1]
        for level in args.levels:
            z = references[name, level]
            x = z["x"][1:].reshape(-1, 10)
            fluxes = support(controls, head, x)
            for stop in args.cut:
                n = stop // 2
                t = z["indices"][: n + 1]
                ref = z["y"][t]
                w = weights(z["rho"], z["volume"][t])
                common = dict(case=name, partition=regime(name), level=level, end=stop, n=n)
                if e is not None:
                    peak = e[c["t"] <= stop].max(axis=1)
                    common.update(pass_all=bool(peak.max() < 0.01), mesh_peak=float(peak.max()))
                    if level == 2:
                        primary = c["indices"][: n + 1]
                        grid_gap = accuracy(c["y"][primary], ref, w, config)
                        differences.append(
                            dict(
                                **common,
                                peak_at=float(c["t"][peak.argmax()]),
                                peak_output=float(e[primary].max()),
                                **grid_gap,
                            )
                        )
                else:
                    common.update(pass_all=None, mesh_peak=None)
                for model, flux in fluxes.items():
                    q = z["flux"][1 : n + 1].reshape(-1, 3)
                    direct.append(dict(**common, model=model, **local_scores(q, flux[: len(q)], scale)))
                for (case, model, rule), v in forecasts.items():
                    if name != case:
                        continue
                    record = dict(**common, model=model, rule=rule, complete=v is not None)
                    if v is not None:
                        pred = v[: n + 1]
                        if model != "power":
                            np.testing.assert_allclose(pred[0], ref[0], atol=1e-10, rtol=1e-11)
                        record.update(accuracy(pred, ref, w, config))
                        baselines = {
                            "current": ("control", "boundary"),
                            "circular": ("control", "jprofile"),
                        }.get(case, ("control",))
                        for baseline in baselines:
                            other = forecasts.get((baseline, model, rule))
                            if baseline == case or other is None:
                                continue
                            old = references[baseline, level]
                            gt = old["y"][old["indices"][: n + 1]]
                            pair = common.copy()
                            if baseline in grid_error:
                                btime = references[baseline, 1]["t"]
                                other_peak = grid_error[baseline][btime <= stop].max()
                                pair["mesh_peak"] = max(pair["mesh_peak"], float(other_peak))
                                pair["pass_all"] = pair["mesh_peak"] < 0.01
                            response_rows.append(
                                dict(
                                    **pair,
                                    model=model,
                                    rule=rule,
                                    baseline=baseline,
                                    **response(pred, other[: n + 1], ref, gt, w),
                                )
                            )
                    per_method.append(record)
    tables = {}
    for key, records in (
        ("grid", differences),
        ("forecast", per_method),
        ("change", response_rows),
        ("flux", direct),
    ):
        if records:
            fp = args.dest / (key + ".csv")
            dense_table(fp, records)
            tables[key] = sha(fp)
            print(key, len(records), flush=True)
    write(
        args.dest / "proof.json",
        dict(
            code=sha(Path(__file__)),
            end=args.end,
            cut=args.cut,
            scenarios=conditions,
            levels=args.levels,
            physical={f"{k}-{n}": s["profiles"] for (k, n), s in sources.items()},
            snapshots=snapshots,
            head=locked["sha256"],
            forecasts={str(i): sha(k / "complete.json") for i, k in enumerate(args.forecasts)},
            scales=scale.tolist(),
            tables=tables,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "weights", "base", "input", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--include", nargs="+", choices=("main", "extra"))
    cli.add_argument("--levels", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    cli.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    cli.add_argument("--end", choices=TIMES[1:], type=int, required=True)
    cli.add_argument("--cut", nargs="+", type=int, required=True)
    cli.add_argument("--forecasts", nargs="+", type=Path, required=True)
    args = cli.parse_args()
    require(
        2 in args.levels and all(t in TIMES[1:] and t <= args.end for t in args.cut), "Out of range"
    )
    output(args.dest)
    score(args)
