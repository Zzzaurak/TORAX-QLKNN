"""Include simple controls and a separate post-test group in the offline viewer.

All scores are recovered from saved arrays. Only the optional exploratory group
uses the follow-up and continuation folders. The primary groups retain their
original validation selections.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
from multistep.files import EX, REF, load_arrays, read, sha, verify_inputs
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import SEED, TEST, TRAIN, require

from .audit import decompose
from .inspector import gather, render, series
from .schemes import SCHEMES

CONTROL = {
    "warm.B": "短预热 B 配方",
    "warm.local": "短预热通量配方",
    "longfit.fine_q1_e24": "细解 24 遍",
    "longfit.paired_q1_e24": "混合 24 遍",
}
VARIANTS = {
    "plain2": "常规 2 步",
    "focus2": "强化 2 步",
    "focus8": "强化 8 步",
    "fast8": "强化 8 步高学习率",
}
POINT = {
    "chosen": "两组中选出",
    "fine": "细解组内选",
    "paired": "混合组内选",
    "fine_end": "细解 192 遍移动平均",
    "paired_end": "混合 192 遍移动平均",
}


def mean_controls(data, scheme, key, label, runs, digest, *, update=None, val_te=None, val_score=None):
    """Append a complete three-power comparison using the original metric order."""
    group = data["groups"][scheme]
    require(set(runs) == set(TEST), "Missing comparison power")
    require(all(row["key"] != key for row in group["records"]), "Duplicate label")
    raw = []
    for mw in TEST:
        case = runs[mw]
        require(case.power == mw, "Comparison power mismatch")
        grid, truth = reference(mw)
        for k, value in grid.items():
            np.testing.assert_array_equal(getattr(case, k), value)
        np.testing.assert_array_equal(case.reference, truth)
        cross_check(case)
        raw.append({**case.score()[0], **decompose(case)[0]})
    sets = {str(mw): series(runs[mw]) for mw in TEST}
    require(
        group["sets"].setdefault(digest, sets) == sets, "Shared identifier has different predictions"
    )
    row = {
        k: float(np.mean([r[k] for r in raw])) if k in raw[0] else None
        for k in data["groups"]["resolved"]["records"][0]
    }
    row.update(key=key, id=digest, complete=3, update=update, val_te=val_te, val_score=val_score)
    group["records"].append(row)
    data["labels"][key] = label


def linear_profiles():
    """At each physical time, linearly extrapolate or interpolate two training trajectories."""
    rule = EX / "checks/training_windows.json"
    files = {p: REF / f"{p}MW/reference_2s.npz" for p in TRAIN}
    verify_inputs([rule, *files.values()])
    scales = np.array(read(rule)["scales"])
    profiles = {}
    for p, f in files.items():
        v = load_arrays(f)
        profiles[p] = np.stack([v[k] for k in FIELDS], axis=-1)
    result = {}
    for p in TEST:
        a, b = (18, 20) if p < 20 else (20, 22)
        y = profiles[a] + (p - a) / (b - a) * (profiles[b] - profiles[a])
        grid, truth = reference(p)
        result[p] = Profiles(power=p, **grid, scales=scales, prediction=y, reference=truth)
    return result


def original_controls(root, data):
    base = root / "control10"
    dst = base / "test"
    controls = read(base / "lock.json")["models"]
    config = read(dst / "setup.json")
    proof = read(dst / "done.json")
    require(
        config["controls"] == sha(base / "lock.json")
        and config["catalog"] == sha(root / "catalog.json")
        and proof["scores"] == sha(dst / "by_power.csv")
        and proof["setup"] == sha(dst / "setup.json"),
        "Wrong 10D comparison",
    )
    with (dst / "by_power.csv").open() as h:
        results = {(r["scheme"], r["model"], int(r["power"])): r for r in csv.DictReader(h)}
    scales = np.array(read(EX / "checks/training_windows.json")["scales"])
    for scheme in ("main", "resolved"):
        for name, label in CONTROL.items():
            digest = controls[name]["checkpoint"]
            cases = {}
            for mw in TEST:
                path = dst / scheme / f"{name}_{mw}.npz"
                record = read(path.with_suffix(".json"))
                require(
                    record["hash"] == sha(path)
                    and record["checkpoint"] == digest
                    and record["complete"],
                    "Changed 10D prediction",
                )
                grid, y = reference(mw)
                runs = load_arrays(path)
                case = Profiles(
                    power=mw, **grid, scales=scales, prediction=runs["prediction"], reference=y
                )
                row = results[scheme, name, mw]
                np.testing.assert_allclose(case.score()[0]["te_keV"], float(row["te_keV"]), rtol=1e-11)
                cases[mw] = case
            mean_controls(
                data,
                scheme,
                "matched10." + name,
                "同标签 10D / " + label,
                cases,
                digest,
                update=int(row["updates"]),
            )


def sealed_cases(folder, digest, binding=None):
    out = {}
    for mw in TEST:
        path = folder / f"{digest}_{mw}.npz"
        r = read(path.with_suffix(".json"))
        require(
            r["model"] == digest and r["path"] == sha(path) and r["complete"] and r["end_s"] == 80,
            "Incomplete or unbound secondary prediction",
        )
        if binding:
            require(r[binding[0]] == binding[1], "Wrong secondary selection")
        out[mw] = Profiles.from_arrays(load_arrays(path))
    return out


def exploration(root, data):
    scheme = "explore"
    original = read(root / "catalog.json")["entries"]
    uid = original["resolved.guarded"]["snapshot"]["sha256"]
    data["groups"][scheme] = {"records": [], "sets": {}, "failed": []}
    res = next(r for r in data["groups"]["resolved"]["records"] if r["key"] == "resolved.guarded")
    data["groups"][scheme]["records"].append(res)
    data["groups"][scheme]["sets"][uid] = data["groups"]["resolved"]["sets"][uid]
    post = root / "post_test"
    done = read(post / "done.json")
    lock = read(post / "lock.json")
    require(
        done["exploratory"]
        and done["lock"] == sha(post / "lock.json")
        and lock["design"] == sha(post / "design.json")
        and done["scores"] == sha(post / "summary.csv")
        and read(post / "design.json")["catalog"] == sha(root / "catalog.json"),
        "Invalid post-test lock",
    )
    with (post / "summary.csv").open() as h:
        for r in csv.DictReader(h):
            seed, method, rule = r["seed"], r["method"], r["rule"]
            is_first = int(seed) == SEED
            key = f"{seed}.{method}.{rule}"
            if is_first:
                chosen = original[f"resolved.{method}." + ("score" if rule == "fixed" else rule)]
                base = root / "test/resolved"
            else:
                chosen = lock["records"][key]
                base = post / "profiles"
            digest = chosen["snapshot"]["sha256"]
            require(
                r["weight"] == digest and int(r["update"]) == chosen["update"],
                "Mismatched follow-up model",
            )
            cases = sealed_cases(base, digest, None if is_first else ("lock", done["lock"]))
            tag = {"fixed": "固定次数", "score": "综合选模", "te": "温度选模"}[rule]
            label = f"复验 / 强化 {method[-1]} 步 · {tag} · {seed}"
            mean_controls(
                data,
                scheme,
                "post." + key,
                label,
                cases,
                digest,
                update=chosen["update"],
                val_te=float(r["val_te"]),
            )
    extended = root / "extended"
    joint = extended / "joint"
    test = extended / "test"
    config = read(test / "setup.json")
    lock = read(joint / "lock.json")
    require(
        config["catalog"] == sha(root / "catalog.json")
        and config["lock"] == sha(joint / "lock.json")
        and lock["design"] == sha(joint / "design.json")
        and read(test / "done.json")["setup"] == sha(test / "setup.json"),
        "Wrong extension lock",
    )
    winner = lock["winner"]["arm"]
    for name, entry in lock["entries"].items():
        digest = entry["snapshot"]["sha256"]
        cases = sealed_cases(test, digest, ("setup", sha(test / "setup.json")))
        if name.startswith("point."):
            label = "延长预热 / " + POINT[name.split(".")[1]]
        elif name == "average":
            label = "追加 / 三份入选权重的参数平均"
        else:
            strategy, seed = name.split(".")
            flag = "入选" if strategy == winner else "追加"
            label = f"{flag} / {VARIANTS[strategy]} · {seed}"
        mean_controls(
            data,
            scheme,
            "continued." + name,
            label,
            cases,
            digest,
            update=entry["updates"],
            val_te=entry["validation"]["te_keV"],
            val_score=entry["validation"]["score"],
        )
    data["focusModel"] = f"continued.{winner}.{SEED}"


def full_training(root, data, horizon, review=None):
    """Retain step-matched controls and label all full-training data as exploratory."""
    folder = horizon / "fit"
    result = horizon / "test"
    lock = read(folder / "lock.json")
    cfg = read(result / "setup.json")
    proof = read(result / "done.json")
    forecast = {
        "horizon": {"0": 0.03125, "2": 2.0},
        "resolved": SCHEMES["resolved"][0],
        "sharper": SCHEMES["sharper"][0],
    }
    require(
        cfg["lock"] == sha(folder / "lock.json")
        and cfg["baseline"] == sha(root / "catalog.json")
        and cfg["dt"] == forecast
        and proof["setup"] == sha(result / "setup.json")
        and proof["by_power"] == sha(result / "by_power.csv")
        and lock["design"] == sha(folder / "design.json")
        and not proof["incomplete"],
        "Wrong full-training experiment",
    )
    data["groups"]["horizon"] = {"records": [], "sets": {}, "failed": []}
    chosen = str(lock["choice"])
    data["fullModel"] = "full.u" + chosen
    for key in sorted(lock["entries"], key=int):
        record = lock["entries"][key]
        uid = record["snapshot"]["sha256"]
        require(uid == sha(folder / record["snapshot"]["file"]), "Wrong full-training weight")
        title = "两步起点 · 未追加训练" if key == "0" else f"整轨迹 · 第 {key} 次更新"
        if key == chosen:
            title += " · 19 MW 入选"
        tag = "full.u" + key
        for scheme, target in (("horizon", "horizon"), ("resolved", "explore"), ("sharper", "sharper")):
            if key == "0" and target != "horizon":
                continue
            cases = {}
            for mw in TEST:
                path = result / f"{scheme}_{key}_{mw}.npz"
                marker = path.with_suffix(".json")
                z = read(marker)
                require(
                    sha(marker) == proof["files"][marker.name]
                    and z["complete"]
                    and z["end_s"] == 80
                    and z["power"] == mw
                    and z["scheme"] == scheme
                    and z["checkpoint"] == uid
                    and z["setup"] == proof["setup"]
                    and z["profiles"] == sha(path),
                    "Unverified full-training prediction",
                )
                cases[mw] = Profiles.from_arrays(load_arrays(path))
            scores = record["metrics"] if target == "horizon" else {}
            mean_controls(
                data,
                target,
                tag,
                title,
                cases,
                uid,
                update=int(key),
                val_te=scores.get("te_keV"),
                val_score=scores.get("score"),
            )
    if review:
        add_integrator_controls(data, review)
    mean_controls(
        data,
        "horizon",
        "analytic.power",
        "功率线性预测 · 不调用 TORAX",
        linear_profiles(),
        "power-control",
    )


def add_integrator_controls(data, review):
    """Optional CPU replays, including a direct check of the first-step caps."""
    dt = {"0": 0.03125, "2": 2.0}
    legacy = read(review / "legacy/setup.json")
    for key, uid in legacy["checkpoints"].items():
        name = "legacy." + key
        cases = {}
        for mw in TEST:
            p = review / "horizon" / f"{name}_horizon_{mw}.npz"
            stamp = read(p.with_suffix(".json"))
            ref = stamp["binding"]
            require(
                ref["weights"] == uid
                and ref["dt"] == dt
                and ref["power"] == mw
                and stamp["sha256"] == sha(p),
                "Unbound 10D integrator replay",
            )
            cases[mw] = Profiles.from_arrays(load_arrays(p))
        mean_controls(data, "horizon", name, data["labels"][name], cases, uid)
    for label, title in [("first", "顺序 1"), ("average", "三份参数平均")]:
        src = review / "launch" / label
        info = read(src / "settings.json")
        proof = read(src / "done.json")
        require(
            sha(src / "settings.json") == proof["settings"] and not proof["failed"],
            "Startup sweep settings changed",
        )
        for n, scheme in [(32, "sharper"), (64, "horizon")]:
            cases = {}
            for mw in TEST:
                p = src / f"case_{mw}_{n}.npz"
                meta = p.with_suffix(".json")
                z = read(meta)
                require(
                    z["complete"]
                    and z["hash"] == sha(p)
                    and proof["files"][meta.name] == sha(meta)
                    and z["n"] == n
                    and z["mw"] == mw
                    and z["settings"] == proof["settings"],
                    "Changed startup cap check",
                )
                cases[mw] = Profiles.from_arrays(load_arrays(p))
            mean_controls(
                data,
                scheme,
                "caps." + label,
                "八步探索 / " + title,
                cases,
                info["checkpoint"],
                update=100,
            )


def assemble(root, prior=None, replay_dir=None, *, horizon=None, review=None):
    data = gather(root, SCHEMES, prior, replay_dir)
    data.update(
        firstScheme="resolved",
        labels={
            "legacy.previous": "上轮 10D · 8 步残差",
            "legacy.published": "原项目 10D · 2 步纯多步",
        },
    )
    original_controls(root, data)
    exploration(root, data)
    if horizon is not None:
        full_training(root, data, horizon, review)
    simple = linear_profiles()
    for scheme in ("main", "resolved", "explore"):
        mean_controls(
            data, scheme, "analytic.power", "功率线性预测 · 不调用 TORAX", simple, "power-control"
        )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--legacy-replays", type=Path)
    cli.add_argument("--horizon", type=Path, help="Separate 80 s fine-tuning run")
    cli.add_argument("--review", type=Path, help="Supplementary CPU controls for the 80 s experiment")
    args = cli.parse_args()
    render(
        args.dest,
        assemble(args.root, args.prior, args.legacy_replays, horizon=args.horizon, review=args.review),
    )
