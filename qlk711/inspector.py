"""One self-contained offline profile viewer. Test data are processed only after the 19 MW locks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
from multistep.files import EX, load_arrays, read, sha, verify_inputs, writer
from multistep.metrics import UNITS, Profiles, volume_weights
from multistep.protocol import TEST, require

from .audit import checked, decompose
from .schemes import SCHEMES


def series(pr: Profiles):
    delta = (pr.prediction[1:] - pr.reference[1:]) / UNITS
    errors = np.sqrt(np.sum(volume_weights(pr.rho, pr.volume_m3)[1:, :, None] * delta**2, axis=1))
    return dict(
        p=(pr.prediction[1:] / UNITS).round(9).tolist(),
        t=np.column_stack((errors, pr.score()[1])).tolist(),
        m=pr.score()[0],
    )


def render(path, data):
    src = Path(__file__).with_name("inspector.html").read_text(encoding="utf-8")
    token = "__EXPERIMENT_DATA__"
    require(src.count(token) == 1, "Bad template")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    with writer(path) as h:
        h.write(src.replace(token, encoded).encode())


def validation(root):
    from .catalog import check_validation, validation_reference, warm_records

    target = validation_reference()
    truth = (target["reference"][1:] / UNITS).round(9).tolist()
    group = dict(records=[], sets={}, failed=[])
    labels = {}
    data = dict(
        validation=True,
        groups={"main": group},
        labels=labels,
        powers={"19": dict(rho=target["rho"].tolist(), truth=truth)},
        defaultModel="warm.B",
    )

    def add(name, row, folder, label=None):
        if not row["complete"]:
            return
        path = folder / (row["name"] + "_val.npz" if "epoch" in row else f"val_{row['update']:03}.npz")
        pair = Profiles(prediction=load_arrays(path)["prediction"], **target)
        cross_check(pair)
        digest = row["snapshot"]["sha256"]
        view = {"19": series(pair)}
        require(group["sets"].setdefault(digest, view) == view, "Repeated validation trajectory differs")
        group["records"].append(
            dict(
                key=name,
                id=digest,
                update=row.get("updates", row.get("update")),
                **pair.score()[0],
                **decompose(pair)[0],
            )
        )
        if label:
            labels[name] = label

    warm = warm_records(root, target)
    for key, row in warm.items():
        add("warm." + key, row, root / "warm")
    for name in sorted(read(root / "warm/lock.json")["history"]):
        if name == "official":
            continue
        row = check_validation(root / "warm", name, target)
        add(
            "fit." + name,
            row,
            root / "warm",
            f"逐点 · 学习率 {row['lr']:.0e} / 电子热通量 ×{row['focus']} / 第 {row['epoch']} 遍",
        )
    for path in sorted((root / "matrix").glob("*/result.json")):
        r = read(path)
        for i, hash_value in r["validation"].items():
            f = f"val_{int(i):03}"
            require(hash_value == sha(path.parent / (f + ".json")), "Invalid candidate binding")
            v = check_validation(path.parent, f, target)
            if int(i) and v["complete"]:
                add("matrix." + path.parent.name + ".u" + i, v, path.parent)
    return data


def legacy_predictions(prior):
    base = EX / "validation/reselect128_ADYL01/retest"
    prefixes = {
        "legacy.published": base / "profiles_point_multi",
        "legacy.point10": base / "profiles_point",
    }
    if prior is not None:
        prefixes["legacy.previous"] = prior / "predictions/residual"
    cases = {}
    source = EX / "checks/training_windows.json"
    verify_inputs([source])
    scale = np.asarray(read(source)["scales"])
    for name, prefix in prefixes.items():
        for p in TEST:
            file = Path(f"{prefix}_{p}.npz")
            grid, truth = reference(p)
            if name == "legacy.previous":
                receipt = file.with_suffix(".json")
                info = read(receipt)
                require(
                    sha(receipt) == read(prefix.parent / "completed.json")[file.stem]
                    and info["profiles"] == sha(file)
                    and info["key"]["lock"] == sha(prior / "lock.json")
                    and info["key"]["power"] == p,
                    "Changed prior model or forecast",
                )
                pr = Profiles.from_arrays(load_arrays(file))
                np.testing.assert_allclose(pr.score()[0]["score"], info["score"], rtol=1e-11)
            else:
                verify_inputs([file])
                pr = Profiles(p, **grid, scales=scale, **load_arrays(file))
            np.testing.assert_array_equal(truth, pr.reference)
            np.testing.assert_array_equal(scale, pr.scales)
            for k, v in grid.items():
                np.testing.assert_array_equal(v, getattr(pr, k))
            cross_check(pr)
            cases[name, p] = pr
    return cases


def archived_comparisons(root, scheme, prior, replay_dir):
    if scheme == "main":
        return legacy_predictions(prior)
    if replay_dir is None:
        return {}
    info = read(replay_dir / "done.json")
    setup = read(replay_dir / "setup.json")
    require(
        info["settings"] == sha(replay_dir / "setup.json")
        and info["scores"] == sha(replay_dir / "by_power.csv")
        and setup["catalog"] == sha(root / "catalog.json")
        and setup["powers"] == list(TEST),
        "Unverified 10D comparisons",
    )
    if scheme not in setup["schemes"]:
        return {}
    require(setup["schemes"][scheme] == list(SCHEMES[scheme]), "Wrong 10D scheme")
    results = {}
    for model, digest in setup["checkpoints"].items():
        for power in TEST:
            path = replay_dir / scheme / f"{model}_{power}.npz"
            receipt = read(path.with_suffix(".json"))
            require(
                receipt["checkpoint"] == digest and receipt["hash"] == sha(path) and receipt["complete"],
                "Incorrect 10D CPU replay",
            )
            pr = Profiles.from_arrays(load_arrays(path))
            grid, truth = reference(power)
            np.testing.assert_array_equal(pr.reference, truth)
            np.testing.assert_array_equal(pr.scales, read(EX / "checks/training_windows.json")["scales"])
            for k, v in grid.items():
                np.testing.assert_array_equal(getattr(pr, k), v)
            require(pr.power == power, "10D power mismatch")
            cross_check(pr)
            results["legacy." + model, power] = pr
    return results


def gather(root, schemes, prior=None, replay_dir=None):
    cat = read(root / "catalog.json")
    data = dict(
        groups={}, powers={}, choices=cat["choices"], startup=cat["startup"], resolved=cat["resolved"]
    )
    for scheme in schemes:
        report = root / "report" / scheme
        require(
            sha(report / "summary.csv") == read(report / "verified.json")["csv"]["summary.csv"],
            "Changed table",
        )
        with (report / "summary.csv").open() as h:
            rows = list(csv.DictReader(h))
        records, vals, failed = checked(root, scheme)
        sets = {}
        table = []
        for row in rows:
            k = row["name"]
            if row["complete"] != "3":
                continue
            if k.startswith("ensemble."):
                digest = k
                _, length, rule = k.split(".")
                for mw in TEST:
                    pair = Profiles.from_arrays(load_arrays(report / f"{k}_{mw}.npz"))
                    a, b = [vals[f"matrix.{key}{length}.{rule}", mw][0] for key in ("single", "multi")]
                    np.testing.assert_array_equal(a.ensemble(b).prediction, pair.prediction)
                    vals[k, mw] = (pair,)
            else:
                digest = records[k]["snapshot"]["sha256"]
            if digest not in sets:
                cases = {}
                for mw in TEST:
                    pr = vals[k, mw][0]
                    native = {
                        "rho": pr.rho.tolist(),
                        "truth": (pr.reference[1:] / UNITS).round(9).tolist(),
                    }
                    require(data["powers"].setdefault(str(mw), native) == native, "Reference changed")
                    cases[str(mw)] = series(pr)
                sets[digest] = cases
            table.append(
                dict(
                    key=k,
                    id=digest,
                    **{
                        key: (None if not value else float(value))
                        for key, value in row.items()
                        if key != "name"
                    },
                )
            )
        legacy = archived_comparisons(root, scheme, prior, replay_dir)
        if legacy:
            for name in sorted({k for k, _ in legacy}):
                sets[name] = {str(mw): series(legacy[name, mw]) for mw in TEST}
                stats = [
                    dict(**legacy[name, mw].score()[0], **decompose(legacy[name, mw])[0]) for mw in TEST
                ]
                avg = {k: float(np.mean([m[k] for m in stats])) for k in stats[0]}
                result = {k: avg.get(k) for k in table[0]}
                result.update(key=name, id=name, complete=3)
                table.append(result)
        data["groups"][scheme] = dict(records=table, sets=sets, failed=failed)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--schemes", nargs="+", choices=list(SCHEMES), default=list(SCHEMES))
    parser.add_argument("--prior", type=Path, help="Include the previous structure-128 experiment")
    parser.add_argument(
        "--legacy-replays", type=Path, help="Add 10D trajectories at matching solver settings"
    )
    parser.add_argument(
        "--validation", action="store_true", help="Warm and base policy candidates on 19 MW only"
    )
    args = parser.parse_args()
    render(
        args.dest,
        validation(args.root)
        if args.validation
        else gather(args.root, args.schemes, args.prior, args.legacy_replays),
    )
