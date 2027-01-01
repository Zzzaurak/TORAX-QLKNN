"""Export approved original-power predictions for a self-contained validation and metric audit."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from shutil import copyfile

import numpy as np

from multistep.files import (
    EX,
    REF,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.metrics import FIELDS
from multistep.protocol import CANDIDATES, TEST, TIMES, VAL, require

from .audit_outcomes import METRICS, audit
from .design import SAMPLERS, SEEDS, STRATEGIES, Arm
from .evaluate import requests, row_key
from .freeze import read_lock, snapshot

POWERS = (VAL, *TEST)


def geometry(dest):
    scale = EX / "checks/training_windows.json"
    paths = [REF / f"{m}MW/reference_2s.npz" for m in POWERS]
    verify_inputs([scale, *paths])
    data = [load_arrays(fp) for fp in paths]
    for v in data:
        np.testing.assert_array_equal(v["t_s"], TIMES)
    ref = np.stack([np.stack([v[k] for k in FIELDS], axis=-1) for v in data])
    save_arrays(
        dest / "geometry.npz",
        power=np.array(POWERS),
        reference=ref,
        fields=np.array(FIELDS),
        time_s=TIMES,
        scales=np.array(read(scale)["scales"]),
        rho=np.stack([v["rho"] for v in data]),
        volume_m3=np.stack([v["volume_m3"] for v in data]),
    )
    return dict(zip(POWERS, ref, strict=True))


def sample(header, seed, power, stem, proof, ref, key):
    path = stem.with_suffix(".json")
    rec = read(path)
    f = stem.with_suffix(".npz")
    require(
        sha(path) == proof
        and rec["power"] == power
        and rec["complete"]
        and rec["end_s"] == 80
        and rec[key] == sha(f),
        "Incomplete forecast",
    )
    p = load_arrays(f)
    np.testing.assert_array_equal(p["reference"], ref[power])
    a, b, u = header
    row = dict(
        sampler=a,
        strategy=b,
        update=u,
        seed=seed,
        power=power,
        source=proof,
        **{k: rec["metrics"][k] for k in METRICS},
    )
    return row, p["prediction"]


def validate(base, lock, ref):
    for a, b, s in product(SAMPLERS, STRATEGIES, SEEDS):
        arm = Arm(a, b, s)
        root = base / "train" / arm.label
        end = read(root / "done.json")
        require(
            lock["runs"][arm.label] == sha(root / "done.json")
            and end["config"] == sha(root / "config.json"),
            "Training record",
        )
        for n in CANDIDATES:
            stem = root / f"val_{n:03}"
            meta = read(stem.with_suffix(".json"))
            require(
                meta["binding"] == end["config"]
                and meta["update"] == n
                and meta["snapshot"] == snapshot(base, lock, arm, n)[1],
                "Validation binding",
            )
            yield sample(
                (a, b, n), s, VAL, stem, end["records"][stem.name + ".json"], ref, "profiles"
            )


def evaluate(base, lock, complete, ref):
    for key, s in product(requests(lock), SEEDS):
        a, b, n = key
        name = row_key(a, b, n, s)
        folder = base / "evaluation" / name
        model = read(folder / "model.json")
        sig = sha(folder / "model.json")
        end = read(folder / "complete.json")
        require(
            sha(folder / "complete.json") == complete["models"][name]
            and model["binding"] == complete["setup"]
            and end["model"] == sig
            and model["snapshot"] == snapshot(base, lock, Arm(a, b, s), n)[1],
            "Test binding",
        )
        for power in POWERS:
            stem = folder / str(power)
            require(read(stem.with_suffix(".json"))["binding"] == sig, "Rollout binding")
            yield sample(key, s, power, stem, end["records"][str(power)], ref, "data")


def run(base, dest):
    lock, sig = read_lock(base)
    root = base / "evaluation"
    done = read(root / "done.json")
    require(
        sha(root / "setup.json") == done["setup"]
        and read(root / "setup.json")["choices"] == sig
        and not done["failed"],
        "Missing results",
    )
    refs = geometry(dest)
    files = ["geometry.npz", "updates.csv", "audit_outcomes.py", "README.md"]
    for stage, pairs in (
        ("validation", validate(base, lock, refs)),
        ("evaluation", evaluate(base, lock, done, refs)),
    ):
        records, predictions = zip(*pairs, strict=True)
        index = [dict(index=i, **v) for i, v in enumerate(records)]
        table(dest / (stage + ".csv"), index)
        save_arrays(dest / (stage + ".npz"), prediction=np.stack(predictions))
        files.extend([stage + ".csv", stage + ".npz"])
        del index, records, predictions
    copyfile(base / "selection/updates.csv", dest / "updates.csv")
    copyfile(Path(__file__).with_name("audit_outcomes.py"), dest / "audit_outcomes.py")
    copyfile(Path(__file__).with_name("OUTCOMES.zh-CN.md"), dest / "README.md")
    seal(
        dest / "manifest.json",
        dict(
            format=1,
            selection=sig,
            evaluation=sha(root / "done.json"),
            code=sha(Path(__file__)),
            primary=lock["choices"]["primary"],
            reference=lock["choices"]["reference"],
            files={f: sha(dest / f) for f in files},
        ),
    )
    audit(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest))
