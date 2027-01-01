"""Recompute the conditional 80 s comparisons from all stored restart profiles."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, seal, sha, table
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import TEST, VAL, require

from . import restarts
from .design import SAMPLERS, SEEDS
from .evidence import comparison, rows
from .metrics import original

ROLES = (*SAMPLERS, "primary")
POWERS = (VAL, *TEST)
PATHS = [(0, 2.0, "t0_main")] + [
    (start, cap, f"t{start}_{tag}")
    for start in restarts.STARTS
    for cap, tag in ((2.0, "main"), (0.125, "fine"))
]
FIELDS = (
    "free",
    "reset",
    "previous",
    "cross",
    "free_bias",
    "reset_bias",
    "free_r066",
    "reset_r066",
)


def check_history(history, arrays):
    expected = [(s, cap, t, tag) for s, cap, tag in PATHS for t in range(s + 2, 81, 2)]
    require(set(arrays) == {tag for _, _, tag in PATHS}, "Missing restart path")
    require(
        [(v["start"], v["cap"], v["end"], v["tag"]) for v in history] == expected
        and all(
            (16 if v["cap"] == 0.125 or v["end"] == 2 else 1) <= v["count"] <= restarts.LIMIT
            and v["crashes"] >= 0
            and v["inner"] >= 0
            and v["outer"] >= 0
            for v in history
        ),
        "Invalid order, cap or length",
    )
    for s, _, tag in PATHS:
        z = arrays[tag]
        require(
            z.shape == ((80 - s) // 2, 25, 3) and np.isfinite(z).all() and z.min() > 0,
            "Incomplete or invalid restart",
        )


def components(free, reset, ref, w, i):
    """Stack all paths at their actual output times. Return one row per endpoint and task."""
    e = (free - ref) / UNITS
    b = (reset - ref) / UNITS
    a = e - b

    def avg(x):
        return np.sum(w[:, :, None] * x, axis=1)

    total, now, past = (avg(x * x) for x in (e, b, a))
    cross = 2.0 * avg(a * b)
    np.testing.assert_allclose(total, now + past + cross, atol=1e-14, rtol=1e-11)
    return np.stack(
        [np.sqrt(total), np.sqrt(now), np.sqrt(past), cross, avg(e), avg(b), e[:, i], b[:, i]],
        axis=-1,
    )


def verify_path(dest, key, mw, path, digest, model, setup, evaluated):
    ident = f"{key}_{mw}"
    fp = dest / "paths" / f"{ident}.json"
    r = read(fp)
    data = fp.with_suffix(".npz")
    require(
        sha(fp) == digest
        and r["arrays"] == sha(data)
        and (r["setup"], r["weight"], r["power"]) == (setup, model, mw),
        "Bad restart binding",
    )
    z = load_arrays(data)
    hist = r["history"]
    check_history(hist, z)

    done = read(path / "complete.json")
    pred = path / f"{mw}.npz"
    saved = read(pred.with_suffix(".json"))
    metadata = read(path / "model.json")
    require(
        evaluated["models"][path.name] == sha(path / "complete.json")
        and done["records"][str(mw)] == sha(pred.with_suffix(".json"))
        and done["model"] == saved["binding"] == sha(path / "model.json")
        and metadata["binding"] == evaluated["setup"]
        and metadata["snapshot"]["sha256"] == model
        and saved["complete"]
        and saved["power"] == mw
        and saved["data"] == sha(pred),
        "Different control",
    )
    ref = load_arrays(pred)
    pr = original(mw, ref["prediction"], ref["reference"])
    gap = np.abs((pr.prediction[1:] - z["t0_main"]) / UNITS)
    w = volume_weights(pr.rho, pr.volume_m3)
    end = np.array([v["end"] // 2 for v in hist])
    ts = np.concatenate([z[tag] for _, _, tag in PATHS])
    result = components(
        z["t0_main"][end - 1], ts, pr.reference[end], w[end], np.argmin(abs(pr.rho - 0.66))
    )
    immutable = {"model": key, "mw": mw, "original": saved["data"]}
    for v, scores in zip(hist, result, strict=True):
        values = {"replay_max": gap.max(), "replay_ne": gap[..., 2].max()}
        values.update(
            {
                f"{task}_{field}": value
                for task, vector in zip(restarts.KEYS, scores, strict=True)
                for field, value in zip(FIELDS, vector, strict=True)
            }
        )
        yield dict(**immutable, **v), values


def audit(base):
    dest = base / "tail_new"
    models, paths, lock = restarts.catalog(None, base)
    setup = read(dest / "setup.json")
    proof = read(dest / "done.json")
    control = base / "evaluation"
    evaluated = read(control / "done.json")
    require(
        setup["models"] == {k: v[1]["sha256"] for k, v in models.items()}
        and setup["lock"] == lock == read(control / "setup.json")["choices"]
        and setup["code"] == sha(Path(restarts.__file__))
        and setup["starts"] == list(restarts.STARTS)
        and setup["env"]["backend"] == "cpu"
        and setup["env"]["x64"]
        and proof["setup"] == sha(dest / "setup.json")
        and proof["results"] == sha(dest / "epochs.csv")
        and evaluated["setup"] == sha(control / "setup.json")
        and set(proof["proof"]) == {f"{k}_{p}" for k, p in product(models, POWERS)},
        "Unverified control or replay",
    )
    logged = iter(rows(dest / "epochs.csv"))
    terminal = {}
    source, saved = [], []
    for mw, key in product(POWERS, models):
        for spec, values in verify_path(
            dest,
            key,
            mw,
            paths[key],
            proof["proof"][f"{key}_{mw}"],
            setup["models"][key],
            proof["setup"],
            evaluated,
        ):
            log = next(logged, None)
            require(
                log
                and set(log) == spec.keys() | values.keys()
                and all(str(v) == log[k] for k, v in spec.items()),
                "Missing or reordered endpoints",
            )
            source.append(list(values.values()))
            saved.append([float(log[k]) for k in values])
            if spec["end"] == 80:
                terminal[key, mw, spec["tag"]] = values
    require(
        next(logged, None) is None and len(terminal) == len(models) * len(POWERS) * len(PATHS),
        "Incomplete conditional coverage",
    )
    np.testing.assert_allclose(source, saved, rtol=1e-10, atol=1e-14)
    return terminal, len(source)


def results(terminal):
    totals = []
    effects = []
    names = [f"{k}_{f}" for k in restarts.KEYS for f in FIELDS]
    for mw, (s, cap, tag) in product(("test", *POWERS), PATHS):
        powers = TEST if mw == "test" else (mw,)
        per = {}
        for model in ROLES:
            v = [[terminal[model + str(i), p, tag] for p in powers] for i in range(len(SEEDS))]
            per[model] = {k: np.array([[r[k] for r in g] for g in v]) for k in names}
            terms = per[model]
            numbers = {k: x.mean() for k, x in terms.items()}
            for task in restarts.KEYS:
                for f in ("free", "reset", "previous"):
                    key = f"{task}_{f}"
                    numbers[key + "_mse"] = (terms[key] ** 2).mean()
                numbers[task + "_lower"] = int(
                    (terms[task + "_reset"] < terms[task + "_free"]).sum()
                )
            totals.append(
                dict(role=model, power=mw, start=s, cap=cap, paths=len(powers) * len(v), **numbers)
            )
        for model, ref in [*((r, "A") for r in ROLES[1:]), ("primary", "D")]:
            for task in restarts.KEYS:
                k = task + "_reset"
                pairs = zip(per[model][k].mean(axis=1), per[ref][k].mean(axis=1), strict=True)
                effects.append(
                    dict(
                        role=model,
                        control=ref,
                        power=mw,
                        start=s,
                        cap=cap,
                        task=task,
                        **comparison(list(pairs)),
                    )
                )
    return totals, effects


def run(base, dest):
    terminal, n = audit(base)
    totals, effects = results(terminal)
    peak = max(v["replay_max"] for v in terminal.values())
    table(dest / "terminal.csv", totals)
    table(dest / "paired.csv", effects)
    seal(
        dest / "audit.json",
        {
            "code": sha(Path(__file__)),
            "tail": sha(base / "tail_new/done.json"),
            "main": sha(base / "evaluation/done.json"),
            "replay_max": peak,
            "outputs": n,
            "paths": len(terminal),
            "summary": sha(dest / "terminal.csv"),
            "effects": sha(dest / "paired.csv"),
        },
    )
    print("Verified", n, "outputs", len(terminal), "paths", "maximum deviation", peak)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest))
