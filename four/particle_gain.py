"""Exploratory response to damping the historical particle residual, with both endpoints reused."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha, write
from multistep.protocol import TEST, VAL, require

from .design import SEEDS
from .evaluate import predict
from .evidence import comparison
from .freeze import dense_table, read_lock
from .head_results import read_outputs
from .local_head import attached
from .metrics import detail, original, trace
from .recheck_head import METHODS, sources

ORDERS = tuple(str(i) for i in range(len(SEEDS)))
POWERS = (VAL, *TEST)
INTERIOR = (1, 2, 3)


def scale(head, k):
    require(
        k in INTERIOR and float(head["gain"]) == 1.0 and float(head["sigma"]) == 0.04,
        "Wrong starting head or multiplier",
    )
    return {**head, "gain": np.float64(k / 4)}


def inputs(base, i):
    prior = base / "head_check" / i / "prior"
    folder, snap = sources(base, i)["A" + i]
    done = read(prior / "done.json")
    meta = read(prior / "sources.json")
    tag = f"A{i}tail"
    spec = meta["catalog"][tag]
    head = prior / (tag + ".npz")
    require(
        done["setup"] == sha(prior / "setup.json")
        and read(prior / "setup.json")["sources"] == sha(prior / "sources.json")
        and meta["order"] == i
        and spec["kind"] == "tail"
        and spec["backbone"] == snap["sha256"]
        and spec["sha256"] == sha(head)
        and meta["code"] == sha(ROOT / "four/recheck_head.py")
        and meta["definition"] == sha(ROOT / "four/local_head.py"),
        "Broken particle control",
    )
    binding = dict(
        order=i,
        backbone=snap["sha256"],
        head=sha(head),
        prior=sha(prior / "done.json"),
        scales=INTERIOR,
        methods=METHODS,
        code=sha(Path(__file__)),
    )
    return (folder, snap), load_arrays(head), binding


def simulate(base, dest, orders):
    import jax

    from qlk711.network import load
    from qlk711.physics import Physics, session

    with session(dest, "cpu") as (o, net, env), attached(net):
        seal(dest / "setup.json", dict(env=env, code=sha(Path(__file__)), powers=POWERS))
        for i in orders:
            folder = output(dest / i)
            snap, head, record = inputs(base, i)
            seal(folder / "source.json", record)
            sig = sha(folder / "source.json")
            weights = load(*snap)
            models = {k: dict(fixed=weights, head=jax.device_put(scale(head, k))) for k in INTERIOR}
            files = {}
            for method, dt in zip(METHODS, (0.125, 0.03125), strict=True):
                sim = Physics(o, net, dt={"0": dt, "2": 2.0})
                refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
                for k, params in models.items():
                    for mw, ref in refs.items():
                        tag = f"{method}_q{k}_{mw}"
                        meta, _ = predict(sim, params, ref, folder / tag, sig)
                        files[tag] = sha(folder / (tag + ".json"))
                        print("GAIN", i, tag, meta["complete"], meta.get("ne_1e19_m3"), flush=True)
            seal(folder / "done.json", dict(setup=sha(dest / "setup.json"), source=sig, records=files))


def metrics(pr):
    z = detail(pr)
    x = trace(pr)
    stats = {k: z[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3", "score", "ne_76_80", "ne_80")}
    for t in (68, 74, 78):
        stats[f"ne_to_{t}"] = float(np.sqrt(x[: t // 2, 2].mean()))
    return stats


def summary(records):
    by = {(r["method"], r["q"], r["order"], r["power"]): r for r in records}
    require(
        len(by) == len(records) == len(METHODS) * 5 * len(ORDERS) * len(POWERS), "Incomplete gain panel"
    )
    changes = []
    for method in METHODS:
        for group, powers in (("test", TEST), ("val", (VAL,)), *((str(p), (p,)) for p in TEST)):
            for k in range(5):
                batch = [[[by[method, j, i, mw] for mw in powers] for i in ORDERS] for j in (k, 0)]
                valid = all(r["complete"] for frame in batch for seq in frame for r in seq)
                for metric in (
                    "ti_keV",
                    "te_keV",
                    "ne_1e19_m3",
                    "score",
                    "ne_to_68",
                    "ne_to_74",
                    "ne_to_78",
                    "ne_76_80",
                    "ne_80",
                ):
                    row = dict(method=method, subset=group, gain=k / 4, metric=metric, complete=valid)
                    if valid:
                        a, b = np.asarray(
                            [[[r[metric] for r in seq] for seq in frame] for frame in batch]
                        ).mean(axis=2)
                        row.update(comparison(list(zip(a, b, strict=True))))
                    changes.append(row)
    return changes


def report(base, dest):
    lock, digest = read_lock(base)
    read_outputs(base, lock)
    setup = sha(dest / "setup.json")
    require(read(dest / "setup.json")["code"] == sha(Path(__file__)), "Code changed")
    rows = []
    proof = {}
    for i in ORDERS:
        folder = dest / i
        _, _, record = inputs(base, i)
        fp = folder / "done.json"
        proof[i] = sha(fp)
        own = read(fp)
        require(
            own["setup"] == setup
            and own["source"] == sha(folder / "source.json")
            and read(folder / "source.json")
            == {**record, "scales": list(INTERIOR), "methods": list(METHODS)},
            "Stale multiplier series",
        )
        prior = base / "head_check" / i / "prior"
        for k in range(5):
            path = folder if k in INTERIOR else prior
            label = f"q{k}" if k in INTERIOR else f"A{i}" + ("base" if k == 0 else "tail")
            source = read(path / "done.json")
            for method in METHODS:
                for mw in POWERS:
                    tag = f"{method}_{label}_{mw}"
                    log = path / (tag + ".json")
                    meta = read(log)
                    require(
                        sha(log) == source["records"][tag]
                        and meta["data"] == sha(log.with_suffix(".npz"))
                        and meta["binding"] == source["source" if k in INTERIOR else "setup"]
                        and meta["power"] == mw,
                        "Changed prediction",
                    )
                    row = dict(
                        order=i,
                        method=method,
                        q=k,
                        gain=k / 4,
                        power=mw,
                        complete=meta["complete"],
                        seconds=meta["seconds"],
                    )
                    if meta["complete"]:
                        z = load_arrays(log.with_suffix(".npz"))
                        row.update(metrics(original(mw, z["prediction"], z["reference"])))
                    rows.append(row)
    dense_table(dest / "power.csv", rows)
    dense_table(dest / "effects.csv", summary(rows))
    write(
        dest / "release.json",
        dict(lock=digest, order=proof, rows=sha(dest / "power.csv"), effects=sha(dest / "effects.csv")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--order", nargs="+", choices=ORDERS)
    mode.add_argument("--report", action="store_true")
    args = cli.parse_args()
    dest = output(args.base / "particle_gain")
    with exclusive(dest):
        if args.report:
            report(args.base, dest)
        else:
            simulate(args.base, dest, args.order)
