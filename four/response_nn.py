"""Frozen average networks responding to two heating ramps from identical incoming states."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.protocol import require

from . import conditional_nn, fit_export, transfer_average
from .features import trusted_pair
from .pooled_grid import pooled
from .power_response import CAPS, CASES, DOC, DRIVES, END, START, changed, check_drive
from .regimes import physical
from .response_ref import context
from .scenario import load_catalog, parameters, prepare, profiles

SOURCES = (
    "response_nn",
    "power_response",
    "conditional_nn",
    "features",
    "scenario",
    "response_ref",
    "local_refine",
)


def models(base, study):
    _, new, _ = fit_export.verified(study)
    records = {**pooled(base), **transfer_average.verified(base), **new}
    names = ("avgA", "avgD", *transfer_average.GROUPS, *fit_export.KEYS)
    require(
        set(records) == set(names) and len(records) == 16, "Expected all paired means"
    )
    return {k: records[k] for k in names}


def setup(case, drive, record, inputs, catalog, env):
    ramp = changed(parameters(case), drive)
    require(physical(parameters(case)) == inputs, "Physical inputs changed")
    return {
        "case": case,
        "drive": drive,
        "state": record["state"],
        "inputs": physical(ramp),
        "caps": list(CAPS),
        "start": START,
        "end": END,
        "protocol": sha(DOC),
        "env": env,
        "models": {k: s for k, (_, s) in catalog.items()},
        "sources": {k: sha(ROOT / "four" / (k + ".py")) for k in SOURCES},
    }


def initialize(joint, src, case, drive, record, first):
    import jax
    import torax

    prepare(case, src)
    cfg = changed(parameters(case), drive)
    step = joint.experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
    table = check_drive(step, drive)
    item = {
        "index": record["index"],
        "name": record["state_file"],
        "sha256": record["state"],
    }
    pair = trusted_pair(src / "blocks", item)
    require(float(pair[0].t) == START, "Wrong incoming time")
    np.testing.assert_array_equal(profiles(pair[0]), first)
    return step, jax.tree.map(jax.numpy.asarray, pair), table


def meta(sig, case, k, cap):
    return {"inputs": sig, "case": case, "model": k, "cap": cap, "start": START}


def name(k, cap):
    return k + "-" + str(CAPS.index(cap)) + ".json"


def check(folder, case, k, cap, sig):
    stamp = folder / name(k, cap)
    row = read(stamp)
    require(
        all(row[t] == q for t, q in meta(sig, case, k, cap).items())
        and row["data"] == sha(stamp.with_suffix(".npz")),
        "Unexpected trajectory",
    )
    conditional_nn.verify(stamp, row)
    return (load_arrays(stamp.with_suffix(".npz")) if row["complete"] else None), sha(
        stamp
    )


def evaluate(base, study, dest, case, drive, backend):
    import jax

    from qlk711.physics import session

    folder = output(dest / "predictions" / (case + "-" + drive))
    reference = base / "revised"
    fine, truth = context(reference, case)
    record = fine["anchors"][START]
    with exclusive(folder), session(folder, backend) as (o, net, env):
        catalogue = models(base, study)
        plan = setup(case, drive, record, fine["setup"]["inputs"], catalogue, env)
        step, pair, settings = initialize(
            o.j, reference / (case + "-2"), case, drive, record, truth["y"][0]
        )
        seal(folder / "setup.json", plan)
        sig = sha(folder / "setup.json")
        solve = conditional_nn.forecast(o.j)
        files = {}
        for (k, p), cap in product(load_catalog(net, catalogue).items(), CAPS):
            fp = folder / name(k, cap)
            if not fp.exists():
                t = perf_counter()
                n, bad, x, r = jax.device_get(
                    solve(step, p, pair, np.float64(END), np.float64(cap))
                )
                elapsed = perf_counter() - t
                n = int(n)
                ok = bool(n and not bad and abs(r[n - 1, 1] - END) < 1.0e-8)
                data = fp.with_suffix(".npz")
                save_arrays(data, y=x[:n], records=r[:n])
                seal(
                    fp,
                    {
                        **meta(sig, case, k, cap),
                        "complete": ok,
                        "bad": bool(bad),
                        "calls": n,
                        "seconds": elapsed,
                        "data": sha(data),
                    },
                )
            z, files[fp.name] = check(folder, case, k, cap, sig)
            print("NN", case, drive, k, cap, len(z["y"]) if z else "failed", flush=True)
        seal(folder / "done.json", {"files": files, "setup": sig, "power": settings})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "study", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--case", choices=CASES, required=True)
    cli.add_argument("--drive", choices=DRIVES, required=True)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    a = cli.parse_args()
    evaluate(
        a.base.resolve(),
        a.study.resolve(),
        a.dest.resolve(),
        a.case,
        a.drive,
        a.backend,
    )
