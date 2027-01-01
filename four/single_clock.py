"""Paired startup and tail caps, every forecast run by one unmodified TORAX solver."""

from __future__ import annotations

import argparse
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
from multistep.protocol import TIMES, require

from . import native_profile as native
from .fixed_grid import check
from .freeze import dense_table
from .integrators import Scheme, controller
from .startup_shape import check as startup
from .steps import score

STARTS = (64, 128)
LATER = {"two": 2.0, "one": 1.0, "half": 0.5, "quarter": 0.25}


def plan(model, base, env):
    cfg, target = native.inputs(model, list(native.POWERS), list(native.STEPS))
    receipt = read(base / "done.json")
    sig = sha(base / "setup.json")
    require(
        read(base / "setup.json") == {**cfg, "env": env}
        and env["x64"]
        and receipt["setup"] == sig
        and receipt["scores"] == sha(base / "scores.csv")
        and len(receipt["files"]) == 12
        and receipt["failed"] == 0,
        "Different model, backend or reference",
    )
    return {
        "inputs": cfg,
        "env": env,
        "counts": list(STARTS),
        "later": LATER,
        "code": sha(Path(__file__)),
        "check": sha(ROOT / "four/fixed_grid.py"),
        "protocol": sha(ROOT / "four/SINGLE_CLOCK.zh-CN.md"),
        "control": sha(base / "done.json"),
    }, target


def reference(base, mw, n):
    fp = base / f"{mw}_{n}.json"
    row = read(fp)
    meta = read(base / "done.json")
    data = fp.with_suffix(".npz")
    require(
        meta["files"][fp.name] == sha(fp)
        and row["setup"] == meta["setup"] == sha(base / "setup.json")
        and row["complete"]
        and (row["power"], row["nominal"]) == (mw, n)
        and row["data"] == sha(data),
        "Wrong control",
    )
    z = load_arrays(data)
    startup(z, native.STEPS[n])
    return z, sha(fp)


def verify(before, after, key):
    np.testing.assert_allclose(
        after["internal_t"][after["targets"]], TIMES, atol=1e-8, rtol=0
    )
    np.testing.assert_array_equal(
        after["internal_state"][0], before["internal_state"][0]
    )
    return check(before, after, LATER[key])


def trajectory(dest, sig, mw, n, key, before, prior, advance=None):
    name = f"{mw}_{n}_{key}"
    fp = dest / (name + ".json")
    data = fp.with_suffix(".npz")
    bound = {"power": mw, "nominal": n, "cap": key, "setup": sig, "prior": prior}
    if not fp.exists():
        require(advance is not None, "Missing forecast")
        if key == "one":
            seal(fp, {**bound, "complete": True, "reuse": prior})
        else:
            tick = perf_counter()
            try:
                z = advance(Scheme("fixed", 2 / n, LATER[key]))
            except (ValueError, ArithmeticError) as exc:
                seal(fp, {**bound, "complete": False, "error": str(exc)})
            else:
                seconds = perf_counter() - tick
                verify(before, z, key)
                save_arrays(data, **z)
                seal(
                    fp,
                    {**bound, "complete": True, "seconds": seconds, "data": sha(data)},
                )
    item = read(fp)
    require(all(item[k] == v for k, v in bound.items()), "Wrong model or scheme")
    if key == "one":
        require(
            item["complete"] and item["reuse"] == prior and not data.exists(),
            "Expected control",
        )
        z = before
    elif item["complete"]:
        require(item["data"] == sha(data) and item["seconds"] > 0, "Forecast modified")
        z = load_arrays(data)
    if item["complete"]:
        item.update(startup_gap=verify(before, z, key), **score(mw, z))
    return fp, item


def run(model, base, dest, backend):
    env = native.device(backend)
    spec, cfg = plan(model, base, env)
    from qlk711.stock import make_step

    seal(dest / "setup.json", spec)
    sig = sha(dest / "setup.json")
    step = make_step(model, 2.0, spec["inputs"]["tolerance"])
    weight = np.asarray(cfg["weight"])
    scale = np.asarray(cfg["scales"])
    files = {}
    rows = []
    for mw in native.POWERS:
        initial, forward = native.start(step, mw, backend)

        def solve(scheme, first=initial, one=forward):
            return controller(first, one, scheme, weight, scale)

        for n in STARTS:
            before, prior = reference(base, mw, n)
            np.testing.assert_array_equal(initial.profiles, before["internal_state"][0])
            for key in LATER:
                fp, item = trajectory(dest, sig, mw, n, key, before, prior, solve)
                rows.append(item)
                files[fp.name] = sha(fp)
                print(
                    "INDEPENDENT",
                    mw,
                    n,
                    key,
                    item.get("te_keV"),
                    item.get("error", ""),
                    flush=True,
                )
    require(plan(model, base, env)[0] == spec, "Inputs changed while running")
    dense_table(dest / "scores.csv", rows)
    failures = sum(not item["complete"] for item in rows)
    seal(
        dest / "done.json",
        {
            "setup": sig,
            "scores": sha(dest / "scores.csv"),
            "failed": failures,
            "files": files,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "base", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()
    folder = output(args.dest)
    with exclusive(folder):
        run(args.model.resolve(), args.base.resolve(), folder, args.backend)
