"""Cross-platform CPU replay via the release segment code or unmodified TORAX.

Run --engine release and --engine stock as separate Python processes.
The third mode (--engine resolution) evaluates the previously trained sampling
controls with the same unmodified solver. No scores enter the catalog.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from multistep.archive import cross_check
from multistep.files import (
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
)
from multistep.metrics import Profiles, pooled
from multistep.protocol import EVAL_CAP, TEST, require
from multistep.replay import replay
from multistep.solver import host_reference

from .audit import checked, decompose
from .config import configuration
from .network import load
from .physics import session
from .schemes import DIAG_KEYS, SCHEMES
from .stock import export_plain, make_step, solve


def make_segment(original, scheme):
    j = original.j
    step = j.experimental.make_step_fn(configuration(*SCHEMES[scheme]))
    step.runtime_params_provider(0.0)

    @jax.jit
    def segment(params, power, state, post, target):
        provider = j.power_provider(step.runtime_params_provider, params, power)
        new, out, n, ok, dts = j.advance_to(step, provider, state, post, target, max_steps=EVAL_CAP)
        return (new, out), (
            new.t,
            n,
            ok,
            dts,
            new.solver_numeric_outputs.solver_error_state,
            j.get_profiles(new),
        )

    return segment


def release(root, folder, scheme, unique, runs):
    with session(folder, "cpu") as (o, net, env):
        seal(folder / "runtime.json", env)
        segment = make_segment(o, scheme)
        for mw in TEST:
            src = REF / f"{mw}MW/torax_states_2s.pkl"
            verify_inputs([src])
            ref = host_reference(o.j, src)
            require(ref["power_MW"] == mw, "Wrong power")
            for digest, (key, entry) in unique.items():
                if (key, mw) not in runs:
                    continue
                path = folder / f"{digest}_{mw}.npz"
                if path.with_suffix(".json").is_file():
                    continue
                p = load(root / entry["directory"], entry["snapshot"])
                y, info = replay(o, segment, p, ref)
                if not info["complete"]:
                    write(folder / f"failed_{digest}_{mw}.json", info)
                    raise ArithmeticError(f"Replay incomplete for {key}, {mw} MW")
                pr = replace(runs[key, mw][0], prediction=y)
                store(path, key, digest, pr, [s["dt"] for s in info["steps"]], info["seconds"])


def store(path, key, digest, pair, dts, seconds):
    cross_check(pair)
    save_arrays(path, **pair.arrays())
    write(
        path.with_suffix(".json"),
        dict(name=key, digest=digest, power=pair.power, dts=dts, seconds=seconds, hash=sha(path)),
    )
    print("CPU", key, pair.power, pair.score()[0]["te_keV"], round(seconds, 3), flush=True)


def native(root, folder, scheme, unique, runs, resolutions):
    dt, tol = SCHEMES[scheme]
    for digest, (key, entry) in unique.items():
        path = folder / f"{digest}.qlknn"
        src = resolutions if resolutions else root / entry["directory"]
        export_plain(src, entry["snapshot"], path)
        advance = make_step(path, dt, tol)
        for mw in TEST:
            if not resolutions and (key, mw) not in runs:
                continue
            output_path = folder / f"{digest}_{mw}.npz"
            if output_path.with_suffix(".json").is_file():
                continue
            start = perf_counter()
            pair, steps = solve(advance, mw, 2.0)
            store(output_path, key, digest, pair, steps, perf_counter() - start)


def sampling(root, folder):
    done = read(folder / "done.json")
    cfg = read(folder / "design.json")
    require(
        done["design"] == sha(folder / "design.json")
        and done["scores"] == sha(folder / "scores.csv")
        and cfg["snapshot"] == read(root / "catalog.json")["entries"]["warm.B"]["snapshot"],
        "Wrong sampling control",
    )
    out = {}
    for k, digest in done["models"].items():
        r = read(folder / (k + ".json"))["snapshot"]
        require(digest == r["sha256"] == sha(folder / r["file"]), "Unbound control")
        out[k] = dict(snapshot=r)
    return out


def compare(primary, check, initial, dts):
    np.testing.assert_array_equal(primary.reference, check.reference)
    for field in ("t_s", "rho", "volume_m3", "scales"):
        np.testing.assert_array_equal(getattr(primary, field), getattr(check, field))
    delta = abs(check.prediction - primary.prediction)
    agree = np.allclose(primary.prediction, check.prediction, rtol=1e-7, atol=1e-9)
    return dict(
        gpu=primary.score()[0]["score"],
        gpu_te_keV=primary.score()[0]["te_keV"],
        max_scaled_gap=float((delta / primary.scales).max()),
        max_te_gap=float(delta[:, :, 1].max()),
        close=bool(agree),
        same_steps=bool(
            len(dts) == len(initial)
            and all(
                len(a) == len(b) and np.allclose(a, b, rtol=1e-10, atol=1e-12)
                for a, b in zip(dts, initial, strict=True)
            )
        ),
    )


def run(root, folder, engine, scheme, control=None):
    registry, forecasts, failed = checked(root, scheme)
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Use the CPU in double precision")
    if engine == "stock":
        registry = {
            name: registry[name]
            for name in DIAG_KEYS
            if name in registry and registry[name]["snapshot"]["variant"] == "mlp"
        }
    if engine == "resolution":
        registry = sampling(root, control)
    by_sha = {}
    for name, r in registry.items():
        by_sha.setdefault(r["snapshot"]["sha256"], (name, r))
    cfg = dict(
        scheme=scheme,
        parameters=SCHEMES[scheme],
        engine=engine,
        input_sha=sha(root / "test" / scheme / "done.json"),
        catalog=sha(root / "catalog.json"),
        source=sha(Path(__file__)),
        stock=sha(Path(__file__).with_name("stock.py")),
        models={k: m[0] for k, m in by_sha.items()},
        failed=failed,
    )
    seal(folder / "setup.json", cfg)
    if engine == "release":
        release(root, folder, scheme, by_sha, forecasts)
    else:
        native(root, folder, scheme, by_sha, forecasts, control)
    rows, summary = [], []
    for key, item in registry.items():
        start = len(rows)
        digest = item["snapshot"]["sha256"]
        for mw in TEST:
            if control is None and (key, mw) not in forecasts:
                continue
            path = folder / f"{digest}_{mw}.npz"
            meta = read(path.with_suffix(".json"))
            data = Profiles.from_arrays(load_arrays(path))
            require(
                meta["digest"] == digest
                and meta["hash"] == sha(path)
                and data.power == meta["power"] == mw,
                "Broken CPU replay binding",
            )
            dts = meta["dts"]
            require(
                len(dts) == 40
                and all(len(h) > 0 and min(h) > 0 and abs(sum(h) - 2) < 1e-8 for h in dts),
                "Bad CPU steps",
            )
            name = key if control is None else "warm.B"
            ref = forecasts[name, mw][0]
            other = registry[name] if not control else read(root / "catalog.json")["entries"][name]
            uid = other["snapshot"]["sha256"]
            native_steps = read(root / "test" / scheme / f"{uid}_{mw}.json")["steps"]
            cross_check(data)
            row = dict(
                name=key,
                power=mw,
                **data.score()[0],
                **decompose(data)[0],
                seconds=meta["seconds"],
                internal=sum(map(len, dts)),
                first=len(dts[0]),
                **compare(ref, data, [z["dt"] for z in native_steps], dts),
            )
            rows.append(row)
        group = rows[start:]
        if len(group) == len(TEST):
            summary.append(
                dict(
                    name=key,
                    **pooled(group),
                    max_scaled_gap=max(r["max_scaled_gap"] for r in group),
                    max_te_gap=max(r["max_te_gap"] for r in group),
                    same_steps=sum(r["same_steps"] for r in group),
                    close=sum(r["close"] for r in group),
                )
            )
    table(folder / "summary.csv", summary)
    table(folder / "by_power.csv", rows)
    comparisons = [r for r in rows if not control or r["name"] == "repeat"]
    proof = dict(
        models=len(by_sha),
        rows=len(rows),
        close=sum(r["close"] for r in comparisons),
        compared=len(comparisons),
        max_gap=max(r["max_scaled_gap"] for r in comparisons),
        setup=sha(folder / "setup.json"),
        summary=sha(folder / "summary.csv"),
        full=sha(folder / "by_power.csv"),
    )
    write(folder / "proof.json", proof)
    print("CPU CHECK", engine, scheme, proof, flush=True)
    require(proof["close"] == proof["compared"], "CPU / GPU mismatch - inspect by_power.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--engine", choices=["stock", "resolution", "release"], default="release")
    cli.add_argument("--scheme", choices=tuple(SCHEMES), default="main")
    cli.add_argument("--resolution", type=Path)
    args = cli.parse_args()
    if (args.engine == "resolution") != (args.resolution is not None):
        cli.error("Only --engine resolution requires the sampling control folder --resolution")
    work = output(args.out / args.engine / args.scheme)
    with exclusive(work):
        run(args.root.resolve(), work, args.engine, args.scheme, args.resolution)
