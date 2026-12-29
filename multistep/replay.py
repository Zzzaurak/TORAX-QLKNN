"""Post-selection CPU diagnostics using the release's original per-interval advance_to."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .archive import cross_check
from .files import (
    HERE,
    REF,
    exclusive,
    load_arrays,
    method_dir,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
)
from .metrics import Profiles, pooled
from .protocol import EVAL_CAP, FIRST, FULL, TEST, TIMES, require
from .report import checked_predictions
from .runtime import isolated
from .selection import lock, snapshot

SCHEMES = {"nominal": (2.0, 1e-5), "half-step": (1.0, 1e-5), "tighter": (2.0, 1e-6)}


def make_step(original, scheme: str):
    """Change one numerical setting at a time, leaving times and inputs fixed."""
    j = original.j
    cfg = read(Path(original.q.TORAX_PATH).parent / "baseline.json")
    dt, tol = SCHEMES[scheme]
    cfg["time_step_calculator"]["dt"] = dt
    cfg["solver"].update(residual_tol=tol, residual_coarse_tol=tol)
    step = j.experimental.make_step_fn(j.torax.ToraxConfig.from_dict(cfg))

    @original.jax.jit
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


def replay(original, segment, params, ref) -> tuple[np.ndarray, dict]:
    power = np.float64(ref["power_MW"])
    state, post = ref["states"][0], ref["posts"][0]
    require(float(state.t) == 0.0, "Expected the initial pair")
    values = [np.asarray(original.j.get_profiles(state))]
    history = []
    start = perf_counter()
    for goal in TIMES[1:]:
        (state, post), raw = segment(params, power, state, post, np.float64(goal))
        t, n, ok, dts, code, y = original.jax.device_get(raw)
        dt = dts[: int(n)]
        valid = bool(
            ok
            and int(code) == 0
            and 1 <= n <= EVAL_CAP
            and abs(t - goal) < 1e-8
            and np.isfinite(y).all()
            and y.min() > 0
            and (dt > 0).all()
            and abs(dt.sum() - 2) < 1e-8
        )
        history.append(
            dict(
                goal=int(goal),
                accepted=int(n),
                ok=valid,
                code=int(code),
                dt=[float(h) if np.isfinite(h) else None for h in dt],
            )
        )
        if not valid:
            break
        values.append(y)
    return np.stack(values), dict(steps=history, complete=len(values) == 41, seconds=perf_counter() - start)


def run(out: Path, scheme: str, extend: bool) -> None:
    methods = FULL if extend else FIRST
    stage = "full" if extend else "first"
    records = lock(out, extend, verify_only=True)["records"]
    verified = checked_predictions(out, extend, records)
    folder = output(out / "cpu" / scheme)
    with isolated(folder, "cpu") as (original, _, env):
        step = make_step(original, scheme)
        dt, tol = SCHEMES[scheme]
        seal(
            folder / "config.json",
            dict(
                env=env,
                source=sha(HERE / "replay.py"),
                dt=dt,
                tolerance=tol,
                binding=sha(out / "binding.json"),
                cap=EVAL_CAP,
            ),
        )
        rows = []
        for power in TEST:
            src = REF / f"{power}MW/torax_states_2s.pkl"
            verify_inputs([src])
            ref = original.j.load_reference(src)
            require(ref["power_MW"] == power, "Wrong CPU replay reference")
            profiles = {}
            for m in methods:
                key = m.name
                fixed = records[key]["selected"]
                target = verified[key, power][0]
                path = folder / f"{key}_{power}.npz"
                meta = path.with_suffix(".json")
                if meta.exists():
                    raw = read(meta)
                    require(
                        raw["snapshot"] == fixed["snapshot"] and sha(path) == raw["sha256"],
                        "CPU replay checkpoint or file changed",
                    )
                    run_data = Profiles.from_arrays(load_arrays(path))
                    np.testing.assert_array_equal(run_data.reference, target.reference)
                else:
                    params = original.load_params(snapshot(method_dir(out, m), fixed))
                    require(
                        original.verify_params(params) == fixed["snapshot"]["tree"],
                        "Changed selected weights",
                    )
                    pred, raw = replay(original, step, params, ref)
                    if not raw["complete"]:
                        write(folder / f"failed_{key}_{power}.json", raw)
                        raise ArithmeticError(f"Incomplete CPU replay for {key}, {power} MW, {scheme}")
                    run_data = replace(target, prediction=pred)
                    cross_check(run_data)
                    save_arrays(path, **run_data.arrays())
                    write(meta, dict(raw, snapshot=fixed["snapshot"], sha256=sha(path)))
                profiles[key] = run_data
                print(scheme, key, power, run_data.score()[0]["score"], raw["seconds"], flush=True)
            for k in (2, 4, 8) if extend else (2,):
                a, b = f"single{k}", f"multi{k}"
                profiles[f"ensemble{k}"] = profiles[a].ensemble(profiles[b])
            for key, run_data in profiles.items():
                if key.startswith("ensemble"):
                    a, b = f"single{key[-1]}", f"multi{key[-1]}"
                    primary = verified[a, power][0].ensemble(verified[b, power][0])
                else:
                    primary = verified[key, power][0]
                gap = run_data.prediction - primary.prediction
                rows.append(
                    dict(
                        method=key,
                        power=power,
                        **run_data.score()[0],
                        primary=primary.score()[0]["score"],
                        max_scaled_gap=float(np.max(np.abs(gap) / primary.scales)),
                        same_profiles=bool(
                            np.allclose(run_data.prediction, primary.prediction, rtol=1e-7, atol=1e-9)
                        ),
                    )
                )
    table(folder / f"by_power_{stage}.csv", rows)
    summary = []
    for name in dict.fromkeys(row["method"] for row in rows):
        subset = [row for row in rows if row["method"] == name]
        summary.append(
            dict(
                method=name,
                **pooled(subset),
                primary=float(np.mean([r["primary"] for r in subset])),
                max_scaled_gap=max(r["max_scaled_gap"] for r in subset),
                close_cases=sum(r["same_profiles"] for r in subset),
            )
        )
    table(folder / f"summary_{stage}.csv", summary)
    if scheme == "nominal":
        require(
            all(r["same_profiles"] for r in rows), "Some CPU profiles outside original comparison tolerances"
        )
    print("COMPLETE", scheme, stage, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scheme", choices=SCHEMES, default="nominal")
    parser.add_argument("--extend", action="store_true")
    args = parser.parse_args()
    out = output(args.directory)
    with exclusive(out):
        run(out, args.scheme, args.extend)


if __name__ == "__main__":
    main()
