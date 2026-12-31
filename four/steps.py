"""Adaptive time-step evaluation with the untouched TORAX package and a frozen native 7_11 file."""

from __future__ import annotations

import argparse
import pickle
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    EX,
    REF,
    ROOT,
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
from multistep.protocol import TEST, TIMES, VAL, require

from .integrators import SCHEMES, State, controller, work
from .metrics import FIELDS, dense, detail, original

FAMILIES = ("fixed", "speed", "double")
BUDGETS = (120, 300, 800)
ANCHORS = ("default", "resolved", "sharper", "short", "half", "fine", "tail", "dense")


def select(items, budgets=BUDGETS):
    require(all(v["power"] == VAL for v in items), "Selection is validation only")
    out = []
    for cap in budgets:
        for family in FAMILIES:
            valid = [v for v in items if v["family"] == family and v["complete"] and v["calls"] <= cap]
            if not valid:
                continue
            for field in ("score", "te_keV", "ne_1e19_m3", "dense_te"):
                hit = min(valid, key=lambda q: (q[field], q["calls"], q["name"]))
                out.append(
                    dict(
                        budget=cap,
                        metric=field,
                        family=family,
                        choice=hit["name"],
                        value=hit[field],
                        calls=hit["calls"],
                    )
                )
    return out


def create_step(weights: Path):
    import jax
    import jax.numpy as jnp

    from qlk711.stock import make_step

    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "Use CPU float64")
    step = make_step(weights, 2.0, 1.0e-5)

    def wrap(pair):
        state, _ = pair
        x = state.core_profiles.kinetic
        values = np.stack((x.T_i.value, x.T_e.value, x.n_e.value), axis=-1)
        stats = state.solver_numeric_outputs
        return State(
            pair,
            float(state.t),
            values,
            int(stats.inner_solver_iterations),
            int(stats.outer_solver_iterations),
        )

    def start(mw):
        fp = REF / f"{mw}MW/torax_states_2s.pkl"
        verify_inputs([fp])
        with fp.open("rb") as h:
            source = pickle.load(h)
        require(
            source["verified"] and source["complete"] and source["power_MW"] == mw, "Bad initial state"
        )
        state = wrap(jax.tree.map(jnp.asarray, (source["states"][0], source["posts"][0])))

        def advance(old, upper):
            s, p, bad = step(*old.pair, np.float64(mw), upper)
            if bool(bad) or int(s.solver_numeric_outputs.solver_error_state) != 0:
                raise ArithmeticError(f"Failed TORAX step at {old.t} with cap {upper}")
            return wrap((s, p))

        return state, advance

    return start


def score(mw, data):
    pr = original(mw, data["internal_state"][data["targets"]])
    fp = REF / f"{mw}MW/fine_all_steps.npz"
    verify_inputs([fp])
    z = load_arrays(fp)
    fine = np.stack([z[k] for k in FIELDS], axis=-1)
    density = dense(
        data["internal_t"], data["internal_state"], z["t_s"], fine, z["rho"], z["volume_m3"]
    )
    np.testing.assert_array_equal(fine[np.searchsorted(z["t_s"], TIMES)], pr.reference)
    return dict(**work(data), **detail(pr), **density)


def cases(start, dest, powers, rules, binding):
    fp = EX / "checks/training_windows.json"
    verify_inputs([fp])
    cfg = read(fp)
    w, s = np.array(cfg["weight"]), np.array(cfg["scales"])
    stats = []
    for mw in powers:
        state, advance = start(mw)
        probe = advance(state, np.float64(0.125))
        require(probe.t > 0, "Failed warming up the JIT")
        for name in rules:
            scheme = SCHEMES[name]
            file = dest / f"{name}_{mw}.npz"
            stamp = file.with_suffix(".json")
            if not stamp.exists():
                t = perf_counter()
                try:
                    raw = controller(state, advance, scheme, w, s)
                except (ArithmeticError, ValueError) as err:
                    write(
                        stamp,
                        dict(
                            name=name,
                            family=scheme.family,
                            power=mw,
                            complete=False,
                            reason=str(err),
                            binding=binding,
                        ),
                    )
                else:
                    seconds = perf_counter() - t
                    save_arrays(file, **raw)
                    fields = score(mw, raw)
                    write(
                        stamp,
                        dict(
                            name=name,
                            family=scheme.family,
                            power=mw,
                            complete=True,
                            seconds=seconds,
                            binding=binding,
                            data=sha(file),
                            **fields,
                        ),
                    )
            v = read(stamp)
            require(
                v["binding"] == binding and v["name"] == name and v["power"] == mw,
                "Different controller or power",
            )
            if v["complete"]:
                require(v["data"] == sha(file), "Changed array")
            print(
                "CONTROL",
                mw,
                name,
                v.get("calls"),
                v.get("score"),
                v.get("te_keV"),
                v.get("ne_1e19_m3"),
                v.get("reason", ""),
                flush=True,
            )
            stats.append(v)
    cols = list(dict.fromkeys(k for v in stats for k in v))
    table(dest / "cost.csv", [{k: v.get(k) for k in cols} for v in stats])
    return stats


def run(model, base, stage, all_test):
    dest = output(base / stage)
    config = dict(
        model=sha(model),
        schemes={k: asdict(v) for k, v in SCHEMES.items()},
        budgets=BUDGETS,
        sources={
            name: sha(ROOT / name)
            for name in ("four/steps.py", "four/integrators.py", "four/metrics.py", "qlk711/stock.py")
        },
        diagnostic="Training scales only for the controller. Reference used after each complete forecast.",
    )
    seal(base / "setup.json", config)
    setup = sha(base / "setup.json")
    start = create_step(model)
    if stage == "validation":
        records = cases(start, dest, (VAL,), list(SCHEMES), setup)
        selections = select(records)
        table(dest / "choices.csv", selections)
        keys = sorted(set(ANCHORS) | {v["choice"] for v in selections})
        seal(
            dest / "lock.json",
            dict(
                cost=sha(dest / "cost.csv"),
                choices=sha(dest / "choices.csv"),
                setup=setup,
                keys=keys,
                by_case={r["name"]: sha(dest / f"{r['name']}_19.json") for r in records},
            ),
        )
    else:
        v = base / "validation"
        lock = read(v / "lock.json")
        require(
            lock["setup"] == setup
            and lock["choices"] == sha(v / "choices.csv")
            and lock["cost"] == sha(v / "cost.csv"),
            "Controller selection changed",
        )
        binding = sha(v / "lock.json")
        keys = list(SCHEMES) if all_test else lock["keys"]
        seal(dest / "setup.json", dict(keys=keys, lock=binding))
        records = cases(start, dest, TEST, keys, binding)
        seal(
            dest / "done.json",
            dict(
                cost=sha(dest / "cost.csv"),
                setup=sha(dest / "setup.json"),
                lock=binding,
                failed=[(r["power"], r["name"]) for r in records if not r["complete"]],
                by_case={
                    f"{r['name']}_{r['power']}": sha(dest / f"{r['name']}_{r['power']}.json")
                    for r in records
                },
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("stage", choices=("validation", "test"))
    cli.add_argument(
        "--all-test",
        action="store_true",
        help="Include predeclared diagnostic thresholds in addition to choices",
    )
    args = cli.parse_args()
    base = output(args.dest)
    with exclusive(base):
        run(args.model.resolve(), base, args.stage, args.all_test)
