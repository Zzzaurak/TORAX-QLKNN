"""Held-out evaluation after an independent replay of the validation-only lock."""

from __future__ import annotations

from time import time

import numpy as np

from .archive import cross_check, reference
from .files import (
    HERE,
    REF,
    load_arrays,
    method_dir,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
    write,
)
from .fit import Experiment
from .metrics import Profiles
from .protocol import EXTRA, FIRST, TEST, require
from .selection import lock, snapshot
from .solver import host_reference


def evaluate(exp: Experiment, extend: bool) -> None:
    out = exp.out
    stage = "full" if extend else "first"
    choices = lock(out, extend, verify_only=True)["records"]
    methods = EXTRA if extend else FIRST
    s = exp.solver
    lock_hash = sha(out / f"lock_{stage}.json")
    folder = out / "predictions"
    folder.mkdir(exist_ok=True)
    receipt = dict(lock=lock_hash, source=sha(HERE / "evaluate.py"), binding=exp.binding)
    seal(folder / f"bound_{stage}.json", receipt)
    models = {}
    # Compile on validation data and require deterministic re-scoring of
    # each selected model before opening the first held-out reference.
    for m in methods:
        for key in ("selected", "matched"):
            item = choices[m.name][key]
            if item is None:
                continue
            name = m.name if key == "selected" else f"{m.name}_240"
            if key == "matched" and item["update"] == choices[m.name]["selected"]["update"]:
                continue
            path = snapshot(method_dir(out, m), item)
            params = s.original.load_params(path)
            require(s.original.verify_params(params) == item["snapshot"]["tree"], "Wrong checkpoint")
            info, _, _ = s.predict(params, s.validation)
            if key == "selected":
                require(info["complete"], "Locked validation failed to replay")
                np.testing.assert_allclose(info["score"], item["score"], rtol=1e-10, atol=1e-13)
            write(folder / f"validation_{name}.json", dict(info, update=item["update"], **receipt))
            models[name] = (params, item)
            print("REPLAY", name, item["update"], info["score"], flush=True)
    records = {}
    for power in TEST:
        restart = REF / f"{power}MW/torax_states_2s.pkl"
        verify_inputs([restart])
        ref = host_reference(s.joint, restart)
        require(ref["power_MW"] == power, "Wrong held-out power")
        grid, truth = reference(power)
        for name, (params, item) in models.items():
            stem = f"{name}_{power}"
            path, meta = folder / f"{stem}.npz", folder / f"{stem}.json"
            key = dict(
                receipt, restart=sha(restart), method=name, snapshot=item["snapshot"], update=item["update"]
            )
            if meta.is_file():
                previous = read(meta)
                require(previous["key"] == key and previous["profiles"] == sha(path), "Prediction changed")
                run = Profiles.from_arrays(load_arrays(path))
                np.testing.assert_array_equal(run.reference, truth)
                cross_check(run)
            else:
                start = time()
                info, pred, target = s.predict(params, ref)
                if not info["complete"]:
                    write(folder / f"{stem}_failure.json", dict(info, key=key))
                    raise ArithmeticError(f"Incomplete evaluation {stem}")
                np.testing.assert_array_equal(target, truth)
                run = Profiles(power, **grid, scales=np.asarray(s.scale), prediction=pred, reference=target)
                trace = cross_check(run)
                np.testing.assert_allclose(trace.mean(), info["score"], rtol=1e-12, atol=1e-14)
                save_arrays(path, **run.arrays())
                write(meta, dict(info, key=key, profiles=sha(path), started=start))
                print("TEST", name, power, info["score"], f"{info['seconds']:.3f}s", flush=True)
            records[stem] = sha(meta)
    seal(folder / f"completed_{stage}.json", dict(receipt, records=records))
    print("INFERENCE COMPLETE", stage, len(records), flush=True)
