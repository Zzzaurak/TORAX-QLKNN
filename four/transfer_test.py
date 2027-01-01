"""Fixed-update external evaluation. There is no search over the expansion results."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, TIMES, VAL, require
from multistep.selection import validate_steps

from .design import BUDGET, CAP, INITIAL, SEEDS
from .evaluate import predict
from .expansion import CELLS, EPOCHS, UPDATES, label, orders
from .features import TRAIN_EXTRA
from .freeze import dense_table
from .metrics import detail, original, pooled


def cold(pre, state):
    return f"{pre.title()}{state.title()}"


def tag(pre, state, seed):
    return cold(pre, state) + str(SEEDS.index(seed))


def check_trajectory(base, pre, state, seed):
    parent = base / "transfer"
    case = parent / label(pre, state, seed)
    group = parent / (pre + "-" + state + ".json")
    details = read(group)
    proof = read(case / "config.json")
    result = read(case / "done.json")
    require(
        details["setup"] == sha(parent / "setup.json")
        and details["test"] == sha(parent / "provider.json")
        and proof["group"] == sha(group)
        and result["config"] == sha(case / "config.json")
        and result["history"] == sha(case / "history.json")
        and result["profiles"] == sha(case / "val.npz")
        and result["power"] == VAL
        and (proof["seed"], proof["pre"], proof["kind"]) == (seed, pre, state),
        "Changed training or validation",
    )
    if pre == "none":
        require(proof["initial"] == INITIAL, "Control warm start")
        if state == "old":
            require(result["replay"]["max_abs"] < 1e-10, "D comparison")
    else:
        src = base / "rewarm" / pre
        init = read(src / f"s{seed}.json")
        require(
            details["rewarm"] == sha(src / "setup.json") == init["setup"]
            and init["snapshot"]["sha256"] == proof["initial"] == sha(src / f"s{seed}.npz")
            and init["updates"] == EPOCHS * UPDATES,
            "Unmatched fine-tuning budget",
        )
    if state == "mix":
        refs = read(parent / "references.json")
        require(
            details["references"] == sha(parent / "references.json")
            and set(refs) == set(TRAIN_EXTRA)
            and all(sha(base / "physical" / (k + "-2.json")) == v for k, v in refs.items()),
            "Bad added data",
        )
    schedule = orders(seed)
    hist = read(case / "history.json")
    require(len(hist) == BUDGET, "Unequal expansion budget")
    for i, r in enumerate(hist):
        mw, t = map(int, schedule["origins"][i])
        j = int(schedule["replaced"][i]) if state == "mix" else -1
        source = TRAIN_EXTRA[j] if j >= 0 else str(mw)
        require(
            (r["step"], r["case"], r["power_slot"], r["t0"]) == (i + 1, source, mw, t),
            "Changed regime draw",
        )
        validate_steps(r["steps"], [t + 2, t + 4], CAP)
    snap = result["snapshot"]
    require(sha(case / snap["file"]) == snap["sha256"], "Expanded model changed")
    return case, result


def freeze(base, dest):
    from .rewarm import verify_pair

    for seed in SEEDS:
        verify_pair(base, seed)
    catalog, verified = {}, {}
    validation = []
    for pre, state in CELLS:
        for seed in SEEDS:
            src, v = check_trajectory(base, pre, state, seed)
            key = tag(pre, state, seed)
            catalog[key] = dict(folder=os.path.relpath(src, dest), snapshot=v["snapshot"])
            verified[key] = sha(src / "done.json")
            r = dict(pre=pre, windows=state, seed=seed, model=key, power=VAL, complete=v["complete"])
            if v["complete"]:
                validate_steps(v["steps"], TIMES[1:], 128)
                z = load_arrays(src / "val.npz")
                r.update(detail(original(VAL, z["prediction"], z["reference"])))
                np.testing.assert_allclose(r["score"], v["score"], rtol=1e-10)
            validation.append(r)
    dense_table(dest / "val.csv", validation)
    seal(dest / "catalog.json", catalog)
    seal(
        dest / "lock.json",
        dict(
            keys=verified,
            snapshots=sha(dest / "catalog.json"),
            validation=sha(dest / "val.csv"),
            update=BUDGET,
            cells=CELLS,
            seeds=SEEDS,
        ),
    )
    return catalog


def run(base, dest, backend):
    catalog = freeze(base, dest)
    if backend == "lock":
        return
    from qlk711.network import load
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    details, scores, means = [], [], []
    with session(dest, backend) as (o, net, env):
        seal(
            dest / "setup.json",
            dict(
                lock=sha(dest / "lock.json"),
                env=env,
                dt=SCHEMES["resolved"][0],
                impl=sha(Path(__file__)),
            ),
        )
        sim = Physics(o, net, SCHEMES["resolved"][0])
        refs = {p: sim.test_reference(p) for p in TEST}
        for pre, which in CELLS:
            groups = []
            for seed in SEEDS:
                model = tag(pre, which, seed)
                m = catalog[model]
                params = load((dest / m["folder"]).resolve(), m["snapshot"])
                source = output(dest / model)
                seal(source / "model.json", dict(signature=sha(dest / "setup.json"), model=m))
                sig = sha(source / "model.json")
                label_info = dict(pre=pre, windows=which, seed=seed, model=model)
                records = []
                for power, ref in refs.items():
                    result, pr = predict(sim, params, ref, source / str(power), sig)
                    details.append(dict(**label_info, **result))
                    if pr is not None:
                        records.append(detail(pr))
                avg = dict(**label_info, complete=len(records) == len(TEST))
                if avg["complete"]:
                    fields = pooled(records)
                    groups.append(fields)
                    avg.update(fields)
                scores.append(avg)
                print("TRANSFER TEST", model, avg.get("te_keV"), avg.get("ne_1e19_m3"), flush=True)
            mean = dict(pre=pre, windows=which, complete=len(groups) == len(SEEDS))
            if mean["complete"]:
                mean.update(pooled(groups))
            means.append(mean)
    for name, rows in (("by_power", details), ("by_seed", scores), ("results", means)):
        dense_table(dest / (name + ".csv"), rows)
    seal(
        dest / "done.json",
        dict(
            setup=sha(dest / "setup.json"),
            totals=len(details),
            failed=sum(not r["complete"] for r in details),
            files={k: sha(dest / (k + ".csv")) for k in ("by_power", "by_seed", "results")},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu", "lock"), default="cpu")
    args = cli.parse_args()
    dest = output(args.base / "transfer_test")
    with exclusive(dest):
        run(args.base.resolve(), dest, args.backend)
