"""Repeat the 20 MW control scans on fixed binary inputs, rank counts and schedules."""

from __future__ import annotations

import argparse
import atexit
import csv
import pickle
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import require

from . import replay_scheduling as schedule
from .probe_fortran import fluxes
from .revisit import compare

SAMPLES = tuple(range(0, 17, 2))
FLAGGED = {0, 4, 6, 8, 16}
RANKS = (6, 12)
DOC = ROOT / "four/RANK_REPEAT.zh-CN.md"


def blocks(ranks):
    require(ranks in RANKS, "Unexpected rank count")
    for i, (label, times) in enumerate(
        (("first", SAMPLES), ("reverse", SAMPLES[::-1]), ("second", SAMPLES))
    ):
        order = schedule.MODES[:: 1 if (i + RANKS.index(ranks)) % 2 == 0 else -1]
        for mode in order:
            yield label, mode, times


def scans(run, driver):
    orig = run / "revised/control-1"
    other = run / "revisit/control-1"
    start = read(orig / "setup.json")
    done = read(other / "done.json")
    validated = read(other / "setup.json")
    require(
        start["driver"] == validated["driver"] == driver
        and start["case"] == "control"
        and start["level"] == 1
        and start["cpu"] == 6,
        "Different input simulation",
    )
    require(
        done["setup"] == sha(other / "setup.json")
        and done["summary"] == sha(other / "scans.csv")
        and validated["original"] == sha(orig / "setup.json")
        and done["count"] == 41,
        "Invalid prior replay",
    )
    with (other / "scans.csv").open(encoding="utf8", newline="") as fp:
        records = list(csv.DictReader(fp))
    require(
        [int(v["time_s"]) for v in records] == list(range(80, -1, -2))
        and {int(v["time_s"]) for v in records if v["flagged"] == "True"} == FLAGGED,
        "Changed selection evidence",
    )
    source = {}
    for row in records:
        t = int(row["time_s"])
        if t not in SAMPLES:
            continue
        require(
            int(row["ranks"]) == 6
            and int(row["level"]) == 1
            and row["case"] == "control",
            "Wrong input group",
        )
        files = []
        for root, key, check in [
            (orig, "source_id", "original"),
            (other, "repeat_id", "replica"),
        ]:
            p = root / "spectra" / f"call{int(row[key]):05d}.npz"
            require(sha(p) == row[check], "Different source scan")
            files.append(load_arrays(p))
        a, b = files
        fields = set(a) - {"mode", "elapsed", "efi_GB", "efe_GB", "pfe_GB"}
        require(len(fields) == 20 and set(a) == set(b), "Incorrect scan fields")
        for k in fields:
            np.testing.assert_array_equal(a[k], b[k])
        x, y = fluxes(a), fluxes(b)
        require(
            compare(x, y)["flagged"] == (t in FLAGGED), "Changed source classification"
        )
        source[t] = ({k: a[k][7:24].copy() for k in fields}, x, y)
    return source, sha(other / "done.json")


def measured(engine, worker, plan, mode, inventory, t):
    cls = engine.rg.qrun.QuaLiKizRun
    generate = cls.generate_input
    before = {
        k: (worker.root / p).stat().st_mtime_ns
        for k, p in schedule.FIELDS.items()
        if (worker.root / p).exists()
    }

    def prepare(instance, *args, **kwargs):
        result = generate(instance, *args, **kwargs)
        digests = schedule.fingerprint(worker.root)
        expected = inventory.setdefault(str(t), digests)
        require(digests == expected, "Prepared input drift")
        schedule.schedule(worker.root, expected, mode)
        return result

    with patch.object(cls, "generate_input", prepare):
        y = worker.evaluate(plan, maxruns=1)
    require(
        worker.mode == 1
        and schedule.fingerprint(worker.root)
        == schedule.permitted(inventory[str(t)], mode),
        "Invalid contour or binary drift",
    )
    f = np.stack((y["efi_GB"][:, 0], y["efe_GB"], y["pfe_GB"]))
    return {"flux": f, **schedule.spectra(worker.root, before)}


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from recheck_fluxes import get_plan_builder
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    args.power = 20
    args.cores = max(RANKS)
    args.recorded_transport = args.recorded_flux = args.use_archived = False
    require_mpi(args.cores)
    driver = sha(args.build / "qlk_repeat")
    sources, stamp = scans(args.runs, driver)
    archive = REF / "20MW/torax_states_2s.pkl"
    verify_inputs([archive])
    root = output(args.dest)
    with (
        exclusive(root),
        TemporaryDirectory(dir=root) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        config = prepare_driver(Path(tmp), args, archive.parent)
        import advance_series as engine

        builder = get_plan_builder(engine, config)
        with archive.open("rb") as fp:
            first = pickle.load(fp)["states"][0]
        require(float(first.t) == 0.0, "Wrong control state")
        template = builder(first)
        require(set(template["scan_dict"]) == set(sources[0][0]), "Wrong TORAX fields")
        for k, v in template["scan_dict"].items():
            np.testing.assert_allclose(
                v[7:24], sources[0][0][k], rtol=1.0e-8, atol=1.0e-9, err_msg=k
            )
        inputs = {
            "archive": sha(archive),
            "source": stamp,
            "binary": driver,
            "code": sha(Path(__file__)),
            "plan": sha(DOC),
            "schedule": sha(Path(schedule.__file__)),
            "ranks": list(RANKS),
            "times": list(SAMPLES),
        }
        seal(root / "setup.json", inputs)
        inventory = {}
        results = {}
        for t, (_, original, replica) in sources.items():
            results[f"old_{t}"] = original
            results[f"again_{t}"] = replica
        counters = {}
        for ranks in RANKS:
            for label, mode, times in blocks(ranks):
                trial = f"n{ranks}_{label}_{mode}"
                ledger = root / (trial + ".json")
                data = root / (trial + ".npz")
                if not ledger.exists():
                    worker = engine.Worker(ranks)
                    z = {}
                    stats = []
                    print("START", trial, flush=True)
                    try:
                        for t in times:
                            values, old, other = sources[t]
                            plan = deepcopy(template)
                            for k, v in values.items():
                                plan["scan_dict"][k] = v.copy()
                            out = measured(engine, worker, plan, mode, inventory, t)
                            for name, item in out.items():
                                z[f"{trial}_{t}_{name}"] = item
                            left, right = (
                                compare(old, out["flux"]),
                                compare(other, out["flux"]),
                            )
                            stats.append(
                                [t, worker.elapsed, worker.output.count(b"maxM")]
                            )
                            print(
                                "DONE",
                                trial,
                                t,
                                left["exact"],
                                right["exact"],
                                left["max_rel"],
                                flush=True,
                            )
                    finally:
                        atexit.unregister(worker.close)
                        worker.close()
                    save_arrays(data, **z)
                    seal(
                        ledger,
                        {
                            "setup": sha(root / "setup.json"),
                            "files": inventory,
                            "observations": stats,
                            "values": sha(data),
                        },
                    )
                v = read(ledger)
                if not inventory:
                    inventory = v["files"]
                require(
                    v["setup"] == sha(root / "setup.json")
                    and sha(data) == v["values"]
                    and v["files"] == inventory
                    and [x[0] for x in v["observations"]] == list(times),
                    "Invalid rank experiment",
                )
                results.update(load_arrays(data))
                counters[trial] = v["observations"]
        save_arrays(root / "comparisons.npz", **results)
        seal(
            root / "done.json",
            {
                "arrays": sha(root / "comparisons.npz"),
                "setup": sha(root / "setup.json"),
                "inputs": {
                    m: {k: schedule.permitted(z, m) for k, z in inventory.items()}
                    for m in schedule.MODES
                },
                "timings": counters,
            },
        )
        print(
            "COMPLETE",
            len(counters),
            "series",
            sum(map(len, counters.values())),
            "calls",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "build", "dest"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
