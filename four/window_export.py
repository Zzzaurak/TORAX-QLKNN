"""Export checked numerical arrays for bounded windows and replayed fluxes."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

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
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_windows as audit
from . import conditional as c
from . import conditional_nn as nn
from . import control_window as w
from .probe_fortran import fluxes


def save_series(out, key, trial):
    out[key + "_t"] = trial["t"]
    out[key + "_y"] = trial["y"] / UNITS


def geometry(out, prefix, truth):
    v = truth["volume"]
    np.testing.assert_allclose(v, v[-1] * np.ones_like(v), rtol=1.0e-12, atol=0)
    out[prefix + "volume"] = v[-1]
    out[prefix + "rho"] = truth["rho"]


def checked_table(home, p, expected):
    require(sha(p) == expected, "Changed summary")
    copyfile(p, home / p.name)


def control(run, results, home):
    original = results / "control26"
    proof = read(original / "audit.json")
    require(sha(original / "inputs.json") == proof["inputs"], "Unbound input records")
    inputs = read(original / "inputs.json")
    fine, truth = c.targets(run / "revised", "control", 24)
    require(
        inputs["fine"] == fine["chain"] and inputs["code"] == sha(Path(w.__file__)),
        "Control provenance mismatch",
    )
    for k in [*audit.FILES["control"], "decomposition"]:
        if k in proof["files"]:
            checked_table(home, original / (k + ".csv"), proof["files"][k])
    data = {}
    geometry(data, "", truth)
    save_series(data, "u64-10", truth)
    for key in w.VARIABLE:
        old = w.archive(key)
        require(inputs[key] == old["source"], "Wrong archived reference")
        save_series(data, key, old)
    for name, chi in w.SLOTS:
        key = f"{name}-{chi}"
        p = run / "control26" / key / "receipt.json"
        series, row = w.result(run / "revised", run / "control26", name, chi, fine, truth)
        require(row == read(p) and sha(p) == inputs[key], "Unbound restart")
        if series is not None:
            save_series(data, key, series)
    return data, sha(original / "audit.json")


def forecast(run, results, home):
    original = run / "condition_results"
    source = run / "conditional_nn"
    done = read(original / "done.json")
    require(
        sha(original / "scope.json") == done["scope"]
        and sha(ROOT / "four/conditional_results.py") == done["code"],
        "Changed forecast plan",
    )
    for k in ("profiles", "physical", "means", "controls"):
        checked_table(home, original / (k + ".csv"), done["tables"][k + ".csv"])
    copyfile(results / "tables/restart-changes.csv", home / "restart-changes.csv")
    data = {}
    checks = audit.indexed(home, "physical", "case", "start", "level")
    for case, t in product(audit.CASES, (22, 78)):
        prefix = f"{case}_{t}"
        fine, truth = c.targets(run / "revised", case, t)
        geometry(data, prefix + "_", truth)
        save_series(data, prefix + "_L2", truth)
        for lv in (4, 8, 16):
            item = checks.get((case, str(t), str(lv)))
            if item is not None:
                path = run / "condition_main" / c.key(case, t, lv)
                require(item["done"] == sha(path / "done.json"), "Unbound physical solution")
                trial = c.verify(
                    run / "revised", run / "condition_main", case, t, lv, fine, truth
                )
                if trial is not None:
                    save_series(data, f"{prefix}_L{lv}", trial)
        for group, models in audit.SOURCES.items():
            d = source / group
            meta = read(d / "complete.json")
            require(
                done["groups"][group] == sha(d / "complete.json")
                and meta["starts"][prefix] == sha(d / (prefix + ".json"))
                and read(d / (prefix + ".json"))["state"] == fine["anchors"][t]["state"],
                "Wrong prediction group",
            )
            for model, cap in product(models, audit.CAPS):
                key = nn.label(case, t, model, cap)
                p = d / (key + ".json")
                require(sha(p) == meta["records"][key], "Changed model outcome")
                rec = read(p)
                require(
                    rec["inputs"] == meta["starts"][prefix]
                    and rec["case"] == case
                    and rec["cap"] == cap
                    and rec["start"] == t
                    and rec["model"] == model,
                    "Prediction key mismatch",
                )
                pred = nn.verify(p, rec)
                if pred is not None:
                    data[key] = pred / UNITS
    return data, sha(original / "done.json")


def repeat(run, _results, home):
    original = run / "repeat_results"
    proof = read(original / "proof.json")
    require(proof["code"] == sha(ROOT / "four/revisit_audit.py"), "Changed replica checker")
    checked_table(home, original / "repeat.csv", proof["scans"])
    checked_table(home, original / "by_case.csv", proof["summary"])
    values = []
    for rec in audit.records(home, "repeat"):
        key = rec["case"] + "-" + rec["level"]
        require(
            key in {f"{case}-{lv}" for case, lv in product(audit.ALL, (1, 2))},
            "Unexpected replay",
        )
        require(
            sha(run / "revisit" / key / "done.json") == proof["inputs"][key], "Changed replay"
        )
        pair = []
        for name, tag, sig in (
            ("revised", "source_id", "original"),
            ("revisit", "repeat_id", "replica"),
        ):
            path = run / name / key / "spectra" / f"call{int(rec[tag]):05}.npz"
            require(sha(path) == rec[sig], "Changed spectrum")
            pair.append(fluxes(load_arrays(path)))
        values.append(pair)
    return {"spectra": np.asarray(values)}, sha(original / "proof.json")


def export(part, run, results, dest):
    target = output(dest)
    with exclusive(target), TemporaryDirectory(dir=target) as tmp:
        root = Path(tmp)
        home = root / part
        home.mkdir()
        data, source = {"control": control, "forecast": forecast, "repeat": repeat}[part](
            run, results, home
        )
        save_arrays(home / "arrays.npz", **data)
        manifest = {
            "part": part,
            "files": {p.name: sha(p) for p in home.iterdir()},
            "source": source,
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
        }
        seal(home / "manifest.json", manifest)
        audit.audit(root, part)
        old = target / "manifest.json"
        require(not old.exists() or read(old) == manifest, "Use a fresh directory")
        for p in sorted(home.iterdir(), key=lambda x: x.name == "manifest.json"):
            p.replace(target / p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=audit.PARTS)
    for key in ("run", "results", "dest"):
        parser.add_argument(key, type=Path)
    export(**vars(parser.parse_args()))
