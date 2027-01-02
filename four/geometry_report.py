"""Bind three physics settings to the final snapshots, with no trial selection."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
)
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_geometry_fit as audit
from . import audit_location as heat
from . import audit_windows as window
from . import geometry_fit as fit
from . import geometry_pool as pool
from . import geometry_predict as pred
from .power_anchors import truth


def targets(results):
    restart = results / "window-audit/forecast"
    window.audit(restart.parent, "forecast")
    data = load_arrays(restart / "arrays.npz")
    x = data["circular_22_rho"]
    w = window.weights(x, data["circular_22_volume"])
    active = w > 0
    z = {"restart_rho": x[active]}
    for i in (2, 4, 8):
        y = data[f"circular_22_L{i}_y"]
        z["restart_L" + str(i)] = y[[0, -1]][:, active]
        z[f"restart_L{i}_w"] = np.tile(w[active], (2, 1))
    study = results / "location-study"
    cfg = read(study / "manifest.json")
    require(cfg["inputs"] == sha(study / "inputs.json"), "Changed location index")
    record = read(study / "inputs.json")["cases"]["displaced-circular"]
    path = study / "displaced-circular.npz"
    require(sha(path) == record["file"], "Wrong held case")
    item = load_arrays(path)
    require(heat.validate(item, record, True)["passed"], "Sensitive held target")
    mask = heat.active(item["rho"])
    z["displaced_rho"] = item["rho"][mask]
    for i in (1, 2):
        y, w = heat.sample(item, i)
        z["displaced_L" + str(i)] = np.concatenate([item["y" + str(i)][:1, mask], y])
        z[f"displaced_L{i}_w"] = np.vstack([w[:1], w])
    stamps = {
        "restart": sha(restart / "manifest.json"),
        "displaced": sha(study / "manifest.json"),
    }
    for mw in pred.POWERS:
        k = "p" + str(mw)
        for i in (1, 2):
            y, w, r, check = truth(mw, coarse=i == 1)
            target = f"{k}_L{i}"
            z[target] = y
            z[target + "_w"] = w
            np.testing.assert_array_equal(z.setdefault(k + "_rho", r), r)
            stamps[target] = check
    return z, stamps


def forecasts(root, z):
    evidence = {}
    sig = sha(root / "fit/lock.json")
    for case in pred.CASES:
        x = root / "predict" / case
        info = read(x / "setup.json")
        done = read(x / "done.json")
        require(
            info["program"] == sha(Path(pred.__file__))
            and info["case"] == case
            and info["settings"] == list(pred.parameters(case))
            and info["models"] == sig
            and done["setup"] == sha(x / "setup.json")
            and set(done["trials"]) == set(fit.MODELS),
            "Changed forecasts",
        )
        ledger = {}
        init = None
        for label, h in done["trials"].items():
            path = x / (label + ".json")
            rec = read(path)
            require(
                sha(path) == h
                and rec["label"] == label
                and rec["setup"] == done["setup"]
                and sha(path.with_suffix(".npz")) == rec["data"],
                "Incomplete output",
            )
            ledger[label] = rec
            data = load_arrays(path.with_suffix(".npz"))
            if init is None:
                init = data["initial"]
            np.testing.assert_array_equal(init, data["initial"])
            if rec["complete"]:
                full = pred.check(case, data["initial"], data["y"], data["calls"])
                require(rec["steps"] == len(data["calls"]), "Steps mismatch")
                # The same 16 scoring cells occur in all three evaluations.
                np.testing.assert_allclose(
                    z[case + "_rho"],
                    np.arange(6, 22) * 0.04 + 0.02,
                    rtol=0,
                    atol=1.0e-10,
                )
                key = case + "_" + label
                z[key] = full[:, 6:22, :] / UNITS
                z[key + "_steps"] = data["calls"]
        evidence[case] = {
            "env": info["env"],
            "initial": info["initial"],
            "models": ledger,
            "proof": sha(x / "done.json"),
        }
    return evidence


def package(old, runs, root, results, dest):
    folder = output(dest)
    catalog = fit.catalogue(old, runs, root)
    z, stamps = targets(results)
    ledger = forecasts(root, z)
    with exclusive(folder), TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp)
        (p / "weights").mkdir()
        for k, (parent, rec) in catalog.items():
            name = rec["file"]
            shutil.copyfile(parent / name, p / "weights" / name)
            if k in fit.MEANS:
                shutil.copyfile(parent / (k + ".qlknn"), p / "weights" / (k + ".qlknn"))
        for k in ("plan.json", "lock.json", "history.npz"):
            shutil.copyfile(root / "fit" / k, p / k)
        shutil.copyfile(root / "data/input.json", p / "input.json")
        shutil.copyfile(pool.DOC, p / pool.DOC.name)
        license = "LICENSE-fusion_surrogates"
        shutil.copyfile(runs / "transfer_average/weights" / license, p / license)
        shutil.copyfile(Path(audit.__file__), p / "audit_geometry_fit.py")
        save_arrays(p / "paths.npz", **z)
        meta = {
            "lock": sha(p / "lock.json"),
            "paths": sha(p / "paths.npz"),
            "audit": sha(p / "audit_geometry_fit.py"),
            "targets": stamps,
            "predictions": ledger,
            "code": sha(Path(__file__)),
        }
        tables = audit.compute(z, meta)
        for k, rows in tables.items():
            table(p / (k + ".csv"), rows)
        meta["tables"] = {k: sha(p / (k + ".csv")) for k in tables}
        seal(p / "manifest.json", meta)
        audit.verify(p)
        for source in p.rglob("*"):
            if not source.is_file():
                continue
            target = folder / source.relative_to(p)
            target.parent.mkdir(exist_ok=True)
            require(
                not target.exists() or sha(target) == sha(source), "Different evidence"
            )
            source.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs", "root", "results", "dest"):
        cli.add_argument(k, type=Path)
    package(**vars(cli.parse_args()))
