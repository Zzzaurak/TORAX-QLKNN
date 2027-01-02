"""Bind the fixed temporal comparison to prior runs and a separate 80 s simulation."""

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
from multistep.metrics import FIELDS, UNITS, volume_weights
from multistep.protocol import TIMES, require

from . import audit_circular as audit
from . import audit_geometry_fit as previous
from . import circular_fit as fit
from . import circular_predict as pred
from . import circular_windows as windows
from . import physical_data


def targets(runs, prior):
    previous.verify(prior)
    meta = read(prior / "manifest.json")
    old = load_arrays(prior / "paths.npz")
    data = {}
    stamps = dict(meta["targets"])
    for case, levels in previous.STAGES.items():
        data[case + "_rho"] = old[case + "_rho"]
        for lv in levels:
            k = f"{case}_L{lv}"
            for v in (k, k + "_w"):
                data[v] = old[v]
        for k, v in audit.REPEATS.items():
            data[f"prior_{case}_{k}"] = old[f"{case}_{v}"]
    for lv in (1, 2):
        key = f"free_L{lv}"
        q, stamp = physical_data.verified(runs / "physical", "circular", lv)
        src = runs / "revised" / f"circular-{lv}"
        require(
            stamp["source"] == sha(src / "done.json")
            and stamp["setup"] == sha(src / "setup.json"),
            "Invalid layout",
        )
        x = np.asarray(read(src / "geometry.json")["rho"])
        mask = (x >= 0.25) & (x < 0.90)
        np.testing.assert_array_equal(data.setdefault("free_rho", x[mask]), x[mask])
        idx = q["anchors"]
        np.testing.assert_array_equal(q["t_s"][idx], TIMES)
        frames = np.stack([q[k][idx] for k in FIELDS], axis=-1)
        data[key] = frames[:, mask] / UNITS
        data[key + "_w"] = volume_weights(x, q["volume_m3"][idx])[:, mask]
        stamps[key] = stamp["data"]
    return data, stamps, meta


def forecasts(runs, folder, z, previous_info):
    ledger = {}
    for case in windows.CASES:
        src = folder / "predict" / case
        cfg = read(src / "setup.json")
        source = (
            sha(runs / "revised/circular-2/blocks/block_00000.npz")
            if case == "free"
            else previous_info["predictions"][case]["initial"]
        )
        require(
            cfg == pred.signature(folder, case, source, cfg["env"]),
            "Changed plan or initial state",
        )
        done = read(src / "done.json")
        require(
            set(done["trials"]) == set(fit.MODELS)
            and done["setup"] == sha(src / "setup.json"),
            "Missing forecast",
        )
        records = {}
        initial = None
        for name in fit.MODELS:
            p = src / (name + ".json")
            d = read(p)
            blob = p.with_suffix(".npz")
            require(
                done["trials"][p.name] == sha(p)
                and d["setup"] == done["setup"]
                and d["label"] == name
                and d["data"] == sha(blob),
                "Changed block",
            )
            v = load_arrays(blob)
            if initial is None:
                initial = v["initial"]
            np.testing.assert_array_equal(initial, v["initial"])
            require(len(v["calls"]) == d["steps"], "Wrong number of calls")
            if d["complete"]:
                y = pred.check(case, initial, v["y"], v["calls"])
                z[f"{case}_{name}"] = y[:, 6:22, :] / UNITS
                z[f"{case}_{name}_steps"] = v["calls"]
            records[name] = d
        ledger[case] = {
            "env": cfg["env"],
            "models": records,
            "initial": source,
            "proof": sha(src / "done.json"),
        }
    return ledger


def package(old, runs, folder, prior, dest):
    models = fit.catalogue(old, runs, folder)
    z, inputs, meta = targets(runs, prior)
    ledger = forecasts(runs, folder, z, meta)
    dest = output(dest)
    with exclusive(dest), TemporaryDirectory(dir=dest) as stage:
        root = Path(stage)
        output(root / "weights")
        for name, (parent, record) in models.items():
            file = record["file"]
            shutil.copyfile(parent / file, root / "weights" / file)
            if name in fit.MEANS:
                fn = name + ".qlknn"
                shutil.copyfile(parent / fn, root / "weights" / fn)
        for file in ("plan.json", "lock.json", "history.npz"):
            shutil.copyfile(folder / "fit" / file, root / file)
        license = "LICENSE-fusion_surrogates"
        shutil.copyfile(prior / license, root / license)
        for src in [
            folder / "data/input.json",
            windows.DOC,
            Path(previous.__file__),
            Path(audit.__file__),
        ]:
            shutil.copyfile(src, root / src.name)
        save_arrays(root / "paths.npz", **z)
        proof = {
            "previous": sha(prior / "manifest.json"),
            "lock": sha(root / "lock.json"),
            "audit": sha(Path(audit.__file__)),
            "library": sha(Path(previous.__file__)),
            "paths": sha(root / "paths.npz"),
            "targets": inputs,
            "predictions": ledger,
            "code": sha(Path(__file__)),
        }
        tables = audit.compute(z, proof)
        for k, rows in tables.items():
            table(root / (k + ".csv"), rows)
        proof["tables"] = {k: sha(root / (k + ".csv")) for k in tables}
        seal(root / "manifest.json", proof)
        audit.verify(root, prior)
        for fp in sorted(root.rglob("*"), key=lambda p: p.name == "manifest.json"):
            if not fp.is_file():
                continue
            target = dest / fp.relative_to(root)
            target.parent.mkdir(exist_ok=True, mode=0o700)
            require(not target.exists() or sha(target) == sha(fp), "Changed archive")
            fp.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs", "folder", "prior", "dest"):
        cli.add_argument(k, type=Path)
    package(**vars(cli.parse_args()))
