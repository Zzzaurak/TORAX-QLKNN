"""Join the checked solver and frozen rollout inventories without changing priors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_ramp as audit
from . import circular_ramp as study
from . import ramp_predict as predict
from . import response_nn as network
from .power_response import CAPS, DRIVES, LEVELS, START


def source(base, root, results, z, proof, case):
    ref = study.prior
    fine, truth = study.context(base / "revised", case)
    old = case != study.CASE
    physical = base / "response" if old else root
    archive = results / "response"
    origin = read(archive / "proof.json")
    if not old:
        z.update(
            ref_start=truth["y"][0] / UNITS,
            ref_weight=truth["weight"],
            ref_volume=truth["volume"][-1],
            ref_rho=truth["rho"],
        )
    else:
        data = load_arrays(archive / (case + ".npz"))
        np.testing.assert_array_equal(truth["y"][0] / UNITS, data["start"])
        np.testing.assert_array_equal(truth["weight"], data["weight"])
    for drive in DRIVES:
        for level in LEVELS:
            p = ref.directory(physical, case, drive, level)
            if old:
                require(
                    origin["inputs"][p.name] == sha(p / "verified.json"),
                    "Old response changed",
                )
            else:
                series = study.verified(
                    base / "revised",
                    base / "env/build",
                    root,
                    drive,
                    level,
                    fine,
                    truth,
                )
                require(series is not None, "Missing circular reference")
                setup = read(p / "setup.json")
                done = read(p / "done.json")
                proof["physical"][f"{drive}-{level}"] = {
                    "receipt": sha(p / "verified.json"),
                    "driver": setup["driver"],
                    "cores": setup["cores"],
                    "state": setup["restart"],
                    "calls": len(done["calls"]),
                    "warnings": len(done["warnings"]),
                    "first": max(read(p / "first.json")["rel"]),
                    "residual": float(series["diagnostics"][:, 0].max()),
                }
                z[f"ref_L{level}_{drive}"] = series["y"] / UNITS
                z[f"ref_L{level}_{drive}_t"] = series["t"]
                v = np.asarray(read(p / "verified.json")["power"], dtype=float)
                np.testing.assert_array_equal(z.setdefault("ref_power_" + drive, v), v)
    return physical, fine


def checked_predictions(root, physical, fine, bank, case, drive, proof, z):
    tag = case + "-" + drive
    folder = root / "predictions" / tag
    plan = read(folder / "setup.json")
    with predict.experiment():
        expected = network.setup(
            case,
            drive,
            fine["anchors"][START],
            fine["setup"]["inputs"],
            bank,
            plan["env"],
        )
    require(plan == expected and plan["env"]["x64"], "Neural configuration mismatch")
    done = read(folder / "done.json")
    sig = sha(folder / "setup.json")
    require(
        done["setup"] == sig and len(done["files"]) == len(bank) * len(CAPS),
        "Output count",
    )
    for level in LEVELS:
        p = study.prior.directory(physical, case, drive, level)
        require(
            read(p / "setup.json")["inputs"] == plan["inputs"],
            "Wrong prescribed inputs",
        )
        np.testing.assert_allclose(
            done["power"],
            read(p / "verified.json")["power"],
            rtol=1.0e-12,
            atol=1.0e-10,
        )
    ledger = {}
    for name in bank:
        results = []
        for i, cap in enumerate(CAPS):
            run, h = network.check(folder, case, name, cap, sig)
            require(done["files"][network.name(name, cap)] == h, "Unbound trajectory")
            results.append(run is not None)
            if run is not None:
                key = f"{case}_{name}_c{i}_{drive}"
                z[key] = run["y"] / UNITS
                z[key + "_calls"] = run["records"]
        ledger[name] = results
    proof["predictions"][tag] = {
        "done": sha(folder / "done.json"),
        "power": done["power"],
        "trials": ledger,
    }
    proof["devices"][tag] = plan["env"]["device"]


def archive(old, base, results):
    root = base / "circular-ramp"
    bank = predict.models(base, old)
    check = read(root / "checked/coverage.json")
    origin = results / "response"
    weights = results / "circular-penalty"
    audit.prior.verify(origin)
    require(
        check["variant"] == "checked"
        and check["binary"] == sha(root / "checked/qlk_repeat")
        and study.CASES == audit.CASES
        and set(bank) == set(audit.MODELS)
        and sha(base / "circular-penalty/fit/lock.json") == sha(weights / "lock.json"),
        "Trial changed",
    )
    proof = {
        "checked": check["binary"],
        "protocol": sha(study.DOC),
        "fit": sha(weights / "lock.json"),
        "source": sha(Path(__file__)),
        "primary": "late256_avg",
        "models": {k: value["sha256"] for k, (_, value) in bank.items()},
        "original": sha(origin / "archive.json"),
        "physical": {},
        "predictions": {},
        "devices": {},
    }
    dest = output(results / "circular-ramp")
    with exclusive(dest):
        z = {}
        for case in study.CASES:
            physical, fine = source(base, root, results, z, proof, case)
            for drive in DRIVES:
                checked_predictions(root, physical, fine, bank, case, drive, proof, z)
        file = dest / "paths.npz"
        if not file.exists():
            save_arrays(file, **z)
        stored = load_arrays(file)
        require(z.keys() == stored.keys(), "Incomplete path file")
        for k, x in z.items():
            np.testing.assert_array_equal(x, stored[k])
        seal(dest / "evidence.json", {**proof, "arrays": sha(file)})
        audit.verify(dest, True, weights)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "base", "results"):
        cli.add_argument(k, type=Path)
    archive(**vars(cli.parse_args()))
