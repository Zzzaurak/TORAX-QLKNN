"""Export each five-order average without any re-selection, including the two controls."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block
from qlk711.point import predict

from .design import SEEDS
from .fit_check import catalog
from .fit_design import CELLS, label
from .transfer_average import array_file, mean_parameters

KEYS = tuple(map(label, CELLS))


def plan(lock):
    names = (
        "four/fit_export",
        "four/transfer_average",
        "qlk711/export",
        "qlk711/point",
        "qlk711/stock",
    )
    return {
        "audit": lock,
        "base": MODEL_SHA,
        "orders": list(SEEDS),
        "combinations": list(KEYS),
        "source": {k: sha(ROOT / (k + ".py")) for k in names},
    }


def members(bank, cell):
    pairs = [bank[label(cell, seed)] for seed in SEEDS]
    paths = [folder / snap["file"] for folder, snap in pairs]
    hashes = [snap["sha256"] for _, snap in pairs]
    require([sha(f) for f in paths] == hashes, "Changed members")
    return mean_parameters([load_arrays(f) for f in paths]), hashes


def export(old, study, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration
    from qlk711.export import NATIVE, portable
    from qlk711.network import Network, load
    from qlk711.stock import export_plain

    bank, lock = catalog(study)
    seal(dest / "plan.json", plan(lock))
    configuration()
    require(
        jax.config.x64_enabled and jax.default_backend() == "cpu",
        "Expected double precision CPU",
    )
    net = Network()
    checkpoints = output(dest / "checkpoints")
    weights = output(dest / "weights")
    levels, _, _ = get_block(old / "data", VAL)
    ref = old / "data" / f"fine_{VAL}.npz"
    grid = load_arrays(ref)
    anchor = levels[grid["anchors"]]
    x = np.vstack([anchor.reshape(-1, 10), levels.reshape(-1, 10)[::16]])
    models = {}
    sample = {}
    for cell in CELLS:
        key = label(cell)
        values, digests = members(bank, cell)
        file = checkpoints / (key + ".npz")
        array_file(file, values)
        rec = {"file": file.name, "variant": "mlp", "sha256": sha(file)}
        p = load(checkpoints, rec)
        simple = weights / file.name
        expected, summed = predict(array_file(simple, portable(net, p, rec)), x)
        native = weights / (key + ".qlknn")
        y = export_plain(checkpoints, rec, native).predict(jnp.asarray(x))
        actual = np.column_stack([np.asarray(y[k]).ravel() for k in NATIVE])
        flux = np.asarray(net.total(p, jnp.asarray(x)))
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(flux, summed, rtol=1e-10, atol=1e-9)
        gap = float(max(np.max(abs(actual - expected)), np.max(abs(flux - summed))))
        models[key] = {
            "snapshot": rec,
            "inputs": digests,
            "numpy": sha(simple),
            "native": sha(native),
            "points": len(x),
            "gap": gap,
        }
        sample[key] = flux[17:34]
        print("CHECK", key, len(x), gap, flush=True)
    example = weights / "example.npz"
    array_file(
        example,
        {
            "X": anchor[1],
            "rho": grid["rho"],
            "features": np.asarray(FEATURES),
            **sample,
        },
    )
    lic = distribution("fusion_surrogates")
    path = next(f for f in lic.files if str(f).endswith(".dist-info/licenses/LICENSE"))
    shutil.copyfile(lic.locate_file(path), weights / "LICENSE-fusion_surrogates")
    shutil.copyfile(ROOT / "qlk711/point.py", weights / "point.py")
    seal(
        dest / "models.json",
        {
            "models": models,
            "plan": sha(dest / "plan.json"),
            "example": sha(example),
            "features": sha(ref),
            "license": sha(weights / "LICENSE-fusion_surrogates"),
        },
    )


def verified(study):
    bank, lock = catalog(study)
    dest = study / "export"
    weights = dest / "weights"
    details = read(dest / "models.json")
    require(
        read(dest / "plan.json") == plan(lock)
        and details["plan"] == sha(dest / "plan.json")
        and details["example"] == sha(weights / "example.npz")
        and details["license"] == sha(weights / "LICENSE-fusion_surrogates")
        and sha(weights / "point.py") == sha(ROOT / "qlk711/point.py")
        and set(details["models"]) == set(KEYS),
        "Unverified export",
    )
    result = {}
    for cell in CELLS:
        name = label(cell)
        rec = details["models"][name]
        folder = dest / "checkpoints"
        snapshot = rec["snapshot"]
        expected, hashes = members(bank, cell)
        file = folder / (name + ".npz")
        require(
            rec["inputs"] == hashes
            and rec["native"] == sha(weights / (name + ".qlknn"))
            and rec["numpy"] == sha(weights / file.name)
            and snapshot == {"variant": "mlp", "sha256": sha(file), "file": file.name},
            "Export changed",
        )
        z = load_arrays(file)
        require(z.keys() == expected.keys(), "Unknown parameter keys")
        for k, x in expected.items():
            np.testing.assert_array_equal(x, z[k])
        result[name] = (folder, snapshot)
    return bank, result, sha(dest / "models.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("study", type=Path)
    a = parser.parse_args()
    target = output(a.study / "export")
    with exclusive(target):
        export(a.old.resolve(), a.study.resolve(), target)
        verified(a.study.resolve())
