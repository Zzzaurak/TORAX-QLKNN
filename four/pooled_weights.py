"""Export the two prespecified across-order parameter averages with the original QLKNN reader."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block
from qlk711.point import predict

from .design import SEEDS, Arm
from .freeze import read_lock, snapshot


def average(base, lock, selected, root, role):
    sources = []
    a, b, n = lock["choices"][role]
    weights = []
    for s in SEEDS:
        folder, model = snapshot(base, lock, Arm(a, b, s), n)
        sources.append(model["sha256"])
        weights.append(load_arrays(folder / model["file"]))
    snap = selected["snapshot"]
    fp = root / snap["file"]
    require(
        selected["choice"] == [a, b, n]
        and selected["inputs"] == sources
        and snap["file"] == role + ".npz"
        and snap["variant"] == "mlp"
        and sha(fp) == snap["sha256"],
        "Expected the locked average of all five plain networks",
    )
    stored = load_arrays(fp)
    require(all(u.keys() == stored.keys() for u in weights), "Different parameter sets")
    for k, w in stored.items():
        np.testing.assert_array_equal(np.mean(np.stack([z[k] for z in weights]), axis=0), w)
    return snap


def export(old, base, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration
    from qlk711.export import NATIVE, portable
    from qlk711.network import Network, load
    from qlk711.stock import export_plain

    configuration()
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Use CPU float64")
    lock, digest = read_lock(base)
    root = base / "order_test"
    checked = read(root / "done.json")
    folder = root / "pool"
    source = folder / "parameters.json"
    plan = read(root / "setup.json")
    require(
        checked["setup"] == sha(root / "setup.json")
        and plan["pool"] == sha(source)
        and plan["folds"] == sha(root / "folds.json")
        and read(root / "folds.json")["lock"] == digest
        and checked["files"]["derived"] == sha(root / "derived.csv"),
        "Stale validation or average inputs",
    )
    net = Network()
    data = read(source)
    x, _, _ = get_block(old / "data", VAL)
    z = load_arrays(old / "data/fine_19.npz")
    anchors = x[z["anchors"]]
    pts = np.vstack((anchors.reshape(-1, 10), x.reshape(-1, 10)[::16]))
    save_arrays(dest / "example.npz", X=anchors[1], features=FEATURES, rho_face=z["rho"])
    verified = {}
    for role in ("reference", "primary"):
        snap = average(base, lock, data[role], folder, role)
        params = load(folder, snap)
        file = dest / (role + "-average.npz")
        native = file.with_suffix(".qlknn")
        save_arrays(file, **portable(net, params, snap))
        modes, expected = predict(load_arrays(file), pts)
        orig = export_plain(folder, snap, native)
        native_values = orig.predict(jnp.asarray(pts))
        got = np.column_stack([np.asarray(native_values[k]).ravel() for k in NATIVE])
        total = np.asarray(net.total(params, jnp.asarray(pts)))
        np.testing.assert_allclose(got, modes, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(total, expected, atol=1e-9, rtol=1e-10)
        verified[role] = dict(
            **data[role],
            native=sha(native),
            portable=sha(file),
            rows=len(pts),
            gap=float(max(abs(got - modes).max(), abs(total - expected).max())),
        )
        print("POOLED", role, verified[role]["rows"], verified[role]["gap"])
    license = distribution("fusion_surrogates")
    licfile = next(v for v in license.files if str(v).endswith(".dist-info/licenses/LICENSE"))
    shutil.copyfile(license.locate_file(licfile), dest / "LICENSE-fusion_surrogates")
    shutil.copyfile(ROOT / "qlk711/point.py", dest / "point.py")
    seal(
        dest / "verified.json",
        {
            "base": MODEL_SHA,
            "selection": digest,
            "seeds": SEEDS,
            "models": verified,
            "code": sha(Path(__file__)),
            "control": sha(root / "derived.csv"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "base", "dest"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    export(args.old, args.base, output(args.dest))
