"""Export all five orders of each prespecified role. Verify NumPy and native readers."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, save_arrays, sha, write
from multistep.protocol import VAL, require
from qlk711.config import FEATURES, MODEL_SHA, configuration
from qlk711.export import NATIVE, portable
from qlk711.flux import get_block
from qlk711.network import Network, load
from qlk711.point import OUTPUTS, predict
from qlk711.stock import export_plain

from .design import SEEDS, Arm
from .freeze import read_lock, snapshot


def save(old, base, dest):
    import jax
    import jax.numpy as jnp

    configuration()
    lock, binding = read_lock(base)
    x, _, _ = get_block(old / "data", VAL)
    grid = load_arrays(old / "data" / "fine_19.npz")
    inputs = np.vstack((x[grid["anchors"]].reshape(-1, 10), x.reshape(-1, 10)[::16]))
    save_arrays(dest / "example.npz", X=x[grid["anchors"][1]], features=FEATURES, rho_face=grid["rho"])
    net = Network()

    @jax.jit
    def check(p, u):
        m = net.modes(p, u)
        return jnp.concatenate([m[k] for k in OUTPUTS], axis=1), net.total(p, u)

    records = {}
    roles = {}
    for key in ("primary", "native", "reference", "electron", "density", "unrestricted"):
        sampler, strategy, n = lock["choices"][key]
        roles[key] = dict(sampler=sampler, strategy=strategy, update=n, orders={})
        for seed in SEEDS:
            folder, model = snapshot(base, lock, Arm(sampler, strategy, seed), n)
            digest = model["sha256"]
            roles[key]["orders"][str(seed)] = digest
            if digest in records:
                continue
            p = load(folder, model)
            name = f"{key}-{seed}"
            fp = dest / (name + ".npz")
            save_arrays(fp, **portable(net, p, model))
            u, v = predict(load_arrays(fp), inputs)
            a, b = jax.device_get(check(p, jnp.asarray(inputs)))
            np.testing.assert_allclose(a, u, atol=1e-9, rtol=1e-10)
            np.testing.assert_allclose(b, v, atol=1e-9, rtol=1e-10)
            item = dict(
                model=model["variant"],
                file=fp.name,
                checksum=sha(fp),
                rows=len(inputs),
                numpy_gap=float(np.max(abs(u - a))),
                total_gap=float(np.max(abs(v - b))),
                validation=read(folder / f"val_{n:03}.json")["metrics"],
            )
            if model["variant"] == "mlp":
                file = fp.with_suffix(".qlknn")
                native = export_plain(folder, model, file)
                pred = native.predict(jnp.asarray(inputs))
                c = np.column_stack([np.asarray(pred[k]).ravel() for k in NATIVE])
                np.testing.assert_allclose(c, u, atol=1e-9, rtol=1e-10)
                item.update(
                    native=file.name, native_sha=sha(file), native_gap=float(np.max(abs(c - u)))
                )
            records[digest] = item
            print("EXPORTED", name, item["total_gap"], flush=True)
    pkg = distribution("fusion_surrogates")
    license_file = next(p for p in pkg.files if str(p).endswith(".dist-info/licenses/LICENSE"))
    shutil.copyfile(pkg.locate_file(license_file), dest / "LICENSE-fusion_surrogates")
    shutil.copyfile(ROOT / "qlk711/point.py", dest / "point.py")
    write(
        dest / "manifest.json",
        dict(
            base=MODEL_SHA,
            selection=binding,
            roles=roles,
            artifacts=records,
            default_order=SEEDS[0],
            powers=[VAL],
            test_selection=False,
            example=sha(dest / "example.npz"),
        ),
    )
    require(
        all(records[k]["model"] == "mlp" for k in roles["native"]["orders"].values()), "Native variant"
    )
    for role in ("primary", "native"):
        key = roles[role]["orders"][str(SEEDS[0])]
        m = records[key]
        shutil.copyfile(dest / m["file"], dest / (role + ".npz"))
        if "native" in m:
            shutil.copyfile(dest / m["native"], dest / (role + ".qlknn"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    save(args.old, args.base, output(args.dest))
