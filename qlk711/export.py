"""Portable validation-locked checkpoints, including native 7_11 files for unmodified architectures."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from multistep.files import load_arrays, output, read, save_arrays, sha, write
from multistep.protocol import VAL, require

from .catalog import compile_registry, validation_reference, warm_records
from .config import FEATURES, MODEL_SHA, TARGETS, configuration
from .network import Network, load
from .point import OUTPUTS, TOTALS, predict
from .stock import export_plain

NATIVE = ("efiITG", "efeITG", "pfeITG", "efeTEM", "efiTEM", "pfeTEM", "efeETG", "gamma_max")


def portable(net, p, snapshot):
    stats = net.model.config.stats_data
    fields = {f"{layer}.{k}": np.asarray(v) for layer, row in p.items() for k, v in row.items()}
    fields.update(
        {
            k: np.asarray(getattr(stats, k))
            for k in ("input_mean", "input_stddev", "target_mean", "target_stddev")
        }
    )
    fields.update(
        variant=np.array(snapshot["variant"]),
        features=np.array(FEATURES),
        outputs=np.array(OUTPUTS),
        totals=np.array(TOTALS),
        targets=np.array(TARGETS),
        digest=snapshot["sha256"],
        base=MODEL_SHA,
    )
    return fields


def package(root, folder, *, warm_only=False):
    configuration()
    if warm_only:
        records = {
            "warm." + k: dict(directory="warm", snapshot=row["snapshot"])
            for k, row in warm_records(root, validation_reference()).items()
        }
        control = root / "warm/lock.json"
    else:
        records = compile_registry(root)["entries"]
        control = root / "catalog.json"
        require(records == read(control)["entries"], "Expected the locked registry")
    net = Network()
    model_dir = output(folder / "models")
    source = load_arrays(root / f"data/fine_{VAL}.npz")
    anchors = source["x"][source["anchors"]].reshape(-1, 10)
    x = np.concatenate((anchors, source["x"].reshape(-1, 10)[::16]))
    save_arrays(folder / "example.npz", features=FEATURES, X=anchors[17:34], rho_face=source["rho"])
    mapping = {}
    exported = {}

    @jax.jit
    def check(p, x):
        outs = net.modes(p, x)
        return jnp.concatenate([outs[k] for k in OUTPUTS], axis=1), net.total(p, x)

    for name, row in sorted(records.items()):
        snap = row["snapshot"]
        key = snap["sha256"]
        mapping[name] = key
        if key in exported:
            continue
        src = root / row["directory"]
        params = load(src, snap)
        stem = snap["variant"] + "-" + key[:16]
        path = model_dir / (stem + ".npz")
        save_arrays(path, **portable(net, params, snap))
        y, gb = predict(load_arrays(path), x)
        mode, total = jax.device_get(check(params, jnp.asarray(x)))
        np.testing.assert_allclose(y, mode, atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(gb, total, atol=1e-9, rtol=1e-10)
        receipt = dict(
            file=str(path.relative_to(folder)),
            sha256=sha(path),
            variant=snap["variant"],
            verified_rows=len(x),
            max_abs_modes=float(abs(mode - y).max()),
            max_abs_GB=float(abs(total - gb).max()),
        )
        if snap["variant"] == "mlp":
            native = path.with_suffix(".qlknn")
            model = export_plain(src, snap, native)
            raw = model.predict(jnp.asarray(x))
            native_y = np.column_stack([np.asarray(raw[k]).ravel() for k in NATIVE])
            np.testing.assert_allclose(y, native_y, atol=1e-9, rtol=1e-10)
            receipt.update(
                native=str(native.relative_to(folder)),
                native_sha256=sha(native),
                max_abs_native=float(abs(y - native_y).max()),
            )
        exported[key] = receipt
        print("EXPORTED", name, stem, receipt["max_abs_GB"], flush=True)
    write(
        folder / "manifest.json",
        dict(base=MODEL_SHA, catalog=sha(control), names=mapping, weights=exported),
    )
    shutil.copyfile(Path(__file__).with_name("point.py"), folder / "point.py")
    pkg = distribution("fusion_surrogates")
    license_file = next(p for p in pkg.files if str(p).endswith(".dist-info/licenses/LICENSE"))
    shutil.copyfile(pkg.locate_file(license_file), folder / "LICENSE-fusion_surrogates")
    print("VERIFIED EXPORTS", len(mapping), len(exported), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--warm-only", action="store_true")
    args = parser.parse_args()
    require(jax.config.x64_enabled, "Require JAX_ENABLE_X64=true")
    package(args.root.resolve(), output(args.dest), warm_only=args.warm_only)
