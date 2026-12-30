"""Export the 19 MW choice or the prespecified terminal comparator without reading test data."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from multistep.files import load_arrays, output, save_arrays, sha, write
from multistep.protocol import TRAIN, require

from .config import configuration
from .export import NATIVE, portable
from .flux import get_block
from .horizon import DT, N, seal_choices
from .network import Network, load
from .point import predict
from .stock import export_plain


def checkpoint(choice, *, terminal=False):
    """The comparator cannot replace the validation selection or its files."""
    n = N if terminal else choice["choice"]
    require(str(n) in choice["entries"], "Requested checkpoint did not finish validation")
    return n, choice["entries"][str(n)], "terminal" if terminal else "horizon"


def package(root, home, dest, *, terminal=False):
    source = home / "fit"
    require((source / "lock.json").exists(), "Finish and lock the training run first")
    before = sha(source / "lock.json")
    choice = seal_choices(root, source)
    require(sha(source / "lock.json") == before, "Original selection changed")
    n, r, stem = checkpoint(choice, terminal=terminal)
    configuration()
    net = Network()
    params = load(source, r["snapshot"])
    model = dest / (stem + ".qlknn")
    file = dest / (stem + ".npz")
    native = export_plain(source, r["snapshot"], model)
    save_arrays(file, **portable(net, params, r["snapshot"]))
    x = np.concatenate([get_block(root / "data", mw)[0].reshape(-1, 10)[::97] for mw in TRAIN])
    sample = jnp.asarray(x)
    y, flux = predict(load_arrays(file), x)
    targets = net.total(params, sample)
    raw = native.predict(sample)
    reconstructed = np.column_stack([np.asarray(raw[k]).ravel() for k in NATIVE])
    np.testing.assert_allclose(y, reconstructed, rtol=1.0e-10, atol=1.0e-9)
    np.testing.assert_allclose(flux, targets, rtol=1.0e-10, atol=1.0e-9)
    save_arrays(dest / "example.npz", X=x[:17], features=load_arrays(file)["features"])
    shutil.copyfile(Path(__file__).with_name("point.py"), dest / "point.py")
    dist = distribution("fusion_surrogates")
    license_file = next(path for path in dist.files if path.name == "LICENSE")
    shutil.copyfile(dist.locate_file(license_file), dest / "LICENSE-fusion_surrogates")
    info = {
        "exploratory": True,
        "role": "terminal" if terminal else "validation",
        "validation_selected": n == choice["choice"],
        "validation": r["metrics"],
        "dt": DT,
        "scheme": "horizon",
        "update": n,
        "selection": before,
        "snapshot": r["snapshot"]["sha256"],
        "native": model.name,
        "native_sha256": sha(model),
        "file": file.name,
        "file_sha256": sha(file),
        "verified_rows": len(x),
        "max_modes_gap": float(abs(y - reconstructed).max()),
        "max_flux_gap": float(abs(flux - targets).max()),
    }
    write(dest / ("terminal.json" if terminal else "model.json"), info)
    print("HORIZON EXPORT", n, info["snapshot"], info["max_modes_gap"], info["max_flux_gap"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Primary 7_11 run")
    cli.add_argument("home", type=Path, help="Independent full-trajectory run")
    cli.add_argument("dest", type=Path)
    cli.add_argument("--terminal", action="store_true", help="Export update 60 to separate files")
    args = cli.parse_args()
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Use CPU and float64 for export")
    root, home = args.root.resolve(), args.home.resolve()
    dest = output(args.dest)
    require(
        not dest.is_relative_to(root) and not dest.is_relative_to(home),
        "Keep the export outside the raw results",
    )
    package(root, home, dest, terminal=args.terminal)
