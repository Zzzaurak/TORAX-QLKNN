"""Export the complete follow-up families without ranking any test-set scores."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from itertools import product
from pathlib import Path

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
    table,
)
from multistep.protocol import VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block
from qlk711.point import predict

from . import adam_device, adam_test, short_projection, transfer_test
from .design import BUDGET, SAMPLERS, SEEDS
from .expansion import CELLS
from .freeze import read_lock

STAGES = ("startup", "transfer", "displacement")


def layout(stage):
    """Enumerate every endpoint by design. No score, reference profile or best-seed alias."""
    require(stage in STAGES, "Unknown family")
    if stage == "startup":
        for a, b, s in product(short_projection.SAMPLERS, short_projection.METHODS, SEEDS):
            yield (short_projection.label(a, b, "short", s), a, b, s, "none", "old", 1 / 32)
    elif stage == "transfer":
        for (pre, state), s in product(CELLS, SEEDS):
            yield (transfer_test.tag(pre, state, s), "D", "mean", s, pre, state, 1 / 8)
    else:
        for a, b, s in product(SAMPLERS, adam_test.NAMES, SEEDS):
            yield (f"{a}-{b}-{s}", a, b, s, "none", "old", 1 / 8)


def inventory(base, stage):
    rows = list(layout(stage))
    src = (
        base
        / {"startup": "short_projection", "transfer": "transfer_test", "displacement": "post_test"}[
            stage
        ]
    )
    lock = read(src / "lock.json")
    bank = {}
    if stage == "startup":
        items, proof = short_projection.catalogue(base, src)
        require(
            lock == {**proof, "catalog": sha(src / "catalog.json")}
            and read(src / "catalog.json") == items,
            "Startup stage mismatch",
        )
        for key in items:
            v = items[key]
            bank[key] = ((src / v["folder"]).resolve(), v["snapshot"])
    elif stage == "transfer":
        entries = read(src / "catalog.json")
        require(
            sha(src / "catalog.json") == lock["snapshots"]
            and sha(src / "val.csv") == lock["validation"]
            and lock["update"] == BUDGET
            and len(entries) == len(rows) == len(lock["keys"]),
            "Transfer stage mismatch",
        )
        for k, _, _, seed, pre, windows, _ in rows:
            path, metadata = transfer_test.check_trajectory(base, pre, windows, seed)
            item = entries[k]
            require(
                (src / item["folder"]).resolve() == path.resolve()
                and metadata["snapshot"] == item["snapshot"]
                and sha(path / "done.json") == lock["keys"][k],
                "Changed transfer model",
            )
            bank[k] = (path, item["snapshot"])
    else:
        require(
            lock["plan"] == sha(base / "post_adam/setup.json")
            and lock["updates"] == sha(src / "updates.csv")
            and lock.get("cpu_order") == adam_device.proof(base),
            "Displacement stage mismatch",
        )
        for sampler, seed in product(SAMPLERS, SEEDS):
            for key, snap in adam_test.check(base, sampler, seed)[2]:
                bank[key] = (adam_device.source(base, seed) / key, snap)
        require(
            lock["snapshots"] == {k: v[1] for k, v in bank.items()}, "Changed displacement model"
        )
    for k, *_ in rows:
        path, snap = bank[k]
        require(
            path.resolve().is_relative_to(base.resolve())
            and snap["variant"] == "mlp"
            and sha(path / snap["file"]) == snap["sha256"],
            "Need the original plain network",
        )
    return rows, bank, sha(src / "lock.json")


def export(old, base, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration
    from qlk711.export import NATIVE, portable
    from qlk711.network import Network, load
    from qlk711.stock import export_plain

    configuration()
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Use CPU float64")
    _, binding = read_lock(base)
    stages = {k: inventory(base, k) for k in STAGES}
    targets = {k: v[2] for k, v in stages.items()}
    seal(
        dest / "plan.json",
        {
            "code": sha(Path(__file__)),
            "catalogues": targets,
            "selection": binding,
            "base": MODEL_SHA,
            "validation": VAL,
            "orders": SEEDS,
            "updates": BUDGET,
        },
    )
    x, _, _ = get_block(old / "data", VAL)
    grid = load_arrays(old / "data/fine_19.npz")
    observed = x[grid["anchors"]]
    sample = observed[1]
    inputs = np.vstack([observed.reshape(-1, 10), x.reshape(-1, 10)[::16]])
    save_arrays(dest / "example.npz", X=sample, features=FEATURES, rho_face=grid["rho"])
    net = Network()
    device = jnp.asarray(inputs)
    totals = jax.jit(net.total)
    index = []
    probe = []
    for name, (rows, catalog, _) in stages.items():
        folder = output(dest / name)
        for k, sampler, method, seed, pre, windows, dt in rows:
            root, spec = catalog[k]
            native = folder / (k + ".qlknn")
            simple = folder / (k + ".npz")
            weights = load(root, spec)
            params = portable(net, weights, spec)
            if not simple.is_file():
                save_arrays(simple, **params)
            data = load_arrays(simple)
            require(params.keys() == data.keys(), "Wrong feature list")
            for key, value in params.items():
                np.testing.assert_array_equal(value, data[key])
            modes, expected = predict(data, inputs)
            exported = export_plain(root, spec, native)
            output_native = exported.predict(device)
            actual = np.column_stack([np.asarray(output_native[v]).ravel() for v in NATIVE])
            reference = np.asarray(totals(weights, device))
            np.testing.assert_allclose(actual, modes, rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(reference, expected, rtol=1e-10, atol=1e-9)
            index.append(
                {
                    "family": name,
                    "key": k,
                    "order": seed,
                    "sampler": sampler,
                    "method": method,
                    "rewarm": pre,
                    "windows": windows,
                    "startup_s": dt,
                    "update": BUDGET,
                    "source_sha256": spec["sha256"],
                    "native_sha256": sha(native),
                    "numpy_sha256": sha(simple),
                    "checked_rows": len(inputs),
                    "gap_modes": float(np.max(np.abs(actual - modes))),
                    "gap_total": float(np.max(np.abs(reference - expected))),
                }
            )
            n = len(sample)
            probe.append(reference[n : 2 * n])
            print("VERIFIED", name, k, len(index), flush=True)
    table(dest / "index.csv", index)
    save_arrays(
        dest / "example_flux.npz", models=np.array([r["key"] for r in index]), flux=np.stack(probe)
    )
    pkg = distribution("fusion_surrogates")
    lic = next(p for p in pkg.files if str(p).endswith(".dist-info/licenses/LICENSE"))
    shutil.copyfile(pkg.locate_file(lic), dest / "LICENSE-fusion_surrogates")
    shutil.copyfile(ROOT / "qlk711/point.py", dest / "point.py")
    shutil.copyfile(ROOT / "four/model_check.py", dest / "model_check.py")
    shutil.copyfile(ROOT / "four/RESEARCH_MODELS.zh-CN.md", dest / "README.md")
    seal(
        dest / "complete.json",
        {
            "files": {
                f.name: sha(f)
                for f in dest.iterdir()
                if f.is_file() and not f.name.startswith(".") and f.name != "complete.json"
            },
            "models": len(index),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "base", "dest"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        export(args.old, args.base, args.dest)
