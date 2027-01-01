"""Export a single network for each already fixed data-replacement experiment."""

from __future__ import annotations

import argparse
import shutil
from contextlib import nullcontext
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import VAL, require
from qlk711.config import FEATURES, MODEL_SHA
from qlk711.flux import get_block
from qlk711.point import predict

from .boundary import patch
from .design import SEEDS
from .expansion import CELLS
from .fast import compile_path
from .forecast import setup
from .native_profile import POWERS, STEPS
from .native_profile import run as native_run
from .physical_data import ALL
from .portion_results import weights
from .profile_cases import MATCHED, forecast
from .research_models import inventory
from .scenario import load_catalog, prepare, profiles
from .transfer_test import cold, tag

DOC = ROOT / "four/TRANSFER_AVERAGES.zh-CN.md"
GROUPS = tuple(cold(*pair) for pair in CELLS)
MODE = STEPS[128]


def mean_parameters(values):
    require(len(values) == len(SEEDS) and values[0], "Expected five trained networks")
    require(all(z.keys() == values[0].keys() for z in values), "Different model keys")
    result = {}
    for k in values[0]:
        items = [z[k] for z in values]
        require(
            all(
                q.dtype == np.float64 and np.isfinite(q).all() and q.shape == items[0].shape
                for q in items
            ),
            "Inconsistent trained parameters",
        )
        result[k] = np.mean(np.stack(items), axis=0)
    return result


def array_file(path, params):
    if not path.exists():
        save_arrays(path, **params)
    data = load_arrays(path)
    require(data.keys() == params.keys(), "Incomplete parameters")
    for k, x in params.items():
        np.testing.assert_array_equal(data[k], x)
    return data


def members(catalog, pair):
    keys = [tag(*pair, s) for s in SEEDS]
    files = [catalog[k][0] / catalog[k][1]["file"] for k in keys]
    recorded = [catalog[k][1]["sha256"] for k in keys]
    require([sha(f) for f in files] == recorded, "Unmatched inputs")
    return mean_parameters([load_arrays(f) for f in files]), recorded


def export(base, old):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration
    from qlk711.export import NATIVE, portable
    from qlk711.network import Network, load
    from qlk711.stock import export_plain

    configuration()
    require(jax.config.x64_enabled and jax.default_backend() == "cpu", "Expected CPU float64")
    _, catalog, lock = inventory(base, "transfer")
    root = output(base / "transfer_average")
    raw = output(root / "checkpoints")
    dest = output(root / "weights")
    levels, _, _ = get_block(old / "data", VAL)
    grid = load_arrays(old / "data/fine_19.npz")
    q = levels[grid["anchors"]]
    x = np.vstack([q.reshape(-1, 10), levels.reshape(-1, 10)[::16]])
    net = Network()
    models = {}
    with exclusive(root):
        seal(
            root / "plan.json",
            {
                "inputs": lock,
                "orders": list(SEEDS),
                "groups": list(GROUPS),
                "model": MODEL_SHA,
                "protocol": sha(DOC),
                "code": sha(Path(__file__)),
            },
        )
        sample = {}
        for pair in CELLS:
            key = cold(*pair)
            params, source = members(catalog, pair)
            file = raw / (key + ".npz")
            array_file(file, params)
            record = {"variant": "mlp", "file": file.name, "sha256": sha(file)}
            p = load(raw, record)
            simple = dest / file.name
            data = array_file(simple, portable(net, p, record))
            expected, summed = predict(data, x)
            native = dest / (key + ".qlknn")
            result = export_plain(raw, record, native).predict(jnp.asarray(x))
            got = np.column_stack([np.asarray(result[k]).ravel() for k in NATIVE])
            total = np.asarray(net.total(p, jnp.asarray(x)))
            np.testing.assert_allclose(got, expected, rtol=1.0e-10, atol=1.0e-9)
            np.testing.assert_allclose(total, summed, rtol=1.0e-10, atol=1.0e-9)
            models[key] = {
                "snapshot": record,
                "native": sha(native),
                "numpy": sha(simple),
                "inputs": source,
                "gap": float(max(abs(got - expected).max(), abs(total - summed).max())),
                "points": len(x),
            }
            sample[key] = total[17:34]
            print("AVERAGE", key, len(x), models[key]["gap"], flush=True)
        array_file(
            dest / "example.npz",
            {"X": q[1], "rho": grid["rho"], "features": np.asarray(FEATURES), **sample},
        )
        lic = distribution("fusion_surrogates")
        path = next(f for f in lic.files if str(f).endswith(".dist-info/licenses/LICENSE"))
        shutil.copyfile(lic.locate_file(path), dest / "LICENSE-fusion_surrogates")
        shutil.copyfile(ROOT / "qlk711/point.py", dest / "point.py")
        seal(
            dest / "models.json",
            {
                "models": models,
                "plan": sha(root / "plan.json"),
                "example": sha(dest / "example.npz"),
            },
        )


def verified(base):
    root = base / "transfer_average"
    dest = root / "weights"
    spec = read(root / "plan.json")
    m = read(dest / "models.json")
    _, source, lock = inventory(base, "transfer")
    require(
        spec
        == {
            "inputs": lock,
            "orders": list(SEEDS),
            "groups": list(GROUPS),
            "model": MODEL_SHA,
            "protocol": sha(DOC),
            "code": sha(Path(__file__)),
        }
        and m["plan"] == sha(root / "plan.json")
        and m["example"] == sha(dest / "example.npz")
        and set(m["models"]) == set(GROUPS),
        "Different design or sources",
    )
    result = {}
    for pair in CELLS:
        k = cold(*pair)
        info = m["models"][k]
        folder = root / "checkpoints"
        path = folder / (k + ".npz")
        require(
            info["snapshot"] == {"variant": "mlp", "file": path.name, "sha256": sha(path)}
            and sha(dest / (k + ".qlknn")) == info["native"]
            and sha(dest / path.name) == info["numpy"],
            "Export changed",
        )
        expected, hashes = members(source, pair)
        require(hashes == info["inputs"], "Changed member order")
        stored = load_arrays(path)
        require(stored.keys() == expected.keys(), "Unexpected model layout")
        for key, q in expected.items():
            np.testing.assert_array_equal(q, stored[key])
        result[k] = (folder, info["snapshot"])
    return result


def external(base, case):
    import jax

    from qlk711.physics import session

    catalog = verified(base)
    dest = output(base / "transfer_average" / "cases" / case)
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        sources = (
            "transfer_average",
            "profile_cases",
            "fast",
            "forecast",
            "scenario",
            "integrators",
            "startup_shape",
            "boundary",
            "regimes",
        )
        sig = setup(catalog, [case], {MODE: MATCHED[MODE]}, env, dest, sources)
        step, pair, info = prepare(case, base / "revised" / (case + "-2"))
        y = profiles(pair[0])
        geo = pair[0].geometry
        w = weights(np.asarray(geo.rho_norm), np.diff(geo.volume_face)[None])[0]
        file = dest / (case + ".json")
        seal(
            file,
            {
                **info,
                "plan": sig,
                "weight": w.tolist(),
                "scale": scale.tolist(),
                "protocol": sha(DOC),
            },
        )
        solve = compile_path(o.j)
        records = {}
        for key, p in load_catalog(net, catalog).items():

            def call(first, later, network=p):
                return jax.device_get(
                    solve(step, network, pair, np.float64(first), np.float64(later))
                )

            name, h = forecast(dest, key, case, MODE, sha(file), call, y, w, scale)
            records[name] = h
        seal(dest / "complete.json", {"plan": sig, "files": records, "cases": {case: sha(file)}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", type=Path)
    mode.add_argument("--native", choices=GROUPS)
    mode.add_argument("--case", choices=ALL)
    a = cli.parse_args()
    root = a.base.resolve()
    if a.export:
        export(root, a.export.resolve())
    elif a.native:
        verified(root)
        folder = root / "transfer_average"
        native_run(
            folder / "weights" / (a.native + ".qlknn"),
            output(folder / "native" / a.native),
            list(POWERS),
            list(STEPS),
            "cpu",
        )
    else:
        with patch() if a.case == "boundary" else nullcontext():
            external(root, a.case)
