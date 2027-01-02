"""Bind deployed factorial predictions, source checkpoints and old independent clocks."""

from __future__ import annotations

import argparse
import shutil
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import (
    EX,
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
from multistep.protocol import TIMES, require
from multistep.selection import validate_steps

from . import audit_common
from . import audit_deployed as audit
from . import deployed_cross as run
from .design import BUDGET, Arm
from .evaluate import row_key
from .freeze import read_lock, snapshot
from .metrics import original
from .score_neural import reference


def verified_inputs(base):
    lock, binding = read_lock(base)
    src = base / "evaluation"
    proof = read(src / "done.json")
    settings = read(src / "setup.json")
    require(
        settings["choices"] == binding
        and settings["dt"] == {"0": 0.125, "2": 2.0}
        and settings["env"]["x64"]
        and proof["setup"] == sha(src / "setup.json")
        and all(sha(src / (k + ".csv")) == v for k, v in proof["files"].items()),
        "Invalid reference evaluation",
    )
    models = {}
    for i, arm in product(audit.ORDERS, audit.ARMS):
        name = audit.label(arm, i)
        _, snap = snapshot(base, lock, Arm(*arm, audit.SEEDS[i]), BUDGET)
        models[name] = snap
    return {
        "selection": binding,
        "models": models,
        "evaluation": sha(src / "done.json"),
        "prior_environment": settings["env"],
        "cpu": None,
        "gpu": {},
        "native": {},
        "records": {},
        "gpu_records": {},
        "sources": {},
    }, proof


def reduce_path(y, mw, z):
    q = original(mw, y)
    w = (q.rho >= 0.25) & (q.rho < 0.90)
    slim = y[:, w] / UNITS
    np.testing.assert_array_equal(q.rho[w], z[f"rho_{mw}"])
    a = audit.metrics(
        slim, z[f"target_{mw}_fine"], z[f"target_{mw}_fine_weight"], z["scale"]
    )
    values = q.score()[0]
    np.testing.assert_allclose(
        [a[k] for k in ("ti", "te", "ne", "score")],
        [values[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3", "score")],
        rtol=1.0e-10,
        atol=1.0e-13,
    )
    return slim


def original_forecasts(base, meta, proof, z):
    for arm, i in product(audit.ARMS, audit.ORDERS):
        seed = audit.SEEDS[i]
        name = audit.label(arm, i)
        tag = row_key(*arm, BUDGET, seed)
        root = base / "evaluation" / tag
        done = read(root / "complete.json")
        model = read(root / "model.json")
        require(
            model["binding"] == proof["setup"]
            and done["model"] == sha(root / "model.json")
            and proof["models"][tag] == sha(root / "complete.json")
            and (model["sampler"], model["strategy"], model["seed"], model["update"])
            == (*arm, seed, BUDGET)
            and model["snapshot"] == meta["models"][name],
            "Unpaired historical model",
        )
        for mw in audit.POWERS:
            p = root / (str(mw) + ".json")
            v = read(p)
            fp = p.with_suffix(".npz")
            require(
                v["binding"] == done["model"]
                and v["complete"]
                and v["power"] == mw
                and done["records"][str(mw)] == sha(p)
                and sha(fp) == v["data"],
                "Prior run or label changed",
            )
            validate_steps(v["steps"], TIMES[1:], 128)
            require(
                all(
                    max(q["dt"]) <= (0.125 if j == 0 else 2.0) + 1.0e-8
                    for j, q in enumerate(v["steps"])
                ),
                "Previous cap changed",
            )
            data = load_arrays(fp)
            scores = original(mw, data["prediction"], data["reference"]).score()[0]
            for k, x in scores.items():
                np.testing.assert_allclose(
                    x, v["metrics"][k], rtol=1.0e-10, atol=1.0e-13
                )
            key = audit.key(mw, arm, i, "regular")
            z[key] = reduce_path(data["prediction"], mw, z)
            meta["records"][key] = {
                "model": model["snapshot"]["sha256"],
                "complete": True,
                "inner": sum(sum(s["inner"]) for s in v["steps"]),
                "calls": sum(s["accepted"] for s in v["steps"]),
                "seconds": v["seconds"],
                "input": sha(p),
            }


def native(meta, z, weights, paired):
    audit_common.verify(paired)
    files = load_arrays(paired / "paths.npz")
    spec = read(paired / "manifest.json")
    manifest = read(weights / "manifest.json")
    require(
        manifest["selection"] == meta["selection"], "Export from a different selection"
    )
    meta.update(
        paired=sha(paired / "manifest.json"), export=sha(weights / "manifest.json")
    )
    for name in z:
        if name.startswith(("target_", "rho_")):
            np.testing.assert_array_equal(z[name], files[name])
    for i, arm in product(audit.ORDERS, (audit.A, audit.D)):
        role, bit = ("reference", "a") if arm == audit.A else ("primary", "d")
        seed = str(audit.SEEDS[i])
        name = audit.label(arm, i)
        fingerprint = meta["models"][name]["sha256"]
        require(
            manifest["roles"][role]["orders"][seed] == fingerprint,
            "Different checkpoints",
        )
        art = manifest["artifacts"][fingerprint]
        require(
            spec["models"][str(i)][role + "-" + seed]
            == [art["native_sha"], art["checksum"]]
            and sha(weights / art["native"]) == art["native_sha"]
            and sha(weights / art["file"]) == art["checksum"],
            "Different export",
        )
        for mw in audit.POWERS:
            name0 = audit_common.key(i, mw, "compact", "free")
            key = audit.key(mw, arm, i, "quarter")
            ok = spec["records"][name0]["complete"]
            extra = {}
            if ok:
                y = files[name0 + "_" + bit]
                c = files[name0 + "_" + bit + "_steps"]
                z["native_" + key] = y
                extra = {"calls": len(c), "inner": int(c[:, 3].sum())}
            meta["native"][key] = {"complete": ok, **extra}


def block(base, root, device, mw, index, z, meta):
    original_block = device == "cpu"
    folder = root / device / f"{mw}-{index}"
    cfg = read(folder / "setup.json")
    plan = run.configuration(base, mw, index, device)
    receipt = read(folder / "done.json")
    env = cfg["runtime"]
    require(
        cfg == {**plan, "runtime": env}
        and env["x64"]
        and env["backend"] == device
        and cfg["selection"] == meta["selection"]
        and receipt["setup"] == sha(folder / "setup.json")
        and len(receipt["files"]) == 84,
        "Changed dense block",
    )
    if original_block:
        if meta["cpu"] is None:
            meta["cpu"] = env
        require(meta["cpu"] == env, "Mixed CPU environments")
    else:
        meta["gpu"][str(mw)] = env
    meta["sources"][f"{device}_{mw}_{index}"] = sha(folder / "done.json")
    for arm in audit.ARMS:
        tag = audit.label(arm, index)
        require(cfg["models"][tag] == meta["models"][tag], "Different parameters")
        first = None
        for p in run.POLICIES:
            key = audit.key(mw, arm, index, p)
            pathkey = key if original_block else "gpu_" + key
            data, rec, f = run.trial(folder, receipt["setup"], tag, p)
            require(receipt["files"][f.name] == sha(f), "Changed member")
            cost = {}
            if data is not None:
                if first is not None:
                    run.prefix(first, data)
                first = data
                y = data["internal_state"][data["targets"]]
                z[pathkey] = reduce_path(y, mw, z)
                z[pathkey + "_steps"] = data["calls"]
                cost = {
                    "calls": len(data["calls"]),
                    "inner": int(data["calls"][:, 3].sum()),
                }
            item = {
                "model": meta["models"][tag]["sha256"],
                "complete": data is not None,
                "seconds": rec["seconds"],
                "input": sha(f),
                "reason": rec.get("reason"),
                **cost,
            }
            meta["records" if original_block else "gpu_records"][key] = item
    print("Bound", device, mw, index, flush=True)


def run_report(base, root, weights, paired, dest, gpu, check_only):
    meta, proof = verified_inputs(base)
    z = {}
    meta["targets"] = reference(z)
    z["scale"] = np.asarray(read(EX / "checks/training_windows.json")["scales"]) / UNITS
    native(meta, z, weights, paired)
    original_forecasts(base, meta, proof, z)
    print("Original", len(meta["records"]), "native", len(meta["native"]), flush=True)
    for mw in gpu:
        block(base, root, "gpu", mw, 0, z, meta)
    if check_only:
        return
    for mw, i in product(audit.POWERS, audit.ORDERS):
        block(base, root, "cpu", mw, i, z, meta)
    tables = audit.compute(z, meta)
    dest = output(dest)
    with exclusive(dest), TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        shutil.copyfile(Path(audit.__file__), stage / "audit_deployed.py")
        shutil.copyfile(run.DOC, stage / run.DOC.name)
        save_arrays(stage / "paths.npz", **z)
        for k, rows in tables.items():
            table(stage / (k + ".csv"), rows)
        meta.update(
            code=sha(Path(__file__)),
            audit=sha(Path(audit.__file__)),
            doc=sha(run.DOC),
            arrays=sha(stage / "paths.npz"),
            tables={k: sha(stage / (k + ".csv")) for k in tables},
        )
        seal(stage / "manifest.json", meta)
        audit.verify(stage, paired)
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
            q = dest / p.name
            require(
                not q.exists() or sha(p) == sha(q),
                "Refusing to overwrite a different comparison",
            )
            p.replace(q)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "root", "weights", "paired", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--gpu", nargs="*", type=int, choices=(19, 23), default=(19, 23))
    cli.add_argument("--check-only", action="store_true")
    run_report(**vars(cli.parse_args()))
