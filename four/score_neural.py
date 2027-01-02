"""Bind paired 7_11 channel simulations to previous native and controlled predictions."""

from __future__ import annotations

import argparse
from itertools import product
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
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_neural as audit
from . import neural_channels as n
from .power_anchors import truth


def previous(weights, evaluation, single, pair, mask, mw, model):
    b = int(mask[0])
    if pair == "warm":
        p = single / model.stem
        log = p / f"{mw}_128_quarter.json"
        stamp = read(p / "done.json")
        spec = read(p / "setup.json")
        r = read(log)
        require(
            stamp["setup"] == sha(p / "setup.json") == r["setup"]
            and spec["inputs"]["model"] == sha(model)
            and stamp["files"][log.name] == sha(log)
            and r["complete"]
            and r["power"] == mw
            and (r["nominal"], r["cap"]) == (128, "quarter")
            and r["data"] == sha(log.with_suffix(".npz")),
            "Unverified compact control",
        )
        z = load_arrays(log.with_suffix(".npz"))
        n.check(z, n.SCHEDULES["compact"])
        return z["internal_state"][z["targets"]], sha(log)
    seed = n.SEEDS[int(pair)]
    role = read(weights / "manifest.json")["roles"][("reference", "primary")[b]]
    key = role["orders"][str(seed)]
    p = evaluation / f"{role['sampler']}-{role['strategy']}-120-{seed}"
    log = p / f"{mw}.json"
    r = read(log)
    stamp = read(p / "complete.json")
    require(
        read(p / "model.json")["snapshot"]["sha256"] == key
        and stamp["model"] == sha(p / "model.json") == r["binding"]
        and stamp["records"][str(mw)] == sha(log)
        and r["complete"]
        and r["data"] == sha(log.with_suffix(".npz"))
        and r["power"] == mw,
        "Unverified original run",
    )
    return load_arrays(log.with_suffix(".npz"))["prediction"], sha(log)


def reference(arrays):
    proofs = {}
    for mw, grid in product(audit.POWERS, audit.GRIDS):
        y, w, rho, proof = truth(mw, coarse=grid == "basic")
        k = audit.reference_key(mw, grid)
        arrays[k] = y
        arrays[k + "_weight"] = w
        proofs[k] = proof
        np.testing.assert_array_equal(arrays.setdefault(f"rho_{mw}", rho), rho)
    return proofs


def load_trial(folder, receipt, sig, mw, scheme):
    p = folder / f"{mw}_{scheme}.json"
    rec = read(p)
    require(
        receipt["files"][p.name] == sha(p)
        and rec["setup"] == sig
        and (rec["power"], rec["schedule"]) == (mw, scheme),
        "Unpaired run receipt",
    )
    if not rec["complete"]:
        return None, {"complete": False, "reason": rec["reason"]}
    data = p.with_suffix(".npz")
    require(sha(data) == rec["data"], "Changed solver outputs")
    z = load_arrays(data)
    counts = n.check(z, n.SCHEDULES[scheme])
    require(counts == rec["counts"] and rec["seconds"] > 0, "Changed solver costs")
    pred = z["internal_state"][z["targets"]]
    stats = n.original(mw, pred).score()[0]
    keys = ("ti_keV", "te_keV", "ne_1e19_m3")
    fine = [stats[k] for k in keys]
    np.testing.assert_allclose(fine, [rec["score"][k] for k in keys], rtol=1e-11, atol=1e-13)
    return pred, {
        "complete": True,
        "fine": fine,
        "calls": counts["calls"],
        "inner": counts["inner"],
        "seconds": rec["seconds"],
        "digest": rec["data"],
    }


def collect(args):
    env = None
    arrays = {}
    proofs = reference(arrays)
    runs = {}
    snapshots = {}
    for pair, mask in product(args.pairs, n.MASKS):
        files, example = n.pair_files(args.weights, args.warm, pair)
        folder = args.root / (pair + "-" + mask)
        receipt = read(folder / "done.json")
        setup = read(folder / "setup.json")
        if env is None:
            env = setup["env"]
        design, cfg = n.design(files, example, pair, mask, env)
        require(
            env["x64"]
            and setup == design
            and receipt["setup"] == sha(folder / "setup.json")
            and receipt["inputs"]["gap"] <= 1.0e-8
            and len(receipt["files"]) == 8,
            "Unverified model comparison",
        )
        snapshots[pair] = setup["models"]
        proofs[folder.name] = sha(folder / "done.json")
        missing = 0
        cells = np.array(cfg["weight"]) > 0
        require(cells.sum() == 16, "Wrong forecast support")
        for mw, scheme in product(n.native.POWERS, n.SCHEDULES):
            key = audit.names(pair, mw, scheme, mask)
            y, r = load_trial(folder, receipt, receipt["setup"], mw, scheme)
            runs[key] = r
            if y is None:
                missing += 1
                continue
            arrays[key] = y[:, cells] / UNITS
            if audit.active_control(pair, mask, scheme):
                z, h = previous(
                    args.weights,
                    args.evaluation,
                    args.single,
                    pair,
                    mask,
                    mw,
                    files[int(mask[0])],
                )
                arrays["previous_" + key] = z[:, cells] / UNITS
                proofs["previous_" + key] = h
        require(receipt["failed"] == missing, "Wrong failure count")
    return arrays, {
        "env": env,
        "records": runs,
        "inputs": proofs,
        "models": snapshots,
        "pairs": args.pairs,
    }


def export(args):
    dest = output(args.dest)
    with exclusive(dest), TemporaryDirectory(dir=dest) as tmp:
        p = Path(tmp)
        arrays, meta = collect(args)
        tables = audit.compute(arrays, meta["records"], args.pairs)
        counts = {}
        for key, values in tables.items():
            if values:
                table(p / (key + ".csv"), values)
                counts[key] = sha(p / (key + ".csv"))
        save_arrays(p / "profiles.npz", **arrays)
        binding = {
            **meta,
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
            "profiles": sha(p / "profiles.npz"),
            "tables": counts,
        }
        seal(p / "manifest.json", binding)
        if args.pairs == list(n.PAIRS):
            audit.verify(p)
        else:
            print("Subset review", args.pairs)
        require(
            not (dest / "manifest.json").exists() or read(dest / "manifest.json") == binding,
            "Different comparison",
        )
        for fp in sorted(p.iterdir(), key=lambda f: f.name == "manifest.json"):
            fp.replace(dest / fp.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("weights", "warm", "root", "evaluation", "single", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--pairs", nargs="+", choices=n.PAIRS, default=list(n.PAIRS))
    export(cli.parse_args())
