"""Paired CPU timing against a bare stock checkpoint, checked against separate replay outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, VAL, require

from . import bundle_head, particle_fast
from .freeze import dense_table

MODES = ("automatic", "matrix")


def benchmark(bundle, original, dest, method):
    root = output(dest / method)
    seal(
        root / "experiment.json",
        dict(
            method=method,
            bundle=sha(bundle / "manifest.json"),
            code=sha(Path(__file__)),
            impl=sha(Path(particle_fast.__file__)),
            stock=sha(original / "resolved.qlknn"),
        ),
    )
    saved = bundle_head.addon
    try:
        if method == "matrix":
            bundle_head.addon = SimpleNamespace(
                with_torax=lambda folder: particle_fast.with_torax(folder, matrix=True)
            )
        bundle_head.bench(original, bundle, root)
    finally:
        bundle_head.addon = saved


def check(dest, prior, bundle):
    logged = read(prior / "done.json")
    require(logged["setup"] == sha(prior / "setup.json"), "Unmatched incidence")
    pairs = []
    summaries = []
    proofs = {}
    for method in MODES:
        src = dest / method
        meta = read(src / "experiment.json")
        records = read(src / "done.json")
        proofs[method] = [sha(src / k) for k in ("experiment.json", "done.json")]
        require(
            meta["method"] == method
            and meta["code"] == sha(Path(__file__))
            and meta["impl"] == sha(ROOT / "four/particle_fast.py")
            and meta["bundle"] == sha(bundle / "manifest.json")
            and meta["stock"] == read(bundle / "manifest.json")["files"]["base.qlknn"]
            and records["setup"] == sha(src / "setup.json")
            and records["table"] == sha(src / "runtime.csv")
            and read(src / "setup.json")["code"] == sha(ROOT / "four/bundle_head.py"),
            "Changed implementation",
        )
        with (src / "runtime.csv").open() as f:
            rows = list(csv.DictReader(f))
        bank = {(r["model"], int(r["power"]), r["scheme"]): r for r in rows}
        require(len(rows) == len(bank) == 16, "Unpaired runtime measurements")
        for mw in (VAL, *TEST):
            for rule in ("resolved", "short"):
                rec = dict(method=method, mw=mw, scheme=rule)
                for kind, control in (("base", "A0base"), ("head", "A0tail")):
                    stem = f"{kind}_{mw}_{rule}"
                    fp = src / (stem + ".npz")
                    key = f"{rule}_{control}_{mw}"
                    original = prior / (key + ".npz")
                    require(
                        sha(fp) == records["profiles"][stem]
                        and logged["records"][key] == sha(original.with_suffix(".json"))
                        and read(original.with_suffix(".json"))["data"] == sha(original),
                        "Stale trajectory",
                    )
                    actual = load_arrays(fp)
                    ref = load_arrays(original)["prediction"]
                    pred = actual["internal_state"][actual["targets"]]
                    gap = float(np.max(abs(pred / ref - 1.0)))
                    r = bank[kind, mw, rule]
                    rec[kind + "_gap"] = gap
                    rec[kind + "_seconds"] = float(r["elapsed"])
                    rec[kind + "_calls"] = int(r["calls"])
                    for field in ("score", "te_keV", "ne_1e19_m3"):
                        rec[kind + "_" + field] = float(r[field])
                    require(
                        len(actual["calls"]) == int(r["calls"])
                        and pred.shape == ref.shape == (41, 25, 3)
                        and np.isfinite(gap),
                        "Invalid rollout",
                    )
                    if method == "matrix":
                        z = load_arrays(dest / MODES[0] / fp.name)
                        y = z["internal_state"][z["targets"]]
                        rec[kind + "_method_gap"] = float(np.max(abs(y / pred - 1.0)))
                        rec[kind + "_call_diff"] = len(z["calls"]) - len(actual["calls"])
                rec["ratio"] = rec["head_seconds"] / rec["base_seconds"]
                pairs.append(rec)
    dense_table(dest / "paired.csv", pairs)
    for mode in MODES:
        for scheme in ("resolved", "short", "all"):
            group = [
                r for r in pairs if r["method"] == mode and (scheme == "all" or r["scheme"] == scheme)
            ]
            a, b = [sum(r[k + "_seconds"] for r in group) for k in ("base", "head")]
            peak = max(max(r["base_gap"], r["head_gap"]) for r in group)
            mismatch = max(max(r.get(k + "_method_gap", 0.0) for k in ("base", "head")) for r in group)
            summaries.append(
                dict(
                    method=mode,
                    scheme=scheme,
                    pairs=len(group),
                    base_seconds=a,
                    head_seconds=b,
                    ratio=b / a,
                    median=np.median([r["ratio"] for r in group]),
                    replay_max=peak,
                    method_max=mismatch,
                )
            )
            print("COST", mode, scheme, a, b, b / a, peak, mismatch, flush=True)
    dense_table(dest / "summary.csv", summaries)
    seal(
        dest / "audit.json",
        dict(
            proofs=proofs,
            reference=sha(prior / "done.json"),
            summary=sha(dest / "summary.csv"),
            pairs=sha(dest / "paired.csv"),
        ),
    )
    require(
        max(max(q["method_max"], q["replay_max"]) for q in summaries) < 1e-6, "Review numerical drift"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "original", "prior", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("mode", choices=(*MODES, "report"))
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        if args.mode == "report":
            check(args.dest, args.prior, args.bundle)
        else:
            benchmark(args.bundle, args.original, args.dest, args.mode)
