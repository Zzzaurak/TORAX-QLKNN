"""Collect the locked power predictions and matched-control runs for independent NumPy checks."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    writer,
)
from multistep.metrics import FIELDS, UNITS
from multistep.protocol import TEST, VAL, require

from . import audit_series as audit
from .design import SEEDS
from .evidence import rows
from .explorer import table as parse
from .metrics import original
from .native_profile import STEPS
from .portion import verified
from .profile_cases import models as matched_models
from .profile_scores import bank
from .regime_score import cases
from .transfer_steps import inputs
from .transfer_test import CELLS, check_trajectory, tag
from .view_native import FILES
from .view_native import contents as native_data


class Archive:
    def __init__(self, dest):
        self.dest = dest
        self.sources = {}
        self.masks = {}
        self.observations = []
        self.paths = set()

    def reference(self, label, level, t, y, rho, volume, source):
        key = label, level
        require(key not in self.masks, "Cannot replace a reference")
        mask = (rho >= 0.25) & (rho < 0.90)
        require(mask.sum() == 16, "Invalid scoring cells")
        w = volume[:, mask]
        fp = f"reference/{label}-{level}.npz"
        save_arrays(
            self.dest / fp,
            t=t,
            rho=rho[mask],
            y=y[:, mask] / UNITS,
            weight=w / w.sum(axis=1, keepdims=True),
        )
        self.sources[fp] = source
        self.masks[key] = mask

    def record(self, study, case, model, n, z, stats, source):
        key = (study, case, model, n)
        require(key not in self.paths, "Repeated prediction")
        self.paths.add(key)
        name = f"{study}/{case}-{model}-{n}.npz"
        mask = self.masks[case, 2]
        save_arrays(self.dest / name, t=z["internal_t"], y=z["internal_state"][:, mask] / UNITS)
        self.sources[name] = source
        for (level, stop), s in stats.items():
            np.testing.assert_array_equal(mask, self.masks[case, level])
            basic = [
                s[k]
                for k in (
                    ["ti", "te", "ne"]
                    if study == "physical"
                    else ["ti_keV", "te_keV", "ne_1e19_m3"]
                )
            ]
            self.observations.append(
                dict(
                    study=study,
                    case=case,
                    model=model,
                    steps=n,
                    later=2 if n == 16 else 1,
                    level=level,
                    end=stop,
                    reference=f"reference/{case}-{level}.npz",
                    prediction=name,
                    **dict(zip(audit.FIELDS[:3], basic, strict=True)),
                    dense_te=None if n == 16 else s["dense_te"],
                )
            )

    def finish(self, sections):
        for src, filename in (
            ("audit_series.py", "audit_series.py"),
            ("SERIES.zh-CN.md", "README.md"),
        ):
            with writer(self.dest / filename) as f:
                f.write((ROOT / "four" / src).read_bytes())
        records = sorted(
            self.observations,
            key=lambda r: (r["case"], r["level"], r["study"], r["model"], r["steps"], r["end"]),
        )
        table(self.dest / "scores.csv", records)
        bound = {
            k: sha(self.dest / k)
            for k in [*self.sources, "scores.csv", "audit_series.py", "README.md"]
        }
        seal(
            self.dest / "manifest.json",
            dict(
                format=1,
                sections=list(sections),
                sources=self.sources,
                files=bound,
                code=sha(Path(__file__)),
                predictions=len(self.paths),
                records=len(records),
            ),
        )
        audit.verify(self.dest, sections)


def powers(dest):
    for mw in (VAL, *TEST):
        path = REF / f"{mw}MW/fine_all_steps.npz"
        verify_inputs([path])
        d = load_arrays(path)
        y = np.stack([d[k] for k in FIELDS], axis=-1)
        dest.reference(str(mw), 2, d["t_s"], y, d["rho"], d["volume_m3"], sha(path))


def export_native(base, dest):
    receipt = native_data(base, None, parse)
    for key, label in FILES.items():
        folder = base / "native_profile" / label
        for r in rows(folder / "scores.csv"):
            mw, n = r["power"], int(r["nominal"])
            fp = folder / f"{mw}_{n}.npz"
            require(r["complete"] == "True" and r["data"] == sha(fp), "Incomplete native data")
            dest.record(
                "native",
                mw,
                key,
                n,
                load_arrays(fp),
                {(2, 80): r},
                [receipt["receipts"][label], sha(fp)],
            )


def export_expanded(base, scores, dest):
    source = base / "transfer_test"
    lock = read(source / "lock.json")
    require(lock["validation"] == sha(source / "val.csv"), "Changed validation results")
    summary = {}
    for name in ("val", "by_power"):
        for r in rows(source / (name + ".csv")):
            require(r["complete"] == "True", "Incomplete baseline")
            summary[r["model"], int(r["power"])] = r
    receipt = read(scores / "proof.json")
    require(
        receipt["files"]["profiles"] == sha(scores / "profiles.csv") and receipt["failed"] == 0,
        "Missing aligned comparisons",
    )
    metrics = {
        (r["model"], int(r["seed"]), int(r["power"]), int(r["steps"])): r
        for r in rows(scores / "profiles.csv")
    }
    require(len(summary) == 120 and len(metrics) == 240, "Missing scores")
    for power in (VAL, *TEST):
        key = str(power)
        models = inputs(base, power)[0]
        sub = base / "transfer_steps" / key
        require(receipt["source"][key] == sha(sub / "complete.json"), "Changed trajectory list")
        for (pre, orig), s in product(CELLS, SEEDS):
            folder, meta = check_trajectory(base, pre, orig, s)
            model = tag(pre, orig, s)
            if power == VAL:
                fp = folder / "val.npz"
                digest = meta["profiles"]
            else:
                fp = source / model / (key + ".npz")
                digest = read(fp.with_suffix(".json"))["data"]
                require(
                    read(fp.with_suffix(".json"))["binding"]
                    == sha(source / model / "model.json"),
                    "Unbound baseline",
                )
            require(sha(fp) == digest, "Changed baseline array")
            d = load_arrays(fp)
            y = d["prediction"]
            original(power, y, d["reference"])
            z = {"internal_t": np.arange(0.0, 81.0, 2.0), "internal_state": y}
            dest.record(
                "expanded",
                key,
                model,
                16,
                z,
                {(2, 80): summary[model, power]},
                [lock["keys"][model], digest],
            )
        for r, z, link in cases(sub):
            name = r["model"]
            n = {v: k for k, v in STEPS.items()}[r["method"]]
            require(
                z is not None and models[name][1]["sha256"] == r["weight"], "Missing expansion"
            )
            data = metrics[name[:-1], SEEDS[int(name[-1])], power, n]
            dest.record(
                "expanded",
                key,
                name,
                n,
                z,
                {(2, 80): data},
                [receipt["source"][key], link, r["weight"]],
            )


def physical(base, scores, dest):
    proof = read(scores / "proof.json")
    require(
        not proof["failed"]
        and proof["end"] == 80
        and proof["files"]["scores"] == sha(scores / "scores.csv"),
        "Unfinished physical evaluation",
    )
    table = {
        (r["case"], r["model"], int(r["steps"]), int(r["level"]), int(r["end"])): r
        for r in rows(scores / "scores.csv")
    }
    catalog = matched_models(base)
    for case in audit.SCENARIOS:
        info = proof["sources"][case]
        for level in (1, 2):
            grid, meta = verified(base / "portion80", case, level, 80)
            require(meta["profiles"] == info["references"][level - 1], "Changed labels")
            dest.reference(
                case, level, grid["t"], grid["y"], grid["rho"], grid["volume"], meta["profiles"]
            )
        trials, evidence = bank(base, case, catalog, meta["setup"], matched=True)
        require(evidence == info["cases"], "Unmatched controls")
        for (name, n), z in trials.items():
            require(z is not None, "Missing rollouts")
            vals = {
                (level, end): table[case, name, n, level, end]
                for level, end in product((1, 2), (4, 80))
            }
            dest.record(
                "physical",
                case,
                name,
                n,
                z,
                vals,
                [evidence["profile_matched"], catalog[name][1]["sha256"]],
            )


def collect(base, scores, dest, sections=audit.SECTIONS):
    require(
        len(set(sections)) == len(sections) > 0 and set(sections) <= set(audit.SECTIONS),
        "No studies or repeated studies",
    )
    with exclusive(output(dest)):
        bundle = Archive(dest)
        if set(sections) & {"native", "expanded"}:
            powers(bundle)
        if "native" in sections:
            export_native(base, bundle)
        if "expanded" in sections:
            export_expanded(base, scores / "transfer_step_summary", bundle)
        if "physical" in sections:
            physical(base, scores / "profile80", bundle)
        bundle.finish(sections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "scores", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sections", choices=audit.SECTIONS, nargs="+", default=audit.SECTIONS)
    args = parser.parse_args()
    collect(args.base.resolve(), args.scores, args.dest, args.sections)
