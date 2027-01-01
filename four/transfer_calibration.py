"""Export and score the calibration supplement after building the six-model archive."""

from __future__ import annotations

import argparse
import csv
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
)
from multistep.protocol import TIMES, require

from . import audit_calibration as audit
from . import audit_transfer
from .audit_series import indices
from .freeze import dense_table
from .offset_scores import copy, metrics
from .power_anchors import truth
from .profile_offset import apply, read_anchor
from .transfer_anchors import PROTOCOL, check
from .transfer_average import GROUPS, verified


def anchors(base, home):
    root = base / "transfer_average"
    verified(base)
    evidence, values = {}, {}
    for key in GROUPS:
        src = check(root, key)
        dest = home / "anchors" / f"{key}.npz"
        copy(src, dest)
        a = read_anchor(dest)
        require(sha(home.parent / "weights" / f"{key}.qlknn") == str(a["model"]), "Different model")
        evidence[key] = sha(src.parent / "fit.json")
        values[key] = a
    return evidence, values


def references(parent, case, level):
    if case in audit.NUMBERS and level == 1:
        y, w, r, _ = truth(int(case), coarse=True)
        ref = {"t": TIMES, "y": y, "weight": w, "rho": r}
        save_arrays(parent / "calibration" / "reference" / f"{case}-1.npz", **ref)
        return ref
    ref = load_arrays(parent / "reference" / f"{case}-{level}.npz")
    idx = indices(ref["t"], TIMES)
    return {"t": TIMES, "y": ref["y"][idx], "weight": ref["weight"][idx], "rho": ref["rho"]}


def score(parent, physical, values):
    with (parent / "scores.csv").open(newline="", encoding="utf8") as f:
        prior = {
            (r["case"], r["model"], int(r["level"]), int(r["end"])): r
            for r in csv.DictReader(f)
            if int(r["steps"]) == 128
        }
    rows = []
    cases = (*audit.NUMBERS, *(audit.PHYSICAL if physical else ()))
    for case in cases:
        legacy = case in audit.NUMBERS
        refs = {lv: references(parent, case, lv) for lv in (1, 2)}
        for k in GROUPS:
            name = f"forecasts/{case}-{k}-128.npz"
            raw = load_arrays(parent / name)
            table = apply(values[k], raw, int(case) if legacy else None)
            cuts = (80,) if legacy else (4, 80)
            for level, stop in product((1, 2), cuts):
                ref = refs[level]
                np.testing.assert_allclose(ref["rho"], values[k]["rho"], atol=1e-12, rtol=0)
                fields = {}
                if not legacy:
                    source = prior[case, k, level, stop]
                    fields = {"passed": source["passed"], "peak": source["peak"]}
                for tag, pred in table.items():
                    item = metrics(pred, ref["y"], ref["weight"], stop)
                    rows.append(
                        {
                            "case": case,
                            "model": k,
                            "method": tag,
                            "level": level,
                            "end": stop,
                            **fields,
                            **item,
                        }
                    )
    return rows


def build(base, parent):
    home = output(parent / "calibration")
    with exclusive(home):
        require(not (home / "manifest.json").exists(), "Calibration already exported")
        audit_transfer.verify(parent)
        m = read(parent / "manifest.json")
        fits, values = anchors(base, home)
        rows = score(parent, m["physical"], values)
        dense_table(home / "scores.csv", rows)
        for name in ("audit_calibration.py", "audit_offsets.py", "profile_offset.py"):
            copy(ROOT / "four" / name, home / name)
        copy(PROTOCOL, home / "README.md")
        files = {
            p.relative_to(home).as_posix(): sha(p)
            for p in sorted(home.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and "__pycache__" not in p.parts
        }
        seal(
            home / "manifest.json",
            {
                "parent": sha(parent / "manifest.json"),
                "physical": m["physical"],
                "fits": fits,
                "files": files,
                "rows": len(rows),
                "code": sha(Path(__file__)),
            },
        )
        audit.verify(home)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("averages", type=Path)
    args = parser.parse_args()
    build(args.base.resolve(), args.averages.resolve())
