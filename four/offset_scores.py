"""Validate the training-only calibration and record raw and corrected profile errors."""

from __future__ import annotations

import argparse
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
    verify_inputs,
    writer,
)
from multistep.metrics import UNITS
from multistep.protocol import TIMES, require

from .device_paths import difference
from .explorer import table
from .freeze import dense_table
from .native_profile import POWERS
from .physical_data import ALL
from .portion import verified
from .portion_results import weights
from .power_anchors import COUNT, confirm, load_trial, plan, states, truth
from .profile_cases import models
from .profile_offset import read_anchor, variants
from .profile_scores import bank
from .view_native import FILES, contents, read_export


def metrics(y, reference, w, stop):
    require(stop in (4, 80) and len(y) == 41, "Wrong duration")
    n = stop // 2 + 1
    require(len(reference) >= n and w.shape == reference.shape[:2], "Missing reference")
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=1.0e-12)
    e = np.sum((y[1:n] - reference[1:n]) ** 2 * w[1:n, :, None], axis=1)
    ti, te, ne = np.sqrt(e.mean(axis=0))
    r = {
        "ti": ti,
        "te": te,
        "ne": ne,
        "te_2": np.sqrt(e[0, 1]),
        "te_end": np.sqrt(e[-1, 1]),
        "minimum": y[1:n].min(),
        "positive": bool(y[1:n].min() > 0),
    }
    if stop == 80:
        r.update(
            te_to78=np.sqrt(np.mean(e[:-1, 1])),
            ne_to78=np.sqrt(np.mean(e[:-1, 2])),
            te_no_events=np.sqrt(np.mean(e[~np.isin(TIMES[1:], [2, 20, 22]), 1])),
            te_no_first=np.sqrt(np.mean(e[1:, 1])),
        )
    return r


def copy(src, dest):
    with writer(dest) as f:
        f.write(src.read_bytes())
    require(sha(src) == sha(dest), "Inconsistent copy")


def fixed(root, dest, key):
    folder = root / "power_anchors" / key
    path, _ = read_export(root, key)
    spec = read(folder / "setup.json")
    require(
        spec["env"]["backend"] == "cpu"
        and spec["env"]["x64"]
        and spec == plan(path, key, spec["env"]),
        "Unexpected training plan",
    )
    sig = sha(folder / "setup.json")
    require(
        read(folder / "fit.json") == confirm(folder, sig, spec["model"]), "Changed training data"
    )
    out = folder / "controls"
    expected = {
        "fit": sha(folder / "fit.json"),
        "inputs": verify_inputs([states(m) for m in POWERS]),
    }
    receipt = read(out / "done.json")
    require(
        read(out / "setup.json") == expected
        and receipt["setup"] == sha(out / "setup.json")
        and set(receipt["records"]) == set(map(str, POWERS)),
        "Missing control powers",
    )
    copy(folder / "anchors.npz", dest / "anchors" / (key + ".npz"))
    anchor = read_anchor(folder / "anchors.npz")
    return out, receipt, anchor


def old(root, dest, sources):
    rows = []
    gaps = []
    anchors = {}
    info = contents(root, None, table)
    inputs = {}
    sources["native"] = info["receipts"]
    for key, stem in FILES.items():
        out, receipt, anchor = fixed(root, dest, key)
        sources[key] = sha(out / "done.json")
        anchors[key] = anchor
        for mw in POWERS:
            raw, link = load_trial(out, receipt["setup"], mw)
            require(link == receipt["records"][str(mw)], "New output digest")
            name = f"{mw}_{COUNT}.npz"
            gpu = root / "native_profile" / stem
            q = difference(load_arrays(out / name), load_arrays(gpu / name))
            gaps.append({"power": mw, "model": key, **q})
            choices = variants(anchor["truth"], anchor["prediction"], anchor["weight"], raw, mw)
            save_arrays(dest / "predictions" / f"{mw}-{key}.npz", t=TIMES, y=raw)
            for level in (1, 2):
                y, w, rho, h = truth(mw, coarse=(level == 1))
                np.testing.assert_allclose(anchor["rho"], rho, rtol=1.0e-12)
                base = f"{mw}-{level}"
                if base not in inputs:
                    inputs[base] = h
                    save_arrays(dest / "reference" / (base + ".npz"), t=TIMES, rho=rho, y=y, w=w)
                require(inputs[base] == h, "Changed test label")
                for variant, pred in choices.items():
                    record = metrics(pred, y, w, 80)
                    rows.append(
                        {
                            "case": mw,
                            "model": key,
                            "method": variant,
                            "level": level,
                            "end": 80,
                            **record,
                        }
                    )
    sources["power"] = inputs
    require(len(rows) == 160 and len(gaps) == 16, "Incomplete power comparisons")
    dense_table(dest / "device.csv", gaps)
    return rows, anchors


def physical(root, dest, profiles, anchors):
    doc = read(profiles / "proof.json")
    require(
        not doc["failed"]
        and doc["end"] in (18, 80)
        and doc["files"]["scores"] == sha(profiles / "scores.csv")
        and set(doc["sources"]) == set(ALL),
        "Missing physical controls",
    )
    end = doc["end"]
    stops = (4, 80) if end == 80 else (4,)
    prior = {
        (r["case"], r["model"], r["level"], r["end"]): r
        for r in table(profiles / "scores.csv")
        if r["steps"] == COUNT and r["end"] in stops
    }
    require(len(prior) == len(ALL) * len(FILES) * 2 * len(stops), "Wrong coverage")
    saved = []
    catalog = models(root)
    for case in ALL:
        folder = root / ("portion80" if end == 80 else "portion")
        info = doc["sources"][case]
        refs = {}
        for level in (1, 2):
            v, meta = verified(folder, case, level, end)
            require(meta["profiles"] == info["references"][level - 1], "Different reference")
            idx = v["indices"][: max(stops) // 2 + 1]
            np.testing.assert_allclose(v["t"][idx], TIMES[: len(idx)], rtol=0, atol=1.0e-8)
            mask = (v["rho"] >= 0.25) & (v["rho"] < 0.90)
            y = v["y"][idx][:, mask] / UNITS
            w = weights(v["rho"], v["volume"][idx])[:, mask]
            rho = v["rho"][mask]
            refs[level] = (y, w)
            save_arrays(
                dest / "reference" / f"{case}-{level}.npz", t=TIMES[: len(idx)], rho=rho, y=y, w=w
            )
        predictions, source = bank(root, case, catalog, meta["setup"], matched=True)
        require(source == info["cases"], "Changed transfer trajectories")
        for key, a in anchors.items():
            _, identity = read_export(root, key)
            require(catalog[key][1]["sha256"] == identity, "Different exported model")
            np.testing.assert_allclose(a["rho"], rho, rtol=1.0e-12, atol=1.0e-14)
            z = predictions[key, COUNT]
            require(z is not None, "Missing full forecast")
            raw = z["internal_state"][z["targets"]][:, mask] / UNITS
            choices = variants(a["truth"], a["prediction"], a["weight"], raw)
            save_arrays(dest / "predictions" / f"{case}-{key}.npz", t=TIMES, y=raw)
            for level, stop in product((1, 2), stops):
                record = prior[case, key, level, stop]
                y, w = refs[level]
                for label, pred in choices.items():
                    r = metrics(pred, y, w, stop)
                    if label == "raw":
                        for k in ("ti", "te", "ne"):
                            np.testing.assert_allclose(record[k], r[k], atol=1.0e-13, rtol=1.0e-11)
                    saved.append(
                        {
                            "case": case,
                            "model": key,
                            "method": label,
                            "level": level,
                            "end": stop,
                            "passed": record["passed"],
                            "peak": record["peak"],
                            **r,
                        }
                    )
    return saved


def report(root, dest, profiles=None):
    with exclusive(dest):
        sources = {}
        rows, anchors = old(root, dest, sources)
        if profiles is not None:
            rows.extend(physical(root, dest, profiles, anchors))
            sources["transfer"] = sha(profiles / "proof.json")
        dense_table(dest / "scores.csv", rows)
        for name, target in [
            ("profile_offset.py", "profile_offset.py"),
            ("PROFILE_OFFSET.zh-CN.md", "README.md"),
            ("audit_offsets.py", "audit_offsets.py"),
        ]:
            copy(ROOT / "four" / name, dest / target)
        files = {
            p.relative_to(dest).as_posix(): sha(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
            and p.suffix in (".npz", ".py", ".csv", ".md")
            and not p.name.startswith(".")
        }
        seal(
            dest / "manifest.json",
            {
                "files": files,
                "sources": sources,
                "code": sha(Path(__file__)),
                "rows": len(rows),
                "steps": COUNT,
            },
        )
        print("OFFSET", len(rows), "nonpositive", sum(not r["positive"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--profiles", type=Path)
    args = cli.parse_args()
    report(args.base.resolve(), output(args.dest), args.profiles)
