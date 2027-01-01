"""Score calibration across integrators and attribute the exact change in corrected errors."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, TIMES, TRAIN, require

from . import audit_calibration
from . import calibration_steps as job
from .audit_offsets import check_row, coefficient, rebuild
from .audit_series import indices
from .freeze import dense_table
from .native_profile import POWERS
from .offset_scores import metrics
from .power_anchors import truth
from .profile_offset import fraction, interpolate, read_anchor, variants
from .transfer_anchors import check
from .transfer_average import GROUPS, verified

COUNTS = (64, 128, 256)


def components(raw, anchor, mw):
    require(mw in POWERS, "Expected a non-training power")
    i, j = (0, 1) if mw < 20 else (1, 2)
    p = anchor["prediction"]
    expected = interpolate(mw, TRAIN[i], TRAIN[j], p[i], p[j])
    return raw, expected, anchor["fraction"]


def decompose(a, b, y0, y1, target, w):
    """All terms are for rule 1 minus rule 0. The common power line cancels."""
    f0, b0, u = a
    f1, b1, v = b
    avg = (u + v) * 0.5
    parts = np.stack([avg * (f1 - f0), -avg * (b1 - b0), (v - u) * ((f1 - b1) + (f0 - b0)) * 0.5])
    np.testing.assert_allclose(parts.sum(axis=0)[1:], (y1 - y0)[1:], atol=2e-13, rtol=1e-10)
    errors = np.stack([y0 - target, y1 - target])[:, 1:]
    weight = w[1:, :, None]
    rmse = np.sqrt(((errors**2) * weight).sum(axis=2).mean(axis=1))
    num = (parts[:, 1:] * errors.sum(axis=0) * weight).sum(axis=2).mean(axis=1)
    denom = rmse.sum(axis=0)
    changes = np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)
    np.testing.assert_allclose(changes.sum(axis=0), rmse[1] - rmse[0], atol=2e-13)
    return changes


def training(base, parent, model):
    root = base / "transfer_average"
    anchor = check(root, model)
    require(
        sha(anchor) == sha(parent / "calibration/anchors" / (model + ".npz")),
        "Different calibration",
    )
    main = read_anchor(anchor)
    spectra = {128: main}
    d = root / "calibration_steps" / model
    meta = read(d / "done.json")
    header = read(d / "setup.json")
    env = header["env"]
    require(
        env["backend"] == "cpu"
        and env["x64"]
        and header == job.plan(root, model, env)
        and meta["setup"] == sha(d / "setup.json"),
        "Unexpected scheme",
    )
    inputs = {}
    for n in job.COUNTS:
        traces = []
        for mw in TRAIN:
            x, h = job.checked(d, meta["setup"], mw, n)
            inputs[f"{mw}_{n}.json"] = h
            traces.append(x)
        z = np.stack(traces)
        spectra[n] = {
            **main,
            "prediction": z,
            "fraction": fraction(main["truth"], z, main["weight"]),
        }
    require(inputs == meta["results"], "Wrong training files")
    for a in spectra.values():
        coefficient(a)
    return spectra, sha(d / "done.json")


def run(base, parent, dest):
    verified(base)
    audit_calibration.verify(parent / "calibration")
    proofs = {}
    rows = []
    terms = []
    fitted = []
    refs = {(mw, j): truth(mw, coarse=j == 1) for mw, j in product(POWERS, (1, 2))}
    with (parent / "calibration/scores.csv").open() as f:
        prior = {
            (int(r["case"]), r["model"], r["method"], int(r["level"])): r
            for r in csv.DictReader(f)
            if r["case"].isdigit()
        }
    require(len(prior) == 240, "Power scores missing")
    for model in GROUPS:
        anchors, proofs[model] = training(base, parent, model)
        for n, a in anchors.items():
            fitted.append(
                {
                    "model": model,
                    "steps": n,
                    "ti": a["fraction"][0],
                    "te": a["fraction"][1],
                    "ne": a["fraction"][2],
                }
            )
        for mw in POWERS:
            pred = {}
            parts = {}
            for n in COUNTS:
                a = anchors[n]
                z = load_arrays(parent / "forecasts" / f"{mw}-{model}-{n}.npz")
                raw = z["y"][indices(z["t"], TIMES)]
                parts[n] = components(raw, a, mw)
                y = pred[n] = variants(a["truth"], a["prediction"], a["weight"], raw, mw)
                other = rebuild(a, raw, str(mw), coefficient(a))
                for k, t in y.items():
                    np.testing.assert_allclose(t, other[k], rtol=1e-12, atol=1e-12)
                    for j in (1, 2):
                        target, w, r, _ = refs[mw, j]
                        np.testing.assert_allclose(r, a["rho"], rtol=1e-12, atol=1e-14)
                        vals = metrics(t, target, w, 80)
                        evidence = {"t": TIMES, "w": w, "y": target}
                        check_row({f: str(v) for f, v in vals.items()}, evidence, other[k], 80)
                        if n == 128:
                            check_row(prior[mw, model, k, j], evidence, other[k], 80)
                        rows.append(
                            {
                                "model": model,
                                "power": mw,
                                "steps": n,
                                "method": k,
                                "level": j,
                                **vals,
                            }
                        )
            for n, m in ((64, 128), (128, 256)):
                for j in (1, 2):
                    target, w, _, _ = refs[mw, j]
                    changes = decompose(
                        parts[n], parts[m], pred[n]["shrink"], pred[m]["shrink"], target, w
                    )
                    for i, field in enumerate(("ti", "te", "ne")):
                        terms.append(
                            {
                                "model": model,
                                "power": mw,
                                "before": n,
                                "after": m,
                                "level": j,
                                "metric": field,
                                "raw": changes[0, i],
                                "training": changes[1, i],
                                "coefficient": changes[2, i],
                                "delta": changes[:, i].sum(),
                            }
                        )
    require(len(rows) == 720 and len(terms) == 288 and len(fitted) == 18, "Wrong counts")
    for key in GROUPS:
        for n in COUNTS:
            sub = [
                r
                for r in rows
                if r["model"] == key and r["steps"] == n and r["power"] in TEST and r["level"] == 2
            ]
            print(
                "STEP",
                key,
                n,
                {
                    m: float(np.mean([r["te"] for r in sub if r["method"] == m]))
                    for m in ("raw", "shrink", "linear")
                },
            )
    tables = {"scores": rows, "contributions": terms, "coefficients": fitted}
    for k, v in tables.items():
        dense_table(dest / (k + ".csv"), v)
    seal(
        dest / "proof.json",
        {
            "code": sha(Path(__file__)),
            "training": proofs,
            "archive": sha(parent / "calibration/manifest.json"),
            "files": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "dest"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    with exclusive(output(a.dest)):
        run(a.base.resolve(), a.archive.resolve(), a.dest)
