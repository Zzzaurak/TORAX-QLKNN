"""Export matched post-startup caps and output corrections to the offline explorer."""

from __future__ import annotations

import csv
from itertools import product

import numpy as np

from multistep.files import read, sha
from multistep.protocol import require

from .audit_later import FIELDS, HELD, LIMITS, MODELS, verify
from .audit_offsets import METHODS, load, rebuild
from .view_native import FILES

CURVES = ("raw", "linear", "shrink")


def linked(data, before, transfer):
    """Bind the one-second run to the paired CPU runs in both calibration archives."""
    require(before and transfer, "Supply both native and transfer calibration archives")
    require(set(transfer["models"]) == set(MODELS) - {"avgA"}, "Unmatched transfer group")
    for name, mw, level in product(MODELS, HELD, (1, 2)):
        key = f"{mw}/{level}/80"
        if name == "avgA":
            cpu = before["scores"][key][list(FILES).index("avgA")]
        else:
            cpu = transfer["calibrated"][key][transfer["models"].index(name)]
        gpu = data[f"{name}/one/{mw}/{level}"]["scores"]
        for m in METHODS:
            require(cpu[m] is not None, "Missing calibration control")
            np.testing.assert_allclose(
                cpu[m][:3], np.asarray(gpu[m])[[1, 0, 2]], atol=2e-11, rtol=0
            )


def entries(z, name, cap, beta, mw, j):
    initial = {"truth": z["train"], "prediction": z[f"train_{name}_{cap}"]}
    raw = z[f"raw_{name}_{cap}_{mw}"]
    values = rebuild(initial, raw, str(mw), beta)
    w = z[f"w_{mw}_{j}"][1:, :, None]
    ref = z[f"y_{mw}_{j}"][1:]
    curves = {}
    scores = {}
    for method in METHODS:
        err2 = ((values[method][1:] - ref) ** 2 * w).sum(axis=1)
        require(err2.shape == (40, 3) and np.isfinite(err2).all(), "Incomplete field scores")
        scores[method] = np.sqrt(err2.mean(axis=0)).tolist()
        if method in CURVES:
            curves[method] = np.sqrt(err2.T).round(9).tolist()
    return {"series": curves, "scores": scores}


def contents(source, before, transfer):
    if source is None:
        return None
    proof = sha(source / "proof.json")
    selected = verify(source)["chosen"]
    doc = read(source / "proof.json")
    z = load(source, "profiles.npz")
    with (source / "coefficients.csv").open(newline="") as f:
        params = {
            f"{r['model']}/{r['cap']}": [float(r[k]) for k in FIELDS] for r in csv.DictReader(f)
        }
    data = {}
    for name, cap, mw, j in product(MODELS, LIMITS, HELD, (1, 2)):
        beta = np.array(params[f"{name}/{cap}"])
        data[f"{name}/{cap}/{mw}/{j}"] = entries(z, name, cap, beta, mw, j)
    linked(data, before, transfer)
    require(
        sha(source / "proof.json") == proof
        and all(sha(source / k) == h for k, h in doc["files"].items()),
        "Corrections changed during assembly",
    )
    return {
        "models": MODELS,
        "limits": LIMITS,
        "selected": selected,
        "values": data,
        "beta": params,
        "receipt": proof,
    }
