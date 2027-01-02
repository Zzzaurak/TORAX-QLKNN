"""Compare a displaced heat source on two prescribed backgrounds, at 2 and 4 s."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, read, sha
from multistep.protocol import require

from . import audit_location as study
from .profile_cases import models

PAIRS = tuple((case, "control") for case in study.BACKGROUNDS) + (
    ("current", "boundary"),
    ("circular", "jprofile"),
)


def traces(inputs, case, baseline):
    """Two differences of heat responses, indexed by output, field, radius."""
    q = {}
    for level in study.LEVELS:
        ref = study.interaction(
            inputs, case, baseline, lambda x, lv=level: study.sample(x, lv)[0]
        )
        q[str(level)] = np.swapaxes(ref, 1, 2).round(11).tolist()
    pred = {}
    for i, key in enumerate(study.MODELS):
        v = study.interaction(inputs, case, baseline, lambda x, k=i: study.prediction(x, k))
        if v is not None:
            pred[key] = np.swapaxes(v, 1, 2).round(11).tolist()
    return {"reference": q, "forecasts": pred}


def pack(folder, expected):
    receipt = sha(folder / "manifest.json")
    spec = read(folder / "inputs.json")
    require(
        not spec["pilot"]
        and spec["weights"] == expected
        and spec["audit"] == sha(Path(study.__file__)),
        "Use the full audited combination study with matching weights",
    )
    study.verify(folder)
    inputs = {(a, k): load_arrays(folder / (a + "-" + k + ".npz")) for a, k in study.sets(False)}
    rho = inputs["standard", "control"]["rho"]
    curves = {f"{a}/{b}": traces(inputs, a, b) for a, b in PAIRS}

    def rows(name):
        with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)

    quality = {
        r["location"] + "/" + r["case"]: [float(r["peak"]), r["passed"] == "True"]
        for r in rows("quality")
    }
    profiles = {}
    for r in rows("profiles"):
        pos = "/".join(r[k] for k in ("case", "level", "model", "kind"))
        profiles[pos] = {
            "values": [float(r[k]) for k in study.FIELDS],
            "positive": r["positive"] == "True",
        }
    effects = {}
    for r in rows("interactions"):
        label = "/".join(r[k] for k in ("case", "baseline", "level", "model", "field"))
        scores = {
            k: float(r[k]) if r[k] else None
            for k in ("signal", "error", "grid", "relative", "gain", "prediction")
        }
        scores["passed"] = r["passed"] == "True"
        effects[label] = scores
    for a, b in PAIRS:
        block = curves[f"{a}/{b}"]
        for name, level in product(block["forecasts"], study.LEVELS):
            truth = np.array(block["reference"][str(level)])
            y = np.array(block["forecasts"][name])
            weights = study.sample(inputs["displaced", a], level)[1] / 2
            error = np.sqrt(np.einsum("ij,ikj->k", weights, (truth - y) ** 2))
            saved = [effects[f"{a}/{b}/{level}/{name}/{k}"]["error"] for k in study.FIELDS]
            np.testing.assert_allclose(error, saved, atol=2e-11, rtol=1e-10)
    require(sha(folder / "manifest.json") == receipt, "Location study changed")
    return {
        "receipt": receipt,
        "pairs": PAIRS,
        "models": study.MODELS,
        "rho": rho[study.active(rho)].round(8).tolist(),
        "plots": curves,
        "profiles": profiles,
        "effects": effects,
        "quality": quality,
    }


def contents(base, matched, folder):
    if folder is None:
        return None
    require(matched is not None, "Include the matched training archive")
    expected = {k: rec["sha256"] for k, (_, rec) in models(base).items()}
    for src in (base / "transfer_average/weights", matched / "weights"):
        expected.update(
            {
                k: rec["snapshot"]["sha256"]
                for k, rec in read(src / "models.json")["models"].items()
            }
        )
    require(set(expected) == set(study.MODELS), "Missing combination controls")
    return pack(folder, expected)
