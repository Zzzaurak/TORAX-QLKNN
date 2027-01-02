"""Reproduce one 128-step startup and a chosen fixed later cap using a native 7_11 file."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, output, save_arrays, seal, sha, table
from multistep.metrics import UNITS
from multistep.protocol import TIMES, require

from . import native_profile
from .integrators import TOL, Scheme, controller
from .paired_clock_scores import metrics
from .power_anchors import truth

LATER = (0.25, 0.5, 1.0, 2.0)
LABELS = ("Ti_keV", "Te_keV", "ne_1e19_m3")


def check(path, later):
    t, y, indices, calls = (
        path[k] for k in ("internal_t", "internal_state", "targets", "calls")
    )
    require(
        later in LATER
        and len(t) == len(calls) + 1
        and y.shape == (len(t), 25, 3)
        and np.isfinite(y).all()
        and y.min() > 0
        and indices.shape == (41,)
        and t[0] == 0.0
        and indices[0] == 0
        and indices[-1] == len(t) - 1
        and np.all(np.diff(t) > 0),
        "Incomplete or invalid native prediction",
    )
    np.testing.assert_allclose(t[indices], TIMES, atol=TOL, rtol=0)
    np.testing.assert_allclose(calls[:, :2], np.column_stack((t[:-1], t[1:])), atol=TOL, rtol=0)
    ends = 2 * (1 + np.floor((t[:-1] + TOL) / 2))
    upper = np.minimum(ends - t[:-1], np.where(t[:-1] < 2 - TOL, 1 / 64, later))
    np.testing.assert_allclose(calls[:, 2], upper, atol=TOL, rtol=0)
    require(np.all(np.diff(t) <= upper + TOL), "Step exceeded requested limit")


def extract(values, weight, mw):
    ref, w, rho, source = truth(mw)
    active = weight > 0
    require(weight.shape == (25,) and active.sum() == 16, "Unexpected evaluation mask")
    np.testing.assert_allclose(
        np.broadcast_to(weight[active], w.shape), w, atol=1e-12, rtol=1e-10
    )
    y = values["internal_state"][values["targets"]][:, active] / UNITS
    np.testing.assert_allclose(y[0], ref[0], atol=1e-12, rtol=1e-10)
    rows = []
    for i, t in enumerate(TIMES):
        for j, pos in enumerate(rho):
            row = {"power_MW": mw, "t_s": int(t), "rho": pos}
            for tag, a in [("reference", ref), ("raw", y)]:
                row.update({tag + "_" + k: v for k, v in zip(LABELS, a[i, j], strict=True)})
            rows.append(row)
    scores = np.sqrt(np.mean(np.sum(((y - ref)[1:] ** 2) * w[1:, :, None], axis=1), axis=0))
    return rows, scores, source


def run(model, folder, power, later, backend):
    require(later in LATER, "Unsupported cap")
    spec, cfg = native_profile.inputs(model, [power], [128])
    spec["cap"] = later
    spec["env"] = native_profile.device(backend)
    for name in ("predict_caps", "paired_clock_scores", "power_anchors"):
        k = "four/" + name + ".py"
        spec["code"][k] = sha(ROOT / k)
    from qlk711.stock import make_step

    dest = output(folder)
    with exclusive(dest):
        require(not any(p.name != ".lock" for p in dest.iterdir()), "Use a fresh output folder")
        seal(dest / "setup.json", spec)
        print("NATIVE", spec["env"], "cap", later, flush=True)
        step = make_step(model, 2.0, spec["tolerance"])
        first, advance = native_profile.start(step, power, backend)
        w = np.array(cfg["weight"])
        start = perf_counter()
        z = controller(
            first, advance, Scheme("fixed", 1 / 64, later), w, np.array(cfg["scales"])
        )
        elapsed = perf_counter() - start
        check(z, later)
        np.testing.assert_array_equal(first.profiles, z["internal_state"][0])
        require(sha(model) == spec["model"], "Weights changed")
        save_arrays(dest / "trajectory.npz", **z)
        # References enter the calculation here, after this free trajectory is complete.
        rows, scores, source = extract(z, w, power)
        audit = metrics(z, power)
        np.testing.assert_allclose(
            scores,
            [audit[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3")],
            atol=1e-12,
            rtol=1e-10,
        )
        table(dest / "profiles.csv", rows)
        table(dest / "errors.csv", [{"method": "raw", **dict(zip(LABELS, scores, strict=True))}])
        table(
            dest / "scores.csv",
            [{"power": power, "steps": 128, "later": later, "seconds": elapsed, **audit}],
        )
        names = ("setup.json", "profiles.csv", "errors.csv", "scores.csv", "trajectory.npz")
        receipt = {
            "model": model.stem,
            "weight": spec["model"],
            "backend": backend,
            "power_MW": power,
            "reference": source,
            "later_seconds": later,
            "anchor": None,
            "outputs": {k: sha(dest / k) for k in names},
        }
        seal(dest / "verified.json", receipt)
        print(
            "PROFILE",
            power,
            "MW",
            later,
            "s",
            audit["calls"],
            "calls, Te",
            scores[1],
            "keV",
            flush=True,
        )
        return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--power", type=int, choices=native_profile.POWERS, required=True)
    cli.add_argument("--later", type=float, choices=LATER, required=True)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    a = cli.parse_args()
    run(a.model.resolve(), a.dest, a.power, a.later, a.backend)
