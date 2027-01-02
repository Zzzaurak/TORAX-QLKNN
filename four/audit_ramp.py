"""Independent scoring of fixed models under three paired heating interventions."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_dispatch as table
    from . import audit_response as prior
else:
    import audit_dispatch as table
    import audit_response as prior

CASES = ("circular", "control", "current")
ARMS = tuple(k + str(n) for k in ("full", "late") for n in (1, 16, 256))
MODELS = (
    "initial",
    *(k + "_" + str(i) for k in ARMS for i in range(5)),
    *(k + "_avg" for k in ARMS),
)
CANDIDATE = "late256_avg"
LEVELS = prior.LEVELS
DRIVES = prior.DRIVES
CAPS = prior.CAPS
FIELDS = prior.FIELDS
need = prior.need
read = table.read
digest = prior.digest


def driving(v, end):
    need(v.shape == (8, 2), "Drive sampling")
    t, p = v.T
    np.testing.assert_array_equal(t, [0, 21, 22, 22.5, 23, 23.5, 24, 25])
    np.testing.assert_allclose(
        p, 1.0e6 * np.interp(t, [22, 24], [20, end]), atol=1.0e-7, rtol=1.0e-12
    )


def reference(case, folder, z):
    if case == "circular":
        aux = {k: z.pop("ref_" + k) for k in ("rho", "start", "weight")}
        paths = {k[4:]: z.pop(k) for k in list(z) if k.startswith("ref_")}
    else:
        aux = prior.numeric(folder / (case + ".npz"))
        paths = prior.numeric(folder / (case + "-paths.npz"))
    rho, start, w = (aux[k] for k in ("rho", "start", "weight"))
    vol = paths["volume"]
    need(
        rho.shape == vol.shape == w.shape == (25,)
        and np.min(vol) > 0
        and np.all(np.diff(rho) > 0)
        and start.shape == (25, 3)
        and np.min(start) > 0,
        "Invalid start",
    )
    v = vol * ((rho >= 0.25) & (rho < 0.90))
    need(np.count_nonzero(v) == 16, "Wrong scoring region")
    np.testing.assert_allclose(w, v / v.sum(), rtol=1.0e-12, atol=1.0e-13)
    grids = []
    endpoints = {k: [] for k in LEVELS}
    for drive, end in DRIVES.items():
        driving(paths["power_" + drive], end)
        series = {}
        for level in LEVELS:
            label = f"L{level}_{drive}"
            np.testing.assert_array_equal(
                paths[label + "_t"], np.linspace(22, 24, level * 32 + 1)
            )
            y = paths[label]
            need(y.min() > 0, "Nonpositive reference")
            np.testing.assert_array_equal(y[0], start)
            series[level] = y
            endpoints[level].append(y[-1])
        grid = prior.mesh_values(series[4], series[8], vol, w)
        grids.append(
            {"case": case, "drive": drive, "pass": bool(grid["peak"] < 0.01), **grid}
        )
    return endpoints, w, start, grids, paths


def work(y, c, cap):
    return prior.neural(c, y, cap, y[-1])


def check_previous(current, records, prev, old):
    equal = len(records) == len(old)
    status = equal and np.allclose(old[:, :3], records[:, :3], atol=1.0e-10, rtol=0)
    return {
        "same_length": equal,
        "same_grid": bool(status),
        "same_counters": bool(status and np.array_equal(old[:, 3:], records[:, 3:])),
        "max_te": float(abs(current[:, :, 1] - prev[:, :, 1]).max())
        if status
        else None,
        "end_te": float(abs(current[-1, :, 1] - prev[-1, :, 1]).max()),
    }


def ratio(x, y):
    return float(x / y) if y > 0 else None


def pair_scores(case, name, cap, estimates, endpoints, start, w, passed):
    difference = (endpoints[4][0] - endpoints[4][1]) - (
        endpoints[8][0] - endpoints[8][1]
    )
    uncertainty = prior.spatial(difference, w)
    pair = estimates if len(estimates) == 2 else None
    rows = []
    for level in LEVELS:
        refs = endpoints[level]
        hold = prior.metrics((start, start), refs, w)
        metrics = prior.metrics(pair, refs, w)
        for j, field in enumerate(FIELDS):
            row = {
                "case": case,
                "model": name,
                "cap": cap,
                "level": level,
                "field": field,
                "complete": bool(pair),
                "mesh_pass": passed,
                "hold": float(hold["rms"][j]),
                "mesh_gap": float(uncertainty[j]),
                "mesh_ratio": ratio(uncertainty[j], hold["signal"][j]),
            }
            for k in (
                "signal",
                "high",
                "low",
                "rms",
                "common",
                "response",
                "gain",
                "other",
                "observed",
                "predicted",
            ):
                row[k] = float(metrics[k][j]) if k in metrics else None
            row["response_ratio"] = (
                ratio(row["response"], row["signal"]) if pair else None
            )
            rows.append(row)
    return rows


def contrasts(scores):
    values = {
        (r["case"], r["model"], r["cap"], r["level"]): r
        for r in scores
        if r["field"] == "te"
    }
    results = []
    for case, cap, level in itertools.product(CASES, CAPS, LEVELS):
        a, b = (values[case, m, cap, level] for m in ("initial", CANDIDATE))
        eligible = (
            a["mesh_pass"] and a["mesh_ratio"] is not None and a["mesh_ratio"] < 1.0
        )
        row = {
            "case": case,
            "level": level,
            "cap": cap,
            "primary": case == "circular" and level == 8 and cap == 1 / 32,
            "mesh_pass": a["mesh_pass"],
            "resolvable": eligible,
            "complete": a["complete"] and b["complete"],
            "signal": a["signal"],
            "mesh_gap": a["mesh_gap"],
            "hold": a["hold"],
        }
        for metric in ("rms", "response", "common", "gain", "observed", "predicted"):
            row["base_" + metric] = a[metric]
            row["candidate_" + metric] = b[metric]
        row.update(
            rms_reduced=None,
            response_reduced=None,
            simultaneous=None,
            beats_hold=None,
            beats_zero=None,
        )
        if row["complete"]:
            first = b["rms"] < a["rms"]
            second = b["response"] < a["response"]
            row.update(
                rms_reduced=first,
                response_reduced=second,
                simultaneous=bool(eligible and first and second),
                beats_hold=b["rms"] < a["hold"],
                beats_zero=b["response"] < b["signal"],
            )
        results.append(row)
    return results


def calculate(folder, z, info):
    models = info["models"]
    need(
        set(models) == set(MODELS) and info["primary"] == CANDIDATE,
        "Missing fixed comparison",
    )
    need(
        len(info["physical"]) == 4
        and len(info["predictions"]) == 6
        and len(set(info["devices"].values())) == 1,
        "Wrong number of branches or mixed hardware",
    )
    need(set(info["devices"]) == set(info["predictions"]), "Device coverage")
    for drive, level in itertools.product(DRIVES, LEVELS):
        p = info["physical"][f"{drive}-{level}"]
        need(
            p["calls"] == level * 32 + 1
            and p["cores"] == 12
            and p["driver"] == info["checked"]
            and p["residual"] <= 1.0e-8
            and p["first"] <= 1.0e-4,
            "Physical verification",
        )
    scores = []
    runs = []
    controls = []
    grids = []
    for case in CASES:
        ref, w, start, tests, old = reference(case, folder, z)
        passed = all(r["pass"] for r in tests)
        grids.extend(tests)
        for name, (i, cap) in itertools.product(MODELS, enumerate(CAPS)):
            estimates = []
            for drive in DRIVES:
                key = f"{case}_{name}_c{i}_{drive}"
                meta = info["predictions"][case + "-" + drive]
                driving(np.array(meta["power"]), DRIVES[drive])
                complete = meta["trials"][name][i]
                row = {
                    "case": case,
                    "model": name,
                    "cap": cap,
                    "drive": drive,
                    "complete": complete,
                    "steps": None,
                    "inner": None,
                }
                if complete:
                    y, trace = z.pop(key), z.pop(key + "_calls")
                    steps, inner = work(y, trace, cap)
                    row.update(steps=int(steps), inner=int(inner))
                    estimates.append(y[-1])
                    if name == "initial" and case != "circular":
                        tag = f"OldOld_c{i}_{drive}"
                        controls.append(
                            {
                                "case": case,
                                "cap": cap,
                                "drive": drive,
                                **check_previous(
                                    y, trace, old[tag], old[tag + "_records"]
                                ),
                            }
                        )
                runs.append(row)
            scores.extend(
                pair_scores(case, name, cap, estimates, ref, start, w, passed)
            )
    need(
        not z and (len(runs), len(scores), len(grids)) == (666, 1998, 6),
        "Wrong archive scope",
    )
    tables = {
        "runs": runs,
        "scores": scores,
        "grids": grids,
        "primary": contrasts(scores),
    }
    if controls:
        tables["replication"] = controls
    return tables


def verify(folder, write=False, weights=None):
    info = read(folder / "evidence.json")
    baseline = folder.parent / "response"
    need(
        info["original"] == digest(baseline / "archive.json")
        and info["arrays"] == digest(folder / "paths.npz"),
        "Archive changed",
    )
    prior.verify(baseline)
    if weights is not None:
        parent = read(weights / "lock.json")
        need(
            info["fit"] == digest(weights / "lock.json")
            and info["models"] == {k: v["sha256"] for k, v in parent["models"].items()},
            "Different model lock",
        )
    tables = calculate(baseline, prior.numeric(folder / "paths.npz"), info)
    table.finish(
        folder,
        __file__,
        tables,
        write,
        [
            Path(__file__).with_name(k)
            for k in ("audit_dispatch.py", "audit_rank_repeat.py", "audit_response.py")
        ],
    )
    (main,) = (r for r in tables["primary"] if r["primary"])
    print(
        "Circular forcing check",
        sum(r["complete"] for r in tables["runs"]),
        "of 666 completed",
    )
    print("Primary", main)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--write", action="store_true")
    opts = cli.parse_args()
    verify(opts.folder, opts.write, opts.weights)
