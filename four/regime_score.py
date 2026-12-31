"""Audit reference refinement, whole-scenario transfer, and response to physical changes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    REF,
    ROOT,
    load_arrays,
    output,
    read,
    sha,
    verify_inputs,
    write,
)
from multistep.metrics import FIELDS, UNITS, Profiles, volume_weights
from multistep.protocol import TIMES, TRAIN, require

from .freeze import dense_table
from .integrators import work
from .metrics import dense, detail
from .physical_data import ALL, EXTERNAL, verified
from .regimes import WAVE_MW

CHANNELS = ("ti", "te", "ne")


def values(v, field="internal_state"):
    if field in v:
        return v[field]
    return np.stack([v[k] for k in FIELDS], axis=-1)


def changes(a, b, w):
    require(a.shape == b.shape and a.shape[:2] == w.shape and a.shape[-1] == 3, "Unmatched case arrays")
    return np.sqrt(np.sum(w[..., None] * (a - b) ** 2, axis=1)) / UNITS


def response(a, b, x, y, w):
    """Report RMS error in the change of the fields versus the corresponding control."""
    signal = changes(x[1:], y[1:], w[1:])
    delta = changes(a[1:] - b[1:], x[1:] - y[1:], w[1:])
    result = {}
    for j, k in enumerate(CHANNELS):
        size = float(np.sqrt(np.mean(signal[:, j] ** 2)))
        residual = float(np.sqrt(np.mean(delta[:, j] ** 2)))
        result.update(
            {
                f"signal_{k}": size,
                f"response_error_{k}": residual,
                f"relative_{k}": residual / size if size > 1e-12 else None,
            }
        )
    return result


def pair_quality(name, coarse, fine):
    u, v = values(coarse), values(fine)[::2]
    vol = coarse["volume_m3"]
    t = coarse["t_s"]
    np.testing.assert_allclose(t, fine["t_s"][::2], atol=1e-9, rtol=0)
    np.testing.assert_allclose(vol, fine["volume_m3"][::2], rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(coarse["anchors"] * 2, fine["anchors"])
    rel = np.sqrt(np.sum(vol[..., None] * (u - v) ** 2, axis=1) / np.sum(vol[..., None] * v**2, axis=1))
    w = volume_weights(fine["rho"], vol[coarse["anchors"]])
    idx = coarse["anchors"]
    dif = changes(u[idx], v[idx], w)
    failed = np.flatnonzero(rel.max(axis=1) >= 0.01)
    ok = rel.max(axis=1) < 0.01
    quality = dict(
        case=name,
        coarse=len(u) - 1,
        fine=len(fine["t_s"]) - 1,
        peak=float(rel.max()),
        at_s=float(t[np.argmax(rel.max(axis=1))]),
        peak_output=float(rel[idx].max()),
        exceeds=len(failed),
        first_exceed=float(t[failed[0]]) if len(failed) else None,
        duration_over=float(np.diff(t)[~(ok[1:] & ok[:-1])].sum()),
        pass_all=bool(ok.all()),
        pass_output=bool(ok[idx].all()),
    )
    for j, k in enumerate(CHANNELS):
        quality.update(
            {f"peak_{k}": float(rel[:, j].max()), f"rms_{k}": float(np.sqrt(np.mean(dif[1:, j] ** 2)))}
        )
    grid = []
    for left, right in zip(idx[:-1], idx[1:], strict=True):
        part = rel[left : right + 1]
        grid.append(
            dict(
                case=name,
                start=int(t[left]),
                end=int(t[right]),
                peak=part.max(),
                passed=bool(part.max() < 0.01),
                **{f"peak_{k}": part[:, j].max() for j, k in enumerate(CHANNELS)},
            )
        )
    return quality, grid


@dataclass
class Truth:
    name: str
    level: int
    source: dict
    grid: dict
    y: np.ndarray
    scales: np.ndarray

    @property
    def anchors(self):
        return self.y[self.grid["anchors"]]

    @property
    def volume(self):
        return self.grid["volume_m3"][self.grid["anchors"]]

    @property
    def weights(self):
        return volume_weights(self.grid["rho"], self.volume)

    def stats(self, pred, *, power_rule=False):
        y = pred.copy()
        if not power_rule:
            np.testing.assert_allclose(
                y[0], self.anchors[0], rtol=1e-11, atol=1e-10, err_msg="Mismatched state"
            )
        # Time zero is always excluded. Independent CPU starts can differ by roundoff.
        y[0] = self.anchors[0]
        obj = Profiles(20, TIMES, self.grid["rho"], self.volume, self.scales, y, self.anchors)
        return detail(obj)


def load_truth(base, name, level):
    data, report = verified(base, name, level)
    t = data["t_s"]
    y = values(data)
    np.testing.assert_array_equal(t[data["anchors"]], TIMES)
    return Truth(
        name, level, report, data, y, np.asarray(read(EX / "checks/training_windows.json")["scales"])
    )


def heuristic():
    files = {mw: REF / f"{mw}MW/reference_2s.npz" for mw in TRAIN}
    verify_inputs(list(files.values()))
    data = {mw: values(load_arrays(f)) for mw, f in files.items()}

    def predict(name):
        power = (
            np.interp(TIMES, list(WAVE_MW), list(WAVE_MW.values()))
            if name == "wave"
            else np.full(41, 20.0)
        )
        diff = (power - 20.0)[:, None, None]
        slope = np.where(diff >= 0, (data[22] - data[20]) / 2, (data[20] - data[18]) / 2)
        return data[20] + diff * slope

    return predict


def cases(folder):
    proof = read(folder / "complete.json")
    plan = read(folder / "plan.json")
    require(
        proof["plan"] == sha(folder / "plan.json")
        and all(sha(ROOT / "four" / (k + ".py")) == v for k, v in plan["sources"].items()),
        "Blind code mismatch",
    )
    expected = len(plan["models"]) * len(plan["rules"]) * len(plan["cases"])
    require(len(proof["files"]) == expected, "Missing attempts")
    for case in plan["cases"]:
        fp = folder / (case + ".json")
        detail = read(fp)
        require(proof["cases"][case] == sha(fp) and detail["plan"] == proof["plan"], "Scenario inputs")
        for key, snap in plan["models"].items():
            for rule in plan["rules"]:
                label = f"{case}_{key}_{rule}"
                f = folder / (label + ".json")
                rec = read(f)
                require(
                    proof["files"][label] == sha(f) and rec["binding"] == proof["cases"][case],
                    "Changed trajectory",
                )
                prefix = "revised_sbdf" if "transition" in detail else "sbdf"
                method = prefix + str(rule) if isinstance(rule, int) else rule
                head = dict(
                    case=case,
                    model=key,
                    method=method,
                    weight=snap["sha256"],
                    complete=rec["complete"],
                    seconds=rec["seconds"],
                    accepted=rec.get("accepted"),
                    calls=rec.get("calls"),
                    inner=rec.get("inner"),
                    outer=rec.get("outer"),
                    reason=rec.get("error"),
                )
                z = None
                if rec["complete"]:
                    arr = f.with_suffix(".npz")
                    require(rec["data"] == sha(arr), "Unbound profiles")
                    z = load_arrays(arr)
                    np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, atol=1e-8, rtol=0)
                    if isinstance(rule, int):
                        require(
                            rec["log"] == sha(folder / label / "step_data.jsonl"),
                            "Numerical log changed",
                        )
                    else:
                        require(all(rec[k] == v for k, v in work(z).items()), "Trial-call mismatch")
                yield head, z, detail["check"]


def run(base, folders, dest):
    truths = {(name, j): load_truth(base, name, j) for name in ALL for j in (1, 2)}
    quality = []
    grids = []
    for name in ALL:
        v, g = pair_quality(name, truths[name, 1].grid, truths[name, 2].grid)
        for j in (1, 2):
            proof = truths[name, j].source
            v.update(
                {
                    f"warnings{j}": len(proof["flagged_spectra"]),
                    f"calls{j}": proof["calls"],
                    f"max_inc{j}": proof["max_increment"],
                    f"residual{j}": proof["peak_residual"],
                }
            )
        quality.append(v)
        grids.extend(g)
    dense_table(dest / "refinement.csv", quality)
    dense_table(dest / "refinement_intervals.csv", grids)
    valid = {q["case"]: q["pass_all"] for q in quality}
    scores = []
    preds = {}

    def evaluate(head, forecast, raw):
        name, key, rule = head["case"], head["model"], head["method"]
        tag = name, key, rule
        require(tag not in preds, "Repeated forecast label")
        preds[tag] = forecast
        for j in (1, 2):
            ref = truths[name, j]
            rec = dict(**head, grid=j, reliable=valid[name], held_out=name in EXTERNAL)
            if forecast is not None:
                rec.update(ref.stats(forecast, power_rule=key == "power"))
                if raw is not None:
                    rec.update(
                        dense(
                            raw["internal_t"],
                            raw["internal_state"],
                            ref.grid["t_s"],
                            ref.y,
                            ref.grid["rho"],
                            ref.grid["volume_m3"],
                        )
                    )
            scores.append(rec)

    simple = heuristic()
    for name in ALL:
        y = simple(name)
        y[0] = truths[name, 2].anchors[0]
        evaluate(dict(case=name, model="power", method="linear", complete=True), y, None)
    for directory in folders:
        for header, z, sig in cases(directory):
            require(truths[header["case"], 2].source["setup"] == sig, "Physical inputs mismatch")
            y = None if z is None else z["internal_state"][z["targets"]]
            evaluate(header, y, z)
    dense_table(dest / "regimes.csv", scores)
    effect = []
    controls = {"current": ("control", "boundary"), "circular": ("control", "jprofile")}
    for (case, key, method), pred in preds.items():
        if pred is None or case == "control":
            continue
        for other in controls.get(case, ("control",)):
            b = preds.get((other, key, method))
            if b is None:
                continue
            for level in (1, 2):
                c = truths[case, level]
                r = truths[other, level]
                effect.append(
                    dict(
                        case=case,
                        baseline=other,
                        model=key,
                        method=method,
                        grid=level,
                        reliable=valid[case] and valid[other],
                        **response(pred, b, c.anchors, r.anchors, c.weights),
                    )
                )
    dense_table(dest / "response.csv", effect)
    write(
        dest / "regime_checks.json",
        dict(
            physical={f"{n}-{j}": v.source["data"] for (n, j), v in truths.items()},
            blind={str(i): sha(f / "complete.json") for i, f in enumerate(folders)},
            pairs=valid,
            forecasts=len(preds),
            failed=[list(k) for k, v in preds.items() if v is None],
            proof={
                n: sha(dest / (n + ".csv"))
                for n in ("regimes", "response", "refinement", "refinement_intervals")
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("physical", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("runs", type=Path, nargs="+")
    args = cli.parse_args()
    run(args.physical, args.runs, output(args.dest))
