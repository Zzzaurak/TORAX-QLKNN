"""Join native forecasts and all individual members with the same quadrature and step controls."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    REF,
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
from multistep.metrics import FIELDS, UNITS
from multistep.protocol import TIMES, require

from . import audit_transfer as audit
from .design import SEEDS
from .freeze import dense_table
from .local_refine import discrepancy
from .native_profile import POWERS, STEPS, inputs
from .physical_data import ALL
from .portion import verified as grid
from .profile_scores import evaluate_one
from .regime_score import cases
from .startup_shape import check, power_file
from .steps import score
from .transfer_average import DOC, GROUPS, MODE, verified
from .transfer_steps import COUNTS
from .transfer_steps import inputs as power_inputs


def reference(folder, k, level, t, rho, y, volume):
    mask = (rho >= 0.25) & (rho < 0.9)
    require(mask.sum() == 16, "Wrong domain")
    v = volume[:, mask]
    ref = {
        "t": t,
        "rho": rho[mask],
        "y": y[:, mask] / UNITS,
        "weight": v / v.sum(axis=1, keepdims=True),
    }
    save_arrays(folder / "reference" / f"{k}-{level}.npz", **ref)
    return ref, mask


def profile(dest, case, model, n, z, mask):
    require(z is not None, "Missing prediction")
    check(z, STEPS[n])
    np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1.0e-8)
    save_arrays(
        dest / "forecasts" / f"{case}-{model}-{n}.npz",
        t=z["internal_t"],
        y=z["internal_state"][:, mask] / UNITS,
    )


def individual(base, dest, mw, r, mask, known):
    """Reconstruct the five trajectories at actual scoring times. Do not average across powers."""
    original, _, _, _, _ = power_inputs(base, mw)
    path = base / "transfer_steps" / str(mw)
    binding = sha(power_file(str(mw)))
    bank = {}
    for h, z, link in cases(path):
        tag = h["model"]
        k, s = tag[:-1], int(tag[-1])
        n = COUNTS[h["method"]]
        require(
            z is not None
            and link == binding
            and h["weight"] == original[tag][1]["sha256"] == known[k]["inputs"][s]
            and (k, s, n) not in bank,
            "Missing or unmatched individual model",
        )
        check(z, h["method"])
        bank[k, s, n] = z["internal_state"][z["targets"]][:, mask] / UNITS
    require(len(bank) == 60, "Missing members")
    result = {}
    for k, n in product(GROUPS, (64, 128)):
        y = np.stack([bank[k, i, n] for i in range(len(SEEDS))])
        one, ens = audit.compare_members(y, r)
        save_arrays(dest / "members" / f"{mw}-{k}-{n}.npz", y=y, seed=np.asarray(SEEDS))
        result[k, n] = {
            "individual_" + m: v for m, v in zip(audit.METRICS, one.mean(axis=0), strict=True)
        }
        result[k, n].update({"profile_" + m: v for m, v in zip(audit.METRICS, ens, strict=True)})
    return result


def old(base, dest, root, rows, proof, meta):
    refs = {}
    previous = {}
    for mw in POWERS:
        f = REF / f"{mw}MW/fine_all_steps.npz"
        verify_inputs([f])
        data = load_arrays(f)
        y = np.stack([data[k] for k in FIELDS], axis=-1)
        r, mask = refs[mw] = reference(dest, mw, 2, data["t_s"], data["rho"], y, data["volume_m3"])
        previous[mw] = individual(base, dest, mw, r, mask, meta)
        proof["members-" + str(mw)] = sha(base / "transfer_steps" / str(mw) / "complete.json")
        proof["reference-" + str(mw)] = sha(f)
    for k in GROUPS:
        p = root / "native" / k
        spec = read(p / "setup.json")
        platform = spec.pop("env")
        expect, _ = inputs(root / "weights" / (k + ".qlknn"), list(POWERS), list(STEPS))
        done = read(p / "done.json")
        require(
            platform["backend"] == "cpu"
            and platform["x64"]
            and spec == expect
            and done["setup"] == sha(p / "setup.json")
            and done["scores"] == sha(p / "scores.csv")
            and done["failed"] == 0
            and len(done["files"]) == 12,
            "Different native settings",
        )
        proof["native-" + k] = sha(p / "done.json")
        for mw, n in product(POWERS, STEPS):
            f = p / f"{mw}_{n}.json"
            a = read(f)
            fp = f.with_suffix(".npz")
            require(
                sha(f) == done["files"][f.name]
                and a["setup"] == done["setup"]
                and a["power"] == mw
                and a["nominal"] == n
                and a["complete"]
                and a["data"] == sha(fp),
                "Missing native prediction",
            )
            z = load_arrays(fp)
            profile(dest, mw, k, n, z, refs[mw][1])
            s = score(mw, z)
            item = {
                "case": mw,
                "model": k,
                "steps": n,
                "level": 2,
                "end": 80,
                "ti": s["ti_keV"],
                "te": s["te_keV"],
                "ne": s["ne_1e19_m3"],
                "dense_te": s["dense_te"],
                "score": s["score"],
                "calls": s["calls"],
                "inner": s["inner"],
                "te_2": s["te_2"],
                "te_after_2": s["te_4_80"],
            }
            if n != 256:
                item.update(previous[mw][k, n])
            rows.append(item)
        print("Verified native", k, flush=True)


def external(base, dest, root, rows, proof, meta):
    cfg = EX / "checks/training_windows.json"
    verify_inputs([cfg])
    scale = np.asarray(read(cfg)["scales"])
    for c in ALL:
        path = root / "cases" / c
        levels = [grid(base / "portion80", c, j, 80) for j in (1, 2)]
        a, b = (q for q, _ in levels)
        np.testing.assert_allclose(a["t"], b["t"][::2], atol=1.0e-9, rtol=0)
        np.testing.assert_array_equal(a["rho"], b["rho"])
        rel = discrepancy(a["y"], b["y"][::2], a["volume"])
        for j, (q, src) in enumerate(levels, 1):
            _, mask = reference(dest, c, j, q["t"], q["rho"], q["y"], q["volume"])
            proof[f"{c}-{j}"] = src["profiles"]
        require(read(path / (c + ".json"))["protocol"] == sha(DOC), "Changed design")
        proof[c] = sha(path / "complete.json")
        names = set()
        for h, z, link in cases(path):
            k = h["model"]
            require(
                k not in names
                and link == levels[-1][1]["setup"]
                and h["method"] == MODE
                and h["weight"] == meta[k]["snapshot"]["sha256"],
                "Changed external control",
            )
            profile(dest, c, k, 128, z, mask)
            names.add(k)
            for n, j in product((4, 80), (1, 2)):
                peak = float(rel[a["t"] <= n].max())
                fields, _ = evaluate_one(z, levels[j - 1][0], n, scale)
                rows.append(
                    {
                        "case": c,
                        "model": k,
                        "level": j,
                        "end": n,
                        "steps": 128,
                        "calls": h["calls"],
                        "inner": h["inner"],
                        "peak": peak,
                        "passed": peak < 0.01,
                        **fields,
                    }
                )
        require(names == set(GROUPS), "Missing case models")
        print("Verified transfer", c, flush=True)


def copy(src, target):
    with writer(target) as file:
        file.write(src.read_bytes())
    require(sha(src) == sha(target), "Invalid copy")


def run(base, dest, physical):
    verified(base)
    root = base / "transfer_average"
    weights = root / "weights"
    with exclusive(dest):
        meta = audit.check_models(weights)["models"]
        for src in [
            "example.npz",
            "models.json",
            "point.py",
            "LICENSE-fusion_surrogates",
            *(k + ext for k, ext in product(GROUPS, (".qlknn", ".npz"))),
        ]:
            copy(weights / src, dest / "weights" / src)
        for f in ["audit_transfer.py", "audit_series.py"]:
            copy(ROOT / "four" / f, dest / f)
        copy(DOC, dest / "README.md")
        rows = []
        proof = {"plan": sha(root / "plan.json")}
        old(base, dest, root, rows, proof, meta)
        if physical:
            external(base, dest, root, rows, proof, meta)
        dense_table(dest / "scores.csv", rows)
        files = {
            p.relative_to(dest).as_posix(): sha(p)
            for p in sorted(dest.rglob("*"))
            if p.is_file()
            and not p.name.startswith(".")
            and p.name not in ("manifest.json", "SHA256SUMS")
            and "__pycache__" not in p.parts
        }
        seal(
            dest / "manifest.json",
            {"code": sha(Path(__file__)), "physical": physical, "sources": proof, "files": files},
        )
        audit.verify(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--with-cases", action="store_true")
    args = cli.parse_args()
    run(args.base.resolve(), output(args.dest), args.with_cases)
