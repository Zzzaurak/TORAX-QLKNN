"""Pair the same weights under both Newton initial guesses, with full solver-path checks."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.protocol import TEST, TIMES, VAL, require

from . import newton_start as ns
from . import power_anchors as anchors
from . import solver_tolerance as tol
from .freeze import dense_table
from .integrators import TOL, work
from .mesh_effects import agree
from .native_profile import POWERS
from .startup_shape import check as startup
from .steps import score
from .view_native import read_export

METRICS = ("ti_keV", "te_keV", "ne_1e19_m3", "dense_te", "calls", "inner", "shortened")


def bound(folder, design, keys, field):
    spec = read(folder / "setup.json")
    sig = sha(folder / "setup.json")
    done = read(folder / "done.json")
    require(
        spec["design"] == design
        and spec["env"]["backend"] == "cpu"
        and spec["env"]["x64"]
        and done["setup"] == sig
        and set(done[field]) == keys,
        "Solver, weights, or sweep changed",
    )
    require(
        all(sha(folder / k) == v for k, v in done[field].items()), "Changed evidence"
    )
    return sig, spec["env"]


def trials(base, mesh, prior, root, proof):
    study, weight, scale, ref = tol.load_study(base, mesh)
    keys = {tol.tag(k, j) for k in study for j in tol.steps(k)}
    comparison = {}
    environment = None
    for mode in ns.MODES:
        native = mode == "x_old"
        loc = prior / "e7" if native else root / "training"
        spec = tol.binding(mesh, 7) if native else ns.window_plan(mesh)
        sig, env = bound(loc, spec, keys, "results")
        require(
            environment is None or environment == env, "Different probe environments"
        )
        environment = env
        proof["windows-" + mode] = sha(loc / "done.json")
        for key, (slot, data, _, inc) in study.items():
            start, mw = data["origin"]["start"], data["origin"]["power"]
            y = ref[mw][start // 2 + 1 : start // 2 + 3]
            for j in tol.steps(key):
                rec = read(loc / tol.tag(key, j))
                require(
                    rec["input"]
                    == {
                        "setup": sig,
                        "source": sha(slot / "outcome.json"),
                        "alpha": 2.0 ** (-j),
                    }
                    and rec["trials"].keys() == set(tol.RULES),
                    "Incompatible trial",
                )
                for scheme in tol.RULES:
                    values, _, times = tol.evaluate(
                        rec["trials"][scheme], start, y, weight, scale, scheme
                    )
                    comparison[mode, key, j, scheme] = (
                        {
                            "mode": mode,
                            "seed": key[0],
                            "sampler": key[1],
                            "update": key[2],
                            "alpha": 2.0 ** (-j),
                            "start": start,
                            "power": mw,
                            "scheme": scheme,
                            "original_rise": inc,
                            **values,
                        },
                        times,
                    )
    rows = []
    for (mode, k, j, s), (row, times) in comparison.items():
        if mode != "x_old":
            continue
        after, alt = comparison["linear", k, j, s]
        if times is not None and alt is not None:
            for key, a, b in zip(tol.CANDIDATES, times, alt, strict=True):
                row[key + "_paired"] = after[key + "_paired"] = agree(a, b)
        rows.extend([row, after])
    require(len(rows) == 380, "Wrong probe coverage")
    return rows


def check_caps(z, scheme):
    t, r = z["internal_t"], z["calls"]
    y = z["internal_state"]
    require(
        y.shape == (len(t), 25, 3)
        and y.min() > 0
        and np.isfinite(y).all()
        and t[0] == 0
        and z["targets"].shape == (41,)
        and r.shape == (len(t) - 1, 6)
        and (r[:, 5] == 0).all(),
        "Invalid profile path",
    )
    np.testing.assert_allclose(t[z["targets"]], TIMES, rtol=0, atol=TOL)
    np.testing.assert_allclose(
        r[:, :2], np.column_stack((t[:-1], t[1:])), rtol=0, atol=TOL
    )
    end = 2 * (1 + np.floor((t[:-1] + TOL) / 2))
    caps = np.minimum(end - t[:-1], [scheme.fixed(v) for v in t[:-1]])
    np.testing.assert_allclose(caps, r[:, 2], rtol=0, atol=TOL)
    require(
        (np.diff(t) <= caps + TOL).all() and (np.diff(t) > 0).all(), "Invalid step size"
    )
    return work(z)


def stock(base, key):
    averaged = key in ("avgA", "avgD")
    if averaged:
        path, _ = read_export(base, key)
        d = base / "power_anchors" / key
        spec = read(d / "setup.json")
        require(
            spec == anchors.plan(path, key, spec["env"])
            and spec["env"]["backend"] == "cpu"
            and spec["env"]["x64"]
            and read(d / "fit.json")
            == anchors.confirm(d, sha(d / "setup.json"), spec["model"]),
            "Invalid native average",
        )
        loc = d / "controls"
        require(
            read(loc / "setup.json")
            == {
                "fit": sha(d / "fit.json"),
                "inputs": verify_inputs([anchors.states(p) for p in POWERS]),
            },
            "Stale average forecast",
        )
    else:
        from .native_profile import STEPS, inputs

        d = base / "transfer_average"
        loc = d / "native" / key
        spec = read(loc / "setup.json")
        env = spec.pop("env")
        meta, _ = inputs(d / "weights" / (key + ".qlknn"), list(POWERS), list(STEPS))
        require(
            spec == meta and env["backend"] == "cpu" and env["x64"],
            "Native pretraining comparison",
        )
    idx = read(loc / "done.json")
    require(idx["setup"] == sha(loc / "setup.json"), "Native control setup")
    out = {}
    for mw in POWERS:
        fp = loc / f"{mw}_128.json"
        data = fp.with_suffix(".npz")
        h = idx["records"][str(mw)] if averaged else idx["files"][fp.name]
        v = read(fp)
        require(
            h == sha(fp)
            and v["setup"] == idx["setup"]
            and v["complete"]
            and v["data"] == sha(data)
            and v["power"] == mw
            and v["nominal"] == 128,
            "Unverified native replay",
        )
        z = load_arrays(data)
        startup(z, "twice")
        out[mw] = data
    return out, sha(loc / "done.json")


def matched(initial, alternate):
    np.testing.assert_array_equal(
        initial["internal_state"][0], alternate["internal_state"][0]
    )
    a = initial["internal_t"]
    b = alternate["internal_t"]
    diff = next(
        (min(t, u) for t, u in zip(a, b, strict=False) if abs(t - u) > TOL), None
    )
    if diff is None and len(a) != len(b):
        diff = min(a[-1], b[-1])
    delta = (
        initial["internal_state"][initial["targets"]]
        - alternate["internal_state"][alternate["targets"]]
    )
    return {
        "same_grid": diff is None,
        "first_different": diff,
        "peak_te": float(np.abs(delta[..., 1]).max()),
    }


def paired_score(row, other):
    vals = {}
    for k in METRICS:
        vals[k + "_change"] = other[k] - row[k]
    return vals


def trajectories(base, root, proof):
    sources = ns.catalog(base)
    keys = {ns.name(k, m, s) for k, m, s in product(ns.KEYS, POWERS, ns.RULES)}
    label = {}
    environment = None
    for mode in ns.MODES:
        loc = root / mode
        sig, env = bound(loc, ns.rollout_plan(mode, sources), keys, "records")
        require(
            environment is None or environment == env, "Different roll-out environments"
        )
        environment = env
        proof["full-" + mode] = sha(loc / "done.json")
        label[mode] = sig
    rows = []
    pairs = []
    replays = []
    for key in ns.KEYS:
        controls, proof["native-" + key] = stock(base, key)
        for mw, (rule, scheme) in product(POWERS, ns.RULES.items()):
            tag = {"model": key, "power": mw, "rule": rule}
            record = {}
            for mode in ns.MODES:
                fp = root / mode / ns.name(key, mw, rule)
                q = read(fp)
                require(
                    (q["setup"], q["power"], q["network"], q["rule"])
                    == (label[mode], mw, key, rule),
                    "Mixed forecasts",
                )
                if not q["complete"]:
                    rows.append(
                        {**tag, "mode": mode, "complete": False, "error": q["error"]}
                    )
                    continue
                path = fp.with_suffix(".npz")
                require(q["data"] == sha(path), "Altered forecast")
                z = load_arrays(path)
                require(q["cost"] == check_caps(z, scheme), "Different solver work")
                baseline = load_arrays(controls[mw])
                np.testing.assert_array_equal(
                    z["internal_state"][0], baseline["internal_state"][0]
                )
                stats = score(mw, z)
                if mode == "x_old" and rule == "deployed":
                    native = score(mw, baseline)
                    replays.append(
                        {**tag, **matched(baseline, z), **paired_score(native, stats)}
                    )
                record[mode] = z, stats
                rows.append({**tag, "mode": mode, "complete": True, **stats})
            if len(record) == 2:
                a, b = (record[m] for m in ns.MODES)
                pairs.append(
                    {
                        **tag,
                        "complete": True,
                        **matched(a[0], b[0]),
                        **paired_score(a[1], b[1]),
                    }
                )
            else:
                pairs.append({**tag, "complete": False})
    require(len(rows) == 128 and len(pairs) == 64, "Unexpected forecast coverage")
    return {"predictions": rows, "pairs": pairs, "controls": replays}


def means(rows):
    for mode, rule, key, (label, powers) in product(
        ns.MODES, ns.RULES, ns.KEYS, (("validation", (VAL,)), ("test", TEST))
    ):
        allcases = [
            r
            for r in rows
            if (r["mode"], r["rule"], r["model"]) == (mode, rule, key)
            and r["power"] in powers
        ]
        require(
            len(allcases) == len(powers)
            and {r["power"] for r in allcases} == set(powers),
            "Incomplete group",
        )
        count = sum(q["complete"] for q in allcases)
        row = {
            "mode": mode,
            "rule": rule,
            "model": key,
            "sample": label,
            "expected": len(powers),
            "complete": count,
        }
        if count == len(powers):
            row.update({k: float(np.mean([r[k] for r in allcases])) for k in METRICS})
        yield row


def run(base, mesh, prior, root):
    proof = {}
    probes = trials(base, mesh, prior, root, proof)
    reports = trajectories(base, root, proof)
    reports.update(windows=probes, means=list(means(reports["predictions"])))
    folder = output(root / "summary")
    with exclusive(folder):
        files = {}
        for name, table in reports.items():
            if not table:
                print("Empty", name)
                continue
            path = folder / (name + ".csv")
            dense_table(path, table)
            files[path.name] = sha(path)
            print("CHECK", name, len(table))
        seal(
            folder / "receipt.json",
            {"code": sha(Path(__file__)), "receipt": proof, "files": files},
        )
    for row in reports["means"]:
        if row["sample"] == "test":
            print("TE", row["model"], row["mode"], row["rule"], row.get("te_keV"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "mesh", "prior", "dest"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    run(a.base.resolve(), a.mesh.resolve(), a.prior.resolve(), a.dest.resolve())
