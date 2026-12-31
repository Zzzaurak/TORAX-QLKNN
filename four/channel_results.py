"""Audit the paired live heat / particle interventions and score at a common endpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    load_arrays,
    output,
    read,
    sha,
    verify_inputs,
    write,
)
from multistep.metrics import FIELDS, UNITS, volume_weights
from multistep.protocol import TEST, VAL, require
from qlk711.flux import get_block
from qlk711.point import predict

from .channels import CELLS, START, STOP, exchange
from .freeze import dense_table
from .probe_fortran import fluxes

NAMES = ("ti", "te", "ne")


def attribution(val):
    """Average the two orders of substitution. Positive means a lower loss after using Fortran."""
    a, b, c, d = [float(val[k]) for k in ("NN", "NF", "FN", "FF")]
    p0, p1 = a - b, c - d
    h0, h1 = a - c, b - d
    particle = (p0 + p1) / 2
    heat = (h0 + h1) / 2
    np.testing.assert_allclose(particle + heat, a - d, rtol=1e-10, atol=1e-14)
    return dict(
        total=a - d,
        particle_given_N=p0,
        particle_given_F=p1,
        heat_given_N=h0,
        heat_given_F=h1,
        particle=particle,
        heat=heat,
        interaction=p0 - p1,
    )


def check_arrays(home, weights, z, done, base, xx, yy):
    key, n = done["key"], done["steps"]
    stamps = z["t"]
    s = z["spectrum"]
    length = len(z["prediction"]) - 1
    np.testing.assert_array_equal(stamps, np.linspace(START, STOP, n + 1)[: length + 1])
    np.testing.assert_array_equal(z["target"], base[-1])
    np.testing.assert_array_equal(z["prediction"][0], base[-2])
    np.testing.assert_allclose(z["x"][0], xx, rtol=1e-8, atol=1e-9)
    x = z["x"]
    pred = predict(weights, x.reshape(-1, 10))[1].reshape(len(x), 17, 3)
    np.testing.assert_allclose(pred, z["network"], rtol=1e-10, atol=1e-10)
    if done["complete"]:
        require(length == n and len(x) == 2 * n, "Expected beginning and end calls on every step")
        np.testing.assert_array_equal(
            z["checks"][:, :2], np.column_stack((2 * np.arange(n), 2 + 2 * np.arange(n)))
        )
        np.testing.assert_allclose(x[1:-1:2], x[2::2], rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(s[1:-1:2], s[2::2])
    if key == "NN":
        np.testing.assert_array_equal(z["total"], z["network"])
        require(np.max(abs(s)) == 0 and not done["driver_calls"], "Unexpected physical closure")
    else:
        unique = np.unique(s)
        require(len(done["driver_calls"]) == len(unique) and min(s) > 0, "Incomplete spectrum record")
        if done["complete"]:
            require(len(unique) == n + 1, "Unmatched physical calls")
        scans = {}
        for i in unique:
            f = home / "spectra" / f"call{i:05}.npz"
            require(sha(f) == done["driver_calls"][f.name], "Stale flux")
            q = load_arrays(f)
            scans[i] = fluxes(q).T
            ix = int(np.where(s == i)[0][0])
            if ix < 2 * length + 1:
                state = z["prediction"][(ix + 1) // 2] / UNITS
                values = (state[6:23] + state[7:24]) / 2
                direct = np.column_stack([q[k][7:24] for k in ("Ti0", "Te", "ne")])
                np.testing.assert_allclose(values, direct, rtol=1e-10, atol=1e-11)
        delta = scans[s[0]] - yy
        rel = np.linalg.norm(delta, axis=0) / np.maximum(np.linalg.norm(yy, axis=0), 1e-12)
        require(max(rel) <= 1e-4, "Initial flux correspondence")
        done["initial"] = dict(
            first_strict=bool(np.allclose(scans[s[0]], yy, rtol=1e-6, atol=1e-7)),
            first_rel=float(rel.max()),
            first_abs=float(abs(delta).max()),
        )
        for i, idx in enumerate(s):
            np.testing.assert_array_equal(z["total"][i], exchange(key, z["network"][i], scans[idx]))
    return length


def assess(home, key, n, setup, base, rho, volume, xx, yy, weights):
    path = home / f"{key}-{n}"
    done = read(path / "done.json")
    require(
        done["key"] == key
        and done["steps"] == n
        and done["setup"] == setup
        and done["log"] == sha(path / "step_data.jsonl")
        and done["profiles"] == sha(path / "states.npz"),
        "Modified intervention",
    )
    z = load_arrays(path / "states.npz")
    length = check_arrays(path, weights, z, done, base, xx, yy)
    rec = dict(
        key=key,
        n=n,
        steps=length,
        complete=done["complete"],
        error=done["failure"],
        driver_calls=len(done["driver_calls"]),
        warnings=len(done["warnings"]),
        elapsed=done["elapsed"],
    )
    rec.update(done.get("initial", {}))
    if not rec["complete"]:
        return rec, None
    state = z["prediction"]
    w = volume_weights(rho, volume)[-1]
    diff = (state[-1] - base[-1]) / UNITS
    mse = w @ (diff**2)
    rel = np.sqrt((volume[-1] @ (state[-1] - base[-1]) ** 2) / (volume[-1] @ (base[-1] ** 2)))
    idx = np.argmin(abs(rho - 0.66))
    for i, k in enumerate(NAMES):
        rec.update(
            {
                k: np.sqrt(mse[i]),
                k + "_mse": mse[i],
                k + "_relative": rel[i],
                k + "_bias": w @ diff[:, i],
                k + "_r066": diff[idx, i],
            }
        )
    return rec, state


def refinement(low, high, volume):
    np.testing.assert_allclose(volume, np.broadcast_to(volume[0], volume.shape), rtol=1e-11)
    a, b = low, high[::2]
    require(a.shape == b.shape == (65, 25, 3), "Differing endpoint grids")
    q = np.sqrt(
        np.sum(volume[0, :, None] * (a - b) ** 2, axis=1) / np.sum(volume[0, :, None] * b**2, axis=1)
    )
    rec = dict(
        peak=q.max(),
        passes=bool(q.max() < 0.01),
        end=q[-1].max(),
        t_peak=np.linspace(START, STOP, 65)[np.argmax(q.max(axis=1))],
    )
    for i, k in enumerate(NAMES):
        rec.update({"peak_" + k: q[:, i].max(), "end_" + k: q[-1, i]})
    return rec


def run(root, old, params, dest, powers):
    summary = []
    mesh = []
    effects = []
    proof = {}
    weights = load_arrays(params)
    for mw in powers:
        target = REF / f"{mw}MW/reference_2s.npz"
        verify_inputs([target])
        ref = load_arrays(target)
        base = np.stack([ref[k] for k in FIELDS], axis=-1)
        x, y, _ = get_block(old / "data", mw)
        i = int(load_arrays(old / f"data/fine_{mw}.npz")["anchors"][-2])
        home = root / f"{mw}MW"
        setup = read(home / "setup.json")
        require(
            setup["code"] == sha(Path(__file__).with_name("channels.py"))
            and setup["power"] == mw
            and setup["archive"] == sha(target.with_name("torax_states_2s.pkl"))
            and setup["params"] == sha(params)
            and setup["numpy"] == sha(ROOT / "qlk711/point.py"),
            "Changed channel setup",
        )
        rows = {}
        for key in CELLS:
            pair = []
            for steps in (64, 128):
                rec, state = assess(
                    home,
                    key,
                    steps,
                    sha(home / "setup.json"),
                    base,
                    ref["rho"],
                    ref["volume_m3"],
                    x[i],
                    y[i],
                    weights,
                )
                proof[f"{mw}_{key}_{steps}"] = sha(home / f"{key}-{steps}/done.json")
                rows[key, steps] = rec
                pair.append(state)
            agreed = None
            if all(s is not None for s in pair):
                status = refinement(*pair, ref["volume_m3"])
                mesh.append(dict(mw=mw, key=key, complete=True, **status))
                agreed = status["passes"]
            else:
                mesh.append(dict(mw=mw, key=key, complete=False))
            for n in (64, 128):
                summary.append(dict(mw=mw, consistent=agreed, **rows[key, n]))
        for n in (64, 128):
            if all(rows[k, n]["complete"] for k in CELLS):
                for v in NAMES:
                    for metric in (v, v + "_mse", v + "_r066", v + "_bias"):
                        val = {k: rows[k, n][metric] for k in CELLS}
                        effects.append(dict(mw=mw, n=n, measure=metric, **val, **attribution(val)))
    outputs = {}
    for name, records in (("endpoint", summary), ("refine", mesh), ("effects", effects)):
        if records:
            fp = dest / (name + ".csv")
            dense_table(fp, records)
            outputs[name] = sha(fp)
    write(dest / "checks.json", dict(inputs=proof, tables=outputs, code=sha(Path(__file__))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "params", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--powers", type=int, nargs="+", choices=(VAL, *TEST), default=(VAL, *TEST))
    args = cli.parse_args()
    run(args.root, args.old, args.params, output(args.dest), args.powers)
