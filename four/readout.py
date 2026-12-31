"""A linear particle readout ablation with fixed 7_11 features and heat outputs.

At a fixed input the mode particle ratios enter the total flux linearly.
Use the original physical normalization and evaluate rollouts separately.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TEST, TRAIN, VAL, require
from qlk711.config import MODEL_SHA
from qlk711.flux import fit_scales, get_block
from qlk711.point import predict

from .freeze import dense_table
from .scenario import archived

PROFILES = {"all": (0.0, 1.0), "late": (60.0, 3.0), "end": (74.0, 9.0)}
RIDGES = (0.01, 0.1, 1.0, 10.0)
FRACTIONS = (1.0, 0.25)
COLUMNS = (6, 4)
INITIAL = "pr0"


def design(w, x):
    """Columns for normalized ITG and TEM ratios followed by the corresponding biases."""
    modes, total = predict(w, x)
    h = (x - w["input_mean"]) / w["input_stddev"]
    for i in range(5):
        h = np.tanh(h @ w[f"Dense_{i}.kernel"] + w[f"Dense_{i}.bias"])
    h = np.column_stack((h, np.ones(len(x))))
    gains = modes[:, [0, 3]] * w["target_stddev"][list(COLUMNS)]
    return np.concatenate((gains[:, 0:1] * h, gains[:, 1:2] * h), axis=1), total


def shift(weights, d):
    require(d.shape == (268,) and np.isfinite(d).all(), "Invalid readout shift")
    params = {k: v.copy() for k, v in weights.items() if k.startswith("Dense_")}
    for i, k in enumerate(COLUMNS):
        block = d[134 * i : 134 * (i + 1)]
        params["Dense_5.kernel"][:, k] += block[:-1]
        params["Dense_5.bias"][k] += block[-1]
    return params


def matrices(base, w):
    from qlk711.coarse import paired

    data = base / "data"
    blocks = [get_block(data, s) for s in TRAIN]
    scale = fit_scales(blocks)[:, 2]
    grams = {k: np.zeros((269, 269)) for k in PROFILES}
    counts = []
    for mw, fine in zip(TRAIN, blocks, strict=True):
        coarse = paired(data, base / "coarse", mw)[1]
        for level, (x, y, q) in enumerate((fine, coarse)):
            fp = data / f"fine_{mw}.npz" if not level else base / "coarse" / f"coarse_{mw}.npz"
            t = load_arrays(fp)["t"]
            require(
                np.asarray(x).shape == (len(t), 17, 10) and len(t) == len(q),
                "Misaligned readout features",
            )
            times = {}
            counts.append(
                dict(power=mw, source=sha(fp), grid="fine" if not level else "coarse", rows=len(t) * 17)
            )
            for key, (start, weight) in PROFILES.items():
                p = q * np.where(t >= start, weight, 1.0)
                times[key] = p / (p.sum() * len(TRAIN) * 2 * 17)
            for start in range(0, len(t), 256):
                idx = slice(start, start + 256)
                x0 = x[idx].reshape(-1, 10)
                z, initial = design(w, x0)
                labels = y[idx, :, 2]
                d = labels.ravel() - initial[:, 2]
                bank = np.column_stack((z, d)) / np.sqrt(scale**2 + labels**2).reshape(-1, 1)
                for key in grams:
                    v = bank * np.repeat(np.sqrt(times[key][idx]), 17)[:, None]
                    grams[key] += v.T @ v
            print("READOUT", mw, level, len(t) * 17, flush=True)
    return grams, counts, blocks[0][0][::97].reshape(-1, 10)


def solutions(grams):
    yield dict(name=INITIAL, rule="none", relative=0.0, ridge=0.0, fraction=0.0), np.zeros(268)
    for k, full in grams.items():
        g = full[:-1, :-1]
        cross = full[:-1, -1]
        require(np.isfinite(g).all() and g.trace() > 0, "Degenerate features")
        for i, ratio in enumerate(RIDGES):
            strength = ratio * g.trace() / len(g)
            eq = g + strength * np.eye(len(g))
            opt = np.linalg.solve(eq, cross)
            np.testing.assert_allclose(eq @ opt, cross, rtol=1e-8, atol=1e-11)
            for j, eta in enumerate(FRACTIONS):
                yield (
                    dict(name=f"pr{k}{i}{j}", rule=k, relative=ratio, ridge=strength, fraction=eta),
                    eta * opt,
                )


def build(old, params, dest):
    start = perf_counter()
    folder, initial = archived(old)["original"]
    fixed = load_arrays(params)
    require(
        initial["sha256"] == str(fixed["digest"]) == sha(folder / initial["file"])
        and str(fixed["base"]) == MODEL_SHA
        and str(fixed["variant"]) == "mlp",
        "Wrong particle base",
    )
    saved = load_arrays(folder / initial["file"])
    for k in saved:
        np.testing.assert_array_equal(saved[k], fixed[k])
    grams, counts, x = matrices(old, fixed)
    seal(
        dest / "setup.json",
        dict(
            code=sha(Path(__file__)),
            inputs=counts,
            base=sha(params),
            source=initial,
            profiles=PROFILES,
            ridges=RIDGES,
            fractions=FRACTIONS,
            train=TRAIN,
        ),
    )
    matrix = dest / "gram.npz"
    if not matrix.exists():
        save_arrays(matrix, **grams)
    else:
        prev = load_arrays(matrix)
        for key in grams:
            np.testing.assert_allclose(grams[key], prev[key], rtol=1e-12, atol=1e-14)
    check, raw = design(fixed, x)
    table = []
    models = {}
    for info, d in solutions(grams):
        name = info["name"]
        v = shift(fixed, d)
        weights = dest / (name + ".npz")
        if not weights.exists():
            save_arrays(weights, **v)
        now = load_arrays(weights)
        for k in saved:
            np.testing.assert_array_equal(now[k], v[k])
        result = predict({**fixed, **now}, x)[1]
        np.testing.assert_array_equal(result[:, :2], raw[:, :2])
        np.testing.assert_allclose(result[:, 2], raw[:, 2] + check @ d, rtol=1e-10, atol=1e-10)
        entry = dict(**info, delta=float(np.linalg.norm(d)), snapshot=sha(weights))
        z = np.r_[d, -1.0]
        for key, g in grams.items():
            entry[key] = float(z @ g @ z)
        table.append(entry)
        models[name] = dict(file=weights.name, sha256=sha(weights), variant="mlp")
    require(len(models) == 25, "Missing linear candidates")
    dense_table(dest / "train.csv", table)
    seal(
        dest / "fit.json",
        dict(
            setup=sha(dest / "setup.json"),
            models=models,
            data=sha(matrix),
            report=sha(dest / "train.csv"),
        ),
    )
    print("MODELS", len(table), round(perf_counter() - start, 2), flush=True)


def select(rows):
    require(
        len(rows) == 25 and all(int(v["power"]) == VAL for v in rows),
        "Readout selection must be validation only",
    )
    start = next(r for r in rows if r["name"] == INITIAL and r["complete"])
    valid = [v for v in rows if v["complete"]]
    subset = [v for v in valid if all(v[k] <= start[k] for k in ("score", "te_keV", "ne_1e19_m3"))]

    def pick(opts):
        return min(opts, key=lambda v: (v["ne_1e19_m3"], v["te_keV"], v["score"], v["name"]))["name"]

    winners = {k: pick([v for v in subset if v["rule"] == k or v["name"] == INITIAL]) for k in PROFILES}
    return dict(start=INITIAL, primary=pick(subset), unrestricted=pick(valid), **winners)


def retained(dest):
    stamp = dest / "fit.json"
    info = read(stamp)
    require(
        info["setup"] == sha(dest / "setup.json")
        and read(dest / "setup.json")["code"] == sha(Path(__file__))
        and info["data"] == sha(dest / "gram.npz")
        and info["report"] == sha(dest / "train.csv"),
        "Changed readout study",
    )
    return info["models"], sha(stamp)


def validate(dest, old):
    from qlk711.network import load
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    from .evaluate import predict as solve
    from .evidence import rows

    models, sig = retained(dest)
    folder = output(dest / "validation")
    with session(folder, "cpu") as (o, net, env):
        prior, snap = archived(old)["original"]
        control = prior / "val_120.npz"
        require(
            read(control.with_suffix(".json"))["profiles"] == sha(control),
            "Control validation mismatch",
        )
        sim = Physics(o, net, SCHEMES["resolved"][0])
        seal(
            folder / "setup.json",
            dict(fit=sig, env=env, plan=SCHEMES["resolved"], control=sha(control)),
        )
        checks = []
        for r in rows(dest / "train.csv"):
            key = r["name"]
            p = load(dest, models[key])
            rec, pr = solve(sim, p, sim.validation, folder / key, sha(folder / "setup.json"))
            if key == INITIAL:
                require(pr is not None and models[key]["sha256"] == snap["sha256"], "Wrong baseline")
                np.testing.assert_allclose(
                    pr.prediction, load_arrays(control)["prediction"], rtol=1e-7, atol=1e-8
                )
            checks.append(dict(name=key, rule=r["rule"], **rec))
            print("LINEAR", key, rec.get("score"), rec.get("te_keV"), rec.get("ne_1e19_m3"), flush=True)
        chosen = select(checks)
        dense_table(dest / "validation.csv", checks)
        seal(
            dest / "catalog.json",
            {name: dict(folder=".", snapshot=models[name]) for name in sorted(set(chosen.values()))},
        )
        seal(
            dest / "lock.json",
            dict(
                chosen=chosen,
                setup=sha(folder / "setup.json"),
                fit=sig,
                results=sha(dest / "validation.csv"),
                catalog=sha(dest / "catalog.json"),
                cases={r["name"]: sha(folder / (r["name"] + ".json")) for r in checks},
            ),
        )
        print("LOCKED", chosen, flush=True)


def test(dest):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    from .forecast import as_state, simulate
    from .joint_steps import stepper
    from .metrics import pooled
    from .steps import score

    models, sig = retained(dest)
    proof = read(dest / "lock.json")
    require(
        proof["fit"] == sig
        and proof["catalog"] == sha(dest / "catalog.json")
        and proof["results"] == sha(dest / "validation.csv"),
        "Invalid readout choices",
    )
    subset = sorted(set(proof["chosen"].values()))
    folder = output(dest / "test")
    items = []
    summary = []
    records = {}
    with session(folder, "cpu") as (o, net, env):
        sim = Physics(o, net)
        solve = stepper(sim)
        seal(folder / "setup.json", dict(lock=sha(dest / "lock.json"), env=env))
        sig = sha(folder / "setup.json")
        refs = {VAL: sim.validation, **{p: sim.test_reference(p) for p in TEST}}
        for name in subset:
            par = load(dest, models[name])
            for scheme in ("resolved", "short"):
                stats = []
                for mw, ref in refs.items():
                    init = as_state((ref["states"][0], ref["posts"][0]))
                    before = dict(name=name, scheme=scheme, power=mw)
                    key, h = simulate(
                        folder,
                        str(mw),
                        name,
                        scheme,
                        init,
                        solve(par, mw),
                        np.asarray(sim.weight),
                        np.asarray(sim.scale),
                        sig,
                    )
                    records[key] = h
                    data = read(folder / (key + ".json"))
                    rec = dict(**before, complete=data["complete"], reason=data.get("error"))
                    if data["complete"]:
                        z = load_arrays(folder / (key + ".npz"))
                        out = score(mw, z)
                        rec.update(out)
                        if mw == VAL and scheme == "resolved":
                            f = dest / "validation" / (name + ".json")
                            require(
                                sha(f) == proof["cases"][name]
                                and sha(f.with_suffix(".npz")) == read(f)["data"],
                                "No matching validation",
                            )
                            expected = load_arrays(f.with_suffix(".npz"))["prediction"]
                            np.testing.assert_allclose(
                                z["internal_state"][z["targets"]], expected, rtol=1e-7, atol=1e-8
                            )
                        if mw in TEST:
                            stats.append(out)
                    items.append(rec)
                v = dict(name=name, scheme=scheme, complete=len(stats) == len(TEST))
                if v["complete"]:
                    v.update(pooled(stats))
                summary.append(v)
    dense_table(dest / "powers.csv", items)
    dense_table(dest / "results.csv", summary)
    seal(
        dest / "done.json",
        dict(
            setup=sig, logs=records, powers=sha(dest / "powers.csv"), results=sha(dest / "results.csv")
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("params", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("stage", choices=("fit", "validation", "test"))
    args = cli.parse_args()
    root = output(args.dest)
    with exclusive(root):
        if args.stage == "fit":
            build(args.old, args.params, root)
        elif args.stage == "validation":
            validate(root, args.old)
        else:
            test(root)
