"""Out-of-order replication of the fixed 306-example particle correction.

Each cell builds a fresh residual bank for the corresponding frozen checkpoint.
Never use held-out profiles for feature or residual calibration.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.protocol import TEST, TIMES, TRAIN, VAL, require
from qlk711.flux import get_block

from .design import BUDGET, SEEDS, Arm
from .freeze import dense_table
from .local_head import PLANS, attached
from .strong import HASHES

SCOPE = ("control", "current", "boundary", "jprofile", "circular")
ORDERS = ("0", "1", "2", "3", "4", "history")
METHODS = ("resolved", "short")


def sources(base, order):
    if order == "history":
        root = base / "history_controls"
        info = read(root / "source.json")
        require(info["catalog"] == sha(root / "catalog.json"), "Historical control catalog")
        catalog = read(root / "catalog.json")
        items = {}
        for k, d in catalog.items():
            fold = (root / d["folder"]).resolve()
            s = d["snapshot"]
            require(sha(fold / s["file"]) == s["sha256"] == HASHES[k], "Historical model source")
            items[k] = (fold, s)
        return items
    seed = SEEDS[int(order)]
    rows = {}
    for k in ("A", "D"):
        arm = Arm(k, "mean", seed)
        fold = base / "train" / arm.label
        cfg = read(fold / "config.json")
        done = read(fold / "done.json")
        key = f"val_{BUDGET:03}.json"
        row = read(fold / key)
        snap = row["snapshot"]
        require(
            cfg["arm"] == asdict(arm)
            and cfg["design"] == sha(base / "train/design.json")
            and row["binding"] == done["config"] == sha(fold / "config.json")
            and done["records"][key] == sha(fold / key)
            and sha(fold / snap["file"]) == snap["sha256"]
            and row["power"] == VAL
            and row["update"] == BUDGET,
            "Training source",
        )
        rows[k + order] = (fold, snap)
    return rows


def encode(x, y, modes, scales, reverse=False):
    require(x.shape == (3, 6, 17, 10) and y.shape == x.shape[:-1], "Sample count")
    q = modes["qi_itg"] + modes["qe_tem"]
    z = (y.reshape(-1, 1) - modes["pfe_itg"] - modes["pfe_tem"]) * q / (1.0 + q * q)
    if reverse:
        z = z.reshape(3, 6, 17)[:, ::-1, :].reshape(-1, 1)
    require(z.shape == (306, 1) and np.isfinite(z).all(), "Invalid residual")
    return dict(
        centers=x.reshape(-1, 10), ratio=z, scales=scales, sigma=np.float64(0.04), gain=np.float64(1.0)
    )


def models(old, base, dest, net, order):
    import jax
    import jax.numpy as jnp

    from qlk711.network import load

    x = []
    y = []
    refs = []
    for mw in TRAIN:
        path = old / f"data/fine_{mw}.npz"
        a, b, _ = get_block(old / "data", mw)
        meta = load_arrays(path)
        index = meta["anchors"]
        np.testing.assert_array_equal(meta["t"][index], TIMES)
        x.append(a[index])
        y.append(b[index, :, 2])
        refs.append(sha(path))
    sd = np.asarray(net.model.config.stats_data.input_stddev)
    result = {}
    catalog = {}
    for label, (folder, snap) in sources(base, order).items():
        p = load(folder, snap)
        choices = ("base", "tail", "span", "reverse") if label.startswith("A") else ("base", "tail")
        for kind in choices:
            library = "tail" if kind in ("tail", "reverse") else "span"
            indices = np.array(PLANS[library]) // 2
            xx = np.stack(x)[:, indices]
            yy = np.stack(y)[:, indices]
            before = jax.device_get(net.modes(p, jnp.asarray(xx.reshape(-1, 10))))
            inputs = encode(xx, yy, before, sd, kind == "reverse")
            if kind == "base":
                inputs["gain"] = np.float64(0.0)
            name = label + kind
            if label == "A0" and kind != "reverse":
                original = dict(base="kr0", span="krspan01", tail="krtail01")[kind]
                previous = load_arrays(base / "local_head" / (original + ".npz"))
                for k, v in inputs.items():
                    np.testing.assert_allclose(v, previous[k], rtol=1e-10, atol=1e-12)
            f = dest / (name + ".npz")
            if f.exists():
                prev = load_arrays(f)
                for k, v in inputs.items():
                    np.testing.assert_array_equal(prev[k], v)
            else:
                save_arrays(f, **inputs)
            result[name] = dict(fixed=p, head=jax.device_put(inputs))
            catalog[name] = dict(
                model=label, kind=kind, backbone=snap["sha256"], sha256=sha(f), variant="local"
            )
    seal(
        dest / "sources.json",
        dict(
            order=order,
            catalog=catalog,
            inputs=refs,
            code=sha(Path(__file__)),
            definition=sha(ROOT / "four/local_head.py"),
        ),
    )
    return result, catalog


def score_old(args, folder):
    from qlk711.physics import Physics, session

    from .evaluate import predict

    folder = output(folder)
    with exclusive(folder), session(folder, "cpu") as (o, net, env):
        bank, catalog = models(args.old, args.base, folder, net, args.order)
        seal(
            folder / "setup.json", dict(env=env, sources=sha(folder / "sources.json"), methods=METHODS)
        )
        sig = sha(folder / "setup.json")
        rows = []
        files = {}
        with attached(net):
            for method, duration in zip(METHODS, (0.125, 0.03125), strict=True):
                sim = Physics(o, net, dt={"0": duration, "2": 2.0})
                refs = {VAL: sim.validation, **{mw: sim.test_reference(mw) for mw in TEST}}
                for name, p in bank.items():
                    for mw, state in refs.items():
                        tag = f"{method}_{name}_{mw}"
                        v, pr = predict(sim, p, state, folder / tag, sig)
                        files[tag] = sha(folder / (tag + ".json"))
                        gap = None
                        if pr is not None and name == "A0base":
                            if method == "resolved" and mw == VAL:
                                original = args.old / "resolved/best2/val_120.npz"
                                known = load_arrays(original)["prediction"]
                            else:
                                z = load_arrays(
                                    args.base
                                    / "steps"
                                    / ("validation" if mw == VAL else "test")
                                    / f"{method}_{mw}.npz"
                                )
                                known = z["internal_state"][z["targets"]]
                            gap = float(np.max(abs(pr.prediction / known - 1.0)))
                            require(gap < 1e-6, "Zero branch did not replicate")
                        rows.append(
                            dict(
                                tag=name,
                                order=args.order,
                                method=method,
                                **catalog[name],
                                **v,
                                replay=gap,
                            )
                        )
                        print(
                            "FOLD",
                            tag,
                            v["complete"],
                            v.get("te_keV"),
                            v.get("ne_1e19_m3"),
                            gap,
                            flush=True,
                        )
        dense_table(folder / "results.csv", rows)
        seal(folder / "done.json", dict(setup=sig, records=files, results=sha(folder / "results.csv")))


def score_external(args, folder):
    from qlk711.physics import session

    from .boundary import patch
    from .fast import compile_path, execute
    from .forecast import setup
    from .integrators import SCHEMES
    from .scenario import prepare, profiles

    require(args.reference is not None, "Supply new case inputs")
    folder = output(folder)
    with exclusive(folder), session(folder, "cpu") as (o, net, env):
        bank, catalog = models(args.old, args.base, folder, net, args.order)
        rules = {k: asdict(SCHEMES[k]) for k in METHODS}
        sig = setup(
            {k: (folder, d) for k, d in catalog.items()},
            SCOPE,
            rules,
            env,
            folder,
            (
                "recheck_head",
                "local_head",
                "fast",
                "regimes",
                "scenario",
                "boundary",
                "integrators",
                "forecast",
            ),
        )
        path = compile_path(o.j)
        scale = np.array(read(EX / "checks/training_windows.json")["scales"])
        proof = {}
        cases = {}
        with attached(net):
            for case in SCOPE:
                with patch() if case == "boundary" else nullcontext():
                    step, pair, info = prepare(case, args.reference / (case + "-2"))
                geo = pair[0].geometry
                rho = np.asarray(geo.rho_norm)
                w = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.9))
                w = w / w.sum()
                record = folder / (case + ".json")
                seal(
                    record,
                    dict(
                        plan=sig,
                        source=sha(folder / "sources.json"),
                        weight=w.tolist(),
                        scale=scale.tolist(),
                        **info,
                    ),
                )
                cases[case] = sha(record)
                for k, p in bank.items():
                    for rule in METHODS:
                        tag, h = execute(
                            folder,
                            k,
                            case,
                            rule,
                            path,
                            (step, p, pair),
                            profiles(pair[0]),
                            w,
                            scale,
                            cases[case],
                        )
                        proof[tag] = h
        seal(folder / "complete.json", dict(plan=sig, cases=cases, files=proof))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("order", choices=ORDERS)
    cli.add_argument("stage", choices=("prior", "external"))
    cli.add_argument("--reference", type=Path)
    opts = cli.parse_args()
    folder = opts.base / "head_check" / opts.order / opts.stage
    if opts.stage == "prior":
        score_old(opts, folder)
    else:
        score_external(opts, folder)
