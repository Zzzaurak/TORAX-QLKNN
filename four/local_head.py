"""An independent, state-local particle correction. No access to rollout time."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TEST, TIMES, TRAIN, VAL, require
from qlk711.flux import get_block

from .freeze import dense_table
from .scenario import archived

PLANS = {"span": (10, 24, 38, 52, 66, 80), "tail": (70, 72, 74, 76, 78, 80)}
SIGMAS = (0.04, 0.08, 0.16, 0.32)
ZERO = "kr0"


def correction(x, parameters, xp=np):
    """Normalized Gaussian smoother with an additional zero observation of mass 0.1."""
    r = (x[..., None, :] - parameters["centers"]) / parameters["scales"]
    w = xp.exp(-0.5 * xp.sum(r * r, axis=-1) / parameters["sigma"] ** 2)
    return parameters["gain"] * (w @ parameters["ratio"]) / (0.1 + w.sum(axis=-1, keepdims=True))


def adjust(modes, amount):
    return {
        **modes,
        "pfe_itg": modes["pfe_itg"] + modes["qi_itg"] * amount,
        "pfe_tem": modes["pfe_tem"] + modes["qe_tem"] * amount,
    }


@contextmanager
def attached(net):
    import jax.numpy as jnp

    plain = net.modes

    def apply(p, x):
        orig = plain(p["fixed"], x)
        z = correction(x, p["head"], jnp)
        return adjust(orig, z)

    net.modes = apply
    try:
        yield
    finally:
        net.modes = plain


def fixed(old):
    from qlk711.network import load

    d, s = archived(old)["original"]
    return load(d, s)


def fit(old, dest, net, p):
    import jax
    import jax.numpy as jnp

    sources = []
    trains = {}
    for mw in TRAIN:
        path = old / f"data/fine_{mw}.npz"
        x, y, _ = get_block(old / "data", mw)
        d = load_arrays(path)
        x = x[d["anchors"]]
        y = y[d["anchors"]]
        np.testing.assert_array_equal(d["t"][d["anchors"]], TIMES)
        trains[mw] = (x, y)
        sources.append(sha(path))
    mu = np.asarray(net.model.config.stats_data.input_stddev)
    require(mu.shape == (10,) and np.all(mu > 0), "Wrong scaling")
    models = {}
    for rule, t in PLANS.items():
        centers = np.concatenate([trains[mw][0][np.array(t) // 2].reshape(-1, 10) for mw in TRAIN])
        target = np.concatenate([trains[mw][1][np.array(t) // 2, :, 2].reshape(-1, 1) for mw in TRAIN])
        require(centers.shape == (306, 10) and target.shape == (306, 1), "Unmatched prototypes")
        y = jax.device_get(net.modes(p, jnp.asarray(centers)))
        q = y["qi_itg"] + y["qe_tem"]
        ratio = (target - y["pfe_itg"] - y["pfe_tem"]) * q / (1 + q * q)
        require(ratio.shape == target.shape and np.isfinite(ratio).all(), "Particle ratios")
        for i, h in enumerate(SIGMAS):
            for j, beta in enumerate((0.5, 1.0, 0.0)):
                if not beta and (i or rule != "span"):
                    continue
                name = ZERO if not beta else f"kr{rule}{i}{j}"
                a = dict(
                    centers=centers, ratio=ratio, scales=mu, sigma=np.float64(h), gain=np.float64(beta)
                )
                probe = centers[::17]
                np.testing.assert_allclose(
                    correction(probe, a),
                    jax.jit(lambda u, r: correction(u, r, jnp))(probe, a),
                    rtol=1e-10,
                    atol=1e-13,
                )
                if not beta:
                    np.testing.assert_array_equal(correction(probe, a), np.zeros((len(probe), 1)))
                path = dest / (name + ".npz")
                if not path.exists():
                    save_arrays(path, **a)
                else:
                    saved = load_arrays(path)
                    for k, v in a.items():
                        np.testing.assert_array_equal(v, saved[k])
                models[name] = dict(
                    file=path.name,
                    sha256=sha(path),
                    rule=rule if beta else "none",
                    sigma=h,
                    gain=beta,
                    variant="local",
                )
    require(len(models) == 17, "Incomplete local head design")
    seal(
        dest / "fit.json",
        dict(
            models=models,
            inputs=sources,
            plans=PLANS,
            code=sha(Path(__file__)),
            base=archived(old)["original"][1],
        ),
    )
    return models


def restore(old, dest):
    info = read(dest / "fit.json")
    require(
        info["code"] == sha(Path(__file__))
        and info["base"] == archived(old)["original"][1]
        and info["inputs"] == [sha(old / f"data/fine_{mw}.npz") for mw in TRAIN],
        "Changed local head",
    )
    lock = read(dest / "lock.json")
    require(
        lock["fit"] == sha(dest / "fit.json") and lock["validation"] == sha(dest / "validation.csv"),
        "Changed choices",
    )
    return {k: info["models"][k] for k in sorted(set(lock["choices"].values()))}


def params(folder, p, s):
    import jax

    fp = folder / s["file"]
    require(sha(fp) == s["sha256"] and s["variant"] == "local", "Changed head")
    return dict(fixed=p, head=jax.device_put(load_arrays(fp)))


def select(records):
    require(len(records) == 17 and all(v["power"] == VAL for v in records), "Only the 19 MW diagnostic")
    complete = [v for v in records if v["complete"]]
    ref = next(v for v in complete if v["model"] == ZERO)
    safe = [r for r in complete if all(r[k] <= ref[k] for k in ("te_keV", "ne_1e19_m3", "score"))]

    def best(group):
        return min(group, key=lambda v: (v["ne_1e19_m3"], v["te_keV"], v["score"], v["model"]))["model"]

    chosen = {k: best([v for v in safe if v["model"] == ZERO or v["rule"] == k]) for k in PLANS}
    return dict(primary=best(safe), start=ZERO, unrestricted=best(complete), **chosen)


def run(old, dest, stage):
    from qlk711.physics import Physics, session

    from .forecast import as_state, simulate
    from .joint_steps import stepper
    from .metrics import pooled
    from .steps import score

    validation = stage == "validation"
    directory = output(dest / stage)
    with exclusive(dest), session(directory, "cpu") as (o, net, env):
        p = fixed(old)
        models = fit(old, dest, net, p) if validation else restore(old, dest)
        prior = old / "resolved/best2/val_120.npz"
        require(
            read(prior.with_suffix(".json"))["profiles"] == sha(prior), "Unexpected initial validation"
        )
        seal(
            directory / "setup.json",
            dict(
                stage=stage,
                fit=sha(dest / "fit.json"),
                lock=None if validation else sha(dest / "lock.json"),
                env=env,
                control=sha(prior),
            ),
        )
        sig = sha(directory / "setup.json")
        sim = Physics(o, net)
        advance = stepper(sim)
        refs = {VAL: sim.validation}
        if not validation:
            refs.update({m: sim.test_reference(m) for m in TEST})
        policies = ("resolved",) if validation else ("resolved", "short")
        attempts = []
        summary = []
        proofs = {}
        with attached(net):
            for name, snap in models.items():
                w = params(dest, p, snap)
                for rule in policies:
                    done = []
                    for mw, r in refs.items():
                        start = as_state((r["states"][0], r["posts"][0]))
                        label, h = simulate(
                            directory,
                            str(mw),
                            name,
                            rule,
                            start,
                            advance(w, mw),
                            np.asarray(sim.weight),
                            np.asarray(sim.scale),
                            sig,
                        )
                        proofs[label] = h
                        meta = read(directory / (label + ".json"))
                        rec = dict(
                            model=name,
                            rule=snap["rule"],
                            sigma=snap["sigma"],
                            gain=snap["gain"],
                            scheme=rule,
                            power=mw,
                            complete=meta["complete"],
                            reason=meta.get("error"),
                        )
                        if rec["complete"]:
                            z = load_arrays(directory / (label + ".npz"))
                            scores = score(mw, z)
                            rec.update(scores)
                            if name == ZERO and mw == VAL and rule == "resolved":
                                y = z["internal_state"][z["targets"]]
                                np.testing.assert_allclose(
                                    y, load_arrays(prior)["prediction"], rtol=1e-7, atol=1e-8
                                )
                            if mw in TEST:
                                done.append(scores)
                        attempts.append(rec)
                        print(
                            "LOCAL",
                            name,
                            rule,
                            mw,
                            rec.get("te_keV"),
                            rec.get("ne_1e19_m3"),
                            rec.get("score"),
                            flush=True,
                        )
                    if not validation:
                        row = dict(model=name, scheme=rule, complete=len(done) == len(TEST))
                        if row["complete"]:
                            row.update(pooled(done))
                        summary.append(row)
        fp = dest / (stage + ".csv")
        dense_table(fp, attempts)
        if validation:
            selected = select(attempts)
            seal(
                dest / "lock.json",
                dict(
                    fit=sha(dest / "fit.json"),
                    choices=selected,
                    validation=sha(fp),
                    checks=proofs,
                    setup=sig,
                ),
            )
            print("CHOICES", selected)
        else:
            dense_table(dest / "results.csv", summary)
            seal(
                dest / "done.json",
                dict(setup=sig, records=sha(fp), summary=sha(dest / "results.csv"), proofs=proofs),
            )


def transfer(old, dest, reference, folder):
    from multistep.files import EX
    from qlk711.physics import session

    from .boundary import patch
    from .fast import compile_path, execute
    from .forecast import setup
    from .integrators import SCHEMES
    from .physical_data import ALL
    from .scenario import prepare, profiles

    models = restore(old, dest)
    folder = output(folder)
    with exclusive(folder), session(folder, "cpu") as (o, net, env):
        p = fixed(old)
        run = compile_path(o.j)
        policies = ("resolved", "short")
        catalog = {k: (dest, s) for k, s in models.items()}
        sig = setup(
            catalog,
            ALL,
            {k: asdict(SCHEMES[k]) for k in policies},
            env,
            folder,
            ("local_head", "fast", "forecast", "scenario", "regimes", "integrators", "boundary"),
        )
        scale = np.asarray(read(EX / "checks/training_windows.json")["scales"])
        files = {}
        cases = {}
        with attached(net):
            for name in ALL:
                with patch() if name == "boundary" else nullcontext():
                    solver, pair, case = prepare(name, reference / (name + "-2"))
                geo = pair[0].geometry
                rho = np.asarray(geo.rho_norm)
                weight = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.9))
                weight /= weight.sum()
                path = folder / (name + ".json")
                seal(
                    path,
                    dict(
                        plan=sig,
                        lock=sha(dest / "lock.json"),
                        weight=weight.tolist(),
                        scale=scale.tolist(),
                        **case,
                    ),
                )
                cases[name] = sha(path)
                for k, snap in models.items():
                    w = params(dest, p, snap)
                    for scheme in policies:
                        tag, h = execute(
                            folder,
                            k,
                            name,
                            scheme,
                            run,
                            (solver, w, pair),
                            profiles(pair[0]),
                            weight,
                            scale,
                            cases[name],
                        )
                        files[tag] = h
        seal(folder / "complete.json", dict(plan=sig, cases=cases, files=files))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("stage", choices=("validation", "test", "transfer"))
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--folder", type=Path)
    args = cli.parse_args()
    dest = output(args.dest)
    if args.stage == "transfer":
        require(
            args.reference is not None and args.folder is not None,
            "Missing physical inputs or destination",
        )
        transfer(args.old, dest, args.reference, args.folder)
    else:
        run(args.old, dest, args.stage)
