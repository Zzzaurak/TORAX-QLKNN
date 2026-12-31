"""Validate and freeze multiplicative electron heat corrections before any free test rollout."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    encode,
    exclusive,
    load_arrays,
    output,
    read,
    seal,
    sha,
)
from multistep.protocol import TEST, TRAIN, VAL, require

from . import heat_fit, local_head
from .freeze import dense_table

PLANS = ("zero", *heat_fit.PLANS)
PARTICLE = ("kr0", "krtail01")
POLICIES = ("resolved", "short")
HEAT_KEYS = ("qe_itg", "qe_tem", "qe_etg")


def tag(heat, particle):
    require(heat in PLANS and particle in PARTICLE, "Invalid pairing")
    return ("eh" if particle == PARTICLE[0] else "ep") + heat


def decision(rows, point):
    require(
        len(rows) == len(PLANS) * 2
        and all(r["power"] == VAL and r["scheme"] == "resolved" for r in rows),
        "Validation only",
    )
    choices = {"point": point, "baseline": "zero"}
    for i, group in enumerate(PARTICLE):
        attempts = [r for r in rows if r["particle"] == group]
        require({r["heat"] for r in attempts} == set(PLANS), "Missing heat candidates")
        usable = [r for r in attempts if r["complete"]]
        anchor = next(r for r in usable if r["heat"] == "zero")
        safe = [r for r in usable if all(r[m] <= anchor[m] for m in ("te_keV", "ne_1e19_m3", "score"))]

        def best(batch):
            return min(batch, key=lambda r: (r["te_keV"], r["count"], r["heat"]))["heat"]

        choices["safe" + str(i)] = best(safe)
        choices["free" + str(i)] = best(usable)
    return choices


def compact(head, length):
    n = len(head["ratio"])
    require(
        head["centers"].shape == (n, 10) and head["ratio"].shape == (n, 1) and length >= n,
        "Kernel shape",
    )
    mu = head["centers"].mean(axis=0)
    b = (head["centers"] - mu) / head["scales"]
    return dict(
        mu=mu,
        b=np.pad(b, ((0, length - n), (0, 0))),
        scale=head["scales"],
        sigma2=head["sigma"] ** 2,
        mass=(np.arange(length) < n).astype(float),
        target=np.pad(head["gain"] * head["ratio"], ((0, length - n), (0, 0))),
    )


def operation():
    """The tables are frozen constants. Only TORAX input states take a derivative."""
    import jax
    import jax.numpy as jnp

    def terms(x, h):
        u = (x - h["mu"]) / h["scale"]
        v = h["b"]
        d = (u * u).sum(axis=-1, keepdims=True) + (v * v).sum(axis=-1) - 2 * (u @ v.T)
        w = h["mass"] * jnp.exp(-0.5 * d / h["sigma2"])
        den = 0.1 + w.sum(axis=-1, keepdims=True)
        y = (w @ h["target"]) / den
        return y, u, w, den

    @jax.custom_jvp
    def value(x, h):
        return terms(x, h)[0]

    @value.defjvp
    def linear(primals, tangents):
        x, h = primals
        dx, _ = tangents
        y, u, w, den = terms(x, h)
        a = w * (h["target"][:, 0] - y) / den
        g = (a @ h["b"] - u * a.sum(axis=-1, keepdims=True)) / (h["scale"] * h["sigma2"])
        return y, jnp.sum(dx * g, axis=-1, keepdims=True)

    return lambda x, h: value(x, jax.lax.stop_gradient(h))


def adjust(original, heat, particle, xp=np):
    corrected = local_head.adjust(original, particle)
    scale = xp.exp(heat)
    return {**corrected, **{key: original[key] * scale for key in HEAT_KEYS}}


@contextmanager
def attached(net):
    import jax.numpy as jnp

    old = net.modes
    op = operation()

    def run(p, x):
        return adjust(old(p["fixed"], x), op(x, p["electron"]), op(x, p["particle"]), jnp)

    net.modes = run
    try:
        yield
    finally:
        net.modes = old


def source():
    return {
        k: sha(ROOT / "four" / (k + ".py"))
        for k in ("heat", "heat_fit", "local_head", "joint_steps", "forecast", "integrators", "steps")
    }


def load_models(old, base, validation):
    import jax

    folder = base / "heat"
    spec = heat_fit.verified(old, folder)
    local = base / "local_head"
    priors = local_head.restore(old, local)
    require(set(priors) == set(PARTICLE), "Wrong local controls")
    fixed = local_head.fixed(old)
    if validation:
        heat = PLANS
    else:
        lock = read(folder / "lock.json")
        require(
            lock["fit"] == sha(folder / "fit.json")
            and lock["validation"] == sha(folder / "validation.csv")
            and lock["setup"] == sha(folder / "validation/setup.json")
            and lock["code"] == source()
            and lock["particle"] == sha(local / "lock.json"),
            "Heat selection changed",
        )
        heat = sorted(set(lock["choices"].values()))
    catalogue = {}
    models = {}
    for plan in heat:
        record = spec["models"]["early" if plan == "zero" else plan]
        table = load_arrays(folder / record["file"])
        if plan == "zero":
            table["gain"] = np.float64(0.0)
        for k in PARTICLE:
            p = local_head.params(local, fixed, priors[k])
            head = jax.device_get(p["head"])
            meta = dict(
                heat=plan,
                particle=k,
                count=0 if plan == "zero" else record["count"],
                entry=record["sha256"],
                fixed=read(local / "fit.json")["base"]["sha256"],
                branch=priors[k]["sha256"],
            )
            key = tag(plan, k)
            catalogue[key] = dict(**meta, sha256=sha256(encode(meta)).hexdigest(), variant="heat")
            models[key] = dict(
                fixed=fixed,
                electron=jax.device_put(compact(table, 2346)),
                particle=jax.device_put(compact(head, 306)),
            )
    return catalogue, models


def check_point(old, base, net, catalogue, models, dest, archive):
    import jax
    import jax.numpy as jnp

    from qlk711.flux import get_block
    from qlk711.network import combine
    from qlk711.point import predict

    point = heat_fit.verified(old, base / "heat")
    q = get_block(old / "data", TRAIN[1])[0]
    probes = q[::311].reshape(-1, 10)
    probe = load_arrays(base / "heat" / "both.npz")["centers"][::31]
    probes = np.vstack([probes, probe])
    direction = np.random.default_rng(173).normal(size=probes.shape)
    x = jnp.asarray(probes)

    def run(p, u):
        orig = net.modes(p["fixed"], u)
        op = operation()
        a = op(u, p["electron"])
        b = op(u, p["particle"])
        return a, b, combine(adjust(orig, a, b, jnp)), combine(orig)

    @jax.jit
    def check(p, u, v):
        return jax.jvp(lambda z: run(p, z), (u,), (v,))

    records = []
    fixed = local_head.fixed(old)
    ref = jax.device_get(net.modes(fixed, x))
    require(
        archive is not None and sha(archive) == heat_fit.ORIGINAL, "Verify the exact point-model export"
    )
    weights = load_arrays(archive)
    np.testing.assert_allclose(predict(weights, probes)[1], combine(ref), rtol=1e-10, atol=1e-10)
    for k, s in catalogue.items():
        h = load_arrays(
            base / "heat" / point["models"]["early" if s["heat"] == "zero" else s["heat"]]["file"]
        )
        if s["heat"] == "zero":
            h["gain"] = np.float64(0.0)
        p = load_arrays(base / "local_head" / (s["particle"] + ".npz"))

        def simple(u, d):
            return local_head.correction(u, d)

        a, b = simple(probes, h), simple(probes, p)
        expected = np.asarray(combine(adjust(ref, a, b)))
        (u, v, out, before), (du, dv, _, _) = jax.device_get(
            check(models[k], x, jnp.asarray(direction))
        )
        np.testing.assert_allclose(expected, out, rtol=1e-9, atol=1e-9)
        # A zero correction is exactly zero. The fused JAX sum of mode
        # outputs may round differently from the uncorrected expression.
        equal = [0]
        if s["particle"] == "kr0":
            np.testing.assert_array_equal(v, np.zeros_like(v))
            np.testing.assert_array_equal(dv, np.zeros_like(dv))
            equal.append(2)
        if s["heat"] == "zero":
            np.testing.assert_array_equal(u, np.zeros_like(u))
            np.testing.assert_array_equal(du, np.zeros_like(du))
            equal.append(1)
        np.testing.assert_array_equal(expected[:, equal], np.asarray(combine(ref))[:, equal])
        np.testing.assert_allclose(out[:, equal], before[:, equal], rtol=1e-13, atol=1e-12)
        require(np.max(abs(a)) <= np.log(2.0) + 1e-12, "Heat multiplier bound")
        gaps = []
        for d, value, linear, want in [(h, u, du, a), (p, v, dv, b)]:
            np.testing.assert_allclose(value, want, rtol=1e-9, atol=1e-9)
            eps = 1.0e-6
            estimate = (simple(probes + eps * direction, d) - simple(probes - eps * direction, d)) / (
                2 * eps
            )
            err = np.max(abs(linear - estimate))
            require(err < 1e-5, "State derivative check")
            gaps.append(err)
        records.append(
            dict(
                model=k,
                n=len(x),
                max_flux=np.max(abs(out - expected)),
                unmodified_abs=np.max(abs(out[:, equal] - before[:, equal])),
                heat_jvp=gaps[0],
                particle_jvp=gaps[1],
                min_gain=np.exp(a.min()),
                max_gain=np.exp(a.max()),
            )
        )
    dense_table(dest / "point_checks.csv", records)
    print("HEAT CHECK", len(records), max(r["max_flux"] for r in records), flush=True)


def run(old, base, stage, archive):
    from qlk711.physics import Physics, session

    from .forecast import as_state, simulate
    from .joint_steps import stepper
    from .metrics import pooled
    from .steps import score

    root = base / "heat"
    val = stage == "validation"
    dest = output(root / stage)
    with exclusive(root), session(dest, "cpu") as (o, net, env):
        records, params = load_models(old, base, val)
        if val:
            check_point(old, base, net, records, params, dest, archive)
        seal(
            dest / "setup.json",
            dict(
                fit=sha(root / "fit.json"),
                particle=sha(base / "local_head/lock.json"),
                stage=stage,
                lock=None if val else sha(root / "lock.json"),
                checks=sha(root / "validation/point_checks.csv"),
                env=env,
                models=records,
                code=source(),
            ),
        )
        sig = sha(dest / "setup.json")
        sim = Physics(o, net)
        advance = stepper(sim)
        refs = {VAL: sim.validation}
        if not val:
            refs.update({k: sim.test_reference(k) for k in TEST})
        rows, summary, proofs = [], [], {}
        with attached(net):
            for k, r in records.items():
                for rule in ("resolved",) if val else POLICIES:
                    trials = []
                    for mw, data in refs.items():
                        start = as_state((data["states"][0], data["posts"][0]))
                        label, key = simulate(
                            dest,
                            str(mw),
                            k,
                            rule,
                            start,
                            advance(params[k], mw),
                            np.asarray(sim.weight),
                            np.asarray(sim.scale),
                            sig,
                        )
                        proofs[label] = key
                        proof = read(dest / (label + ".json"))
                        row = dict(
                            model=k,
                            heat=r["heat"],
                            particle=r["particle"],
                            count=r["count"],
                            power=mw,
                            scheme=rule,
                            complete=proof["complete"],
                            reason=proof.get("error"),
                        )
                        if proof["complete"]:
                            z = load_arrays(dest / (label + ".npz"))
                            metrics = score(mw, z)
                            row.update(metrics)
                            if r["heat"] == "zero":
                                target = (
                                    base / "local_head" / "test" / f"{mw}_{r['particle']}_{rule}.npz"
                                )
                                require(
                                    sha(target) == read(target.with_suffix(".json"))["data"],
                                    "Control changed",
                                )
                                a = load_arrays(target)
                                gap = float(
                                    np.max(
                                        abs(
                                            z["internal_state"][z["targets"]]
                                            / a["internal_state"][a["targets"]]
                                            - 1
                                        )
                                    )
                                )
                                require(gap < 1e-6, "New zero branch disagrees")
                                row["zero_gap"] = gap
                            if mw in TEST:
                                trials.append(metrics)
                        rows.append(row)
                        print(
                            "HEAT",
                            label,
                            row.get("te_keV"),
                            row.get("ne_1e19_m3"),
                            row.get("score"),
                            flush=True,
                        )
                    if not val:
                        entry = dict(
                            model=k,
                            heat=r["heat"],
                            particle=r["particle"],
                            scheme=rule,
                            complete=len(trials) == len(TEST),
                        )
                        if entry["complete"]:
                            entry.update(pooled(trials))
                        summary.append(entry)
        path = root / (stage + ".csv")
        dense_table(path, rows)
        if val:
            choices = decision(rows, read(root / "fit.json")["selected"])
            seal(
                root / "lock.json",
                dict(
                    setup=sig,
                    fit=sha(root / "fit.json"),
                    particle=sha(base / "local_head/lock.json"),
                    validation=sha(path),
                    choices=choices,
                    proofs=proofs,
                    code=source(),
                ),
            )
            print("HEAT LOCK", choices)
        else:
            dense_table(root / "results.csv", summary)
            seal(
                root / "done.json",
                dict(setup=sig, records=sha(path), summary=sha(root / "results.csv"), proofs=proofs),
            )


def transfer(old, base, reference, folder):
    from qlk711.physics import session

    from .boundary import patch
    from .fast import compile_path, execute
    from .forecast import setup
    from .integrators import SCHEMES
    from .physical_data import ALL
    from .scenario import prepare, profiles

    folder = output(folder)
    with exclusive(folder), session(folder, "cpu") as (o, net, env):
        catalogue, params = load_models(old, base, False)
        catalog = {k: (base / "heat", s) for k, s in catalogue.items()}
        solve = compile_path(o.j)
        sig = setup(
            catalog,
            ALL,
            {k: asdict(SCHEMES[k]) for k in POLICIES},
            env,
            folder,
            (
                "heat",
                "heat_fit",
                "local_head",
                "fast",
                "forecast",
                "scenario",
                "regimes",
                "integrators",
                "boundary",
            ),
        )
        scale = np.array(read(EX / "checks/training_windows.json")["scales"])
        files, cases = {}, {}
        with attached(net):
            for name in ALL:
                with patch() if name == "boundary" else nullcontext():
                    step, pair, meta = prepare(name, reference / (name + "-2"))
                geo = pair[0].geometry
                rho = np.asarray(geo.rho_norm)
                weight = np.diff(geo.volume_face) * ((rho >= 0.25) & (rho < 0.9))
                weight /= weight.sum()
                fp = folder / (name + ".json")
                seal(
                    fp,
                    dict(
                        plan=sig,
                        lock=sha(base / "heat/lock.json"),
                        weight=weight.tolist(),
                        scale=scale.tolist(),
                        **meta,
                    ),
                )
                cases[name] = sha(fp)
                for k, p in params.items():
                    for rule in POLICIES:
                        label, h = execute(
                            folder,
                            k,
                            name,
                            rule,
                            solve,
                            (step, p, pair),
                            profiles(pair[0]),
                            weight,
                            scale,
                            cases[name],
                        )
                        files[label] = h
        seal(folder / "complete.json", dict(plan=sig, cases=cases, files=files))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "base"):
        cli.add_argument(field, type=Path)
    cli.add_argument("stage", choices=("validation", "test", "transfer"))
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--folder", type=Path)
    args = cli.parse_args()
    if args.stage == "transfer":
        require(
            args.reference is not None and args.folder is not None,
            "Missing physical inputs or destination",
        )
        transfer(args.old, args.base, args.reference, args.folder)
    else:
        run(args.old, args.base, args.stage, args.archive)
