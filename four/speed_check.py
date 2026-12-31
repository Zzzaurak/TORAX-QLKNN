"""Verify the inference-only derivative and compare timed full trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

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
from multistep.protocol import TEST, VAL, require

from . import particle_fast as faster
from . import particle_runtime as ordinary
from .freeze import dense_table


def check(old, bundle, dest):
    import jax
    import jax.numpy as jnp

    from qlk711.flux import get_block

    head = ordinary.load(bundle)
    x, _, _ = get_block(old / "data", VAL)
    example = x[::43].reshape(-1, 10)
    test = np.vstack((head["centers"], example))
    rng = np.random.default_rng(17)
    direction = rng.normal(size=test.shape)
    cases = {
        "ordinary": lambda xx: ordinary.correction(xx, head, jnp),
        "analytic": faster.prepare(head),
        "matrix": faster.prepare(head, matrix=True),
    }
    records = []
    common = None
    probes = jnp.asarray(rng.normal(size=(100, 26, 10)))
    for method, fn in cases.items():

        def compute(x, dx):
            y, v = jax.jvp(fn, (x,), (dx,))
            g = jax.grad(lambda u: fn(u).sum())(x)
            return y, v, g

        result = jax.device_get(jax.jit(compute)(jnp.asarray(test), jnp.asarray(direction)))
        if common is None:
            common = result
        rec = dict(method=method, points=len(test))
        for k, orig, pred in zip(("values", "tangent", "gradient"), common, result, strict=True):
            delta = np.abs(orig - pred)
            rec[k + "_abs"] = float(delta.max())
            rec[k + "_rel"] = float(np.linalg.norm(delta) / np.linalg.norm(orig))
            require(rec[k + "_rel"] < 1e-8 and rec[k + "_abs"] < 1e-8, "Different analytic derivative")
        work = jnp.asarray(test[:26])
        batch = jax.jit(lambda t, p: jax.vmap(lambda q: jax.jvp(fn, (t,), (q,))[1])(p))
        batch(work, probes).block_until_ready()
        measurements = []
        for _ in range(12):
            start = perf_counter()
            batch(work, probes).block_until_ready()
            measurements.append((perf_counter() - start) * 1000)
        rec.update(median_ms=np.median(measurements), best_ms=min(measurements))
        print("DERIV", rec, flush=True)
        records.append(rec)
    dense_table(dest / "derivatives.csv", records)
    seal(
        dest / "derivatives.json",
        dict(
            model=sha(bundle / "manifest.json"),
            table=sha(dest / "derivatives.csv"),
            code=sha(ROOT / "four/particle_fast.py"),
            driver=sha(Path(__file__)),
        ),
    )


def measure(bundle, dest, form, rep):
    from multistep.files import verify_inputs

    from .integrators import SCHEMES, controller
    from .steps import create_step, score

    d = read(dest / "derivatives.json")
    require(
        d["model"] == sha(bundle / "manifest.json")
        and sha(dest / "derivatives.csv") == d["table"]
        and d["code"] == sha(ROOT / "four/particle_fast.py")
        and d["driver"] == sha(Path(__file__)),
        "Missing derivative validation",
    )
    oracle = dest.parent / "runtime"
    incoming = read(oracle / "done.json")
    require(
        incoming["setup"] == sha(oracle / "setup.json")
        and read(oracle / "setup.json")["bundle"] == d["model"],
        "Wrong comparison",
    )
    verify_inputs([EX / "checks/training_windows.json"])
    cfg = read(EX / "checks/training_windows.json")
    w = np.asarray(cfg["weight"])
    scale = np.asarray(cfg["scales"])
    records = []
    points = {}
    root = output(dest / (form + str(rep)))
    context = (
        ordinary.with_torax(bundle)
        if form == "ordinary"
        else faster.with_torax(bundle, matrix=(form == "matrix"))
    )
    # Start each implementation in a fresh process. Compare every internal
    # step with the previously verified native rollout, outside the timer.
    with context as file:
        build = create_step(file)
        powers = (VAL, *TEST)
        labels = ("resolved", "short")
        for k in powers[::rep]:
            init, op = build(k)
            trial = op(init, np.float64(0.125))
            require(trial.t > 0, "Warmup")
            for label in labels[::rep]:
                t = perf_counter()
                z = controller(init, op, SCHEMES[label], w, scale)
                sec = perf_counter() - t
                vals = score(k, z)
                old = oracle / f"head_{k}_{label}.npz"
                require(sha(old) == incoming["profiles"][old.stem], "Changed baseline")
                reference = load_arrays(old)
                np.testing.assert_allclose(
                    z["internal_t"], reference["internal_t"], rtol=1e-9, atol=1e-10
                )
                np.testing.assert_array_equal(z["targets"], reference["targets"])
                gap = float(np.max(abs(z["internal_state"] / reference["internal_state"] - 1)))
                rec = dict(model=form, order=rep, mw=k, scheme=label, seconds=sec, max_gap=gap, **vals)
                records.append(rec)
                proof = root / old.name
                save_arrays(proof, **z)
                points[old.stem] = sha(proof)
                dense_table(root / "timing.csv", records)
                print("TIME", form, rep, k, label, sec, vals["calls"], gap, flush=True)
    require(len(records) == 8 and max(r["max_gap"] for r in records) <= 1e-7, "Trajectory drift")
    seal(
        root / "proof.json",
        dict(
            derivatives=sha(dest / "derivatives.json"),
            data=sha(root / "timing.csv"),
            files=points,
            oracle=sha(oracle / "done.json"),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "bundle", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("stage", choices=("verify", "ordinary", "analytic", "matrix"))
    cli.add_argument("--order", choices=(1, -1), type=int, default=1)
    args = cli.parse_args()
    root = output(args.dest)
    with exclusive(root):
        if args.stage == "verify":
            check(args.old, args.bundle, root)
        else:
            measure(args.bundle, root, args.stage, args.order)
