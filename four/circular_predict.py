"""One fixed measurement per member, including an 80 s circular rollout from t=0."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TIMES, require

from . import circular_fit as fit
from . import circular_windows as windows
from . import fast, scenario
from . import geometry_predict as before


def settings(case):
    require(case in windows.CASES, "Invalid comparison")
    return (0.0, 80.0, 1 / 64, 1.0) if case == "free" else before.parameters(case)


def start(base, case, joint):
    if case != "free":
        return before.start(base, case, joint)
    import jax
    import jax.numpy as jnp

    step, pair, stamp = scenario.prepare("circular", base / "revised/circular-2")
    return step, jax.tree.map(jnp.asarray, pair), stamp["initial"]


def solver(joint, case):
    if case != "free":
        return before.solver(joint, case)
    advance = fast.compile_path(joint)

    def forward(step, p, s):
        j, n, bad, ys, rec, _ = advance(step, p, s, np.float64(1 / 64), np.float64(1.0))
        return n, bad | (j != 40), ys, rec[:, :5]

    return forward


def check(case, initial, y, c):
    if case != "free":
        return before.check(case, initial, y, c)
    require(
        initial.shape == (25, 3)
        and y.shape == (len(c), 25, 3)
        and c.ndim == 2
        and c.shape[1] == 5
        and 0 < len(c) <= fast.CAPACITY
        and np.isfinite(y).all()
        and np.isfinite(c).all()
        and y.min() > 0,
        "Invalid free trajectory",
    )
    t = np.r_[0.0, c[:, 1]]
    np.testing.assert_allclose(t[:-1], c[:, 0], atol=fast.TOL, rtol=0)
    caps = np.minimum(
        np.where(t[:-1] < 2.0 - fast.TOL, 1 / 64, 1.0),
        2 * (1 + np.floor((t[:-1] + fast.TOL) / 2)) - t[:-1],
    )
    np.testing.assert_allclose(c[:, 2], caps, atol=fast.TOL, rtol=0)
    require(
        np.all(np.diff(t) > 0)
        and np.all(np.diff(t) <= caps + fast.TOL)
        and abs(t[-1] - 80) < fast.TOL,
        "Bad integration",
    )
    idx = np.searchsorted(t, TIMES - fast.TOL)
    np.testing.assert_allclose(t[idx], TIMES, atol=fast.TOL, rtol=0)
    return np.concatenate([initial[None], y])[idx]


def signature(root, case, source, env):
    return {
        "program": sha(Path(__file__)),
        "init": sha(Path(before.__file__)),
        "fast": sha(Path(fast.__file__)),
        "models": sha(root / "fit/lock.json"),
        "case": case,
        "settings": list(settings(case)),
        "initial": source,
        "env": env,
    }


def run(old, runs, root, case, backend):
    import jax

    from qlk711.physics import session

    models = fit.catalogue(old, runs, root)
    folder = output(root / "predict" / case)
    with exclusive(folder), session(folder, backend) as (o, net, env):
        step, pair, source = start(runs, case, o.j)
        initial = scenario.profiles(pair[0])
        advance = solver(o.j, case)
        seal(folder / "setup.json", signature(root, case, source, env))
        sig = sha(folder / "setup.json")
        completed = {}
        for name, p in scenario.load_catalog(net, models).items():
            rec = folder / (name + ".json")
            path = rec.with_suffix(".npz")
            if not rec.exists():
                n, bad, y, c = jax.device_get(advance(step, p, pair))
                n = int(n)
                ok = bool(
                    n and not bad and abs(c[n - 1, 1] - settings(case)[1]) <= fast.TOL
                )
                if ok:
                    check(case, initial, y[:n], c[:n])
                save_arrays(path, initial=initial, y=y[:n], calls=c[:n])
                seal(
                    rec,
                    {
                        "label": name,
                        "complete": ok,
                        "steps": n,
                        "setup": sig,
                        "data": sha(path),
                    },
                )
            r = read(rec)
            require(
                r["setup"] == sig and r["data"] == sha(path) and r["label"] == name,
                "Changed forecast",
            )
            z = load_arrays(path)
            np.testing.assert_array_equal(z["initial"], initial)
            require(r["steps"] == len(z["calls"]), "Changed count")
            if r["complete"]:
                check(case, initial, z["y"], z["calls"])
            completed[name] = sha(rec)
            print(
                "EVAL",
                case,
                len(completed),
                name,
                r["steps"],
                r["complete"],
                flush=True,
            )
        seal(folder / "done.json", {"setup": sig, "trials": completed})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("case", choices=windows.CASES)
    cli.add_argument("--backend", required=True, choices=("cpu", "gpu"))
    run(**vars(cli.parse_args()))
