"""Exchange three restored 7_11 flux channels during autonomous TORAX forecasts.

Use one process per paired network and mask. Only patch the instance loader while
tracing the current solver. Never modify either model or its installed code.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from multistep.files import (
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
)
from multistep.protocol import TIMES, require
from qlk711.point import FEATURES, OUTPUTS, predict

from . import native_profile as native
from .design import SEEDS
from .integrators import TOL, Scheme, controller, work
from .metrics import original

PAIRS = tuple(str(i) for i in range(len(SEEDS))) + ("warm",)
MASKS = tuple(f"{i:03b}" for i in range(8))
SCHEDULES = {"regular": Scheme("fixed", 0.125, 2.0), "compact": Scheme("fixed", 1 / 64, 0.25)}
CHANNELS = (("qi_itg", "qi_tem"), ("qe_itg", "qe_tem", "qe_etg"), ("pfe_itg", "pfe_tem"))


def combine(left, right, mask):
    """Pick full reconstructed fluxes, retaining all instability branches together."""
    require(
        mask in MASKS and set(left) == set(right) == set(OUTPUTS),
        "Missing modes or invalid mask",
    )
    return {
        k: (right if bit == "1" else left)[k]
        for group, bit in zip((*CHANNELS, ("gamma_max",)), mask + mask[1], strict=True)
        for k in group
    }


def pair_files(weights, warm, pair):
    require(pair in PAIRS, "Unknown pair")
    sources = []
    if pair == "warm":
        folder = warm
        record = read(warm / "models.json")
        for k in ("OldOld", "MixOld"):
            item = record["models"][k]
            require(len(item["inputs"]) == 5, "Expected five-order mean")
            sources.append((warm / (k + ".qlknn"), item["native"], item["numpy"]))
    else:
        folder = weights
        stamp = read(weights / "manifest.json")
        seed = str(SEEDS[int(pair)])
        require(stamp["test_selection"] is False, "Unexpected selection rule")
        record = stamp
        for name, expected in [("reference", ("A", "mean")), ("primary", ("D", "pcgrad"))]:
            role = stamp["roles"][name]
            require(
                (role["sampler"], role["strategy"]) == expected and role["update"] == 120,
                "Wrong comparison arms",
            )
            item = stamp["artifacts"][role["orders"][seed]]
            require(
                item["native"] == f"{name}-{seed}.qlknn"
                and item["file"] == f"{name}-{seed}.npz",
                "Unexpected native files",
            )
            sources.append((weights / item["native"], item["native_sha"], item["checksum"]))
    for fp, m, h in sources:
        require(sha(fp) == m and sha(fp.with_suffix(".npz")) == h, "Changed weight file")
    example = folder / "example.npz"
    require(sha(example) == record["example"], "Unverified check inputs")
    return tuple(p for p, _, _ in sources), example


def design(files, example, pair, mask, env):
    require(mask in MASKS and pair in PAIRS, "Invalid assignment")
    base, cfg = native.inputs(files[0], native.POWERS, [128])
    base.pop("counts")
    base.pop("cap")
    base.pop("model")
    return {
        **base,
        "pair": pair,
        "mask": mask,
        "env": env,
        "plan": sha(ROOT / "four/NEURAL_CHANNELS.zh-CN.md"),
        "source": sha(Path(__file__)),
        "schedules": {k: [v.start, v.cap] for k, v in SCHEDULES.items()},
        "models": {p.stem: [sha(p), sha(p.with_suffix(".npz"))] for p in files},
        "example": sha(example),
    }, cfg


def self_check(wrappers, model_files, example, mask):
    import jax
    import jax.numpy as jnp

    from qlk711.network import combine as total

    features = load_arrays(example)
    np.testing.assert_array_equal(features["features"], FEATURES)
    x = np.asarray(features["X"]).reshape(-1, 10)
    expected = []
    for model, file in zip(wrappers, model_files, strict=True):
        require(tuple(model.inputs_and_ranges) == FEATURES, "Input coordinate mismatch")
        y, t = predict(load_arrays(file.with_suffix(".npz")), x)
        modes = model.predict(jnp.asarray(x))
        z = np.column_stack([np.asarray(modes[k]).ravel() for k in OUTPUTS])
        np.testing.assert_allclose(z, y, rtol=1.0e-10, atol=1.0e-9)
        np.testing.assert_allclose(total(modes), t, rtol=1.0e-10, atol=1.0e-9)
        expected.append(t)

    @jax.jit
    def check(x):
        return total(combine(wrappers[0].predict(x), wrappers[1].predict(x), mask))

    actual = np.asarray(check(jnp.asarray(x)))
    want = np.stack([expected[int(bit)][:, i] for i, bit in enumerate(mask)], axis=-1)
    np.testing.assert_allclose(actual, want, rtol=1.0e-10, atol=1.0e-9)
    return {"rows": len(x), "gap": float(abs(want - actual).max())}


@contextmanager
def mixed(files, example, mask):
    from torax._src.transport_model import qlknn_model_wrapper as wrapper
    from torax._src.transport_model import qlknn_transport_model as tm

    a, b = [wrapper.QLKNNModelWrapper(str(p)) for p in files]
    diagnostic = self_check((a, b), files, example, mask)
    observed = []

    class Routing:
        def __getattr__(self, k):
            return getattr(a, k)

        def predict(self, x):
            observed.append(x.shape)
            return combine(a.predict(x), b.predict(x), mask)

    instance = Routing()
    old = tm.get_model

    def get_model(path, name):
        if path and Path(path).resolve() == files[0]:
            return instance
        return old(path, name)

    with patch.object(tm, "get_model", get_model):
        yield diagnostic, observed


def check(z, scheme):
    t, y, c, idx = (z[k] for k in ("internal_t", "internal_state", "calls", "targets"))
    n = len(t) - 1
    require(
        t[0] == 0
        and n > 0
        and c.shape == (n, 6)
        and y.shape == (n + 1, 25, 3)
        and idx.shape == (41,)
        and idx[0] == 0
        and idx[-1] == n
        and np.all(np.diff(idx) > 0)
        and np.isfinite(y).all()
        and y.min() > 0
        and np.isfinite(c).all()
        and np.all(np.diff(t) > 0),
        "Incomplete forecast",
    )
    np.testing.assert_allclose(t[idx], TIMES, atol=TOL, rtol=0)
    np.testing.assert_allclose(c[:, :2], np.column_stack((t[:-1], t[1:])), rtol=0, atol=TOL)
    stops = 2 * (1 + np.floor((t[:-1] + TOL) / 2))
    expected = np.minimum(stops - t[:-1], np.where(t[:-1] < 2 - TOL, scheme.start, scheme.cap))
    np.testing.assert_allclose(c[:, 2], expected, atol=TOL, rtol=0)
    require(np.all(np.diff(t) <= expected + TOL), "Exceeded requested bound")
    summary = work(z)
    require(
        summary["accepted"] == summary["trials"] == summary["calls"] == n
        and not summary["rejected"],
        "Unexpected solver protocol",
    )
    return summary


def one(folder, sig, mw, name, cfg, state, advance):
    key = f"{mw}_{name}"
    record = folder / (key + ".json")
    data = folder / (key + ".npz")
    meta = {"power": mw, "schedule": name, "setup": sig}
    if not record.exists():
        start = perf_counter()
        try:
            z = controller(
                state,
                advance,
                SCHEDULES[name],
                np.asarray(cfg["weight"]),
                np.asarray(cfg["scales"]),
            )
        except (ValueError, ArithmeticError) as exc:
            seal(record, {**meta, "complete": False, "reason": str(exc)})
        else:
            duration = perf_counter() - start
            counts = check(z, SCHEDULES[name])
            np.testing.assert_array_equal(state.profiles, z["internal_state"][0])
            score = original(mw, z["internal_state"][z["targets"]]).score()[0]
            save_arrays(data, **z)
            seal(
                record,
                {
                    **meta,
                    "complete": True,
                    "data": sha(data),
                    "counts": counts,
                    "score": score,
                    "seconds": duration,
                },
            )
    item = read(record)
    require(all(item[k] == v for k, v in meta.items()), "Different forecast")
    if item["complete"]:
        require(sha(data) == item["data"], "Changed path")
        z = load_arrays(data)
        require(check(z, SCHEDULES[name]) == item["counts"], "Solver accounting")
        np.testing.assert_array_equal(z["internal_state"][0], state.profiles)
    print(
        "SWAP",
        folder.name,
        key,
        item.get("score", {}).get("te_keV"),
        item.get("counts", {}).get("inner"),
        item.get("reason", "ok"),
        flush=True,
    )
    return record.name, sha(record), not item["complete"]


def run(weights, warm, root, pair, mask, backend):
    files, example = pair_files(weights.resolve(), warm.resolve(), pair)
    env = native.device(backend)
    spec, cfg = design(files, example, pair, mask, env)
    from qlk711.stock import make_step

    dest = output(root / (pair + "-" + mask))
    with exclusive(dest), mixed(files, example, mask) as (qc, observed):
        seal(dest / "setup.json", spec)
        sig = sha(dest / "setup.json")
        print("CHANNELS", pair, mask, env, qc, flush=True)
        step = make_step(files[0], tol=spec["tolerance"])
        records = {}
        failures = 0
        for mw in native.POWERS:
            state, advance = native.start(step, mw, backend)
            require(
                observed and all(shape[-1] == 10 for shape in observed), "Routing hook missed"
            )
            for name in SCHEDULES:
                key, h, failed = one(dest, sig, mw, name, cfg, state, advance)
                records[key] = h
                failures += failed
        require(design(files, example, pair, mask, env)[0] == spec, "Changed settings")
        seal(
            dest / "done.json",
            {"setup": sig, "files": records, "failed": failures, "inputs": qc},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "warm", "root"):
        cli.add_argument(key, type=Path)
    cli.add_argument("pair", choices=PAIRS)
    cli.add_argument("mask", choices=MASKS)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    run(**vars(cli.parse_args()))
