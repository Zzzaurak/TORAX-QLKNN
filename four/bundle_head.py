"""Build and verify an optional local-particle bundle over the historical stock model."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import (
    ROOT,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.protocol import TEST, VAL, require
from qlk711.config import FEATURES
from qlk711.point import OUTPUTS

from . import particle_runtime as addon
from .freeze import dense_table
from .local_head import attached, fixed, params, restore


def export(old, weights, base, dest):
    import jax
    import jax.numpy as jnp
    from torax._src.transport_model import qlknn_transport_model as qt

    from qlk711.config import configuration
    from qlk711.flux import get_block
    from qlk711.network import Network

    configuration()
    root = base / "local_head"
    meta = read(root / "lock.json")
    name = meta["choices"]["primary"]
    model = restore(old, root)[name]
    dest = output(dest)
    files = {
        "base.qlknn": weights / "resolved.qlknn",
        "base.npz": weights / "resolved.npz",
        "head.npz": root / model["file"],
        "particle_runtime.py": ROOT / "four/particle_runtime.py",
        "point.py": ROOT / "qlk711/point.py",
        "LICENSE-fusion_surrogates": weights / "LICENSE-fusion_surrogates",
    }
    require(
        sha(files["head.npz"]) == model["sha256"]
        and str(load_arrays(files["base.npz"])["digest"]) == read(root / "fit.json")["base"]["sha256"],
        "Invalid control",
    )
    for key, source in files.items():
        shutil.copyfile(source, dest / key)
    seal(
        dest / "manifest.json",
        dict(
            name=name,
            validation=sha(root / "lock.json"),
            decision=meta["choices"],
            features=FEATURES,
            inputs=read(root / "fit.json")["inputs"],
            files={k: sha(v) for k, v in files.items()},
            counts=306,
            rule=model["rule"],
            sigma=model["sigma"],
            gain=model["gain"],
        ),
    )
    x, _, _ = get_block(old / "data", VAL)
    ix = load_arrays(old / f"data/fine_{VAL}.npz")["anchors"]
    samples = np.concatenate((x[ix].reshape(-1, 10), x[::41].reshape(-1, 10)))
    net = Network()
    before = fixed(old)
    p = params(root, before, model)
    with attached(net):

        @jax.jit
        def closed(x):
            z = net.modes(p, x)
            return jnp.concatenate([z[k] for k in OUTPUTS], axis=1), net.total(p, x)

        ref, flux = jax.device_get(closed(samples))
    modes, total = addon.predict(dest, samples)
    with addon.with_torax(dest) as path:
        wrapper = qt.get_model(str(path), "")

        def native(x):
            y = wrapper.predict(x)
            return jnp.concatenate([y[k] for k in OUTPUTS], axis=1)

        raw = np.asarray(jax.jit(native)(jnp.asarray(samples)))
    gaps = {}
    for k, a, b in (("numpy_modes", modes, ref), ("runtime_modes", raw, ref), ("total", total, flux)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
        gaps[k] = float(np.max(abs(a - b)))
    save_arrays(
        dest / "example.npz",
        X=x[ix[-1]],
        expected=flux[(len(ix) - 1) * 17 : len(ix) * 17],
        features=FEATURES,
    )
    write(
        dest / "verified.json",
        dict(
            samples=len(samples),
            gaps=gaps,
            manifest=sha(dest / "manifest.json"),
            example=sha(dest / "example.npz"),
        ),
    )
    print("BUNDLE", name, len(samples), gaps, flush=True)


def bench(weights, bundle, dest):
    from multistep.files import EX

    from .integrators import SCHEMES, controller
    from .steps import create_step, score

    dest = output(dest)
    manifest = read(bundle / "manifest.json")
    require(
        sha(weights / "resolved.qlknn") == manifest["files"]["base.qlknn"], "Different stock baseline"
    )
    cfg = read(EX / "checks/training_windows.json")
    w = np.array(cfg["weight"])
    scale = np.array(cfg["scales"])
    seal(dest / "setup.json", dict(bundle=sha(bundle / "manifest.json"), code=sha(Path(__file__))))
    rows = []
    proof = {}
    with addon.with_torax(bundle) as fp:
        starts = {"base": create_step((weights / "resolved.qlknn").resolve()), "head": create_step(fp)}
        pairs = {}
        for i, mw in enumerate((VAL, *TEST)):
            for k, fn in starts.items():
                first, advance = fn(mw)
                trial = advance(first, np.float64(0.125))
                require(trial.t > 0, "Warmup")
                pairs[k] = (first, advance)
            for j, rule in enumerate(("resolved", "short")):
                for k in ("base", "head") if (i + j) % 2 == 0 else ("head", "base"):
                    key = f"{k}_{mw}_{rule}"
                    t = perf_counter()
                    z = controller(*pairs[k], SCHEMES[rule], w, scale)
                    seconds = perf_counter() - t
                    path = dest / (key + ".npz")
                    save_arrays(path, **z)
                    stats = score(mw, z)
                    rows.append(dict(model=k, power=mw, scheme=rule, elapsed=seconds, **stats))
                    proof[key] = sha(path)
                    print(
                        "BUNDLE CHECK",
                        key,
                        stats["calls"],
                        stats["te_keV"],
                        stats["ne_1e19_m3"],
                        seconds,
                        flush=True,
                    )
    dense_table(dest / "runtime.csv", rows)
    write(
        dest / "done.json",
        dict(setup=sha(dest / "setup.json"), profiles=proof, table=sha(dest / "runtime.csv")),
    )


def check(bundle, base, dest):
    lock = read(base / "local_head/lock.json")
    incoming = read(dest / "done.json")
    held = read(base / "local_head/done.json")
    require(
        read(dest / "setup.json")["bundle"] == sha(bundle / "manifest.json")
        and incoming["setup"] == sha(dest / "setup.json"),
        "Wrong benchmark",
    )
    out = []
    for mw in (VAL, *TEST):
        for kind, title in (("base", "start"), ("head", "primary")):
            key = lock["choices"][title]
            for name in ("resolved", "short"):
                canonical = f"{mw}_{key}_{name}"
                original = base / "local_head/test" / canonical
                fp = dest / f"{kind}_{mw}_{name}.npz"
                require(
                    incoming["profiles"][fp.stem] == sha(fp)
                    and held["proofs"][canonical] == sha(original.with_suffix(".json"))
                    and read(original.with_suffix(".json"))["data"]
                    == sha(original.with_suffix(".npz")),
                    "Invalid proof",
                )
                a, b = load_arrays(fp), load_arrays(original.with_suffix(".npz"))
                u, v = a["internal_state"][a["targets"]], b["internal_state"][b["targets"]]
                rel = float(abs(u / v - 1.0).max())
                out.append(
                    dict(
                        group=kind,
                        model=key,
                        scheme=name,
                        power=mw,
                        relative=rel,
                        call_diff=len(a["calls"]) - len(b["calls"]),
                    )
                )
    dense_table(dest / "agreement.csv", out)
    print("MAX FRACTIONAL DISCREPANCY", max(r["relative"] for r in out), flush=True)
    require(
        max(r["relative"] for r in out) < 1e-6, "Different dynamic rollout, review per-power evidence"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "weights", "base", "bundle"):
        cli.add_argument(key, type=Path)
    cli.add_argument("stage", choices=("export", "benchmark", "check"))
    args = cli.parse_args()
    if args.stage == "export":
        export(args.old, args.weights, args.base, args.bundle)
    elif args.stage == "benchmark":
        bench(args.weights, args.bundle, args.base / "runtime")
    else:
        check(args.bundle, args.base, args.base / "runtime")
