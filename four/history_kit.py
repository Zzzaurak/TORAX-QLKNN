"""Export all three historical controls with the fixed particle rule. No ranking or selection."""

from __future__ import annotations

import argparse
import shutil
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

from multistep.files import (
    EX,
    ROOT,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.protocol import TRAIN, VAL, require
from qlk711.config import FEATURES
from qlk711.point import OUTPUTS

from . import particle_fast, particle_runtime
from .local_head import attached
from .recheck_head import METHODS, sources
from .strong import HASHES


def release(old, base, dest, name):
    import jax
    import jax.numpy as jnp

    from qlk711.config import configuration
    from qlk711.export import portable
    from qlk711.flux import get_block
    from qlk711.network import Network, load
    from qlk711.stock import export_plain

    from .integrators import SCHEMES, controller
    from .steps import create_step, score

    configuration()
    folder, snap = sources(base, "history")[name]
    source = base / "head_check/history/prior"
    proof = read(source / "done.json")
    meta = read(source / "sources.json")
    control = name + "tail"
    head = source / (control + ".npz")
    spec = meta["catalog"][control]
    require(
        proof["setup"] == sha(source / "setup.json")
        and read(source / "setup.json")["sources"] == sha(source / "sources.json")
        and meta["inputs"] == [sha(old / f"data/fine_{v}.npz") for v in TRAIN]
        and meta["order"] == "history"
        and meta["code"] == sha(ROOT / "four/recheck_head.py")
        and meta["definition"] == sha(ROOT / "four/local_head.py")
        and spec["model"] == name
        and spec["kind"] == "tail"
        and spec["backbone"] == snap["sha256"] == HASHES[name]
        and spec["sha256"] == sha(head),
        "Incorrect historical pair",
    )
    net = Network()
    p = load(folder, snap)
    export_plain(folder, snap, dest / "base.qlknn")
    save_arrays(dest / "base.npz", **portable(net, p, snap))
    pkg = distribution("fusion_surrogates")
    license_file = next(p for p in pkg.files if str(p).endswith(".dist-info/licenses/LICENSE"))
    for f, k in (
        (head, "head.npz"),
        (ROOT / "qlk711/point.py", "point.py"),
        (ROOT / "four/particle_runtime.py", "particle_runtime.py"),
        (ROOT / "four/particle_fast.py", "particle_fast.py"),
        (pkg.locate_file(license_file), "LICENSE-fusion_surrogates"),
    ):
        shutil.copyfile(f, dest / k)
    files = (
        "head.npz",
        "base.qlknn",
        "base.npz",
        "point.py",
        "particle_runtime.py",
        "particle_fast.py",
        "LICENSE-fusion_surrogates",
    )
    seal(
        dest / "manifest.json",
        dict(
            name=control,
            role="historical comparison",
            primary=False,
            backbone=snap["sha256"],
            sigma=0.04,
            gain=1.0,
            counts=306,
            inputs=meta["inputs"],
            features=FEATURES,
            files={k: sha(dest / k) for k in files},
        ),
    )
    h = particle_runtime.load(dest)
    require(h["gain"] == 1 and h["sigma"] == 0.04, "Changed head")
    grid = load_arrays(old / "data/fine_19.npz")
    x = np.vstack((get_block(old / "data", VAL)[0][grid["anchors"]].reshape(-1, 10), h["centers"]))
    with attached(net):
        params = dict(fixed=p, head=jax.device_put(h))
        inputs = jnp.asarray(x)
        direct = net.modes(params, inputs)
        expect = np.column_stack([np.asarray(direct[k]).ravel() for k in OUTPUTS])
        flux = np.asarray(net.total(params, inputs))
    modes, total = particle_runtime.predict(dest, x)
    np.testing.assert_allclose(expect, modes, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(flux, total, rtol=1e-10, atol=1e-10)
    save_arrays(dest / "example.npz", X=x[-17:], expected=flux[-17:], features=FEATURES)
    cfg = read(EX / "checks/training_windows.json")
    weight, scale = np.asarray(cfg["weight"]), np.asarray(cfg["scales"])
    tests = {}
    with particle_fast.with_torax(dest, matrix=True) as path:
        state, advance = create_step(path)(VAL)
        for rule in METHODS:
            stem = f"{rule}_{control}_{VAL}"
            fp = source / (stem + ".npz")
            require(
                sha(fp.with_suffix(".json")) == proof["records"][stem]
                and sha(fp) == read(fp.with_suffix(".json"))["data"],
                "Changed reference",
            )
            original = load_arrays(fp)["prediction"]
            z = controller(state, advance, SCHEMES[rule], weight, scale)
            estimated = z["internal_state"][z["targets"]]
            gap = float(np.max(abs(estimated / original - 1.0)))
            require(gap < 1e-6, "Different deployment trajectory")
            result = score(VAL, z)
            tests[rule] = dict(
                reference=sha(fp),
                max_relative=gap,
                te=result["te_keV"],
                ne=result["ne_1e19_m3"],
                calls=result["calls"],
            )
            print("REPLAY", name, rule, tests[rule], flush=True)
    write(
        dest / "verified.json",
        dict(
            manifest=sha(dest / "manifest.json"),
            power=VAL,
            points=len(x),
            mode_gap=float(np.max(abs(expect - modes))),
            flux_gap=float(np.max(abs(flux - total))),
            trajectories=tests,
            example=sha(dest / "example.npz"),
            code=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "base", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("name", choices=HASHES)
    args = cli.parse_args()
    release(args.old, args.base, output(args.dest / args.name), args.name)
