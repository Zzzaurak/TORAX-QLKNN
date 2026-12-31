"""Post-fit check of extrapolation in local closure space on paired physical states.

The inputs to both closures describe the same actual state. These are conditional
flux comparisons, not new trajectory forecasts and not additional physical replications.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TIMES, TRAIN, require
from qlk711 import dataset
from qlk711.config import CHANNELS, FEATURES
from qlk711.flux import fit_scales, get_block

from .boundary import patch
from .features import trusted_pair
from .freeze import dense_table, read_lock
from .physical_data import ALL, EXTERNAL, INPUTS, verified
from .scenario import archived, load_catalog, parameters, selected


def snapshotter(name):
    import torax

    with patch() if name == "boundary" else nullcontext():
        cfg = torax.ToraxConfig.from_dict(parameters(name))
    original = dataset.configuration
    try:
        dataset.configuration = lambda: cfg
        return dataset.setup()[0]
    finally:
        dataset.configuration = original


def get_samples(name, level, snapshot, refs, data, save_dir):
    import jax
    import jax.numpy as jnp

    d, proof = verified(data, name, level)
    home = refs / f"{name}-{level}"
    require(proof["source"] == sha(home / "done.json"), "Different physical trajectory")
    labels = d["anchors"][1:]
    np.testing.assert_array_equal(d["t_s"][labels], TIMES[1:])
    y = d["flux"][labels]
    spectra = d["raw"][labels]
    calls = d["spectrum"][labels]
    array = save_dir / f"{name}-{level}.npz"
    stamp = array.with_suffix(".json")
    if not stamp.exists():
        rows = []
        for t in TIMES[1:]:
            state, _ = trusted_pair(home / "blocks", proof["anchor_pairs"][str(t)])
            require(float(state.t) == float(t), "Mismatched power phase")
            x, _ = snapshot(jax.tree.map(jnp.asarray, state))
            rows.append(np.asarray(x))
        x = np.stack(rows)
        require(x.shape == (40, 17, 10) and np.isfinite(x).all(), "Incomplete feature matrix")
        raw = {k: spectra[:, :, i] for i, k in enumerate(INPUTS)}
        matched = {
            "Ati": raw["Ati0"],
            "Ate": raw["Ate"],
            "Ane": raw["Ane"],
            "Ani": raw["Ani0"],
            "Ti_Te": raw["Ti0"] / raw["Te"],
            "normni": raw["ni0"],
            "q": raw["q"],
            "smag": raw["smag"],
        }
        gaps = {}
        for key, v in matched.items():
            a = x[:, :, FEATURES.index(key)]
            gaps[key] = float(abs(a - v).max())
            np.testing.assert_allclose(a, v, rtol=1e-8, atol=1e-9, err_msg=name + " " + key)
        save_arrays(
            array,
            x=x,
            y=y,
            t=TIMES[1:],
            channels=CHANNELS,
            features=FEATURES,
            rho=d["rho_face"][7:24],
            spectrum=calls,
        )
        seal(
            stamp,
            dict(
                inputs=proof["data"],
                gap=gaps,
                key=name,
                level=level,
                file=sha(array),
                code=sha(Path(__file__)),
            ),
        )
    record = read(stamp)
    require(
        record["file"] == sha(array)
        and record["inputs"] == proof["data"]
        and record["code"] == sha(Path(__file__)),
        "Changed local sample",
    )
    z = load_arrays(array)
    np.testing.assert_array_equal(z["y"], y)
    np.testing.assert_array_equal(z["spectrum"], calls)
    return z["x"], y


def scores(y, est, scale):
    require(y.shape == est.shape == (40, 17, 3) and np.isfinite(est).all(), "Bad flux scores")
    delta = est - y
    error = np.arcsinh(est / scale) - np.arcsinh(y / scale)
    result = dict(transformed_mse=float(np.mean(error**2)))
    for j, k in enumerate(("ion", "electron", "particle")):
        mse = float(np.mean(delta[..., j] ** 2))
        norm = float(np.mean(y[..., j] ** 2))
        result.update(
            {
                f"{k}_rmse": np.sqrt(mse),
                f"{k}_relative": np.sqrt(mse / norm) if norm > 0 else None,
                f"{k}_bias": np.mean(delta[..., j]),
                f"{k}_asinh": np.sqrt(np.mean(error[..., j] ** 2)),
                f"{k}_tail_asinh": np.sqrt(np.mean(error[-3:, :, j] ** 2)),
            }
        )
    return result


def run(old, base, refs, dest):
    import jax

    from qlk711.config import configuration
    from qlk711.network import Network

    configuration()
    require(jax.default_backend() == "cpu" and jax.config.x64_enabled, "CPU x64 only")
    net = Network()
    _, digest = read_lock(base)
    expansion = base / "transfer_test"
    manifest = expansion / "catalog.json"
    valid = read(expansion / "lock.json")
    require(
        sha(manifest) == valid["snapshots"] and len(valid["keys"]) == 30, "Freeze all transfer settings"
    )
    models = {**archived(old), **selected(base, ("reference", "primary"))}
    for key, v in read(manifest).items():
        models[key] = ((expansion / v["folder"]).resolve(), v["snapshot"])
    params = load_catalog(net, models)
    scale = fit_scales([get_block(old / "data", mw) for mw in TRAIN])
    seal(
        dest / "setup.json",
        dict(
            choices=digest,
            models={k: v[1] for k, v in models.items()},
            scales=scale.tolist(),
            expansion=sha(expansion / "lock.json"),
            code=sha(Path(__file__)),
            source="Direct at t=2,...,80 s",
        ),
    )

    def local(p, x):
        return net.total(p, x)

    predict = jax.jit(local)
    summary = []
    samples = output(dest / "samples")
    for case in ALL:
        snapshot = snapshotter(case)
        for level in (1, 2):
            x, y = get_samples(case, level, snapshot, refs, base / "physical", samples)
            predictions = {}
            for key, p in params.items():
                f = np.asarray(predict(p, x.reshape(-1, 10))).reshape(y.shape)
                summary.append(
                    dict(
                        case=case,
                        level=level,
                        model=key,
                        held_out=case in EXTERNAL,
                        n=len(x) * 17,
                        **scores(y, f, scale),
                    )
                )
                predictions[key] = f
            save_arrays(dest / f"{case}-{level}.npz", **predictions)
            print("FLUX", case, level, len(predictions), flush=True)
    dense_table(dest / "flux.csv", summary)
    seal(
        dest / "done.json",
        dict(
            setup=sha(dest / "setup.json"),
            summary=sha(dest / "flux.csv"),
            cases={k.name: sha(k) for k in sorted(dest.glob("*.npz"))},
            samples={k.name: sha(k) for k in sorted(samples.glob("*.json"))},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "base", "refs", "dest"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest):
        run(args.old, args.base, args.refs, dest)
