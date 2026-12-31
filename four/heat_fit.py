"""Train-only heat corrections. Each kernel setting is chosen by leaving out one training power."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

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
from multistep.protocol import TIMES, TRAIN, require
from qlk711.flux import get_block
from qlk711.point import predict

from .freeze import dense_table

EARLY = (0.002, 0.03, 0.125, 0.5, 1.0, 1.5)
FULL = tuple(map(float, TIMES[1:]))
PLANS = {
    "early": EARLY,
    "span": (10.0, 24.0, 38.0, 52.0, 66.0, 80.0),
    "mix": (0.03, 1.0, 10.0, 24.0, 46.0, 68.0),
    "hard": None,
    "full": FULL,
    "both": EARLY + FULL,
}
CUTS = (0.0, 0.1, 0.5, 2.0, 20.0, 50.0, 80.0)
WIDTHS = (0.04, 0.08, 0.16, 0.32, 0.64)
GAINS = (0.5, 1.0)
ORIGINAL = "569d66a5ce6c162c9ab8b157393765c4782bfe6f8adfd76c513928779db5a38f"


def logratio(y, f):
    require(y.shape == f.shape and np.isfinite(y).all() and np.isfinite(f).all(), "Bad heat target")
    return np.clip(np.log1p(np.maximum(y, 0)) - np.log1p(np.maximum(f, 0)), -np.log(2.0), np.log(2.0))


def indices(t, plan, difficulty):
    require(
        t.shape == difficulty.shape and np.all(np.diff(t) > 0) and t[0] == 0 and t[-1] == 80,
        "Time axis",
    )
    if plan is not None:
        ids = np.array([np.argmin(abs(t - q)) for q in plan])
    else:
        bin_id = np.searchsorted(CUTS[1:-1], t, side="right")
        ids = np.array([np.where(bin_id == j, difficulty, -np.inf).argmax() for j in range(6)])
        np.testing.assert_array_equal(bin_id[ids], np.arange(6))
    require(len(np.unique(ids)) == len(ids) and np.all(np.diff(ids) > 0), "Overlapping heat samples")
    return ids


def distance(x, z, scale):
    center = z.mean(axis=0)
    a = (x - center) / scale
    b = (z - center) / scale
    d = np.sum(a * a, axis=-1)[:, None] + np.sum(b * b, axis=-1)[None] - 2 * (a @ b.T)
    return np.maximum(d, 0.0)


def fit(old, archive, dest):
    require(sha(archive) == ORIGINAL, "Expected released two-step weights")
    weights = load_arrays(archive)
    scale = weights["input_stddev"]
    require(scale.shape == (10,) and min(scale) > 0, "Bad training feature scale")
    sources = {}
    data = {}
    positions = []
    temporal = []
    for mw in TRAIN:
        path = old / f"data/fine_{mw}.npz"
        x, y, w = get_block(old / "data", mw)
        t = load_arrays(path)["t"]
        sources[str(mw)] = sha(path)
        require(x.shape == (len(t), 17, 10), "Wrong physical support")
        f = np.concatenate(
            [predict(weights, z)[1][:, 1] for z in np.array_split(x.reshape(-1, 10), 40)]
        ).reshape(len(t), 17)
        q = y[:, :, 1]
        target = logratio(q, f)
        loss = np.mean((np.arcsinh(f) - np.arcsinh(q)) ** 2, axis=1)
        for left, right in zip(CUTS[:-1], CUTS[1:], strict=True):
            keep = (t >= left) & ((t < right) | ((t == 80.0) & (right == 80.0)))

            def avg(z):
                return np.average(z[keep], weights=w[keep])

            mse = avg(np.mean((f - q) ** 2, axis=1))
            norm = avg(np.mean(q**2, axis=1))
            temporal.append(
                dict(
                    power=mw,
                    start=left,
                    end=right,
                    n=int(keep.sum()),
                    relative=np.sqrt(mse / norm),
                    rmse=np.sqrt(mse),
                    asinh_rmse=np.sqrt(avg(loss)),
                    target=avg(q.mean(axis=1)),
                    bias=avg((f - q).mean(axis=1)),
                    nonpositive=float((q[keep] <= 0).mean()),
                )
            )
        for key, when in PLANS.items():
            ids = indices(t, when, loss)
            for i in ids:
                positions.append(dict(plan=key, power=mw, index=i, t=t[i], difficulty=loss[i]))
            data[key, mw] = (
                x[ids].reshape(-1, 10),
                target[ids].reshape(-1, 1),
                f[ids].ravel(),
                q[ids].ravel(),
            )
    dense_table(dest / "positions.csv", positions)
    dense_table(dest / "temporal.csv", temporal)

    def bank(plan, powers):
        return tuple(np.concatenate([data[plan, k][j] for k in powers]) for j in range(2))

    folds = []
    models = {}
    means = []
    for plan in PLANS:
        for mw in TRAIN:
            centers, ratio = bank(plan, [v for v in TRAIN if v != mw])
            x, _, f, q = data["both", mw]
            dist = distance(x, centers, scale)
            baseline = np.mean((np.arcsinh(f) - np.arcsinh(q)) ** 2)
            for sigma in WIDTHS:
                w = np.exp(-0.5 * dist / (sigma * sigma))
                change = (w @ ratio).ravel() / (0.1 + w.sum(axis=-1))
                for gain in GAINS:
                    v = f * np.exp(change * gain)
                    folds.append(
                        dict(
                            plan=plan,
                            held=mw,
                            sigma=sigma,
                            gain=gain,
                            training=len(centers),
                            n=len(x),
                            score=np.mean((np.arcsinh(v) - np.arcsinh(q)) ** 2),
                            zero=baseline,
                            raw=np.sqrt(np.mean((v - q) ** 2)),
                            before=np.sqrt(np.mean((f - q) ** 2)),
                        )
                    )
        candidates = []
        for sigma, gain in product(WIDTHS, GAINS):
            group = [r for r in folds if (r["plan"], r["sigma"], r["gain"]) == (plan, sigma, gain)]
            require(tuple(r["held"] for r in group) == TRAIN, "Unpaired training powers")
            candidates.append(
                dict(
                    plan=plan,
                    sigma=sigma,
                    gain=gain,
                    score=np.mean([r["score"] for r in group]),
                    zero=np.mean([r["zero"] for r in group]),
                )
            )
        chosen = min(candidates, key=lambda r: (r["score"], r["sigma"], r["gain"]))
        means.extend(dict(**r, picked=(r == chosen)) for r in candidates)
        centers, ratio = bank(plan, TRAIN)
        fp = dest / (plan + ".npz")
        payload = dict(
            centers=centers,
            scales=scale,
            ratio=ratio,
            sigma=np.float64(chosen["sigma"]),
            gain=np.float64(chosen["gain"]),
        )
        if not fp.exists():
            save_arrays(fp, **payload)
        for k, v in load_arrays(fp).items():
            np.testing.assert_array_equal(payload[k], v)
        models[plan] = dict(**chosen, count=len(centers), file=fp.name, sha256=sha(fp))
        print(
            "TRAIN HEAT",
            plan,
            len(centers),
            chosen["sigma"],
            chosen["gain"],
            float(chosen["score"]),
            float(chosen["zero"]),
            flush=True,
        )
    dense_table(dest / "folds.csv", folds)
    dense_table(dest / "candidates.csv", means)
    selected = min(models, key=lambda k: (models[k]["score"], models[k]["count"], k))
    seal(
        dest / "fit.json",
        dict(
            code=sha(Path(__file__)),
            point=sha(ROOT / "qlk711/point.py"),
            origin=sha(archive),
            sources=sources,
            models=models,
            selected=selected,
            tables={
                k: sha(dest / k)
                for k in ("folds.csv", "candidates.csv", "positions.csv", "temporal.csv")
            },
        ),
    )
    print("POINT CHOICE", selected, flush=True)


def verified(old, folder):
    spec = read(folder / "fit.json")
    require(
        spec["code"] == sha(Path(__file__))
        and spec["point"] == sha(ROOT / "qlk711/point.py")
        and spec["origin"] == ORIGINAL
        and set(spec["models"]) == set(PLANS)
        and spec["sources"] == {str(mw): sha(old / f"data/fine_{mw}.npz") for mw in TRAIN}
        and all(sha(folder / v["file"]) == v["sha256"] for v in spec["models"].values())
        and all(sha(folder / k) == v for k, v in spec["tables"].items()),
        "Changed heat selection",
    )
    return spec


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "archive", "dest"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        fit(args.old, args.archive, args.dest)
