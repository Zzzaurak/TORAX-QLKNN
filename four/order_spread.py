"""Separate changes to the mean trajectory from changes to training-order dispersion.

Only complete, fixed-weight rollouts enter. Every subset of a given size is used.
The ensemble is an average of predicted profiles at output time, with no feedback.
"""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from multistep.files import REF, load_arrays, output, read, seal, sha, verify_inputs
from multistep.metrics import FIELDS, RMSE, UNITS, volume_weights
from multistep.protocol import TEST, TIMES, VAL, require

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm
from .evaluate import row_key
from .freeze import dense_table, read_lock, snapshot

N = len(SEEDS)
POWERS = (VAL, *TEST)
RULES = ("resolved", "short", "speed4", "double3")


def subset_errors(residuals, weights):
    """For five post-initial residual profiles, use all 31 nonempty subsets."""
    x, w = np.asarray(residuals, float), np.asarray(weights, float)
    require(
        x.ndim == 4
        and x.shape[0] == N
        and x.shape[1:3] == w.shape
        and x.shape[3] == 3
        and w.size > 0
        and np.isfinite(x).all()
        and np.isfinite(w).all()
        and np.all(w >= 0),
        "Invalid ensemble inputs",
    )
    require(np.allclose(w.sum(1), 1.0, atol=1e-12, rtol=0), "Volume weights must sum to one")
    # Work in physical error units. Center first to retain small differences.
    mean = x.mean(axis=0)
    center = np.sum(mean**2 * w[..., None], axis=1)
    spread = np.sum(np.mean((x - mean) ** 2, axis=0) * w[..., None], axis=1)
    per = np.einsum("strc,tr,strc->stc", x, w, x, optimize=True)
    np.testing.assert_allclose(per.mean(0), center + spread, rtol=1e-12, atol=1e-16)
    groups = []
    for k in range(1, N + 1):
        members = list(combinations(range(N), k))
        # First take the mean profile of this particular subset, then score it.
        if k == 1:
            mse = per
        elif k == N:
            mse = center[None]
        else:
            means = x[np.array(members)].mean(axis=1)
            mse = np.sum(means**2 * w[..., None], axis=2)
        expected = center + spread * (N - k) / (k * (N - 1))
        np.testing.assert_allclose(mse.mean(axis=0), expected, rtol=1e-11, atol=1e-16)
        groups.append((members, np.sqrt(mse.mean(axis=1))))
    return groups, center, spread


def target(mw, grid):
    fp = REF / f"{mw}MW" / ("reference_2s.npz" if grid == "fine" else "coarse_all_steps.npz")
    verify_inputs([fp])
    z = load_arrays(fp)
    idx = np.searchsorted(z["t_s"], TIMES)
    np.testing.assert_array_equal(z["t_s"][idx], TIMES)
    y = np.stack([z[k][idx] for k in FIELDS], axis=-1)
    w = volume_weights(z["rho"], z["volume_m3"][idx])
    return y, w


def official(root, proof, lock, key, seed):
    a, b, n = key
    label = row_key(a, b, n, seed)
    folder = root / label
    end = read(folder / "complete.json")
    model = read(folder / "model.json")
    require(
        proof["models"][label] == sha(folder / "complete.json")
        and end["model"] == sha(folder / "model.json")
        and model["binding"] == proof["setup"]
        and model["snapshot"] == snapshot(root.parent, lock, Arm(a, b, seed), n)[1]
        and (model["sampler"], model["strategy"], model["seed"], model["update"])
        == (a, b, seed, n),
        "Mismatched ensemble member",
    )
    result = []
    for mw in POWERS:
        path = folder / f"{mw}.json"
        item = read(path)
        require(
            item["complete"]
            and item["power"] == mw
            and end["records"][str(mw)] == sha(path)
            and item["binding"] == end["model"]
            and item["data"] == sha(path.with_suffix(".npz")),
            "Missing evaluation member",
        )
        result.append(load_arrays(path.with_suffix(".npz"))["prediction"])
    return np.stack(result)


def paired(root, proof, role, rule, seed):
    result = []
    for mw in POWERS:
        label = f"{mw}_{role}{seed}_{rule}"
        path = root / (label + ".json")
        m = read(path)
        require(
            m["binding"] == proof["setup"]
            and proof["records"][label] == sha(path)
            and m["complete"]
            and m["data"] == sha(path.with_suffix(".npz"))
            and (m["case"], m["key"], m["scheme"]) == (str(mw), role + str(seed), rule),
            "Unpaired time integration",
        )
        z = load_arrays(path.with_suffix(".npz"))
        np.testing.assert_allclose(z["internal_t"][z["targets"]], TIMES, rtol=0, atol=1e-8)
        result.append(z["internal_state"][z["targets"]])
    return np.stack(result)


def summarize(headers, cube, truth, series):
    """Within a subset, retain the same training orders for every power."""
    require(cube.shape == (N, len(POWERS), 41, 25, 3) and np.all(cube > 0), "Invalid rollout")
    rows, frames = [], []
    for grid in ("fine", "coarse"):
        groups = []
        for i, mw in enumerate(POWERS):
            y, w = truth[mw, grid]
            np.testing.assert_array_equal(cube[:, i, 0], np.broadcast_to(y[0], cube[:, i, 0].shape))
            x = (cube[:, i, 1:] - y[1:]) / UNITS
            subset, center, spread = subset_errors(x, w[1:])
            groups.append([value for _, value in subset])
            if series:
                for j, name in enumerate(RMSE):
                    for t, a, b in zip(TIMES[1:], center[:, j], spread[:, j], strict=True):
                        frames.append(
                            dict(
                                **headers,
                                grid=grid,
                                power=mw,
                                metric=name,
                                time_s=t,
                                mean_profile_mse=a,
                                dispersion=b,
                                single_mse=a + b,
                            )
                        )
        for k in range(N):
            by_power = np.stack([g[k] for g in groups])
            for label, v in [
                ("test", by_power[1:].mean(axis=0)),
                *((str(m), by_power[i]) for i, m in enumerate(POWERS)),
            ]:
                for j, name in enumerate(RMSE):
                    u = v[:, j]
                    rows.append(
                        dict(
                            **headers,
                            grid=grid,
                            group=label,
                            size=k + 1,
                            subsets=len(u),
                            metric=name,
                            mean_rmse=u.mean(),
                            min_rmse=u.min(),
                            max_rmse=u.max(),
                        )
                    )
    return rows, frames


def run(base, dest, joint=False):
    lock, key = read_lock(base)
    roles = {r: tuple(lock["choices"][r]) for r in ("reference", "primary")}
    folder = base / ("joint_steps" if joint else "evaluation")
    done = folder / ("complete.json" if joint else "done.json")
    proof = read(done)
    setup = read(folder / "setup.json")
    require(
        proof["setup"] == sha(folder / "setup.json") and not proof["failed"], "Invalid rollouts"
    )
    if joint:
        require(
            setup["lock"] == key
            and setup["models"] == [[role, s, *v] for role, v in roles.items() for s in SEEDS]
            and set(setup["rules"]) == set(RULES),
            "Mismatched controller test",
        )
        tasks = [(r, role, group) for r, (role, group) in product(RULES, roles.items())]
    else:
        require(setup["choices"] == key, "Selection drift")
        keys = list(
            dict.fromkeys(
                [*((a, b, BUDGET) for a, b in product(SAMPLERS, STRATEGIES)), *roles.values()]
            )
        )
        tasks = [("resolved", None, g) for g in keys]
    truth = {(m, g): target(m, g) for m, g in product(POWERS, ("fine", "coarse"))}
    rows, frames = [], []
    for rule, role, group in tasks:
        if joint:
            cube = np.stack([paired(folder, proof, role, rule, s) for s in SEEDS])
        else:
            cube = np.stack([official(folder, proof, lock, group, s) for s in SEEDS])
        header = dict(sampler=group[0], strategy=group[1], update=group[2], rule=rule)
        a, b = summarize(header, cube, truth, group in roles.values())
        rows.extend(a)
        frames.extend(b)
    dense_table(dest / "subsets.csv", rows)
    dense_table(dest / "frames.csv", frames)
    seal(
        dest / "proof.json",
        dict(
            source=sha(done),
            selection=key,
            joint=joint,
            orders=SEEDS,
            code=sha(Path(__file__)),
            groups=len(tasks),
            tables={k: sha(dest / (k + ".csv")) for k in ("subsets", "frames")},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--joint",
        action="store_true",
        help="Use both frozen roles and all four integration schemes",
    )
    args = cli.parse_args()
    run(args.base, output(args.dest), args.joint)
