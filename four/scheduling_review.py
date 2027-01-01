"""Verify all fixed-input trials and localize changed roots or transport channels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import REF, exclusive, load_arrays, output, read, seal, sha, table
from multistep.protocol import require

from . import replay_scheduling as replay
from .revisit import compare
from .sequence_replay import controls


def roots(obs):
    """Compare pairs of (growth rate, frequency), allowing the two roots to swap."""
    g, w = obs["gam"], obs["ome"]
    require(g.shape == w.shape == (2, 17, 16), "Expected two roots at each point")
    require(np.isfinite(g).all() and np.isfinite(w).all(), "Invalid root")
    order = np.lexsort((w, g), axis=0)
    return np.stack([np.take_along_axis(v, order, 0) for v in (g, w)], axis=-1)


def count_distinct(values):
    # Numerical equality, including plus and minus zero, at the printed precision.
    return np.unique(np.stack(values).reshape(len(values), -1), axis=0).shape[0]


def inspect(label, a, b, rho):
    """Summarize one matched pair, keeping every affected radial face and mode."""
    np.testing.assert_array_equal(a["k"], b["k"])
    x, y = roots(a), roots(b)
    changed = np.any(x != y, axis=(0, 3))
    q = compare(a["flux"], b["flux"])
    diffs = b["flux"] - a["flux"]
    branch = np.stack([b[key] - a[key] for key in ("ITG", "TEM", "ETG")])
    mask = np.any(diffs != 0, axis=0) | np.any(branch != 0, axis=0) | changed.any(axis=1)
    by_face, by_k = [], []
    for slot in np.flatnonzero(mask):
        meta = {**label, "face": int(slot + 7), "rho": rho[slot]}
        v = dict(
            zip(
                ("ion", "electron", "particle", "ITG", "TEM", "ETG"),
                [*diffs[:, slot], *branch[:, slot]],
                strict=True,
            )
        )
        by_face.append({**meta, **v, "changed_k": int(changed[slot].sum())})
        for n in np.flatnonzero(changed[slot]):
            row = {**meta, "column": int(n + 1), "k": a["k"][n]}
            for side, raw in (("a", x), ("b", y)):
                for j in (0, 1):
                    for m, name in enumerate(("gam", "ome")):
                        row[f"{side}_{name}{j}"] = raw[j, slot, n, m]
            by_k.append(row)
    return (
        {
            **label,
            "flux_fields": int(51 - q["exact"]),
            "max_relative": q["max_rel"],
            "max_abs": q["max_abs"],
            "mode_points": int(changed.sum()),
            "branch_fields": int(np.count_nonzero(branch)),
            "changed_faces": int(mask.sum()),
        },
        by_face,
        by_k,
    )


def signature(values, local, server, mode, i):
    flux = [a["flux"] for a in values]
    local_gap = [compare(local, v) for v in flux]
    remote_gap = [compare(server, v) for v in flux]
    return {
        "mode": mode,
        "call": i,
        "n": len(values),
        "flux_versions": count_distinct(flux),
        "mode_versions": count_distinct([roots(a) for a in values]),
        "heat_versions": count_distinct(
            [np.stack([a[k] for k in ("ITG", "TEM", "ETG")]) for a in values]
        ),
        "same_local": sum(q["exact"] == 51 for q in local_gap),
        "same_server": sum(q["exact"] == 51 for q in remote_gap),
        "max_rel_local": max(q["max_rel"] for q in local_gap),
        "max_rel_server": max(q["max_rel"] for q in remote_gap),
    }


def load_trials(args):
    meta, expected = replay.binding(args, REF / "19MW/torax_states_2s.pkl")
    refs = controls(args.local, args.remote, meta["driver"])
    d = args.trial
    plan = read(d / "setup.json")
    idx = read(d / "done.json")
    require(
        plan["driver"] == meta["driver"]
        and plan["ranks"] == replay.RANKS
        and plan["code"] == sha(Path(replay.__file__))
        and plan["previous"] == sha(args.previous / "done.json")
        and plan["switch"] == replay.SWITCH
        and plan["pairs"] == [[a, b, list(seq)] for a, b, seq in replay.paired_runs()],
        "Wrong schedule design",
    )
    require(
        idx["count"] == 48
        and idx["results"] == sha(d / "results.npz")
        and idx["details"] == sha(d / "details.csv")
        and idx["setup"] == sha(d / "setup.json"),
        "Unmatched evidence",
    )
    require(
        set(expected) == set(map(str, refs))
        and idx["inputs"]
        == {
            mode: {k: replay.permitted(sig, mode) for k, sig in expected.items()}
            for mode in replay.MODES
        },
        "Input or flag mismatch",
    )
    arrays = load_arrays(d / "results.npz")
    with (d / "details.csv").open() as fp:
        rows = iter(list(csv.DictReader(fp)))
    trials = {}
    for mode, name, seq in replay.paired_runs():
        for j, i in enumerate(seq, 1):
            prefix = f"{mode}_{name}_{j}"
            obs = {key: arrays.pop(prefix + "_" + key) for key in ("flux", *replay.FIELDS)}
            r = next(rows)
            require(
                r["mode"] == mode
                and r["sequence"] == name
                and int(r["step"]) == j
                and int(r["call"]) == i
                and int(r["files"]) == 53
                and 0 < float(r["seconds"]) < np.inf,
                "Wrong replay order",
            )
            require(all(np.isfinite(v).all() for v in obs.values()), "Nonfinite spectrum")
            require(
                obs["k"].shape == (16,)
                and np.all(np.diff(obs["k"]) > 0)
                and all(obs[k].shape == (17,) for k in ("ITG", "TEM", "ETG")),
                "Shape mismatch",
            )
            for side, other in zip(("local", "server"), refs[i][1:], strict=True):
                q = compare(other, obs["flux"])
                require(q["exact"] == int(r["matches_" + side]), "Different count")
                np.testing.assert_allclose(
                    q["max_rel"], float(r["relative_" + side]), atol=1e-15, rtol=1e-13
                )
            trials[mode, name, j] = (i, obs)
    require(
        next(rows, None) is None and not arrays and len(trials) == 48, "Extra or missing trials"
    )
    return refs, trials


def evaluate(refs, trials):
    summaries, pairs, faces, points = [], [], [], []
    first = {}
    for mode in replay.MODES:
        for i, (_, local, server) in sorted(refs.items()):
            values = [v for (m, _, _), (k, v) in trials.items() if mode == m and i == k]
            require(len(values) == (14 if i == 5 else 2), "Unbalanced input counts")
            summaries.append(signature(values, local, server, mode, i))
    for (mode, name, step), (i, obs) in trials.items():
        tag = f"{mode}_{name}_{step}"
        comparisons = []
        if (mode, i) not in first:
            first[mode, i] = (tag, obs)
        else:
            comparisons.append(("within", *first[mode, i]))
        if mode == "static":
            j, control = trials["dynamic", name, step]
            require(i == j, "Different physical inputs")
            comparisons.append(("paired", f"dynamic_{name}_{step}", control))
        for kind, prior, raw in comparisons:
            label = {"kind": kind, "call": i, "before": prior, "after": tag}
            total, face, modes = inspect(label, raw, obs, refs[i][0]["rho"])
            pairs.append(total)
            faces.extend(face)
            points.extend(modes)
    require(len(pairs) == 60, "Incorrect number of contrasts")
    return {"variations": summaries, "comparisons": pairs, "faces": faces, "modes": points}


def run(args):
    out = output(args.dest)
    with exclusive(out):
        require(not (out / "audit.json").exists(), "Use a new output directory")
        tables = evaluate(*load_trials(args))
        files = {}
        for name, rows in tables.items():
            if rows:
                path = out / (name + ".csv")
                table(path, rows)
                files[path.name] = sha(path)
        seal(
            out / "audit.json",
            {
                "trial": sha(args.trial / "done.json"),
                "script": sha(Path(__file__)),
                "counts": {k: len(v) for k, v in tables.items()},
                "files": files,
            },
        )
        for row in tables["variations"]:
            print(row)
        print(
            "Compared",
            len(tables["comparisons"]),
            "affected faces",
            len(tables["faces"]),
            "root changes",
            len(tables["modes"]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("local", "remote", "build", "previous", "trial", "dest"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
