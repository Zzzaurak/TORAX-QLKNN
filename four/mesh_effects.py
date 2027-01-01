"""Recompute selected two-frame training losses and audit solver decisions without JAX."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import EX, REF, load_arrays, output, read, seal, sha, verify_inputs
from multistep.metrics import FIELDS
from multistep.protocol import TRAIN, require

from .freeze import dense_table
from .shared_mesh import CANDIDATES, CAPS, checked, losses
from .step_paths import GRID_EPS, LOSS_EPS, SEEDS, events
from .update_mesh import sources


def times(start, segments):
    return start + np.cumsum([x for r in segments for x in r["dt"]])


def agree(a, b):
    return len(a) == len(b) and bool(np.allclose(a, b, atol=GRID_EPS, rtol=0))


def check_weights(path, refs, norm):
    values = []
    for key in CANDIDATES:
        fp = path / (key + ".npz")
        require(
            refs[key] == {"file": fp.name, "sha256": sha(fp), "variant": "mlp"},
            "Unmatched candidate",
        )
        values.append(load_arrays(fp))
    p = values[0]
    for q in values[1:]:
        require(
            p.keys() == q.keys() and all(p[k].shape == q[k].shape for k in p),
            "Different parameter structure",
        )
        d = np.sqrt(sum(np.sum((p[k] - q[k]) ** 2) for k in p))
        np.testing.assert_allclose(d, norm, rtol=5.0e-9, atol=2.0e-13)


def measure(trials, original, replay, truth, weight, scale):
    require(set(trials) == set(CAPS), "Incomplete mesh comparison")
    start = original["start"]
    saved = np.array([original[k] for k in ("before", "after_projection", "after_length")])
    linked = [replay["steps"]]
    for key, entry in zip(CANDIDATES[1:], replay["points"][:2], strict=True):
        require(
            entry["candidate"] == key and entry["alpha"] == 1 and entry["complete"],
            "Unmatched replay proposals",
        )
        linked.append(entry["steps"])
    measured = []
    recovered = False
    for rule, cap in CAPS.items():
        group = trials[rule]
        separate = rule == "independent"
        require(len(group) == (3 if separate else 1), "Mismatched trial groups")
        records = [checked(q, start, 1 if separate else 3, cap) for q in group]
        good = all(q is not None for q in records)
        obs = {
            "scheme": rule,
            "complete": good,
            "attempts": sum(len(r["trials"]) for r in group),
            "retries": sum(row.get("accepted") is False for r in group for row in r["trials"]),
            "calls": sum(len(row["calls"]) for r in group for row in r["trials"]),
        }
        if good:
            y = np.concatenate([v[0] for v in records], axis=1)
            grids = [col for v in records for col in v[1].T]
            values = losses(y, truth, weight, scale)
            obs["same_grid"] = all(agree(grids[0], g) for g in grids[1:])
            if separate:
                gap = float(np.max(abs(values - saved)))
                grids_ok = all(agree(g, times(start, r)) for g, r in zip(grids, linked, strict=True))
                obs.update(max_loss_gap=gap, replay_times=grids_ok)
                recovered = grids_ok and gap <= LOSS_EPS
            else:
                require(obs["same_grid"], "Unpaired time grid")
            for j, name in enumerate(CANDIDATES):
                obs[name + "_steps"] = len(grids[j])
                for k, ch in enumerate(("ti", "te", "ne")):
                    obs[name + "_" + ch] = values[j, k]
        for j, method in enumerate(CANDIDATES[1:], 1):
            row = {**obs, "direction": method, "original_rise": saved[j, 1] / saved[0, 1] - 1.0}
            if good:
                row.update(
                    rise=values[j, 1] / values[0, 1] - 1.0,
                    delta=values[j, 1] - values[0, 1],
                    grid_change=not agree(grids[j], grids[0]),
                )
            measured.append(row)
    return [dict(recovered=recovered, **r) for r in measured]


def summary(table):
    for arm, scheme, threshold in product(CANDIDATES[1:], CAPS, (0.01, 0.10)):
        # The eligibility event comes from the original, unmodified training run.
        rows = [
            r
            for r in table
            if r["direction"] == arm and r["scheme"] == scheme and r["original_rise"] > threshold
        ]
        pair = [r for r in rows if r["recovered"] and r["complete"]]
        yield {
            "direction": arm,
            "scheme": scheme,
            "threshold": threshold,
            "original": len(rows),
            "checked": len(pair),
            "failed": sum(not r["complete"] for r in rows),
            "remaining": sum(r["rise"] > threshold for r in pair),
            "still_gt1": sum(r["rise"] > 0.01 for r in pair),
            "grid_changes": sum(r["grid_change"] for r in pair),
            "median_rise": np.median([r["rise"] for r in pair]) if pair else None,
            "max_rise": max((r["rise"] for r in pair), default=None),
            "median_delta": np.median([r["delta"] for r in pair]) if pair else None,
        }


def run(base, dest, seeds):
    require(len(set(seeds)) == len(seeds) > 0, "Repeated order")
    files = {p: REF / f"{p}MW/reference_2s.npz" for p in TRAIN}
    cfg = EX / "checks/training_windows.json"
    hashes = verify_inputs([cfg, *files.values()])
    weight, scale = [np.array(read(cfg)[k]) for k in ("weight", "scales")]
    truth = {
        p: np.stack([v[k] for k in FIELDS], axis=-1)
        for p, path in files.items()
        for v in [load_arrays(path)]
    }
    attempts = []
    counts = {}
    inputs = {}
    for seed in seeds:
        root = base / "update_mesh" / str(seed)
        setup, groups = sources(base, seed)
        sig = sha(root / "setup.json")
        require(
            read(root / "setup.json") == setup
            and read(root / "complete.json")
            == {"setup": sig, "records": {a: sha(root / a / "done.json") for a in groups}},
            "Changed replay study",
        )
        inputs[str(seed)] = sha(root / "complete.json")
        for a, (take, _, original, d) in groups.items():
            loc = root / a
            require(
                read(loc / "done.json") == {"setup": sig, "trace": sha(loc / "history.json")},
                "Changed history",
            )
            seq = read(loc / "history.json")
            replay = read(d / "trace.json")
            require(
                len(seq) == max(take) and [r["update"] for r in seq if "output" in r] == take,
                "Wrong event set",
            )
            counts[f"{a}-{seed}"] = len(seq)
            for i, x in enumerate(seq):
                r = replay[i]
                require(
                    x["update"] == r["update"] == i + 1
                    and x["power"] == r["power"]
                    and x["start"] == r["start"]
                    and not events(x["steps"], r["steps"])["time_changed"],
                    "Changed proposal origin",
                )
                np.testing.assert_allclose(x["before"], r["before"], atol=LOSS_EPS, rtol=0)
                np.testing.assert_allclose(x["terms"], r["terms"], atol=1.0e-9, rtol=1.0e-7)
                np.testing.assert_allclose(x["length"], r["length"], atol=2.0e-13, rtol=5.0e-9)
                if i + 1 not in take:
                    continue
                folder = loc / str(i + 1)
                record = read(folder / "outcome.json")
                meta = record["input"]
                require(
                    meta["setup"] == sig
                    and meta["origin"] == {k: v for k, v in x.items() if k != "output"}
                    and x["output"] == sha(folder / "outcome.json"),
                    "Unbound trial",
                )
                check_weights(folder, meta["weights"], x["length"])
                t = x["start"] // 2
                target = truth[x["power"]][t + 1 : t + 3]
                rows = measure(record["trials"], original[i], r, target, weight, scale)
                header = {
                    "seed": seed,
                    "sampler": a,
                    "update": i + 1,
                    "power": x["power"],
                    "start": x["start"],
                }
                attempts.extend({**header, **v} for v in rows)
    tables = {"events": attempts, "summary": list(summary(attempts))}
    for key, rows in tables.items():
        dense_table(dest / (key + ".csv"), rows)
    seal(
        dest / "receipt.json",
        {
            "code": sha(Path(__file__)),
            "training": hashes,
            "counts": counts,
            "input": inputs,
            "tables": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )
    print("Checked", sum(counts.values()), "updates and", len(attempts) // 8, "events")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = cli.parse_args()
    run(args.base.resolve(), output(args.dest), args.seed)
