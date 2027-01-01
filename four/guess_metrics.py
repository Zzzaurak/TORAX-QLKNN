"""Separate losses that appear and disappear after changing the Newton start."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, output, read, seal, sha
from multistep.protocol import require

from . import guess_cohort as job
from .freeze import dense_table
from .step_paths import ARMS, CHANNELS, events

MODES = ("x_old", "linear")
THRESHOLDS = (0.01, 0.10)


def raw(row):
    return {
        "before": {"loss": row["before"], "steps": row["steps"], "complete": True},
        **{r["candidate"]: r for r in row["points"][:2]},
    }


def measurement(items, method, t):
    a, b = items["before"], items[method]
    for q in (a, b):
        job.check(q, t)
    if not (a["complete"] and b["complete"]):
        return {
            "complete": False,
            "reason": " / ".join(y["reason"] for y in (a, b) if not y["complete"]),
        }
    before = np.array(a["loss"])
    after = np.array(b["loss"])
    require(before.min() > 0, "Missing denominator")
    row = {"complete": True, **events(a["steps"], b["steps"])}
    for i, channel in enumerate(CHANNELS):
        row[channel + "_before"] = before[i]
        row[channel + "_after"] = after[i]
        row[channel + "_change"] = after[i] / before[i] - 1
    for k, z in (("before", a), ("after", b)):
        row[k + "_steps"] = sum(s["accepted"] for s in z["steps"])
        row[k + "_inner"] = sum(sum(s["inner"]) for s in z["steps"])
    return row


def gather(base, root):
    pairs = []
    proof = {}
    for seed in job.SEEDS:
        spec, study = job.preparation(base, seed)
        folder = root / str(seed)
        path = folder / "setup.json"
        require(read(path) == spec, "Different inputs")
        sig = sha(path)
        for name in job.SAMPLERS:
            _, prior, _ = study[name]
            current, h = job.verify(folder, sig, name, prior)
            proof[f"{name}-{seed}"] = {
                "inputs": sig,
                "observations": h,
                "weight_gap": current["final_gap"],
            }
            for a, b in zip(prior, current["windows"], strict=True):
                old = raw(a)
                new = b["linear"]
                for method in ARMS:
                    row = {
                        "sampler": name,
                        "seed": seed,
                        "power": a["power"],
                        "start": a["start"],
                        "update": a["update"],
                        "method": method,
                        "replay_gap": b["replay_gap"],
                    }
                    for k, z in zip(MODES, (old, new), strict=True):
                        row.update(
                            {
                                k + "_" + f: v
                                for f, v in measurement(z, method, a["start"]).items()
                            }
                        )
                    if row["linear_complete"] and row["x_old_complete"]:
                        for key in ("before", method):
                            diff = events(old[key]["steps"], new[key]["steps"])
                            row[key + "_across"] = diff["time_changed"]
                    pairs.append(row)
    require(len(pairs) == 7200 and len(proof) == 30, "Unexpected coverage")
    return pairs, proof


def count(rows, field, threshold):
    paired = [r for r in rows if r["x_old_complete"] and r["linear_complete"]]
    n = len(paired)
    out = {"expected": len(rows), "paired": n, "missing": len(rows) - n}
    if not paired:
        return out
    flags = []
    for mode in MODES:
        before = np.array([r[f"{mode}_{field}_before"] for r in paired])
        after = np.array([r[f"{mode}_{field}_after"] for r in paired])
        changed = np.array([r[mode + "_time_changed"] for r in paired])
        active = after / before - 1 > threshold
        flags.append(active)
        out.update(
            {
                mode + "_flagged": int(active.sum()),
                mode + "_time": int(changed.sum()),
                mode + "_flagged_time": int((changed & active).sum()),
                mode + "_mean_delta": float((after - before).mean()),
                mode + "_mean_loss": float(after.mean()),
                mode + "_mean_before": float(before.mean()),
                mode + "_mean_abs_delta": float(abs(after - before).mean()),
                mode + "_pooled_change": float(after.sum() / before.sum() - 1),
                mode + "_max_rise": float((after / before - 1).max()),
                mode + "_inner": sum(r[mode + "_after_inner"] for r in paired),
            }
        )
    old, new = flags
    counts = {
        "both": old & new,
        "lost": old & ~new,
        "added": ~old & new,
        "neither": ~old & ~new,
    }
    out.update({k: int(mask.sum()) for k, mask in counts.items()})
    require(
        sum(out[k] for k in counts) == n
        and out["x_old_flagged"] == out["both"] + out["lost"]
        and out["linear_flagged"] == out["both"] + out["added"],
        "Invalid paired counts",
    )
    return out


def transitions(rows, field, cut):
    """Report absolute loss changes even for small event classes and zero counts."""
    groups = {
        (True, True): "both",
        (True, False): "lost",
        (False, True): "added",
        (False, False): "neither",
    }
    selected = {k: [] for k in groups}
    for r in rows:
        if r["x_old_complete"] and r["linear_complete"]:
            key = tuple(r[f"{mode}_{field}_change"] > cut for mode in MODES)
            selected[key].append(r)
    totals = count(rows, field, cut)
    for key, label in groups.items():
        sub = selected[key]
        require(len(sub) == totals.get(label, 0), "Unpaired event subgroup")
        yield {"transition": label, **count(sub, field, cut)}


def summaries(rows):
    for method in ARMS:
        group = [r for r in rows if r["method"] == method]
        require(len(group) == 3600, "Missing arm")
        for field, t in product(CHANNELS, THRESHOLDS):
            for label, keys in (
                ("all", ["all"]),
                ("seed", job.SEEDS),
                ("sampler", job.SAMPLERS),
            ):
                for key in keys:
                    selected = (
                        group
                        if label == "all"
                        else [r for r in group if r[label] == key]
                    )
                    yield {
                        "method": method,
                        "field": field,
                        "cut": t,
                        "group": label,
                        "value": key,
                        **count(selected, field, t),
                    }


def run(base, root):
    rows, proof = gather(base, root)
    agg = list(summaries(rows))
    detail = []
    for method in ARMS:
        group = [r for r in rows if r["method"] == method]
        for field, cut in product(CHANNELS, THRESHOLDS):
            for part in transitions(group, field, cut):
                detail.append({"method": method, "field": field, "cut": cut, **part})
    require(len(agg) == 144 and len(detail) == 48, "Aggregation count")
    for r in agg:
        if r["group"] == "all":
            print(
                "SUMMARY",
                r["method"],
                r["field"],
                r["cut"],
                r["paired"],
                r.get("both"),
                r.get("lost"),
                r.get("added"),
            )
    path = output(root / "summary")
    with exclusive(path):
        files = {}
        for name, table in (
            ("updates", rows),
            ("groups", agg),
            ("transitions", detail),
        ):
            out = path / (name + ".csv")
            dense_table(out, table)
            files[out.name] = sha(out)
        seal(
            path / "receipt.json",
            {"source": proof, "program": sha(Path(__file__)), "files": files},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    run(args.base.resolve(), args.dest.resolve())
