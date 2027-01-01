"""Verify short-window and independent rollout results for the offline viewer."""

from __future__ import annotations

from itertools import product

import numpy as np

from multistep.files import read, sha
from multistep.protocol import TEST, VAL, require

from .design import BUDGET, SAMPLERS, SEEDS

FIELDS = ("ti", "te", "ne")
METRICS = ("ti_keV", "te_keV", "ne_1e19_m3")
CUTS = (0.0, 0.001, 0.01, 0.1)
ARMS = ("mean", "pcgrad", "length", "projected")


def severity(records):
    """The scaled alternative must be evaluated at the *projected* arm's origin."""
    values = {}
    seen = set()
    for r in records:
        if r["strategy"] != "projected":
            continue
        group = r["sampler"], r["task"]
        tag = (*group, r["seed"], r["update"])
        require(tag not in seen, "Duplicate proposal")
        seen.add(tag)
        a, b, c = r["before"], r["paired_scaled"], r["paired_projected"]
        if b is None or c is None:
            continue
        require(a > 0 and min(b, c) >= 0 and np.isfinite([a, b, c]).all(), "Invalid proposal")
        values.setdefault(group, []).append([b / a - 1, c / a - 1])
    require(
        seen == set(product(SAMPLERS, FIELDS, SEEDS, range(1, BUDGET + 1))),
        "Missing training proposals",
    )
    out = {}
    for sampler in (*SAMPLERS, "all"):
        counts = []
        for k in FIELDS:
            pairs = [v for (a, f), q in values.items() if f == k and sampler in (a, "all") for v in q]
            rates = np.asarray(pairs).reshape(-1, 2)
            totals = []
            for cutoff in CUTS:
                x, y = (rates > cutoff).T
                totals.append([len(pairs), int(x.sum()), int(y.sum()), int((x & y).sum())])
            counts.append(totals)
        out[sampler] = counts
    return out


def outcomes(rows):
    """One value per training order. Never average a partial grid of powers."""
    all_rows = {}
    for r in rows:
        tag = (r["sampler"], r["strategy"], r["power"], r["seed"])
        require(tag not in all_rows and type(r["complete"]) is bool, "Duplicate or invalid rollout")
        values = None
        if r["complete"]:
            values = np.asarray([r[k] for k in METRICS], dtype=float)
            require(np.isfinite(values).all() and values.min() >= 0, "Invalid rollout error")
        all_rows[tag] = values
    require(set(all_rows) == set(product(SAMPLERS, ARMS, (VAL, *TEST), SEEDS)), "Incomplete records")
    out = {}
    for a in (*SAMPLERS, "all"):
        samples = SAMPLERS if a == "all" else [a]
        out[a] = {}
        for key in ("test", VAL, *TEST):
            powers = TEST if key == "test" else [key]
            cell = {}
            for method in ARMS:
                raw = [all_rows[b, method, p, s] for b, p, s in product(samples, powers, SEEDS)]
                cell[method] = None
                if all(v is not None for v in raw):
                    cell[method] = np.mean(np.array(raw).reshape(-1, len(SEEDS), 3), axis=0).tolist()
            out[a][str(key)] = cell
    return out


def contents(base, post, table):
    if post is None or not (post / "done.json").is_file():
        return None
    lock = read(post / "lock.json")
    done = read(post / "done.json")
    require(
        lock["plan"] == sha(base / "post_adam/setup.json")
        and read(base / "post_adam/setup.json")["measured"] == sha(base / "train/design.json")
        and lock["updates"] == sha(post / "updates.csv")
        and lock["validation"] == sha(post / "validation.csv")
        and read(post / "setup.json")["selection"] == sha(post / "lock.json")
        and done["setup"] == sha(post / "setup.json")
        and done["powers"] == sha(post / "per_power.csv"),
        "Different displacement experiment",
    )
    main = base / "evaluation"
    require(
        read(main / "done.json")["files"]["per_power"] == sha(main / "per_power.csv"),
        "Different main forecasts",
    )
    early = severity(table(post / "updates.csv"))
    rows = table(post / "validation.csv") + table(post / "per_power.csv")
    require(all(r["strategy"] in ARMS[2:] for r in rows), "Unknown displacement model")
    rows.extend(
        r for r in table(main / "per_power.csv") if r["strategy"] in ARMS[:2] and r["update"] == BUDGET
    )
    return {
        "instant": early,
        "final": outcomes(rows),
        "receipts": [sha(post / "lock.json"), sha(post / "done.json")],
    }
