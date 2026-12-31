"""Summaries of the fixed local particle-branch replication, separating all held scenarios."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import ROOT, output, read, sha, write
from multistep.protocol import TEST, VAL, require

from .evidence import comparison, rows
from .freeze import dense_table, read_lock
from .recheck_head import METHODS, ORDERS, SCOPE, sources
from .regime_score import run as score_external

METRICS = ("score", "te_keV", "ne_1e19_m3", "ti_keV", "ne_70_80", "ne_76_80", "ne_80", "te_4_80")
TAGS = (
    ("A", "tail", "base"),
    ("A", "span", "base"),
    ("A", "tail", "span"),
    ("A", "tail", "reverse"),
    ("D", "tail", "base"),
)


def read_outputs(base, lock):
    prior = []
    inputs = {}
    folders = []
    for key in ORDERS:
        part = base / "head_check" / key
        root = part / "prior"
        meta = read(root / "done.json")
        require(
            meta["results"] == sha(root / "results.csv")
            and meta["setup"] == sha(root / "setup.json")
            and read(root / "setup.json")["sources"] == sha(root / "sources.json"),
            "Historical releases changed",
        )
        source = sources(base, key)
        if key != "history":
            for folder, _ in source.values():
                require(
                    lock["runs"][folder.name] == sha(folder / "done.json"), "Unmatched training result"
                )
        for place in ("prior", "external"):
            src = part / place
            spec = read(src / "sources.json")
            require(
                spec["code"] == sha(ROOT / "four/recheck_head.py")
                and spec["definition"] == sha(ROOT / "four/local_head.py")
                and spec["order"] == key,
                "Replication code changed",
            )
            for name, rec in spec["catalog"].items():
                require(
                    rec["backbone"] == source[rec["model"]][1]["sha256"]
                    and rec["sha256"] == sha(src / (name + ".npz")),
                    "Wrong frozen model or branch",
                )
        require(read(part / "external/sources.json") == read(root / "sources.json"), "Different heads")
        for name, proof in meta["records"].items():
            fp = root / (name + ".json")
            require(
                sha(fp) == proof and sha(fp.with_suffix(".npz")) == read(fp)["data"],
                "Changed test output",
            )
        samples = rows(root / "results.csv")
        require(len(samples) == 48 == len(meta["records"]), "Historical panel")
        prior += samples
        inputs[key] = sha(root / "done.json")
        folders.append(part / "external")
    return prior, inputs, folders


def macro(items, label):
    good = all(r["complete"] == "True" for r in items)
    summary = dict(case=label, complete=good)
    if good:
        for k in METRICS:
            summary[k] = float(np.mean([float(row[k]) for row in items]))
    return summary


def compare(prior, external, *, prior_only=False):
    require(not prior_only or len(external) == 0, "Unexpected external scores")
    groups = {}
    for v in prior:
        groups.setdefault((v["tag"], v["method"]), {})[int(v["power"])] = v
    outputs = []
    cfg = {}
    for (model, method), cases in groups.items():
        require(set(cases) == set((VAL, *TEST)), "Power group incomplete")
        for powers, name in (((VAL,), "validation"), (TEST, "test"), *(((m,), str(m)) for m in TEST)):
            record = macro([cases[m] for m in powers], name)
            cfg["old", name, 0, method, model] = record
            outputs.append(
                dict(panel="old", grid=0, model=model, method=method, reliable=True, **record)
            )
    for v in external:
        if v["model"] == "power":
            continue
        r = macro([v], v["case"])
        rep = dict(
            panel="new",
            grid=int(v["grid"]),
            method=v["method"],
            model=v["model"],
            reliable=v["reliable"] == "True",
            **r,
        )
        key = "new", v["case"], int(v["grid"]), v["method"], v["model"]
        require(key not in cfg and v["case"] in SCOPE, "Unexpected physical case")
        cfg[key] = rep
        outputs.append(rep)
    extra = 0 if prior_only else len(SCOPE) * 2
    require(len(cfg) == 36 * len(METHODS) * (5 + extra), "Incomplete paired set")
    effects = []
    for panel, case, level, rule in sorted({k[:-1] for k in cfg}):
        sub = {
            m: row for (p, c, l, s, m), row in cfg.items() if (p, c, l, s) == (panel, case, level, rule)
        }
        require(len(sub) == 36, "Unmatched experiments")
        for family, a, b in TAGS:
            for metric in METRICS:
                z = []
                for i in range(5):
                    u, v = sub[f"{family}{i}{a}"], sub[f"{family}{i}{b}"]
                    if not u["complete"] or not v["complete"]:
                        break
                    z.append((u[metric], v[metric]))
                summary = dict(
                    panel=panel,
                    case=case,
                    grid=level,
                    rule=rule,
                    training=family,
                    metric=metric,
                    challenger=a,
                    control=b,
                    reliable=u.get("reliable", True),
                    complete=len(z) == 5,
                )
                if len(z) == 5:
                    x, y = np.array(z[1:]).T
                    summary.update(
                        **comparison(z),
                        other_four=x.mean(),
                        other_base=y.mean(),
                        other_delta=(x - y).mean(),
                        other_wins=int(sum(x < y)),
                    )
                effects.append(summary)
    return outputs, effects


def run(base, dest, *, prior_only=False):
    lock, proof = read_lock(base)
    prior, inputs, folders = read_outputs(base, lock)
    external, digest = [], None
    if not prior_only:
        physical = output(dest / "physical")
        score_external(base / "physical", folders, physical)
        external = rows(physical / "regimes.csv")
        digest = sha(physical / "regime_checks.json")
    out, effects = compare(prior, external, prior_only=prior_only)
    dense_table(dest / "scores.csv", out)
    dense_table(dest / "paired.csv", effects)
    write(
        dest / "release.json",
        dict(
            code=sha(Path(__file__)),
            selection=proof,
            prior=inputs,
            physical=digest,
            prior_only=prior_only,
            scores=sha(dest / "scores.csv"),
            paired=sha(dest / "paired.csv"),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--prior-only", action="store_true", help="Only the four historic power levels")
    args = cli.parse_args()
    run(args.base, output(args.dest), prior_only=args.prior_only)
