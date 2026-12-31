"""Verify conditional forecasts and show every endpoint under each physical reference."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, output, read, seal, sha
from multistep.protocol import require

from . import conditional as c
from . import conditional_nn as nn
from .freeze import dense_table


def read_plans(old, base, predictions, cases=c.CASES):
    require(
        len(cases) == len(set(cases)) > 0 and set(cases) <= set(c.CASES),
        "Expected distinct, prespecified conditional cases",
    )
    groups = {}
    for name in nn.GROUPS:
        folder = predictions / name
        setup = read(folder / "setup.json")
        done = read(folder / "complete.json")
        catalog = nn.catalogue(old, base, name)
        expected = {
            nn.label(case, start, m, cap)
            for case in cases
            for start in c.STARTS
            for m in catalog
            for cap in nn.CAPS
        }
        require(
            done["plan"] == sha(folder / "setup.json")
            and setup["models"] == {k: s for k, (_, s) in catalog.items()}
            and setup["group"] == name
            and tuple(setup["caps"]) == nn.CAPS
            and tuple(setup["starts"]) == c.STARTS
            and tuple(setup["cases"]) == tuple(cases)
            and set(done["starts"]) == {f"{case}_{t}" for case in cases for t in c.STARTS}
            and set(done["records"]) == expected
            and all(sha(ROOT / "four" / (k + ".py")) == h for k, h in setup["sources"].items()),
            "Forecast plan mismatch",
        )
        groups[name] = (folder, catalog, done)
    return groups


def predictions(groups, fine, case, start):
    for group, (home, catalog, done) in groups.items():
        case_key = f"{case}_{start}"
        source = home / (case_key + ".json")
        setup = read(source)
        sig = sha(source)
        require(
            sig == done["starts"][case_key]
            and setup["plan"] == done["plan"]
            and setup["chain"] == fine["anchors"][start]["_chain"]
            and setup["state"] == fine["anchors"][start]["state"]
            and setup["start"] == start
            and setup["case"] == case,
            "Conditional initial state mismatch",
        )
        for k in catalog:
            for cap in nn.CAPS:
                label = nn.label(case, start, k, cap)
                file = home / (label + ".json")
                rec = read(file)
                require(
                    sha(file) == done["records"][label]
                    and rec["inputs"] == sig
                    and rec["data"] == sha(file.with_suffix(".npz"))
                    and rec["start"] == start
                    and rec["cap"] == cap
                    and rec["model"] == k
                    and rec["case"] == case,
                    "Unpaired conditional forecast",
                )
                yield (
                    dict(group=group, model=k, cap=cap, complete=rec["complete"], calls=rec["calls"]),
                    nn.verify(file, rec),
                )


def pooled(rows):
    batches = defaultdict(list)
    for row in rows:
        model = row["model"]
        role = model[:-1] if row["group"] in ("locked", "extra") else model
        batches[(row["case"], row["start"], row["level"], row["cap"], role)].append(row)
    results = []
    for (case, start, level, cap, role), g in batches.items():
        n = 5 if g[0]["group"] in ("locked", "extra") else 1
        require(len(g) == n and len({r["model"] for r in g}) == n, "Missing model order")
        n_ok = sum(r["complete"] for r in g)
        rec = dict(
            case=case,
            start=start,
            level=level,
            pair_pass=g[0]["pair_pass"],
            cap=cap,
            model=role,
            ok=n_ok,
            n=n,
        )
        if n == n_ok:
            for k in (*c.FIELDS, "calls"):
                rec[k] = float(np.mean([r[k] for r in g]))
                rec[k + "_lo"] = min(r[k] for r in g)
                rec[k + "_hi"] = max(r[k] for r in g)
        results.append(rec)
    return results


def run(args):
    groups = read_plans(args.old, args.base, args.predictions, args.cases)
    seal(
        args.dest / "scope.json",
        dict(cases=args.cases, starts=c.STARTS, caps=nn.CAPS, groups=nn.GROUPS),
    )
    windows = []
    rows = []
    qc = []
    for case in args.cases:
        for start in c.STARTS:
            fine, truth = c.targets(args.reference, case, start)
            block = (
                args.reference
                / f"{case}-2"
                / "blocks"
                / ("block_%05d.json" % fine["anchors"][start]["index"])
            )
            fine["anchors"][start]["_chain"] = sha(block)
            sources = {2: truth}
            passed = {}
            for lv in (4, 8, 16):
                if lv != 4 and not (args.checks / c.key(case, start, lv) / "done.json").exists():
                    continue
                r = c.assess(args.reference, args.checks, case, start, lv)
                windows.append(r)
                passed[lv] = r.get("passed", False)
                if not r["complete"]:
                    continue
                sources[lv] = c.verify(args.reference, args.checks, case, start, lv, fine, truth)
            values = list(predictions(groups, fine, case, start))
            values.append(
                (
                    dict(group="constant", model="constant", cap=0.0, complete=True, calls=0),
                    truth["y"][0],
                )
            )
            for cap in nn.CAPS:
                pair = {r["model"]: z for r, z in values if r["cap"] == cap}
                for label in ("kr0", "reference0"):
                    if pair[label] is None or pair["original"] is None:
                        continue
                    gap = abs(pair[label] / pair["original"] - 1)
                    qc.append(
                        dict(
                            case=case,
                            start=start,
                            cap=cap,
                            model=label,
                            peak=float(gap.max()),
                            sensitive=bool(gap.max() > 1.0e-6),
                        )
                    )
            for level, v in sources.items():
                for row, y in values:
                    r = dict(
                        case=case,
                        start=start,
                        end=start + 2,
                        level=level,
                        pair_pass=passed[max(4, level)],
                        **row,
                    )
                    if y is not None:
                        errors = c.endpoint(y, v["y"][-1], truth["weight"])
                        r.update(dict(zip(c.FIELDS, map(float, errors), strict=True)))
                    rows.append(r)
    dense_table(args.dest / "physical.csv", windows)
    dense_table(args.dest / "profiles.csv", rows)
    dense_table(args.dest / "means.csv", pooled(rows))
    dense_table(args.dest / "controls.csv", qc)
    seal(
        args.dest / "done.json",
        dict(
            scope=sha(args.dest / "scope.json"),
            groups={k: sha(r[0] / "complete.json") for k, r in groups.items()},
            windows=len(windows),
            rows=len(rows),
            checks=len(qc),
            code=sha(Path(__file__)),
            tables={p.name: sha(p) for p in sorted(args.dest.glob("*.csv"))},
        ),
    )
    print(
        "CONDITIONAL",
        len(rows),
        len(windows),
        "passed",
        sum(r.get("passed", False) for r in windows),
        "failed forecast/target",
        sum(not r["complete"] for r in rows),
        "sensitive",
        sum(r["sensitive"] for r in qc),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "base", "reference", "predictions", "checks", "dest"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--cases", nargs="+", choices=c.CASES, default=c.CASES)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        run(args)
