"""Re-score every accepted path and verify validation-only selections under call budgets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import ROOT, load_arrays, output, read, sha, write
from multistep.protocol import TEST, TIMES, VAL, require

from .freeze import dense_table
from .integrators import SCHEMES
from .metrics import original, pooled, trace
from .steps import score, select


def load_result(folder, name, power, proof, binding):
    stem = f"{name}_{power}"
    meta = folder / (stem + ".json")
    arr = folder / (stem + ".npz")
    r = read(meta)
    family = SCHEMES[name].family
    require(
        sha(meta) == proof
        and r["binding"] == binding
        and (r["power"], r["name"], r["family"]) == (power, name, family),
        "Controller binding",
    )
    if not r["complete"]:
        return r, None
    require(sha(arr) == r["data"], "Changed trajectory")
    z = load_arrays(arr)
    fields = score(power, z)
    np.testing.assert_allclose(
        [fields[k] for k in sorted(fields)], [r[k] for k in sorted(fields)], rtol=1e-10, atol=1e-13
    )
    attempts = z["attempts"]
    if family == "double":
        e = attempts[:, 3:6].max(axis=1)
        np.testing.assert_array_equal(e <= SCHEMES[name].target, attempts[:, 6].astype(bool))
        require(np.all(attempts[:, 7] >= 3), "Missing refinement")
    else:
        require(r["rejected"] == 0 and r["accepted"] == r["calls"], "Fixed/speed solver count")
    return r, z


def inspect(base):
    val = base / "validation"
    test = base / "test"
    lock = read(val / "lock.json")
    sig = sha(val / "lock.json")
    done = read(test / "done.json")
    setup = read(base / "setup.json")
    require(
        all(sha(ROOT / k) == v for k, v in setup["sources"].items())
        and lock["setup"] == sha(base / "setup.json")
        and lock["choices"] == sha(val / "choices.csv")
        and lock["cost"] == sha(val / "cost.csv")
        and done["lock"] == sig
        and done["cost"] == sha(test / "cost.csv")
        and done["setup"] == sha(test / "setup.json"),
        "Controller result changed",
    )
    items = {}
    frame = []
    for mw in [VAL, *TEST]:
        for name in SCHEMES:
            if mw == VAL:
                v, z = load_result(val, name, mw, lock["by_case"][name], lock["setup"])
            else:
                v, z = load_result(test, name, mw, done["by_case"][f"{name}_{mw}"], sig)
            items[name, mw] = v
            if z is None:
                continue
            y = z["internal_state"][z["targets"]]
            err = np.sqrt(trace(original(mw, y)))
            for i, t in enumerate(TIMES[1:]):
                calls = z["calls"]
                idx = (calls[:, 0] >= t - 2 - 1e-8) & (calls[:, 0] < t - 1e-8)
                count = int(z["targets"][i + 1] - z["targets"][i])
                frame.append(
                    dict(
                        name=name,
                        power=mw,
                        t=int(t),
                        ti=err[i, 0],
                        te=err[i, 1],
                        ne=err[i, 2],
                        calls=int(idx.sum()),
                        steps=count,
                        inner=int(calls[idx, 3].sum()),
                        outer=int(calls[idx, 4].sum()),
                    )
                )
    picked = select([items[k, VAL] for k in SCHEMES])
    with (val / "choices.csv").open() as f:
        expected = list(csv.DictReader(f))
    require(expected == [{k: str(x) for k, x in r.items()} for r in picked], "Choice mismatch")
    require(
        all(
            sum(v["calls"] for v in frame if v["name"] == n and v["power"] == mw) == r["calls"]
            for (n, mw), r in items.items()
            if r["complete"]
        ),
        "Unattributed trial calls",
    )
    return items, picked, frame


def summarize(items, choices):
    out = {}
    cols = {"binding", "power", "complete", "family", "name", "data"}
    for name in SCHEMES:
        rows = [items[name, mw] for mw in TEST]
        ok = sum(v["complete"] for v in rows)
        header = dict(name=name, family=SCHEMES[name].family, complete=ok == len(TEST), powers=ok)
        if header["complete"]:
            summary = pooled([{k: x for k, x in v.items() if k not in cols} for v in rows])
            header.update(
                **summary,
                calls_min=min(v["calls"] for v in rows),
                calls_max=max(v["calls"] for v in rows),
                te_23_24=items[name, 23]["te_24"],
            )
            r = items[name, VAL]
            header.update(val_score=r.get("score"), val_calls=r.get("calls"), val_te=r.get("te_keV"))
        out[name] = header
    rows = []
    for v in choices:
        name = v["choice"]
        record = out[name]
        cap = v["budget"]
        rows.append(
            dict(
                budget=cap,
                metric=v["metric"],
                choice=name,
                family=v["family"],
                validation=v["value"],
                validation_calls=v["calls"],
                complete=record["complete"],
                test=record.get(v["metric"]),
                test_calls=record.get("calls"),
                inner=record.get("inner"),
                over=sum(items[name, mw].get("calls", np.inf) > cap for mw in TEST),
            )
        )
    return list(out.values()), rows


def compare(first, second):
    res = []
    for key, a in first.items():
        b = second[key]
        entry = dict(name=key[0], power=key[1], ok_first=a["complete"], ok_second=b["complete"])
        if a["complete"] and b["complete"]:
            for field in (
                "calls",
                "inner",
                "outer",
                "score",
                "te_keV",
                "ne_1e19_m3",
                "ti_keV",
                "dense_te",
            ):
                entry[field + "_diff"] = b[field] - a[field]
        res.append(entry)
    return res


def run(src, dest, replica):
    items, choices, frames = inspect(src)
    summary, selection = summarize(items, choices)
    dense_table(dest / "integration.csv", summary)
    dense_table(dest / "integration_budgets.csv", selection)
    dense_table(dest / "integration_per_power.csv", list(items.values()))
    dense_table(dest / "integration_frames.csv", frames)
    proof = dict(
        primary=sha(src / "test/done.json"),
        runs=len(items),
        failed=[list(k) for k, v in items.items() if not v["complete"]],
    )
    if replica:
        other, reselect, _ = inspect(replica)
        require(sha(src / "setup.json") == sha(replica / "setup.json"), "Replica setting changed")
        variants = compare(items, other)
        dense_table(dest / "integration_replica.csv", variants)
        proof.update(
            replica=sha(replica / "test/done.json"),
            changed_calls=sum(bool(v.get("calls_diff")) for v in variants),
            peak_te_diff=max(abs(v.get("te_keV_diff", 0)) for v in variants),
            changed_choices=[
                (a, b) for a, b in zip(choices, reselect, strict=True) if a["choice"] != b["choice"]
            ],
        )
    write(dest / "integration_checks.json", proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--replica", type=Path)
    args = cli.parse_args()
    run(args.base, output(args.dest), args.replica)
