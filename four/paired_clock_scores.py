"""Recheck both clocks, rejected work and agreement with independent TORAX runs."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import TEST, TIMES, VAL, require

from .freeze import dense_table
from .metrics import original
from .paired_clock import CAPS, PAIRS, POWERS, prepare, verify
from .power_anchors import truth
from .steps import score

METRICS = (
    "te_keV",
    "coarse_te",
    "dense_te",
    "ti_keV",
    "ne_1e19_m3",
    "te_no_events",
    "te_to78",
    "calls",
    "inner",
    "lost_inner",
)


def metrics(z, mw):
    row = score(mw, z)
    states = z["internal_state"][z["targets"]] / UNITS
    row["lost_inner"] = int(z["calls"][z["attempts"][:, 6] == 0, 3].sum())
    r = original(mw, z["internal_state"][z["targets"]]).rho
    for j in (1, 2):
        y, w, rho, _ = truth(mw, coarse=j == 1)
        # Scoring cells correspond to the archived radial grid, not a regridded profile.
        mask = (r >= 0.25) & (r < 0.9)
        np.testing.assert_allclose(r[mask], rho, rtol=0, atol=1.0e-12)
        square = (states[1:, mask] - y[1:]) ** 2 * w[1:, :, None]
        e = square.sum(axis=1)
        if j == 1:
            row["coarse_te"] = float(np.sqrt(e[:, 1].mean()))
        else:
            np.testing.assert_allclose(
                np.sqrt(e.mean(axis=0)),
                [row[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3")],
                rtol=1e-11,
            )
            row["te_no_events"] = float(np.sqrt(e[~np.isin(TIMES[1:], [2, 20, 22]), 1].mean()))
            row["te_to78"] = float(np.sqrt(e[:-1, 1].mean()))
    return row


def paths(root, name):
    sources, settings = prepare(root, name)
    folder = root / "paired_clock" / name
    cfg = read(folder / "setup.json")
    env = cfg.pop("env")
    done = read(folder / "done.json")
    require(cfg == settings and env["x64"] and env["backend"] == "cpu", "Different settings")
    require(
        done["setup"] == sha(folder / "setup.json")
        and len(done["results"]) == len(POWERS) * len(CAPS),
        "Incomplete design",
    )
    for mw in POWERS:
        originals = [load_arrays(v[1][mw]) for v in sources]
        yield mw, "free", originals
        for tag, cap in CAPS.items():
            p = folder / f"{mw}-{tag}.json"
            meta = read(p)
            require(
                done["results"][p.name] == sha(p) and meta["setup"] == done["setup"],
                "Changed trial",
            )
            if not meta["complete"]:
                yield mw, tag, None
                continue
            files = [folder / f"{mw}-{tag}-{j}.npz" for j in (0, 1)]
            require(meta["outputs"] == [sha(f) for f in files], "Changed output array")
            values = [load_arrays(f) for f in files]
            counts = verify(*values, PAIRS[name], originals, cap)
            require(counts == meta["prefix"], "Changed common prefix")
            yield mw, tag, values


def summarize(observations, names):
    output = []
    for p, tag, subset in product(names, ("free", *CAPS), ("validation", "repeat")):
        powers = TEST if subset == "repeat" else [VAL]
        group = [observations[p, v, tag] for v in powers]
        ok = sum(a is not None for a in group)
        for field in METRICS:
            r = {"pair": p, "clock": tag, "subset": subset, "complete": ok, "metric": field}
            if ok == len(powers):
                left, right = np.mean([[d[field] for d in row] for row in group], axis=0)
                r.update(
                    left=left,
                    right=right,
                    delta=right - left,
                    percent=100 * (right / left - 1) if left else None,
                )
            output.append(r)
    return output


def audit(root, dest, names):
    rows, events, bank, sources = [], [], {}, {}
    for name in names:
        sources[name] = sha(root / "paired_clock" / name / "done.json")
        for power, tag, pair in paths(root, name):
            base = {"pair": name, "power": power, "clock": tag, "complete": pair is not None}
            result = None
            if pair:
                result = [metrics(a, power) for a in pair]
                if tag != "free":
                    left, right = [v["calls"][int(v["targets"][1]) :] for v in pair]
                    for i in np.flatnonzero(abs(left[:, 1] - right[:, 1]) >= 1e-11):
                        events.append(
                            {
                                **base,
                                "t": left[i, 0],
                                "proposed": left[i, 2],
                                "left": left[i, 1],
                                "right": right[i, 1],
                                "cost_left": int(left[i, 3]),
                                "cost_right": int(right[i, 3]),
                            }
                        )
            bank[name, power, tag] = result
            for i, (k, n) in enumerate(PAIRS[name]):
                rows.append(
                    {**base, "side": i, "model": k, "steps": n, **(result[i] if result else {})}
                )
    summary = summarize(bank, names)
    tables = {"scores": rows, "summary": summary}
    if events:
        tables["retries"] = events
    for k, v in tables.items():
        dense_table(dest / (k + ".csv"), v)
    seal(
        dest / "proof.json",
        {
            "sources": sources,
            "code": sha(Path(__file__)),
            "retries": len(events),
            "files": {k: sha(dest / (k + ".csv")) for k in tables},
        },
    )
    for v in summary:
        if v["metric"] == "te_keV":
            print("CLOCK", v)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    a = cli.parse_args()
    require(len(set(a.pairs)) == len(a.pairs), "Duplicate design")
    with exclusive(output(a.dest)):
        audit(a.base.resolve(), a.dest, a.pairs)
