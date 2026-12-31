"""Group paired repeats within each observed interval, with explicit grid eligibility."""

from __future__ import annotations

import argparse
from pathlib import Path

from multistep.files import output, read, sha, write
from multistep.protocol import require

from . import portion_results
from .design import SEEDS
from .evidence import rows
from .freeze import dense_table
from .grouped_transfer import CONTRASTS, GROUP_KEYS, RESPONSE, grouped
from .head_results import TAGS
from .recheck_head import METHODS, SCOPE

HEADS = {k + b for k, a, c in TAGS for b in (a, c)}
LABELS = {
    **GROUP_KEYS,
    **{k[0] + str(i) + k[1:]: (k, i) for k in HEADS for i in range(len(SEEDS))},
}
PAIRS = (*CONTRASTS, *((k + a, k + b) for k, a, b in TAGS))
METRICS = dict(
    forecast=(
        "score",
        "ti",
        "te",
        "ne",
        "ti_end",
        "te_end",
        "ne_end",
        "te_after_2",
        "te_24",
        "ne_70_80",
        "ne_76_80",
    ),
    flux=(
        "loss",
        "ion_asinh",
        "electron_asinh",
        "particle_asinh",
        "ion_rmse",
        "electron_rmse",
        "particle_rmse",
    ),
    change=RESPONSE,
)


def summarize(items, metrics, cuts, levels):
    """Leave the individual powers, geometries and the paired orders intact."""
    checked = set(levels) == {1, 2}
    require(set(levels) in ({2}, {1, 2}), "Level 2 reference required")
    series = {t: [] for t in cuts}
    for r in items:
        t = int(r["end"])
        require(t in series and int(r["n"]) * 2 == t, "Window mismatch")
        require(int(r["level"]) in levels, "Unexpected numerical level")
        require(r["pass_all"] in (("True", "False") if checked else ("",)), "Incorrect eligibility")
        if checked:
            require((r["pass_all"] == "True") == (float(r["mesh_peak"]) < 0.01), "Invalid mesh pass")
        series[t].append(
            dict(r, grid=r["level"], method=r.get("rule", "local"), reliable=r["pass_all"])
        )
    cells, pairs = [], []
    for t, data in series.items():
        selected = [k for k in metrics if any(r.get(k) for r in data)]
        a, b = grouped(data, selected, labels=LABELS, contrasts=PAIRS)
        for key, group in ((cells, a), (pairs, b)):
            for r in group:
                eligible = r.pop("reliable")
                status = ("pass" if eligible else "sensitive") if checked else "unchecked"
                key.append(dict(end=t, mesh=status, **r))
    return cells, pairs


def coverage(rows, meta, requested):
    # Source forecasts must be present even if a solve failed. Never select by success.
    keys = {(r["case"], r["method"], r["grid"], r["model"], r["end"]) for r in rows}
    model_groups = dict(
        main={"reference", "primary"},
        extra={m for m, _ in GROUP_KEYS.values()} - {"reference", "primary"},
        head=HEADS,
    )
    for study in requested:
        cases = [c for c in meta["scenarios"] if study != "head" or c in SCOPE]
        require(bool(cases), "No cases for this comparison")
        for case in cases:
            for t in meta["cut"]:
                for g in meta["levels"]:
                    for m in model_groups[study]:
                        for rule in METHODS:
                            require(
                                (case, rule, g, m, t) in keys,
                                f"Missing {case} {rule} {m} level {g} to {t}s",
                            )


def run(source, dest, expected):
    meta = read(source / "proof.json")
    require(meta["code"] == sha(Path(portion_results.__file__)), "Changed window metrics")
    records = meta["tables"]
    require("forecast" in records and "flux" in records, "Incomplete scores")
    files = {}
    for name, digest in records.items():
        f = source / (name + ".csv")
        require(digest == sha(f), "Altered window table")
        if name == "grid":
            continue
        a, b = summarize(rows(f), METRICS[name], meta["cut"], meta["levels"])
        if name == "forecast":
            coverage(a, meta, expected)
        for kind, table in (("means", a), ("paired", b)):
            if table:
                fp = dest / f"{name}-{kind}.csv"
                dense_table(fp, table)
                files[fp.name] = sha(fp)
                print(fp.name, len(table), flush=True)
    write(
        dest / "receipt.json",
        dict(
            source=sha(source / "proof.json"), code=sha(Path(__file__)), expected=expected, files=files
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--expect", nargs="+", choices=("main", "extra", "head"), default=())
    args = cli.parse_args()
    run(args.source, output(args.dest), args.expect)
