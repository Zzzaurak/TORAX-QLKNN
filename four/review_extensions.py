"""Review additional numerical comparisons with Python's standard library."""

from __future__ import annotations

import argparse
import csv
import io
import math
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "summaries"
SAMPLERS = tuple("ABCDEU")
RULES = ("mean", "pcgrad", "gradnorm", "uncertainty", "shared", "heads", "sparse")
GRIDS = ("basic", "fine")
STEPS = ("regular", "quarter", "half")
SUPPORT = {
    "circular-penalty": tuple(
        k + str(t) for k in ("full", "late") for t in (1, 16, 256)
    ),
    "geometry-transfer": ("old", "control", "magnetic", "circle"),
    "circular-history": (
        "early",
        "early_keep",
        "full",
        "full_keep",
        "late",
        "late_keep",
    ),
}
NAMES = (
    "deployment",
    "circular",
    "joint_clocks",
    "flux_repeats",
    "coverage",
    "intervention",
    "heating",
)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow(
            {
                k: (format(v, ".14g") if isinstance(v, float) else v)
                for k, v in r.items()
            }
        )
    return stream.getvalue()


def pick(rows, rule):
    need(rule in ("guarded", "te") and rows, "Unknown rule or no validation data")
    cells = {(r["sampler"], r["strategy"]): r for r in rows}
    need(len(cells) == len(rows) and ("A", "mean") in cells, "Invalid validation group")
    target = "val_te"
    if rule == "guarded":
        reference = cells["A", "mean"]
        rows = [
            r
            for r in rows
            if all(float(r[k]) <= float(reference[k]) for k in ("val_te", "val_ne"))
        ]
        target = "val_score"
    return min(rows, key=lambda r: (float(r[target]), r["sampler"], r["strategy"]))


def deployment(folder):
    cells = read(folder / "deployed-cross/cells.csv")
    cols = (
        "val_te",
        "val_ne",
        "val_score",
        "ti",
        "te",
        "ne",
        "score",
        "te_omit",
        "ne_to78",
        "te17",
        "te21",
        "te23",
        "calls",
        "inner",
    )
    out = []
    for r in cells:
        out.append(
            {
                **{k: r[k] for k in ("schedule", "grid", "sampler", "strategy")},
                **{k: float(r[k]) for k in cols},
            }
        )
    return out


def circular(folder):
    out = []
    for pack, arms in SUPPORT.items():
        rows = [r for r in read(folder / pack / "scores.csv") if r["main"] == "True"]
        need(all(r["complete"] == "True" for r in rows), "Incomplete staged forecast")
        values = {(r["model"], r["case"]): r for r in rows}
        need(len(values) == len(rows), "Duplicate scores")
        for kind in ("origin", "members", "average"):
            for arm in ("initial",) if kind == "origin" else arms:
                group = (
                    [arm]
                    if kind == "origin"
                    else [arm + "_avg"]
                    if kind == "average"
                    else [
                        arm + ("_" if pack == "circular-penalty" else "") + str(i)
                        for i in range(5)
                    ]
                )

                def metric(case, k="te", names=group, values=values):
                    return fmean(float(values[name, case][k]) for name in names)

                out.append(
                    {
                        "study": pack,
                        "method": kind,
                        "arm": arm,
                        "restart": metric("restart"),
                        "signal": metric("restart", "signal"),
                        "projection": metric("restart", "projection"),
                        "ratio": metric("restart", "ratio"),
                        "displaced": metric("displaced"),
                        **{k: metric(k) for k in ("p19", "p17", "p21", "p23")},
                        "repeat": fmean(metric(c) for c in ("p17", "p21", "p23")),
                        "free": metric("free") if pack != "geometry-transfer" else "",
                        "late": metric("free", "late_te")
                        if pack != "geometry-transfer"
                        else "",
                    }
                )
    return out


def clocks(folder):
    rows = read(folder / "common-clock/results.csv")
    out = []
    for schedule, mode, grid, power in product(
        ("regular", "compact"), ("free", "shared"), GRIDS, ("19", "17", "21", "23")
    ):
        selected = [
            r
            for r in rows
            if (r["schedule"], r["mode"], r["grid"], r["mw"])
            == (schedule, mode, grid, power)
        ]
        need(
            len(selected) == 5 and {int(r["order"]) for r in selected} == set(range(5)),
            "Missing pair",
        )
        out.append(
            {
                "schedule": schedule,
                "mode": mode,
                "grid": grid,
                "power": power,
                **{
                    k: fmean(float(r[k]) for r in selected)
                    for k in ("a_te", "d_te", "gain", "events", "a_omit", "d_omit")
                },
            }
        )
    return out


def repeats(folder):
    rows = read(folder / "window-audit/repeat/repeat.csv")
    out = []
    for level, n in (("1", "6"), ("1", "12"), ("2", "12")):
        q = [r for r in rows if r["level"] == level and r["ranks"] == n]
        need(
            q and len({(r["case"], r["time_s"]) for r in q}) == len(q), "Invalid replay"
        )
        out.append(
            {
                "comparison": f"level{level}",
                "ranks": n,
                "scans": len(q),
                "identical": sum(r["exact"] == "51" for r in q),
                "flagged": sum(r["flagged"] == "True" for r in q),
                "max_relative": max(float(r["max_rel"]) for r in q),
            }
        )
    pairs = read(folder / "repeat-six/pairs.csv")
    for k in ("same", "order", "ranks", "schedule"):
        q = [r for r in pairs if r["kind"] == k]
        out.append(
            {
                "comparison": k,
                "ranks": "mixed",
                "scans": len(q),
                "identical": sum(r["exact"] == "51" for r in q),
                "flagged": sum(r["flagged"] == "True" for r in q),
                "max_relative": max(float(r["relative"]) for r in q),
            }
        )
    return out


STAGES = ("stock", "original", "reset", "late", "late_reset", "static", "checked")
BASES = ("portable", "reset", "pair")


def coverage(folder):
    nine = read(folder / "task-coverage/coverage.csv")
    seven = read(folder / "snapshot-coverage/comparisons.csv")
    counter = read(folder / "snapshot-coverage/counts.csv")
    control = read(folder / "snapshot-coverage/static.csv")
    need(len(nine) == 63 and len(seven) == 861 and len(counter) == 287, "Missing runs")

    def entry(study, mode, rows, counts):
        expected = "True" if study == "powers" else "51"
        return {
            "study": study,
            "mode": mode,
            "scans": len(rows),
            "measured": len(counts),
            "missing": sum(int(r["missing"]) for r in counts) if counts else "",
            "duplicates": sum(int(r["duplicates"]) for r in counts) if counts else "",
            "identical": sum(r["exact"] == expected for r in rows),
            "flagged": sum(r["flagged"] == "True" for r in rows),
            **{
                k: max(float(r[k]) for r in rows)
                for k in ("ion", "electron", "particle")
            },
        }

    out = []
    for name in STAGES:
        g = [r for r in nine if r["stage"] == name]
        need(
            len(g) == 9 and {int(r["time"]) for r in g} == set(range(0, 17, 2)),
            "Lost trial",
        )
        out.append(entry("nine", name, g, [r for r in g if r["measured"] == "True"]))
    for name in BASES:
        g = [r for r in seven if r["source"] == name]
        need(
            len(g) == 287
            and all(
                (x["mw"], x["time"]) == (y["mw"], y["time"])
                for x, y in zip(g, counter, strict=True)
            ),
            "Snapshot pairing changed",
        )
        out.append(entry("powers", name, g, counter if name == "reset" else []))
    out.append(entry("checks", "static", control, control))
    return out


def intervention(folder):
    rows = read(folder / "snapshot-effect/scores.csv")
    keys = ("group", "name", "setting")
    cases = sorted({tuple(r[k] for k in keys) for r in rows})
    out = []
    for a, b, c in cases:
        t = [r for r in rows if (r["group"], r["name"], r["setting"]) == (a, b, c)]
        expected = set(
            product(
                ("17", "21", "23"), (map(str, range(5)) if a == "primary" else ("-1",))
            )
        )
        need(
            len(t) == len(expected) and {(r["mw"], r["order"]) for r in t} == expected,
            "Missing sampled scores",
        )
        out.append(
            {
                "group": a,
                "name": b,
                "setting": c,
                "paths": len(t),
                **{
                    key: fmean(float(r[key]) for r in t)
                    for key in (
                        "published_te",
                        "archive_te",
                        "independent_te",
                        "delta_te",
                    )
                },
                "largest": max(abs(float(q["delta_te"])) for q in t),
            }
        )
    return out


def heating(folder):
    rows = read(folder / "circular-ramp/scores.csv")
    rows = [
        r
        for r in rows
        if r["field"] == "te" and r["model"] in ("initial", "late256_avg")
    ]
    lookup = {(r["case"], r["level"], r["cap"], r["model"]): r for r in rows}
    need(len(lookup) == len(rows) == 36, "Missing heating test")
    out = []
    for c, k, l in product(
        ("circular", "control", "current"), ("1.0", "0.125", "0.03125"), ("4", "8")
    ):
        a, b = (lookup[c, l, k, name] for name in ("initial", "late256_avg"))
        need(
            a["complete"] == b["complete"] == "True"
            and a["mesh_pass"] == b["mesh_pass"],
            "Incomplete primary pair",
        )
        row = {
            "case": c,
            "cap": k,
            "level": l,
            "primary": c == "circular" and k == "0.03125" and l == "8",
            "mesh_pass": a["mesh_pass"],
            **{s: float(a[s]) for s in ("signal", "hold", "mesh_gap")},
        }
        for tag, x in (("base", a), ("candidate", b)):
            row.update(
                {
                    tag + "_" + s: float(x[s])
                    for s in (
                        "rms",
                        "common",
                        "response",
                        "gain",
                        "observed",
                        "predicted",
                    )
                }
            )
        out.append(row)
    return out


def report(groups):
    d, q, c, f, counts, sampled, ramp = groups

    def check_keys(rows, fields, want):
        keys = {tuple(r[k] for k in fields) for r in rows}
        need(
            len(rows) == len(keys) and keys == set(want),
            "Incomplete or duplicate comparison",
        )

    check_keys(
        d,
        ("schedule", "grid", "sampler", "strategy"),
        product(STEPS, GRIDS, SAMPLERS, RULES),
    )
    check_keys(
        c,
        ("schedule", "mode", "grid", "power"),
        product(
            ("regular", "compact"), ("free", "shared"), GRIDS, ("19", "17", "21", "23")
        ),
    )
    check_keys(
        q,
        ("study", "method", "arm"),
        [(k, "origin", "initial") for k in SUPPORT]
        + [
            (k, s, j)
            for k, v in SUPPORT.items()
            for s, j in product(("members", "average"), v)
        ],
    )
    check_keys(
        f,
        ("comparison", "ranks"),
        [
            ("level1", "6"),
            ("level1", "12"),
            ("level2", "12"),
            *((n, "mixed") for n in ("same", "order", "ranks", "schedule")),
        ],
    )

    def close(x, y):
        need(
            math.isclose(x, y, rel_tol=1.0e-10, abs_tol=1.0e-12),
            "Internal mean mismatch",
        )

    for r in d:
        close(float(r["te"]), fmean(float(r["te" + v]) for v in ("17", "21", "23")))
    for x in STEPS:
        rows = [r for r in d if r["schedule"] == x and r["grid"] == "fine"]
        for rule in ("te", "guarded"):
            r = pick(rows, rule)
            print(
                f"{x} · {rule} · {r['sampler']}/{r['strategy']}，验证 {float(r['val_te']):.6f}，复验 {float(r['te']):.6f} keV"
            )
    for r in c:
        close(float(r["gain"]), float(r["a_te"]) - float(r["d_te"]))
    for scheme, mode in product(("regular", "compact"), ("free", "shared")):
        g = [
            r
            for r in c
            if r["schedule"] == scheme
            and r["mode"] == mode
            and r["grid"] == "fine"
            and r["power"] != "19"
        ]
        print(
            f"{scheme} · {mode}，A 减 D 为 {1000 * fmean(float(t['gain']) for t in g):+.3f} eV"
        )
    for r in q:
        close(float(r["repeat"]), fmean(float(r[k]) for k in ("p17", "p21", "p23")))
        close(float(r["restart"]), float(r["ratio"]) * float(r["signal"]))
        need(
            (r["study"] == "geometry-transfer") == (r["free"] == r["late"] == ""),
            "Unexpected free case",
        )
        if r["study"] == "circular-penalty" and r["method"] != "members":
            print(
                f"{r['arm']} · 重启 {float(r['restart']):.5f}，移位 {float(r['displaced']):.5f}，原功率 {float(r['repeat']):.5f} keV"
            )
    check_keys(
        sampled,
        ("group", "name", "setting"),
        [
            ("primary", model, mode)
            for model, mode in product(("a", "d"), ("regular", "compact"))
        ]
        + [
            ("average", model, mode)
            for model, mode in product(
                ("avgA", "NoneOld", "NoneMix", "OldOld", "OldMix", "MixOld", "MixMix"),
                ("quarter", "half", "one", "two"),
            )
        ],
    )
    need(sum(int(r["paths"]) for r in sampled) == 144, "Wrong sample count")
    for r in sampled:
        close(float(r["independent_te"]) - float(r["archive_te"]), float(r["delta_te"]))
    print(
        "抽样通量替换后，144 条预测中 Te 评分最大绝对改变量为",
        round(1.0e3 * max(float(r["largest"]) for r in sampled), 5),
        "eV。",
    )
    check_keys(
        ramp,
        ("case", "level", "cap"),
        product(
            ("circular", "control", "current"), ("4", "8"), ("1.0", "0.125", "0.03125")
        ),
    )
    for r in ramp:
        primary = (
            r["case"] == "circular" and r["level"] == "8" and r["cap"] == "0.03125"
        )
        need(str(r["primary"]) == str(primary), "Change of primary target")
        for label in ("base", "candidate"):
            close(
                float(r[label + "_rms"]) ** 2,
                float(r[label + "_common"]) ** 2
                + float(r[label + "_response"]) ** 2 / 4,
            )
        if primary:
            print("圆截面升降功率主比较")
            for col in ("rms", "response"):
                print(
                    col,
                    f"{float(r['base_' + col]):.6f} → {float(r['candidate_' + col]):.6f} keV",
                )

    for r in f:
        need(
            0 <= int(r["flagged"]) <= int(r["scans"]) - int(r["identical"]),
            "Replay count",
        )
    replay = [r for r in f if r["ranks"] != "mixed"]
    need(
        sum(int(r["scans"]) for r in replay) == 820
        and sum(int(r["scans"]) for r in f) == 1000,
        "Reproduction totals",
    )
    print(
        "相反顺序重算的 820 次调用中有",
        sum(int(r["flagged"]) for r in replay),
        "次超过 1e-4。",
    )

    check_keys(
        counts,
        ("study", "mode"),
        [("nine", s) for s in STAGES]
        + [("powers", s) for s in BASES]
        + [("checks", "static")],
    )
    for r in counts:
        n = int(r["scans"])
        tagged = int(r["measured"])
        need(0 <= int(r["flagged"]) <= n - int(r["identical"]), "Invalid counts")
        need(tagged in (0, n), "Trace missing")
        if not tagged:
            need(r["missing"] == r["duplicates"] == "", "Unexpected counts")
            continue
        need(
            0 <= int(r["missing"]) <= 272 * n and int(r["duplicates"]) >= 0,
            "Counts out of range",
        )
        print(f"{r['study']} · {r['mode']}，{n} 次求解漏算 {r['missing']} 项。")


def generate(folder):
    return [
        func(folder / "results")
        for func in (
            deployment,
            circular,
            clocks,
            repeats,
            coverage,
            intervention,
            heating,
        )
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--materials", type=Path)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.export and not args.materials:
        cli.error("Supply --materials with --export")
    if args.export:
        data = generate(args.materials)
        report(data)
        args.export.mkdir(parents=True)
        for k, records in zip(NAMES, data, strict=True):
            (args.export / (k + ".csv")).write_text(
                table(records), encoding="utf8", newline=""
            )
    else:
        paths = [ROOT / (k + ".csv") for k in NAMES]
        report([read(p) for p in paths])
        if args.materials:
            for p, expected in zip(paths, generate(args.materials), strict=True):
                need(
                    p.read_text(encoding="utf8") == table(expected),
                    "Archive mismatch for " + p.stem,
                )
            print("七张追加汇总与组内材料一致。")


if __name__ == "__main__":
    main()
