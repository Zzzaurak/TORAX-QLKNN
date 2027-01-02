"""Recompute the four main comparisons without NumPy, training weights or trajectory files."""

from __future__ import annotations

import argparse
import csv
import io
import math
from itertools import product
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent / "summaries"
SAMPLERS = tuple("ABCDEU")
TRAINERS = ("mean", "pcgrad", "gradnorm", "uncertainty", "shared", "heads", "sparse")
SEEDS = [20261210 + 101 * i for i in range(5)]
TEST = (17, 21, 23)
HELD = ("current", "boundary", "jprofile", "circular")
COLUMNS = ("score", "ti_keV", "te_keV", "ne_1e19_m3")
REFERENCE = ("A", "mean")
MODELS = ("avgA", "NoneOld", "NoneMix", "OldOld", "OldMix", "MixOld", "MixMix")
CAPS = ("two", "one", "half", "quarter")
TABLES = ("validation", "training", "sensitivity", "time_steps", "cases", "calibration")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    with p.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def choose(rows):
    check(
        all(int(r["power"]) == 19 and int(r["completed"]) == 5 for r in rows),
        "Validation only on 19 MW",
    )
    val = {(r["sampler"], r["strategy"], int(r["update"])): r for r in rows}
    check(
        len(val) == len(rows)
        and set(val) == set(product(SAMPLERS, TRAINERS, range(0, 121, 20))),
        "Invalid validation design",
    )
    ref = val[(*REFERENCE, 120)]
    admissible = [
        k for k, v in val.items() if all(float(v[x]) <= float(ref[x]) for x in COLUMNS[2:])
    ]
    return min(admissible, key=lambda k: (float(val[k]["score"]), k[2], k[:2])), len(admissible)


def mean(rows, k):
    return fmean(float(r[k]) for r in rows)


def subset(rows, **terms):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in terms.items())]


def select(rows, **terms):
    found = subset(rows, **terms)
    check(len(found) == 1, "Missing or duplicate row " + str(terms))
    return found[0]


def project(row, cols):
    return {k: row[k] for k in cols}


def generate(root):
    """Read only selected table columns from a locally verified group report."""

    def source(name):
        return read(root / (name + ".csv"))

    candidates = source("run/selection/candidates")
    fields = ("sampler", "strategy", "update", "power", "completed", *COLUMNS)
    validation = [project(r, fields) for r in candidates]
    key, _ = choose(validation)
    check(key[2] == 120, "Unexpected update")
    test = source("run/evaluation/per_power")
    gradients = subset(source("run/results/gradients"), band="all")
    ne78 = subset(source("results/endpoints/density"), grid="fine", power="all", end=78)
    train = []
    for sampler, trainer in product(SAMPLERS, TRAINERS):
        block = subset(test, sampler=sampler, strategy=trainer, update=120)
        rows = [r for r in block if int(r["power"]) in TEST]
        check(
            len(rows) == 15
            and all(r["complete"] == "True" for r in rows)
            and {(int(r["seed"]), int(r["power"])) for r in rows} == set(product(SEEDS, TEST)),
            "Unpaired training data",
        )
        g = subset(gradients, sampler=sampler, strategy=trainer)
        check(
            len(g) == 5 and all(int(r["updates"]) == 120 for r in g), "Incomplete gradient log"
        )
        truncated = select(ne78, sampler=sampler if sampler != "A" else "B", method=trainer)
        counts = {
            k: sum(round(float(r[k]) * 120) for r in g)
            for k in ("full_en_neg", "post_en_neg", "te_adam_opposed")
        }
        train.append(
            {
                "sampler": sampler,
                "strategy": trainer,
                **{k: mean(rows, k) for k in COLUMNS},
                "ne_to78": truncated["baseline" if sampler == "A" else "value"],
                **counts,
            }
        )
    sites = source("results/spatial/individual")
    sens = []
    for i, mw in product(SEEDS, TEST):
        records = subset(sites, metric="te_keV", seed=i, power=mw)
        r = select(records, window="full")
        a, b = REFERENCE
        for label, s, t in [("baseline", a, b), ("candidate", *key[:2])]:
            v = select(test, seed=i, power=mw, sampler=s, strategy=t, update=key[2])
            check(
                math.isclose(float(v["te_keV"]), float(r[label]), abs_tol=1.0e-12),
                "Different profile scoring",
            )
        without = select(records, window="drop_times")
        sens.append(
            {
                "order": SEEDS.index(i) + 1,
                "power": mw,
                **project(r, ("baseline", "candidate", "marked_contribution")),
                "base_without_20_22": without["baseline"],
                "new_without_20_22": without["candidate"],
            }
        )
    caps = source("results/single_clock_scores/groups")
    times = []
    for model, steps, cap in product(MODELS, (64, 128), CAPS):
        group = subset(caps, model=model, steps=steps, cap=cap)
        val = select(group, subset="validation")
        rep = select(group, subset="repeat")
        check(int(val["count"]) == 1 and int(rep["count"]) == 3, "Missing power")
        times.append(
            {
                "model": model,
                "steps": steps,
                "cap": cap,
                "te_19": val["te_keV"],
                "te": rep["te_keV"],
                "coarse_19": val["coarse_te"],
                "coarse": rep["coarse_te"],
                "inner": rep["inner"],
            }
        )
    extra = source("results/tables/mean-transfer-physical")
    cases = []
    for case, end, lv in product(HELD, (4, 80), (1, 2)):
        data = subset(extra, case=case, end=end, level=lv, steps=128)
        old = select(data, model="OldOld")
        mix = select(data, model="MixOld")
        check(
            old["peak"] == mix["peak"] and old["passed"] == mix["passed"],
            "Different reference pairs",
        )
        cases.append(
            {
                "case": case,
                "end": end,
                "level": lv,
                "old": old["te"],
                "mixed": mix["te"],
                "peak": old["peak"],
                "passed": old["passed"],
            }
        )
    corrections = source("results/later_calibration/groups")
    scaled = []
    for model, cap in product(MODELS, CAPS):
        block = subset(corrections, model=model, cap=cap, level=2)
        line = select(block, method="linear")
        shrink = select(block, method="shrink")
        raw = select(block, method="raw")
        check(
            math.isclose(
                float(raw["te"]),
                float(select(times, model=model, steps=128, cap=cap)["te"]),
                abs_tol=1e-12,
            ),
            "Mismatched integration",
        )
        scaled.append(
            {
                "model": model,
                "cap": cap,
                **project(shrink, ("te_19", "te_17", "te_21", "te_23", "te")),
                "line": line["te"],
                "line_17": line["te_17"],
            }
        )
    return dict(zip(TABLES, (validation, train, sens, times, cases, scaled), strict=True))


def encode(rows):
    fp = io.StringIO(newline="")
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: (
                    format(float(v), ".14g")
                    if k not in ("sampler", "strategy", "model", "case", "cap", "passed")
                    else v
                )
                for k, v in row.items()
            }
        )
    return fp.getvalue()


def evaluate(tables):
    val, train, sens, times, cases, scaled = [tables[k] for k in TABLES]
    pick, passed = choose(val)
    check(
        [len(v) for v in (train, sens, times, cases, scaled)] == [42, 15, 56, 16, 28],
        "Unexpected sample sizes",
    )

    for data, columns, design in (
        (train, ("sampler", "strategy"), product(SAMPLERS, TRAINERS)),
        (sens, ("order", "power"), product(range(1, 6), TEST)),
        (times, ("model", "steps", "cap"), product(MODELS, (64, 128), CAPS)),
        (cases, ("case", "end", "level"), product(HELD, (4, 80), (1, 2))),
        (scaled, ("model", "cap"), product(MODELS, CAPS)),
    ):
        check(
            {tuple(str(row[k]) for k in columns) for row in data}
            == {tuple(map(str, entry)) for entry in design},
            "Invalid grouping",
        )

    def grade(before, after):
        return (1 - after / before) * 100

    ref = select(train, sampler=REFERENCE[0], strategy=REFERENCE[1])
    winner = select(train, sampler=pick[0], strategy=pick[1])
    check(pick[2] == 120, "Selected checkpoint not in fixed-budget summary")
    before = mean(sens, "baseline")
    after = mean(sens, "candidate")
    check(
        math.isclose(before, float(ref["te_keV"]), abs_tol=1.0e-12)
        and math.isclose(after, float(winner["te_keV"]), abs_tol=1.0e-12),
        "Incompatible aggregates",
    )
    print(
        f"19 MW 有 {passed} 个候选满足两项约束，选中 {pick[0]} / {pick[1]}，更新 {pick[2]} 次。"
    )
    print(
        f"三功率五顺序 Te 从 {before:.6f} 降到 {after:.6f} keV，降幅 {grade(before, after):.2f}%。"
    )
    share = mean(sens, "marked_contribution") / (before - after)
    prior = mean(sens, "base_without_20_22")
    new = mean(sens, "new_without_20_22")
    print(
        f"六个位置贡献净降幅的 {share:.2%}。删除 20、22 秒两帧后为 {prior:.6f} 与 {new:.6f} keV。"
    )
    full, short = 0, 0
    for t, s in product(TRAINERS, SAMPLERS[1:]):
        a = select(train, sampler="A", strategy=t)
        b = select(train, sampler=s, strategy=t)
        full += float(b["ne_1e19_m3"]) < float(a["ne_1e19_m3"])
        short += float(b["ne_to78"]) < float(a["ne_to78"])
    print(
        f"训练窗口改变后，密度误差算到 80 秒有 {full}/35 组改善，算到 78 秒有 {short}/35 组改善。"
    )
    pc = subset(train, strategy="pcgrad")
    x, y, z = [
        sum(int(r[k]) for r in pc) / 3600
        for k in ("full_en_neg", "post_en_neg", "te_adam_opposed")
    ]
    print(
        f"PCGrad 投影前后 Te 与 ne 梯度冲突比例为 {x:.2%} 和 {y:.2%}，Adam 对 Te 不利的位移占 {z:.2%}。"
    )

    def order(r):
        return float(r["te_19"])

    cap_seconds = dict(zip(CAPS, ("2", "1", "0.5", "0.25"), strict=True))
    best = min(times, key=order)
    post = min(times, key=lambda r: float(r["te"]))
    print(
        f"按细参考 19 MW 选原生权重得到 {best['model']}，前 2 秒名义 {best['steps']} 步，后段上限 {cap_seconds[best['cap']]} 秒，复验 {float(best['te']):.6f} keV。"
    )
    print(f"事后最低为 {post['model']}，复验 {float(post['te']):.6f} keV。")
    corrected = min(scaled, key=order)
    print(
        f"按 19 MW 选剖面缩小修正得到 {corrected['model']} 与后段上限 {cap_seconds[corrected['cap']]} 秒，复验 {float(corrected['te']):.6f} keV，功率直线 {float(corrected['line']):.6f} keV。"
    )
    low = sum(float(r["te_17"]) < float(r["line_17"]) for r in scaled)
    print(f"仅看 17 MW，{low}/28 种缩小修正优于功率直线。")
    for t in (4, 80):
        block = subset(cases, end=t, level=2)
        check(
            {v["case"] for v in block} == set(HELD)
            and all((float(v["peak"]) < 0.01) == (v["passed"] == "True") for v in block),
            "Time-mesh checks",
        )
        count = sum(v["passed"] == "True" for v in block)
        print(
            f"四项留出到 {t} 秒有 {count}/4 通过网格检查。OldOld 与 MixOld 平均 Te 误差为 {mean(block, 'old'):.6f} 和 {mean(block, 'mixed'):.6f} keV。"
        )
    print("以上均为模拟结果。80 秒的新增工况只作敏感性分析。")
    return pick, passed, before, after, share, full, short, best, post, corrected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--materials", type=Path, help="root of a local unpacked group report")
    cli.add_argument(
        "--export", type=Path, help="write fresh tables from --materials to a new directory"
    )
    args = cli.parse_args()
    names = {k: BASE / (k + ".csv") for k in TABLES}
    if args.export:
        if not args.materials:
            cli.error("--export requires --materials")
        tables = generate(args.materials)
        evaluate(tables)
        args.export.mkdir(parents=True)
        for k, rows in tables.items():
            (args.export / (k + ".csv")).write_text(encode(rows), encoding="utf8", newline="")
    else:
        tables = {k: read(p) for k, p in names.items()}
        evaluate(tables)
        if args.materials:
            for k, rows in generate(args.materials).items():
                check(
                    encode(rows) == names[k].read_text(encoding="utf8"),
                    "Source disagreement " + k,
                )
            print("六张表均与组内材料一致。")


if __name__ == "__main__":
    main()
