"""Static, reproducible figures using only audited rows, with Chinese and English labels."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#172c3a"
SUB = "#455f70"
GRID = "#d6e1e4"
BLUE = "#1d5da4"
TEAL = "#007d71"
RED = "#bf4a32"
PURPLE = "#8254a3"
GOLD = "#ba7515"
COLORS = dict(single=SUB, multi=TEAL, scheduled=BLUE, equal=PURPLE, ensemble=GOLD)
LABELS = dict(
    single=("单步重置", "Reset"),
    multi=("纯多步", "Free rollout"),
    scheduled=("计划采样", "Scheduled"),
    equal=("等权损失", "Equal loss"),
    ensemble=("预测平均", "Ensemble"),
)
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CHINESE = next(
    (
        name
        for name in (
            "Noto Sans CJK SC",
            "Source Han Sans CN",
            "Microsoft YaHei",
            "Noto Sans CJK JP",
            "WenQuanYi Micro Hei",
            "SimHei",
        )
        if name in FONTS
    ),
    None,
)


def tr(zh, en):
    return zh if CHINESE else en


def label(key: str) -> str:
    return f"{key[-1]} {tr('步', 'steps')}  {tr(*LABELS[key[:-1]])}"


def header(fig, title, subtitle):
    fig.text(
        0.04, 0.966, "TORAX  /  QLKNN      +      80 s", fontsize=10, color=TEAL, weight="bold", va="top"
    )
    fig.text(0.04, 0.918, title, fontsize=21, color=INK, weight="bold", va="top")
    fig.text(0.04, 0.85, subtitle, fontsize=11.5, color=SUB, va="top")


def finish(fig, folder: Path, name: str, note: str):
    fig.text(0.04, 0.034, note, fontsize=10, color=SUB, va="bottom")
    fig.savefig(folder / f"{name}.png", dpi=178, facecolor="white")
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def order(data):
    rows = {r["method"]: r for r in data["summary"]}
    return [f"{mode}{k}" for k in (2, 4, 8) for mode in LABELS if f"{mode}{k}" in rows]


def overview(folder: Path, data: dict):
    keys = order(data)
    n = len(keys)
    rows = {r["method"]: r for r in data["summary"]}
    fig = plt.figure(figsize=(12.4, max(7.3, 4.4 + 0.43 * n)))
    header(
        fig,
        tr("不同训练策略的 80 秒预测误差", "80-second prediction error by training strategy"),
        tr(
            "在 19 MW 选模，在 17、21、23 MW 连续预测。每个功率权重相同。",
            "Checkpoints selected at 19 MW. Equal-weight free runs at 17, 21 and 23 MW.",
        ),
    )
    ax = fig.add_axes([0.185, 0.166, 0.305, 0.545])
    right = fig.add_axes([0.617, 0.166, 0.346, 0.545])
    base = rows["multi2"]
    ax.set_title(tr("综合误差，越低越好", "Score, lower is better"), loc="left", pad=20)
    right.set_title(tr("相对两步纯多步的误差降幅", "Reduction vs. 2-step free rollout"), loc="left", pad=20)
    for a in (ax, right):
        a.set_ylim(n - 0.49, -0.51)
        a.set_yticks(np.arange(n))
        a.set_axisbelow(True)
        a.grid(axis="x", lw=0.75, color=GRID)
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for i in range(1, n):
            if keys[i][-1] != keys[i - 1][-1]:
                a.axhline(i - 0.5, lw=0.9, color=GRID)
    ax.set_yticklabels([label(k) for k in keys], ha="right", fontsize=11)
    right.set_yticklabels([])
    positions = np.arange(n)
    fine = np.array([rows[k]["score"] for k in keys])
    coarse = np.array([rows[k]["coarse_score"] for k in keys])
    ax.vlines(base["score"], -0.5, n - 0.5, color=SUB, linestyle="--", linewidth=1)
    ax.hlines(positions, fine, coarse, color=SUB, lw=1)
    ax.scatter(
        coarse,
        positions,
        s=56,
        facecolor="white",
        edgecolor=SUB,
        linewidths=1.3,
        label=tr("粗参考", "Coarse"),
        zorder=2,
    )
    ax.scatter(fine, positions, s=55, color=TEAL, zorder=3, label=tr("细参考", "Fine"))
    for i, value in enumerate(fine):
        ax.text(
            1.045, i, f"{value:.6f}", transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=10
        )
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4f}"))
    for field, offset, color, text in (
        ("early_2_20", -0.12, BLUE, "2–20 s"),
        ("late_22_80", 0.12, GOLD, "22–80 s"),
    ):
        gain = 100 * (1.0 - np.array([rows[k][field] for k in keys]) / base[field])
        right.hlines(positions + offset, 0, gain, color=color, lw=2.2)
        right.scatter(gain, positions + offset, s=34, color=color, zorder=2, label=text)
    right.axvline(0, color=INK, lw=0.8)
    right.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    for a in (ax, right):
        a.margins(x=0.12)
        a.legend(
            frameon=False,
            loc="upper left",
            ncols=2,
            bbox_to_anchor=(-0.055, -0.08),
            borderaxespad=0,
            handletextpad=0.4,
        )
    finish(
        fig,
        folder,
        "overview",
        tr(
            "粗、细指参考积分时间步长。右图按时段单独计算降幅，正值表示误差减小。初态不计分。",
            "Coarse and fine refer to the reference time step. Positive reductions mean lower error. Initial state excluded.",
        ),
    )


def traces(folder: Path, data: dict):
    keys = order(data)
    d = {name: np.mean([r["score"] for r in data["per_frame"] if r["method"] == name]) for name in keys}
    curves = {
        key: np.array([r["score"] for r in data["per_frame"] if r["method"] == key]).reshape(3, 40).mean(0)
        for key in keys
    }
    for k in keys:
        np.testing.assert_allclose(curves[k].mean(), d[k], rtol=1e-12)
    other = [k for k in keys if k != "multi2"]
    t = np.arange(2, 81, 2)
    fig = plt.figure(figsize=(12.4, 8.35 if len(keys) == 7 else 10.7))
    header(
        fig,
        tr("误差在哪些时刻发生变化？", "When do the errors change?"),
        tr(
            "上图给出两步纯多步的逐帧综合误差。下图显示其他方法比它减少了多少误差。",
            "Top: the 2-step free rollout. Below: frame-by-frame error reduction relative to that baseline.",
        ),
    )
    top = fig.add_axes([0.183, 0.621, 0.71, 0.165])
    top.plot(t, curves["multi2"], color=INK, lw=2)
    top.fill_between(t, 0, curves["multi2"], color="#dcebec")
    top.set_ylim(bottom=0)
    top.set_ylabel(tr("基线误差", "Baseline score"))
    top.yaxis.set_major_locator(MaxNLocator(4))
    top.grid(axis="y", lw=0.6, color=GRID)
    top.axvline(21, color=SUB, linestyle="--", lw=1.1)
    ax = fig.add_axes([0.183, 0.143, 0.71, 0.39])
    delta = np.stack([curves["multi2"] - curves[k] for k in other]) * 1000
    lim = max(float(np.max(np.abs(delta))), 0.01)
    cmap = LinearSegmentedColormap.from_list("change", [RED, "#f7d9c5", "#fafafa", "#b6dcd4", TEAL])
    norm = SymLogNorm(linthresh=lim / 100, vmin=-lim, vmax=lim, base=10)
    image = ax.imshow(
        delta,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="none",
        extent=(1, 81, len(other) - 0.5, -0.5),
    )
    ax.set_yticks(range(len(other)), [label(k) for k in other])
    for i in range(len(other) - 1):
        ax.axhline(i + 0.5, color="white", lw=1.3)
    for a in (ax, top):
        a.set_xlim(1, 81)
        a.set_xticks([2, *range(10, 81, 10)])
    ax.axvline(21, color=INK, ls="--", lw=1.1)
    ax.set_xlabel(tr("物理时刻（秒）", "Time (s)"))
    ax.set_title(
        tr("基线减去当前方法的误差  × 1,000", "Baseline minus method score  × 1,000"), loc="left", pad=11
    )
    cax = fig.add_axes([0.911, 0.143, 0.012, 0.39])
    levels = np.array([-1, -0.1, -0.01, 0, 0.01, 0.1, 1]) * lim
    bar = fig.colorbar(image, cax=cax, ticks=levels)
    bar.ax.set_yticklabels([f"{x:.2g}" for x in levels])
    bar.ax.tick_params(labelsize=9)
    bar.outline.set_visible(False)
    finish(
        fig,
        folder,
        "frames",
        tr(
            "绿色表示改善，橙色表示变差。色标采用对称对数刻度。每列对应一个 2 秒时刻，按三个测试功率取均值。",
            "Green is better, orange worse. Symmetric log color scale. Each column averages all three test powers.",
        ),
    )


def validation(folder: Path, data: dict):
    rows = data["validation"]
    fig = plt.figure(figsize=(12.4, 7.6))
    header(
        fig,
        tr("验证误差和相同推进量下的表现", "Validation and the matched-budget comparison"),
        tr(
            "左图使用 19 MW 的完整 80 秒轨迹。右图固定推进 240 段，列出三个测试功率的平均误差。",
            "19 MW validation trajectories (left). Mean test score at 240 training segments (right).",
        ),
    )
    ax = fig.add_axes([0.096, 0.212, 0.408, 0.515])
    right = fig.add_axes([0.66, 0.212, 0.3, 0.515])
    for name in (k for k in order(data) if k.startswith("multi") or k.endswith("2")):
        selected = [r for r in rows if r["method"] == name]
        if not selected:
            continue
        style = {"2": "-", "4": "--", "8": ":"}[name[-1]]
        ax.plot(
            [r["update"] for r in selected],
            [r["score"] for r in selected],
            style,
            lw=2,
            color=COLORS[name[:-1]],
            marker="o",
            ms=4,
            label=label(name),
        )
    ax.set_title(tr("首轮六组每 20 次更新验证一次", "First six runs, every 20 updates"), loc="left", pad=15)
    ax.set_xticks(range(0, 121, 20))
    ax.set_xlabel(tr("Adam 更新次数", "Adam updates"))
    ax.set_ylabel(tr("验证误差", "Validation score"))
    ax.legend(loc="lower left", ncols=2, frameon=False, fontsize=9.5, borderaxespad=0)
    ax.grid(color=GRID, lw=0.65)
    right.set_title(tr("按累计推进量配对", "Matched training segments"), loc="left", pad=15)
    ordered = sorted(data["matched"], key=lambda r: -r["update"])
    pos = np.arange(len(ordered))
    right.set_yticks(
        pos, [label(r["method"]) + f"\n{r['update']} " + tr("次更新", "updates") for r in ordered]
    )
    scores = [r["score"] for r in ordered]
    bars = right.barh(pos, scores, 0.49, color=[COLORS[r["method"][:-1]] for r in ordered])
    right.set_xlim(0, max(scores) * 1.25)
    right.invert_yaxis()
    right.bar_label(bars, fmt="%.5f", padding=5, fontsize=10, color=INK)
    right.set_xlabel(tr("测试误差", "Test score"))
    right.grid(axis="x", color=GRID, lw=0.65)
    right.set_axisbelow(True)
    finish(
        fig,
        folder,
        "validation",
        tr(
            "相同推进量对照的更新次数与逐点样本数不同。额外保存的第 30 次权重不参与常规选模。",
            "Equal segment counts imply different updates and point-sample counts. Update 30 is outside standard selection.",
        ),
    )


def validation_by_length(folder: Path, data: dict):
    """Paired, within-K comparisons at all checkpoints. Never read held-out scores."""
    scores = {(r["method"], r["update"]): r["score"] for r in data["validation"]}
    if ("single8", 0) not in scores:
        return
    ticks = sorted({u for _, u in scores})
    fig = plt.figure(figsize=(12.4, 6.1))
    header(
        fig,
        tr("训练中各策略的 19 MW 验证表现", "19 MW validation during training"),
        tr(
            "相对同长度、同更新次数的单步重置，正值表示连续 80 秒的平均误差更低。",
            "Reduction vs. reset at the same window length and update. Positive means lower 80 s error.",
        ),
    )
    axes = []
    for i, k in enumerate((2, 4, 8)):
        ax = fig.add_axes([0.079 + 0.305 * i, 0.242, 0.268, 0.446])
        axes.append(ax)
        for mode, marker, style in (("multi", "o", "-"), ("equal", "s", "--"), ("scheduled", "^", ":")):
            ys = []
            for u in ticks:
                base, current = scores[f"single{k}", u], scores[f"{mode}{k}", u]
                ys.append(100 * (1 - current / base) if current is not None and base else np.nan)
            ax.plot(
                ticks, ys, color=COLORS[mode], marker=marker, ls=style, ms=5, lw=2.15, label=tr(*LABELS[mode])
            )
        ax.set_title(tr(f"{k} 步窗口（{2 * k} 秒）", f"{k} steps ({2 * k} s)"), loc="left", pad=12)
        ax.set_xticks(ticks)
        ax.set_xlabel(tr("Adam 更新次数", "Adam updates"))
        ax.axhline(0, lw=0.9, color=SUB, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.set_axisbelow(True)
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    marks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 3, 5, 10]).tick_values(min(lo, 0), hi)
    hi = marks[-1]
    for i, a in enumerate(axes):
        a.set_yticks([v for v in marks if lo <= v <= hi])
        a.set_ylim(lo, hi)
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        a.tick_params(labelleft=i == 0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncols=3,
        frameon=False,
    )
    finish(
        fig,
        folder,
        "validation_by_length",
        tr(
            "0 次更新为共同初值。每条曲线来自同一次训练，只有跑满 80 秒的轨迹才参与比较。",
            "Update zero is the shared initialization. Each curve represents one fit. Gaps indicate incomplete runs.",
        ),
    )


def draw(folder: Path, data: dict) -> None:
    with plt.rc_context(
        {
            "font.family": CHINESE or "DejaVu Sans",
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.labelcolor": SUB,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelpad": 9,
            "xtick.color": SUB,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "ytick.major.pad": 8,
            "font.size": 10.5,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3 if CHINESE else 42,
        }
    ):
        for fn in (overview, traces, validation, validation_by_length):
            fn(folder, data)
