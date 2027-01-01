# 单模型与扩充训练的逐时误差复查

组内研究数据。使用同一基模 QLKNN 7_11、组内 TORAX 与 QuaLiKiz 2.8.7 参考。包内不含可执行求解器、模型文件或完整状态。只保存 0.25 ≤ ρ < 0.90 的 16 个评分单元，不适合重启仿真。全部为数值模拟，不能代替实验诊断。

在解压目录运行下面两条命令。复查只需 Python 3.11 以上与 NumPy，无需 JAX、GPU、编译器或网络。程序一次只保留一份参考与一条预测。

```bash
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python audit_series.py
```

## 内容

| 目录 | 轨迹数 | 范围 |
| --- | ---: | --- |
| native | 48 | 四个原生文件 × 四个功率 × 三种启动上限 |
| expanded | 360 | 六种训练方式 × 五个顺序 × 四个功率 × 三套积分设置 |
| physical | 120 | 十个物理工况 × 四个实际模型 × 三种启动上限 |
| reference | 24 | 四个功率的原细参考，以及十个物理工况各两种网格 |

`scores.csv` 每行指向一个预测文件和一个参考文件。物理组每条预测对照两档网格，各算前 4 秒和完整 80 秒。完整包总计 528 条预测、888 种评分组合。每组评分分别含 Ti、Te、ne 的 RMSE。若有内部预测节点，也给出按真实时间积分的 Te。输出末帧均为 80 秒。

- `native` 和 `physical` 的模型用 `reference0` 和 `primary0` 表示 A 等权、D 加 PCGrad 的第一个顺序，用 `avgA`、`avgD` 表示五份对应网络的参数平均。四个模型分别对应 `weights/reference-20261210.qlknn`、`weights/primary.qlknn`、`averages/reference-average.qlknn`、`averages/primary-average.qlknn`。前者直接在原版 TORAX 中加载，后者在每个物理工况使用对应网络参数。只从各自的物理初态启动。
- `expanded` 均为 D 分层、等权更新。模型名第一项 None、Old、Mix 表示不再继续逐点预热、用旧通量继续预热、混合通量继续预热。第二项 Old、Mix 表示轨迹训练沿用原功率或替换一半窗口。末位 0 至 4 对应种子 20261210 加 101 的 0 至 4 倍。见 `research-models/transfer`。
- `steps` 是前两秒名义步数。16 对应 1/8 秒上限，其后 2 秒。这组只存有 2 秒节点，不计算时间积分 Te。64、128、256 对应 1/32、1/64、1/128 秒上限，其后 1 秒。求解器允许回退。
- 原功率组的 `level=2` 指旧细参考。物理组 `level=1`、`level=2` 使用新网格，不能与前者交换。第 2 和第 4 秒只覆盖启动段。十个工况共同通过的 1% 检查只到第 4 秒。更长时段用于敏感性分析，请结合 `qualikiz-80s/quality.csv`。

## 自己检查一条预测

```python
import csv
import numpy as np

with open("scores.csv", encoding="utf-8") as f:
    r = next(row for row in csv.DictReader(f)
             if row["study"] == "native" and row["case"] == "23"
             and row["model"] == "avgA" and row["steps"] == "128")
with np.load(r["prediction"], allow_pickle=False) as p:
    t, te = p["t"], p["y"][:, :, 1]
with np.load(r["reference"], allow_pickle=False) as q:
    print(t.shape, te.shape, q["rho"], r["te"])
```

`t` 的单位是秒，`y` 的末轴为 Ti（keV）、Te（keV）、ne（10¹⁹ m⁻³）。**本复查包的密度已除以 10¹⁹**。参考文件另有 `rho` 和逐时归一化体积权重 `weight`。常规 RMSE 不计初态，按每 2 秒实际接受节点的空间均方误差等权平均再开方。按真时间积分的 Te 将实际预测剖面线性插值到参考时刻，在每个参考时刻计算空间均方误差，然后用时间梯形积分，除以时长后开方。插值影响在稀疏步长下可能较大。复验均值先按单条轨迹独立开方，再等权平均 17、21、23 MW 和同方案各训练顺序。19 MW 单列。
