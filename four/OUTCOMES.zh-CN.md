# 7_11 两步联合训练的独立复算包

在解压目录运行 `python audit_outcomes.py`。只需 Python 3.10 或更新版本及 NumPy。可另用 `sha256sum -c SHA256SUMS`。这里提供组内模拟结果与数值核对，未含求解器、优化器状态、训练权重或真实实验诊断。使用第 24 遍混合预热、每次展开两个 2 秒窗口、1/8 秒启动、其后 2 秒上限及原生回退。原始配置和四个方向的完整实现见[实验分支](https://github.com/Zzzaurak/TORAX-QLKNN/tree/experiments/qlknn-four/four)。

## 内容

- `geometry.npz` 的功率顺序为 19、17、21、23 MW。数组 `reference` 依次按功率、41 个时刻、25 个径向单元、Ti（keV）/ Te（keV）/ ne（m⁻³）索引。`rho`、`volume_m3` 为各功率的单元中心和体积。`scales` 是原三训练功率确定的三个归一化尺度。
- `validation.npz` 的 `prediction` 包括全部 1,470 条 19 MW 验证轨迹。6 种采样 × 7 种方法 × 7 个检查点 × 5 个训练顺序。对应 `validation.csv` 的 `index` 从 0 开始。由这张表单独完成选择。
- `evaluation.npz` 和 `evaluation.csv` 包含固定预算与验证选中配置，共 55 种配方及更新数的组合、5 个顺序、4 个功率。共 1,100 条。19 MW 用于复算，不进入三个测试功率均值。两阶段中的同一 19 MW 可能由不同的执行路径重新计算。
- `updates.csv` 是全部 25,200 次更新记录。每行给出采样、策略、顺序、训练功率、窗口起点、损失与梯度。在 A 中起点为 0 至 64 秒，在 B 中为 0 至 76 秒，D 使每个 10 秒分层恰有 30 次剖面监督。后缀 ie、in、en 依次代表 Ti 与 Te、Ti 与 ne、Te 与 ne。full 与 post 为投影前后余弦。adam_te 为实际下降方向与 Te 梯度的余弦，小于 −10⁻¹⁰ 时记为局部不利。仅在单个训练窗口计算。
- 每条预测及每个文件均可由清单追溯。CSV 中的 `source` 对应原工作目录里单次验证或预测元数据的摘要。单个数值文件均可通过 `numpy.load(path, allow_pickle=False)` 读取。

## 使用示例

```python
import csv
import numpy as np

with open("evaluation.csv", encoding="utf-8", newline="") as f:
    row = next(r for r in csv.DictReader(f)
               if r["sampler"] == "D" and r["strategy"] == "pcgrad"
               and int(r["update"]) == 120 and int(r["seed"]) == 20261210
               and int(r["power"]) == 21)
with np.load("evaluation.npz", allow_pickle=False) as z:
    te = z["prediction"][int(row["index"]), :, :, 1]
print(te.shape, row["te_keV"])
```

评分不计初态。在 0.25 ≤ ρ < 0.90 的 16 个单元上按体积计算均方误差，40 个评分时刻等权。各功率开方再平均，最后平均五个配对顺序。密度误差换算为 10¹⁹ m⁻³。综合指标是三个场按训练尺度归一化后均方误差的平均值。按 19 MW 上的平均 Te 和 ne 均不超过原 A 等权第 120 次这一约束，选择综合误差最低的一组。保存所有评价阵列以便更换指标重算。17、21、23 MW 已在此前实验中查看，五次结果体现优化的波动。此包不包含新增工况。
