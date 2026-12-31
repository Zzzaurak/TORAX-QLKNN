# 10 个 TORAX 与 QuaLiKiz 2.8.7 耦合工况

数值模拟研究数据，使用原项目的 ITER 电流爬升、原版 Fortran QuaLiKiz 2.8.7、TORAX 2.0.0 和组内 SBDF2 参考求解器。这个包供组内研究复核。它不包含求解器的 pickle 状态、可执行文件或重新启动需要的全部历史。没有使用真实诊断信号拟合这些剖面。

## 先检查质量

在解压目录运行 `python audit_dataset.py`，需要 Python 3.10 以上与 NumPy。可另用 `sha256sum -c SHA256SUMS` 检查所有配套文件。

- `manifest.json` 列出实际终点、训练与留出划分、来源记录及数组 SHA-256。18 秒版只提供开头部分，不含扩充训练集。80 秒版另含训练工况每个实际节点的逐点输入与标签。
- `quality.csv` 每行是一组相邻的 2 秒输出节点之间的检查。用两级独立积分中所有共同时间节点，分别计算 Ti、Te、ne 的全截面体积相对均方根差，分母为细网格的体积加权二范数，再取最大值。
- `pass_interval` 是本时段最大值严格小于 1%。`pass_to_here` 是从 0 秒到该终点始终小于 1%。某段通过不能消除历史上累积的差异。所有工况在 4 秒之前及 4 秒时均通过，至 18 秒均至少有一项超限。长轨迹用于敏感性分析，禁止据此把两个接近的模型排名当成已确定的物理事实。
- 在已存储的输入上，通量是该次 Fortran 调用的直接输出。即使轨迹对时间网格敏感，仍可在同一状态上比较局部预测。要另外检查求解器警告、重复调用及工况占比。

## 划分

| 目录 | 内容 | 使用范围 |
| --- | --- | --- |
| `training` | 变功率 wave、移动热源 location、加宽热源 width、初温 temperature、初始密度 density | 只在扩充训练阶段开放 |
| `control` | 原功率扫描中已有的 20 MW，用新网格重算 | 对照 |
| `held_out` | current 慢电流爬升、boundary 匹配规定密度、circular 圆形磁几何、jprofile 原几何下匹配初始化 | 整类留出，不训练、不调参、不选模 |

每个工况包含 L1 基础时间网格和 L2 细时间网格，分别从初态独立推进。80 秒版分别含 1,992 和 3,983 个状态。物理配置见[工况定义](https://github.com/Zzzaurak/TORAX-QLKNN/blob/experiments/qlknn-four/four/regimes.py)与[密度边界](https://github.com/Zzzaurak/TORAX-QLKNN/blob/experiments/qlknn-four/four/boundary.py)。两套积分在前 2 秒使用热与粒子稳定化系数 30、15，其后为 10、5。

## 读取轨迹

```python
from pathlib import Path
import numpy as np

case = Path("training/wave-L2.npz")
with np.load(case, allow_pickle=False) as v:
    index = v["indices"]
    times = v["t"][index]
    temperature = v["y"][index, :, 1]  # keV
    x = v["x"]
    flux = v["flux"]
    print(times, temperature.shape, x.shape, flux.shape)
```

- `t` 以秒计，`y` 为每个实际时间节点的 25 单元剖面，末轴依次为 Ti（keV）、Te（keV）、ne（m⁻³）。`rho` 为单元中心，`rho_face` 为 26 个面的位置，`volume` 为按时刻存储的单元体积。报告用 0.25 ≤ ρ < 0.90 的 16 个单元计算轨迹误差，不计初态。
- `x` 和 `flux` 仅对应 0、2、4、… 秒真实节点，使用 `rho_face[7:24]` 的 17 个面。输入列名见 `features`，与 7_11 的 10 维接口一致。`flux` 为主离子热、电子热、电子粒子三通量，按组内 gyro-Bohm 约定，顺序见 `channels`。`spectrum` 是每个节点对应的物理调用编号。`raw` 中比对使用的 QuaLiKiz 输入名见 `inputs`，不要直接当成网络特征。

## 读取逐点训练对

仅 80 秒版含 `training/flux`，文件名和相应轨迹一致。这里的 `x` 和 `y` 指每个内部节点、每个径向面的网络输入和三项通量标签。注意这里的 `y` 为通量，轨迹文件的 `y` 才是剖面。`anchors` 索引 2 秒节点，`weight` 为按真实时间间距计算的归一化梯形积分权重。一个时间网格内，各工况与各径向面另做等权处理。

五个工况两级共 507,875 行，包含同源网格和相邻时刻，不能看成同样数量的独立试验。不能在两张网格之间交换 X 和通量。新增数据与原 18、20、22 MW 训练集分开，保留 19 MW 验证。完整方法见[实验分支](https://github.com/Zzzaurak/TORAX-QLKNN/tree/experiments/qlknn-four/four)。
