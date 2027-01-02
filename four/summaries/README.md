# 复算六张汇总表

在仓库根目录运行 `python four/review.py`。这些表只保存汇总误差、配对编号与计数。它们可以核对论文式汇总和数值口径。要重新产生误差，需要用[运行指南](../README.md)中的剖面与权重。

| 文件 | 一行代表什么 |
| --- | --- |
| [validation.csv](validation.csv) | 一种采样、更新规则与检查点在 19 MW 的五顺序均值。6 × 7 × 7 共 294 行 |
| [training.csv](training.csv) | 第 120 次更新后的 42 种固定组合。复验为五顺序、三功率等权。末三项计数来自每行 600 次训练更新 |
| [sensitivity.csv](sensitivity.csv) | 一种训练顺序和一个复验功率下，A 等权与 D 加 PCGrad 的两项 Te 误差、六处有符号贡献和删帧结果 |
| [time_steps.csv](time_steps.csv) | 七个单文件权重、两种启动与四种后段上限。给出验证、三功率复验、基础网格复核和平均内迭代次数 |
| [cases.csv](cases.csv) | 四项整类留出分别截至第 4 或第 80 秒的两级评分。比较 OldOld 与 MixOld。两者使用相同的物理参考 |
| [calibration.csv](calibration.csv) | 128 步启动下的缩小修正，七份模型和四档步长。校正只用三个训练功率，和相邻功率直线比较 |

Ti 与 Te 用 keV，ne 用 10¹⁹ m⁻³。综合误差 `score` 为按训练尺度归一后的均方误差。采样 A、B、C、D、E、U 分别指共同起点、所有两步起点、末段加权、时间分层、训练误差优先和均匀有放回。后段的 `two`、`one`、`half`、`quarter` 分别指 2、1、0.5、0.25 秒上限，求解器仍可回退。

选模时先要求 19 MW 的 Te 与 ne 均不比第 120 次 A 等权差，再最小化同一验证功率的综合误差。推理与缩小修正的补充比较按验证 Te 排序，另报事后最低。原始复验功率使用次数较多。启动步长、参考网格和删帧诊断都没有新增独立样本。六处坐标是看过结果后标出的 20、22 秒和 ρ = 0.26、0.30、0.34。各行的 `marked_contribution` 是基准减候选方向的 Te 贡献，可为负。更多解释见[结果](../RESULTS.zh-CN.md)。

有组内材料时先核对压缩包清单，再将解压目录传入下列第一行，即可从组内表格重新生成并逐项比较。若要额外生成一份独立副本，用第二行并指定全新的目录。

```bash
python four/review.py --materials /path/to/materials
python four/review.py --materials /path/to/materials --export /path/to/new-directory
```

汇总依据 `run/selection/candidates.csv`、`run/evaluation/per_power.csv`、`run/results/gradients.csv` 与材料中 `results/` 下的 `endpoints/density.csv`、`spatial/individual.csv`、`single_clock_scores/groups.csv`、`tables/mean-transfer-physical.csv`、`later_calibration/groups.csv`。没有导出训练记录中的本机路径、版本标识或原始权重。
