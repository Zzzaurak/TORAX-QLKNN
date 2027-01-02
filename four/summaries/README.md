# 复算公开汇总表

## 主实验与六张基础表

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

## 追加复验

运行 `python four/review_extensions.py`。同样可以附加 `--materials /path/to/materials` 检查组内汇总，另加 `--export` 和新的目录导出。温度误差单位为 keV，密度误差为 10¹⁹ m⁻³。

| 文件 | 口径 |
| --- | --- |
| [deployment.csv](deployment.csv) | 42 个终点组合在三套步长与两档参考上的五顺序均值。regular 为 1/8 秒和 2 秒。quarter、half 先用 1/64 秒，后段为 0.25、0.5 秒。val 列只用 19 MW |
| [circular.csv](circular.csv) | 圆截面三项追加研究。origin 是未更新起点，members 是五成员评分的均值，average 是先平均参数再推进。restart 给定 22 秒状态，displaced 移位热源，repeat 原三功率。free 和 late 分别是自由推进的 40 个和后 30 个输出。penalty 研究中 full、late 后的数字是旧输入相对权重 |
| [joint_clocks.csv](joint_clocks.csv) | 同一功率五顺序的 A 等权和 D 分层加 PCGrad。free 各自回退，shared 共用实际时刻。gain 为 A 减 D，events 为 20、22 秒的贡献，omit 为删掉两帧重算 |
| [flux_repeats.csv](flux_repeats.csv) | 前三行是倒序通量复算，末四行是相同九份输入的配对比较，四组复用了同一批调用 |
| [coverage.csv](coverage.csv) | 九个输入的七种调用与原七功率 287 次通量复验。measured 为保存了逐项计数的调用数，未保存时漏算和重复列留空。末三列是分通道的最大相对二范数差。powers 中 portable、reset 均相对原轨迹，pair 相对前次复算 |
| [intervention.csv](intervention.csv) | 对 144 条固定预测，原参考、原通量回放和每两秒替换抽样通量三种计分。delta_te 是替换后减回放，largest 为组内单条的最大绝对改变量 |
| [heating.csv](heating.csv) | 从同一物理状态沿两套加热历程推进。对照为 OldOld，候选为 late256_avg。rms 是两路终点合计误差，response 是升降之差的误差。primary 标出事先指定的主比较，mesh_pass 为两路网格检验是否均通过 |

这些工况来自模拟，使用相同的起点、时间和网格会产生关联。圆截面的全程参考和升降响应须保留时间网格敏感性。
