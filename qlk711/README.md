# 在 TORAX 中微调 QLKNN_7_11

本分支在[原始发布版](https://github.com/2023011182/TORAX-QLKNN/tree/ba04a2b6b1c6a5b0f3039e97444ea4a6ec11e4ac)上复做[第一轮多步训练](../multistep/README.md)。本轮关注电子温度，同时保留离子温度、电子密度和原论文的综合误差。代码和实验约定在本目录，原论文、源码、权重和数据保持不变。

[本次结果与适用范围](RESULTS.zh-CN.md) · [实验协议](PROTOCOL.zh-CN.md) · [原始算例的物理设置](../coursework/qlk_reference/deliverables/19MW/README_zh.txt) · [选模与核验](catalog.py) · [评分](audit.py)

## 数据与物理量

- 18、20、22 MW 训练，19 MW 选模。17、21、23 MW 只在锁定后用于本轮测试。它们属于同一条 ITER 电流爬升算例的功率扫描，先前项目已在这三个功率上做过分析。所有参考均为 TORAX 与 QuaLiKiz 2.8.7 的数值解。
- 从 fusion_surrogates 0.4.8 随附的 `qlknn_7_11_v1` 开始。10 项输入及其顺序、8 项读出和分母由 [config.py](config.py) 和 [network.py](network.py) 检查。使用 5 个 133 单元共享 tanh 隐藏层，float64。关闭旋转和输入裁剪，碰撞率、ITG 电子热修正分别取 1，ETG 修正取 1/3。
- [dataset.py](dataset.py) 从细轨迹的所有已接收时刻重建输入，和同一状态的 3 个总通量按时间和网格面配对。训练主池为 17,777 个状态 × 17 个面，共 302,209 行。[coarse.py](coarse.py) 单独重建 8,890 个粗解状态 × 17 个面，共 151,130 行。粗、细解只有初态的谱重合。相邻时刻或同一状态的网格面彼此相关。
- [flux.py](flux.py) 将预测按 TORAX 的规则合成为主离子热、电子热和电子粒子通量。使用训练集的逐面尺度和真实时间梯形权重。数据没有七个分模态通量及增长率的独立标签。增长率读出在该配置下没有直接监督，新增训练不应直接用于旋转模型。
- 预测从 0 秒的状态和后处理量连续推进到 80 秒。每隔 2 秒评分，跳过初态。对 0.25 ≤ ρ < 0.90 的 16 个单元体积加权。主报告的 Te RMSE 先对每个功率的时空均方误差开方，再取三功率均值。主评分不覆盖磁轴，另见 [compare.py](compare.py) 的径向结果。
- 只从原发布清单或本次可信运行加载 Pickle 状态。核心库安装和输入检查复用原版，临时 TORAX 副本随进程退出清理。每个命令单开 Python 进程。原有 10D 的 B 权重和逐点样本仅在公共环境启动时核对摘要，不进入新训练目标。

## 预测已有权重

若已拿到本轮推荐包，按下方环境说明进入仓库根目录，设置 `JAX_PLATFORMS=cpu` 与 `JAX_ENABLE_X64=true`。将 `weights` 指向解压后包含 `resolved.qlknn` 的目录。可直接运行以下命令。

```bash
python -m qlk711.predict "$weights/resolved.qlknn" ../prediction-711 --scheme resolved --powers 17 21 23
```

本轮正式权重使用 `resolved`，仅在头 2 秒把内部尝试步长设为 0.125 秒。复做上轮默认步长时，使用 `main.qlknn` 配合 `--scheme main`。两种权重的训练和选择均不同。只核对结果包内的汇总表，在解压后的结果目录运行 `python recheck.py` 即可，依赖 NumPy。

完整权重包还支持按选择记录查找模型。在仓库根目录运行。使用 [原分支环境说明](../multistep/README.md#无-sudo-安装) 安装 Linux、Python 3.13 和原始锁定依赖，使用 `python tools/setup_environment.py cpu` 即可进行 CPU 预测。避免关闭 Python 断言。下面假定已解压权重包，其中 `models/`、`manifest.json`、`point.py` 位于 `$weights`。

```bash
. ../activate.sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
weights="$(realpath ../portable)"
model=$(python - "$weights" <<'PY'
from pathlib import Path
import hashlib, json, sys
root = Path(sys.argv[1])
index = json.loads((root/"manifest.json").read_text())
selected = index["weights"][index["names"]["resolved.guarded"]]
path = root/selected["native"]
assert hashlib.sha256(path.read_bytes()).hexdigest() == selected["native_sha256"]
print(path)
PY
)
python -m qlk711.predict "$model" ../prediction-711 --scheme resolved --powers 17 21 23
```

`predict` 使用原版 TORAX 的 `model_path` 读入普通 MLP 的 `.qlknn`，在每个 2 秒目标处限制剩余步长。启动段取值由求解器配置给出，保存在 `setup.json` 中。`profiles_*.npz` 存放完整精度剖面，`profiles_*.json` 中的 `accepted_dt_s` 为各区间实际步长。若使用主实验的权重，请同时改用 `selected.guarded` 和 `--scheme main`。带 LayerNorm 或残差的模型需要 [函数式接口](physics.py) 进行全程推理。

所有结构都可把上例的 `selected["native"]` 和 `selected["native_sha256"]` 改为 `selected["file"]` 和 `selected["sha256"]`。此时 `predict` 自动读取导出包里的数值型 NPZ，并在临时 TORAX 副本内调用函数式接口。训练目录的原始快照不含完整缩放数据，须先运行 `qlk711.export`。

若只需局部通量，用权重包里的 `point.py` 运行 `python point.py <权重.npz> example.npz out.npz`。只需 NumPy，不会推进输运方程。文件中 `X` 为 N × 10 的原生特征，`features` 须与 [point.py](point.py) 一致。输出中的 `flux` 是空间平滑前的三通道 gyro-Bohm 总通量，`modes` 是模型推算的八项输出。

## 完整复现实验

使用有权限的 Slurm 分区以及个人虚拟环境。仓库上层准备好 `activate.sh`、`logs`、`runs` 和 `cache`，GPU 版执行 `python tools/setup_environment.py cuda12`。默认每个 GPU 作业用一张 RTX 4090，6 个逻辑 CPU，32 GiB 主存，6 小时上限。两种 CPU 作业独立运行。资源配置可以用 sbatch 参数覆盖。以下命令用 `--wait` 串行展示依赖关系，运行目录要放在仓库外，勿指向已有的其他实验。

```bash
set -e
umask 077
. ../activate.sh
mkdir -p ../logs ../runs
run="$(realpath ../runs)/study-711"
python tools/verify.py --release
JAX_PLATFORMS=cpu python -m unittest discover -s tests
sbatch --wait qlk711/prepare.slurm "$run/data"
sbatch --wait qlk711/run.slurm warm "$run"
sbatch --wait qlk711/prepare.slurm --coarse "$run"
sbatch --wait qlk711/ablate.slurm "$run"
sbatch --wait qlk711/run.slurm fit "$run" matrix --cap 32
sbatch --wait --time=02:30:00 --mem=20G qlk711/prepare.slurm --origins "$run"
sbatch --wait qlk711/run.slurm fit "$run" structures --cap 32
sbatch --wait qlk711/run.slurm study "$run" focus --cap 32
for seed in 20261311 20261412
do
  sbatch --wait qlk711/run.slurm study "$run" repeat --seed "$seed" --cap 32
done
sbatch --wait qlk711/run.slurm startup "$run" --cap 32
sbatch --wait qlk711/run.slurm longfit "$run"
for seed in 20261210 20261311 20261412
do
  sbatch --wait qlk711/run.slurm resolved "$run" --seed "$seed" --cap 32
done
JAX_PLATFORMS=cpu python -m qlk711.catalog "$run"
for scheme in main startup resolved sharper one half quarter fine tight
do
  sbatch --wait qlk711/run.slurm evaluate "$run" --scheme "$scheme"
  python -m qlk711.audit "$run" --scheme "$scheme"
done
sbatch --wait qlk711/prepare.slurm "$run/data" --test-only
```

需要缩小试跑时，先完成数据准备和逐点预热，再用 `fit "$run" matrix --cap 32 --first-only --stop 1` 核对首组断点。保持同一份输入、代码、运行环境和训练上限，再次执行完整命令即可续跑。每组记录梯度检查、采样表、逐次求解日志、恢复测试、验证快照及选择依据。主训练在第 1 次和以后每 5 次保存。只接受完整成功的时间段。若训练上限不足，保留失败目录并在新目录统一重跑该实验组。

### 选择规则

| 运行设置 | 内部尝试步长 | 代表权重 |
| --- | --- | --- |
| main | 全程 2 秒 | selected.guarded |
| startup | 前 2 秒为 0.5 秒，随后 2 秒 | startup.guarded |
| resolved | 前 2 秒为 0.125 秒，随后 2 秒 | resolved.guarded |
| sharper、one、half、quarter、fine、tight | 前 2 秒为 0.0625 秒、全程 1、0.5、0.25、0.125 秒或收紧容差 | 只评估已选权重 |

`guarded` 在相应逐点起点的 19 MW 综合误差上限内选电子温度 RMSE 最小的权重。`te` 只按该温度指标选，`total` 按原综合误差选。`warm.A` 为官方 7_11，`warm.B` 为按主实验验证综合误差选出的逐点模型。各子实验的选择在 `catalog.json` 中可追踪。测试记录按完全相同的权重摘要去重。各实验保留所有 19 MW 常规候选，三个功率均完成后才计入测试均值。额外两份训练顺序共享逐点初始化，不能当作独立场景。

## 导出与独立复核

将服务器上的 `$run` 同步到有 CPU 环境的机器即可复算。读取旧 8 步残差模型时，`prior` 指上一轮可信的 `structure-128` 目录。不提供该目录时可删除下列各处的 `--prior "$prior"`，仍能复算原版两步模型。

```bash
. ../activate.sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
prior="$(realpath ../runs/structure-128)"
review="$(realpath ../runs)/review-711"
python -m qlk711.export "$run" "$review/portable"
python -m qlk711.flux_audit "$run" "$review/portable" "$review/flux"
for scheme in main startup resolved
do
  python -m qlk711.recheck "$run" "$review/cpu" --scheme "$scheme"
  python -m qlk711.recheck "$run" "$review/cpu" --engine stock --scheme "$scheme"
done
for source in resolution grids
do
  for scheme in main startup
  do
    python -m qlk711.recheck "$run" "$review/$source" --engine resolution --resolution "$run/$source" --scheme "$scheme"
  done
done
python -m qlk711.legacy_replay "$review/legacy" --prior "$prior" --test-root "$run" --schemes main startup resolved sharper one half quarter fine tight
python -m qlk711.compare "$run" "$review/comparison" --prior "$prior" --legacy-replays "$review/legacy"
python -m qlk711.inspector "$run" "$review/index.html" --prior "$prior" --legacy-replays "$review/legacy"
python -m qlk711.inspector "$run" "$review/validation.html" --validation
```

- `recheck` 在独立进程里通过发布版的 `train_joint.advance_to` 重放所有不同的入选网络，或使用原装 TORAX 单步循环读回代表模型。以相对容差 10⁻⁷ 和绝对容差 10⁻⁹ 比较所有剖面值，另列分支步序。
- `audit`、`compare`、`flux_audit` 及生成测试浏览页只需 NumPy 和代码、已归档的实验文件。逐点导出、候选重审和训练命令需训练依赖。绘图和评分保留不同精度，评分始终用原数组，浏览器显示用副本。
- `compare` 给出主评分外的磁轴、内区、径向及峰值误差，并按训练方法列出三个种子的均值、样本标准差和逐种子配对差。正的 gain 表示误差下降。首帧和其他时刻相加得到的是均方误差差值，不能直接相加解释 RMSE。
- 本分支不跟踪运行目录。某些源文件受原发布版的 Git 白名单限制，提交新增文件时仅对审阅过的具体路径使用 `git add -f`，以免把运行数据或凭据带入版本库。

### 旧基模、同标签的额外对照

固定四组逐点配方，在 `ablate.slurm` 之后生成 10D 输入，用两种模型各自的原生特征，保留相同物理状态和标签。额外结果不参与 7_11 选模。

```bash
sbatch --wait qlk711/prepare.slurm --features10 "$run"
sbatch --wait qlk711/run.slurm control10 "$run" fit
sbatch --wait qlk711/prepare.slurm --control10 "$run" validation
# 完成 7_11 longfit 及主测试后
sbatch --wait qlk711/prepare.slurm --control10 "$run" test
```

分组键表示对应的 7_11 配方。10D 结果在 `control10/{validation,test}/by_power.csv`，所有模型都保留独立权重和完整步序。10D 是原系列名称，接口有 9 项输入。

## 留出结果可见后追加的复验

单独运行 `sbatch --wait qlk711/run.slurm followup "$run"`。这一节必须在细启动的正式预测和两次重复训练均已完成后执行。它回答一个事后问题，不能用来改变主选模结论。

初次测试中，细启动两种温度强化策略值得检查对随机顺序的敏感性。因此对两步和八步各用两份已生成的备用训练顺序再训练，保持相同逐点权重、初始化、批次和优化器。独立报告原首种子综合选模时的更新数、各自 19 MW 综合误差选模和各自 19 MW 温度选模。固定次数为两步第 60 次、八步第 100 次。该附加对照只适用于这一份已完成的选择清单。输出全部写到 `post_test`，程序最后检查原始权重目录和选择摘要不变。三个功率仍然是已看过的场景，不构成新留出集。

### 延长预热与统一更新次数的探索实验

这部分在第一批测试结果已知后设计。只读原来的数据、逐点断点、训练顺序和清单，不改写原结果。追加的候选、锁定依据与预测都保存在 `extended` 中。先完成原实验的 `longfit`、三次 `resolved`、`catalog` 和测试。与原设置保持同一个 Python 环境。

```bash
sbatch --wait qlk711/run.slurm anneal "$run"
sbatch --wait qlk711/run.slurm refine "$run" fit
sbatch --wait qlk711/run.slurm refine "$run" test
```

1. 取原先三个通量等权的两个第 24 遍断点。一个只用细解，一个对细解和独立粗解的损失各赋一半权重。恢复各自的 Adam 一阶和二阶矩，继续至第 192 遍。两组每遍共享细解行顺序。学习率从第 25 遍的 3×10⁻⁵ 按余弦降到 10⁻⁶。逐次更新权重的指数移动平均，保留比例 0.999，初值为该组第 24 遍权重。
2. 第 24 遍保留原权重，随后在第 36、48、72、96、144、192 遍分别保存实际参数和移动平均。每个数据流另以本流第 24 遍综合误差为上限选 19 MW 温度误差最低的逐点权重。全体 26 份候选的联合训练起点以原混合组第 24 遍综合误差为上限，按 19 MW 电子温度 RMSE 选择。另保留两个第 192 遍移动平均的同预算对照。
3. 所有后续组都使用细启动 `resolved`。纯多步的四种训练为常规 2 步、学习率 3×10⁻⁶ 的强化 2 步与 8 步，以及学习率 10⁻⁵ 的强化 8 步。强化组取 Te 相对权重 4 并偏向起始窗口 24 次。三种顺序分别复用原来的采样表，训练 120 次，在第 0 次和每 20 次做验证。候选必须在同一方法、同一更新次数下三份 19 MW 验证都完整且各自综合误差不超过原混合组第 24 遍上限。选择三个顺序平均温度误差最低的组合。
4. 锁定每组入选的三个模型和全体入选组合的参数算术平均。后者仅作附加对照，不用来重选。单独执行 `test`，先重放每份入选参数的 19 MW 成绩，再从初态预测 17、21、23 MW。主要比较量是三个顺序各自三功率 Te 均值的平均值。测试场景与前面相同，结果只能作为后续独立场景验证的依据。

### 一起查看正式结果和事后复验

完成全部对照和追加实验后，可用 NumPy 从原始输出生成一个离线对照页。

```bash
python -m qlk711.supplement "$run" "$review/index.html" --prior "$prior" --legacy-replays "$review/legacy"
```

这个版本默认将细启动的已选权重与相同数值设置下的上一轮残差权重进行对照。主实验与细启动还列出四份同标签 10D 模型及功率线性预测。后者在每个网格单元和时刻上对两条相邻训练剖面做线性插值或外推，不运行 TORAX。它适用于本次只改变功率的对照。

“事后复验”单列看过测试后追加的权重，统一使用细启动。甲默认是追加实验里按三个顺序平均的 19 MW 温度误差选出的组合，展示其中第一份训练顺序。乙为细启动正式入选权重。可在地址后添加 `#main`、`#resolved` 或 `#explore` 直接切换。无需这些补充实验时，仍可使用上面的 `qlk711.inspector`。

### 80 秒的完整反向传播

本项在上述实验之后提出，属于探索。保持细启动两步方案的权重作为第 0 次对照。仅将前 2 秒的内部尝试步长固定为 0.03125 秒，后续仍为 2 秒。以此为统一设置，比较只改积分和全程联合训练的增量。输出目录与前述原始清单分开。

```bash
extra="$(realpath ../runs)/horizon-711"
sbatch --wait qlk711/run.slurm horizon fit "$run" "$extra"
sbatch --wait qlk711/run.slurm horizon test "$run" "$extra"
```

每次更新独立从 0 秒推进训练功率 18、20、22 MW 至 80 秒。整个计算图保留 40 个连续目标之间的梯度，不用真实状态重置。Te、Ti、nₑ 的归一化平方误差权重为 4∶1∶1。先平均三个功率的梯度，再加入权重为 0.1 的全部 302,209 行训练细解通量梯度。分块计算保持原有时间权重与样本量。使用重置的 Adam，范数裁剪阈值 1，学习率由 4×10⁻⁶ 余弦下降至 5×10⁻⁷。训练共 60 次更新，在第 0 次和每 5 次用 19 MW 验证。只有综合误差不超过当前步长下第 0 次的完整结果才能入选，按验证 Te、综合误差和更新次数依次择小。

首次运行会在训练功率上对连续轨迹损失做中心差分，保留求解器迭代、步长、梯度和优化器重启检查。训练结束时锁定第 0 次、入选和末次权重，另行执行测试。测试还会在原先的 0.125 秒和 0.0625 秒启动设置下交叉复算，不能回填正式选模。

在原环境中导出单独的原生模型和数值型 NPZ，再复算 19、17、21、23 MW。已取得导出包时，将 `weights` 设为包内包含 horizon.qlknn 的目录，略过导出命令即可。源目录和输出目录应分开。

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
weights="$(realpath ../runs)/whole-model"
python -m qlk711.horizon_export "$run" "$extra" "$weights"
python -m qlk711.horizon native "$weights/horizon.qlknn" ../native-horizon
python -m qlk711.supplement "$run" "$review/index.html" --prior "$prior" --legacy-replays "$review/legacy" --horizon "$extra"
```

若还需复算预定末次权重，另行执行以下命令。它会写到同一目录下的 `terminal.qlknn`、`terminal.npz` 和 `terminal.json`，保留原来的 19 MW 选择结果。默认导出的入选权重始终为 `horizon.qlknn`，`model.json` 与 `terminal.json` 分别记录其角色及是否入选。

```bash
python -m qlk711.horizon_export "$run" "$extra" "$weights" --terminal
python -m qlk711.horizon native "$weights/terminal.qlknn" ../native-terminal
```

上面的 `qlk711.supplement` 命令会在离线页加入单独的“整轨迹复验”分组。主训练与短窗口实验仍按原先 19 MW 结果展示。若使用完整研究归档，还可在该命令追加 `--review "$review"`，同时查看同启动步长的旧 10D 和八步探索对照。这一选项需要归档中的 `review/horizon`、`review/launch` 和 `review/legacy` 原始数组。
