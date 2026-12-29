# TORAX-QLKNN 多步训练

本目录在[原始发布版本](https://github.com/2023011182/TORAX-QLKNN/tree/ba04a2b6b1c6a5b0f3039e97444ea4a6ec11e4ac)上新增受控实验。原版源码、数据、清单和论文数字都保持原样。运行命令时请在仓库根目录，输出目录放在仓库外。原论文复现见[中文指南](../REPRODUCING.zh-CN.md)。

## 无 sudo 安装

使用 Linux 和 Python 3.13。下面的 `python3.13` 可换成已有个人环境中解释器的绝对路径。独立 venv 不继承它的第三方库。CUDA 12 示例只在已获分配的设备上运行。CPU 版把安装目标改为 `cpu`，训练、检查和预测的参数改为 `--backend cpu`。请保留 Python 断言。

```bash
umask 077
mkdir -p ../runtime ../logs ../runs ../cache ../tmp
python3.13 -IB -m venv ../runtime/venv
cat > ../activate.sh <<'ENV'
base="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export XDG_CACHE_HOME="$base/cache" PIP_CACHE_DIR="$base/cache/pip"
export JAX_COMPILATION_CACHE_DIR="$base/cache/jax" TMPDIR="$base/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
. "$base/runtime/venv/bin/activate"
ENV
. ../activate.sh
python tools/verify.py --release
python tools/setup_environment.py cuda12
python tools/reproduce.py --output ../runs/paper
python -m multistep archive ../runs/archived-pair
python tools/check_restarts.py ../runs/restarts.json
python examples/iter_rampup.py --output ../runs/smoke --check
python -m unittest discover -s tests -v
```

已有完整的依赖包缓存时，可在安装命令前设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS`，后者指向 wheel 目录。[安装器](../tools/setup_environment.py)始终使用归档锁文件。只从可信目录加载 Pickle 权重和重启记录。[隔离入口](runtime.py)在临时 TORAX 副本内应用原版接口补丁，重映射两处绝对路径，检查 x64、计算后端及核心库版本。

## 运行和恢复

```bash
. ../activate.sh
run="$(realpath ../runs)/paired-v1"
python -u -m multistep train "$run" --backend gpu
python -u -m multistep test "$run" --backend gpu
python -m multistep report "$run"
```

有 Slurm 时，可从仓库根目录用 `sbatch multistep/run.slurm "$run"` 一次提交训练、测试和纯 NumPy 审计。脚本默认申请一个 RTX 4090、6 个逻辑 CPU 和 40 GiB **主存**，可用 sbatch 选项覆盖。脚本从上一级读取个人的 `activate.sh`，日志写到上一级 `logs`。单独的 `report` 命令会再做一次审计并画图，本机只需 NumPy 和 Matplotlib。图中文字根据可用字体选择中文或英文。

打开报告目录内的 `index.html` 可离线对照任意两种方法。选择测试功率后拖动时间轴，查看逐帧误差、三种径向剖面和对应的 RMSE。曲线显示值保留 9 位小数，评分使用原始数据。模型 A 默认取 19 MW 验证最低的单模型，B 默认取两步纯多步，若两者相同则 B 取两步单步。

- `check` 执行训练前检查，支持用 `--only multi8` 等选项单独校准某条路径。正式 `train` 会补齐全部所需检查。
- 用 `train "$run" --stop-after 1` 可验证写盘。重跑相同的 `train "$run"` 从最近完整断点恢复。断点包含模型、Adam、更新序号、已完成的验证和历史、随机生成器状态、抽样表摘要与下一行位置。第 1 次和以后每 5 次写盘。已完成组跳过。更换数据、训练源码或环境时另开输出目录。
- 先完成首轮并归档。在 19 MW 结果与实测开销支持追加时，再给 `train`、`test` 和 `report` 分别加 `--extend`，或提交 `sbatch multistep/run.slurm "$run" --extend`。追加 6 组复用原选择和预测。分析追加组时注明测试工况此前已公开。
- 只复制 `runs/paired-v1` 到本机即可运行 `python -m multistep report /绝对路径/paired-v1`。需使用相同版本的代码及归档。训练过程中同步文件时排除临时的 `.physics-*` 目录，结束后再做完整校验。

## 固定协议

| 方法 | 2 步 | 4 步 | 8 步 | 每次更新推进段数 |
| --- | --- | --- | --- | --- |
| 单步重置 `single` | 首轮 | 追加 | 追加 | K |
| 纯多步 `multi` | 首轮 | 首轮 | 首轮 | K |
| 计划采样 `scheduled` | 首轮 | 追加 | 追加 | K |
| 等权损失 `equal` | 首轮 | 追加 | 追加 | 2K − 1 |
| 预测平均 `ensemble` | 离线 | 追加后离线 | 追加后离线 | 复用单步和纯多步预测 |

[协议](protocol.py)以绝对时刻为准，18、20、22 MW 训练，19 MW 选模，17、21、23 MW 测试。三种原生窗口分别有 117、111、99 个。主实验共用每个训练工况 0 到 64 秒的 33 个起点，最晚监督到 68、72、80 秒。每段固定推进 2 秒。窗口内各预测时刻平均，首帧排除。初值是第 975 次逐点微调的 `B.pkl`，8 个子网共 275,464 个 float64 参数。每组独立初始化 Adam，学习率 10⁻⁶，总梯度按全局范数 1 裁剪。随机种子 20261210，每组更新 120 次，逐点训练完全复用原 120 × 256 索引。局部辅助项为 0.0875 倍七通量平均损失加 0.0125 倍 gamma 损失。

[求解和反传](solver.py)通过 JAX scan 传递完整的状态与后处理量。计划采样每个中间点只抽一次，参考概率从 1 线性降到 0，独立种子 20261211。等权损失先计算自由演化，再计算参考重置路径的其余 K−1 段。共享首段的权重为 1/K，其余各段权重为 1/(2K)，局部损失仅加一次。预测平均先平均两组连续 80 秒的物理剖面，再从头计分。它需要两次推理。

[回归](regression.py)检查 117 个窗口、原生和显式权重接口，以及相同短窗的剖面、损失和梯度。[导数检查](checks.py)在训练工况上固定掩码和内部步序列，记录接受步长、内外迭代和错误标志。每个输运族至少两个扰动尺度要符号相同且相对误差低于 5%。求解分支变化单列。另检查极端掩码、等权梯度及恢复一致性。训练每段上限 16 个内部步，验证和测试上限 128，两档残差容差均为 10⁻⁵。

[训练](fit.py)只读取训练和验证数据。[锁定](selection.py)单独重算 19 MW 第 0、20、40、60、80、100、120 次的选择，只接纳完整 80 秒，最低分优先，同分取较早更新。[测试](evaluate.py)重放锁定验证后才读留出轨迹。另取纯多步 2、4、8 步的第 120、60、30 次和等权 2 步第 80 次作等推进量对照。额外的第 30 次不参与选模。

## 查看结果

[计算与审计](report.py)对 0.25 ≤ ρ < 0.90 的 16 个单元用体积加权，三项剖面误差用训练集标准差归一化后平方，再对物理量、40 个时刻、3 个功率等权平均。综合分越小越好。温度 RMSE 单位为 keV，密度为 10¹⁹ m⁻³。依论文口径，先按功率开方再平均三个 RMSE。前段指 2 到 20 秒，后段指 22 到 80 秒。归档参考来自数值模拟，单个种子、相邻时间点的差异不能代替独立重复。

| 位置 | 内容 |
| --- | --- |
| `binding.json`、`config.json`、`inputs.json`、`schedule.npz`、`rng.json` | 来源、训练配置、摘要、共享起点、批次和掩码 |
| `checks/`、`resources/` | 梯度、求解、恢复、编译、同步计时及进程显存采样 |
| `seed-20261210/<方法>/` | 候选权重、完整验证记录、训练历史、最新断点与选择 |
| `lock_first.json`、`lock_full.json` | 第一轮与追加后的权重锁定记录 |
| `predictions/` | 逐模型预测、剖面、参考、时刻、网格、内部步和输入绑定 |
| `report_first/`、`report_full/` | 逐功率、逐帧、分时误差、成本、等推进量、粗细网格敏感性、集成数组和图 |

每组显存是同一进程在该组运行区间内的采样峰值，包含缓存。检查阶段单列编译或缓存加载耗时。集成推理成本按两个模型串行运行的耗时相加。粗细参考只切换计分标签，保留相同权重、预测和训练尺度。

静态图均提供 PNG 和 PDF。用 `overview` 查看各组误差和分时降幅，`frames` 查看逐帧差异，`validation` 查看首轮六组与固定 240 段的预算对照。追加后，`validation_by_length` 给出 2、4、8 步各自相对同长度重置策略的验证误差降幅，配对使用同一更新次数。

## 独立的 CPU 求解与敏感性检查

在新预测全部完成并下载后，可用同一份锁文件建立 CPU 环境，逐段调用发布版 `train_joint.advance_to`。这条复算路径不使用新训练循环，不重新选权。

```bash
python -m multistep.replay "$run"
python -m multistep.replay "$run" --scheme half-step
python -m multistep.replay "$run" --scheme tighter
```

默认模式在三个测试功率上逐值比较 CPU 与主实验预测，沿用原始比较器的绝对容差 10⁻⁹ 和相对容差 10⁻⁷。`half-step` 把预测求解器的固定内部步长改成 1 秒，`tighter` 把两档残差容差收紧至 10⁻⁶。两种诊断均保持 2 秒评分间隔和原始细参考。它们与 `report` 中只改变参考标签的粗细对照分别输出。结果按设置写入 `cpu/<设置>/`。传入 `--extend` 可在不改动首轮文件的情况下补算追加模型。

`coverage.csv` 按实际抽样顺序统计三档窗口的监督时段和重置次数。`contributions.csv` 将成对分差分别拆成温度与密度三项贡献，以及前 20 秒和后 60 秒的贡献。两套贡献分别相加均应等于总分差。按功率计算物理量贡献时先平方各功率的 RMSE，再归一化并平均。逐帧胜负数仅作描述。

## 第二阶段的结构对照

在 12 个训练模型全部锁定后运行。只按 19 MW 验证最低分选择训练策略，若同分按推进段数和方法名确定。默认训练段上限为 16，和第一阶段一致，原 MLP 复用已完成的训练。更改上限后四组全部从 B 重训，测试时重新求解四个模型并逐值比对原 MLP 的预测。

```bash
parent=/path/to/paired-host
out=/path/to/structure-128
python -m multistep.architecture train "$parent" "$out" --train-cap 128
python -m multistep.architecture test "$parent" "$out"
python -m multistep.architecture summary "$parent" "$out"
```

也可以提交 `sbatch multistep/architecture.slurm "$parent" "$out" --train-cap 128`。结构实验与第一阶段使用并列的目录。各结构均复用 B 的 64 个参数张量，并继续更新所有原始层及新增层。

原设置下仅加 LayerNorm 的一次更新在 22 MW、44 秒起点遇到训练步数上限，50 到 52 秒这一段需要第 17 个内部步。训练会记录 `failure_007.json` 并拒绝该更新。上例将结构对照统一切换到每段最多 128 步，容差保持 10⁻⁵，仍按 2 秒目标推进。此时必须用新目录，四组均重做前向、导数、恢复和训练检查。第一阶段的 16 步训练及验证、测试的 128 步检查都保持独立。续跑时传入相同上限，评测和汇总自动读取已记录的上限。

- 仅加 LayerNorm 时，在 8 个子网的最后一个 tanh 隐藏层后做逐样本、跨 128 维特征的双精度归一化，ε 为 10⁻⁶，仿射缩放和偏移初始为 1 和 0。直接插入归一化会改变预训练网络的初始预测。
- 仅加残差时，从同一隐藏表示接一个 128 → 32 → 1 的修正分支。第一层用固定种子的 Glorot 均匀初始化和 tanh，输出层的权重、偏置均为零。修正量在反标准化前加到标量输出上。
- 两者同时使用时，原读出与残差分支共享归一化后的隐藏表示。所有结构都沿用原始输入缩放、非负裁剪及通量比重建。训练前对全部 6,653 条训练样本检查加入残差前后的 8 个通道完全一致，并比较初始 19 MW 轨迹。
- `interface.json` 记录初始函数差异，`validation.csv` 给出每次候选结果，`summary.csv` 比较选中更新、三个功率的完成情况、误差、训练耗时及显存。`by_power.csv` 和 `frames.csv` 分别记录各功率和完整轨迹的各帧误差。跨结构对照是从同一 B 出发的有限预算适配实验，不能推断重新预训练后的最优架构。

全部 12 条结构对照轨迹完成后，打开 `$out/index.html` 查看四种结构的剖面差异。将两个阶段的结果下载到本机后可用 CPU 按相同数值设置独立复算。每种设置的结果分别写入 `$out/cpu/<设置>/`，仅当三个功率均完整时汇总。以下检查不参与选模。

```bash
for scheme in nominal half-step tighter; do
    python -m multistep.replay_variants "$parent" "$out" --scheme "$scheme"
done
```

## 将已锁定的网络导出为 NumPy 权重

可在本机对照逐点输出，无需启动 TORAX。导出器只解析已校验快照的数值缓冲区，核对参数树摘要，再按原 3,247 个验证点复算辅助损失，与训练日志比较。所有导出文件放在独立目录。只完成首轮时去掉 `--extend` 和 `--structures`，只完成第一阶段时去掉 `--structures`。

```bash
export_dir=/path/to/portable
python -m multistep.export_points "$parent" "$export_dir" --extend --structures "$out"
python "$export_dir/point_model.py" "$export_dir/multi8.npz" \
    coursework/data/point_val.npz "$export_dir/validation-predictions.npz"
```

`B.npz` 是共同起点，`multi8.npz` 等对应各方法按 19 MW 选中的权重。导出结构对照时也会写出 `residual.npz`、`layernorm.npz` 和 `layernorm_residual.npz`。若重训了原 MLP，另存为 `mlp.npz`。模型包含 8 个子网的缩放、参数及结构信息。请保留随附的 QLKNN 许可和原始引用。

- 自备输入使用 `np.savez` 保存有限实数矩阵 `X` 和字符串数组 `feature_names`。列顺序为 `Zeff, Ati, Ate, An, q, smag, x, Ti_Te, logNustar`，最后一列是以 10 为底的对数。输入与归档同量纲，不要预先做网络标准化。
- 输出文件包含 `prediction` 和 `output_names`。8 列依次为 `qi_itg, qe_itg, pfe_itg, qe_tem, qi_tem, pfe_tem, qe_etg, gamma_max`，保留原版主通量截断和比值重建。该接口只计算局部输出。连续轨迹还需要 TORAX 的状态、后处理量和求解器。
- 正式预测完成后，可在新的导出目录给导出命令加 `--with-test`，补充报告 4,000 个独立逐点测试样本。仅在模型锁定后使用，不能据此更换权重。`points.csv` 中的通道 MSE 用训练尺度归一化，`loss` 为训练时已经乘 0.1 的辅助项。轨迹评分和逐点损失分开解释。
