# QLKNN 7_11 四项复验

[汇总结果与单模型建议](RESULTS.zh-CN.md)给出四个方向的对照、逐功率结果和适用范围。若只需核对主要结论，在仓库根目录运行 `python four/review.py`。再用 `python four/review_extensions.py` 检查部署和参考差异。两条命令只需要 Python 标准库和[公开汇总表](summaries/README.md)。

研究对象是模拟轨迹。主实验设计见[实验约定](PROTOCOL.zh-CN.md)，[数值与扩充设计](EXTENSION.zh-CN.md)和[参数位移实验](POST_ADAM.zh-CN.md)说明后续补充的对照。所有脚本从代码仓库根目录以模块形式执行。前一轮的输入及其重建步骤见[7_11 实验](../qlk711/README.md)。运行产物放在仓库之外。下例用新目录，避免覆盖已有实验。

投影后仍然出现的训练窗损失上升另用[实际求解器路径重放](STEP_PATHS.zh-CN.md)检查。该检查使用训练集的参数快照、窗口和辅助批次。

对选定的 53 个训练起点进一步做[共同时间网格干预](UPDATE_MESH.zh-CN.md)。在每个起点重新恢复更新前的参数、投影提案和等长对照，保持这三个参数点不动，只改变求解器是否同步回退以及内部步长上限。

使用[训练功率偏差校正输出剖面](PROFILE_OFFSET.zh-CN.md)的对照在原生模型推理完成后单独计算，报告中与求解器自身误差分列。

## 环境和数据

[数据核对与公开库比较](DATA.zh-CN.md)区分了原项目 10D 近邻样本、7_11 初始化和 2.8.7 耦合轨迹，列出旧数据的温度梯度覆盖范围。

沿用 Linux x86_64、Python 3.13、TORAX 2.0.0 和 fusion_surrogates 0.4.8 的训练环境。主实验使用单卡 RTX 4090 和 CPU 分批运行。补充的固定步长复验还使用了笔记本 RTX 4060。版本由 `multistep.runtime` 对照归档锁文件检查。训练运行时只改临时复制的 TORAX 包。原生时间步实验在独立进程读入未经修改的 TORAX。NumPy 复核和训练均启用 Python 断言，训练及推理启用 JAX 双精度。

```bash
set -e
umask 077
. ../activate.sh
mkdir -p ../logs
p="$TQ_ROOT/runs/qlk711"
f="$TQ_ROOT/runs/new-four"
model="$TQ_ROOT/results/qlk711/recommended/resolved.qlknn"
mkdir -p "$f"
export TQ_MPI_PREFIX="$f/env"
python tools/verify.py --release
JAX_PLATFORMS=cpu python -m unittest discover -s tests
```

需要前一轮的 `data`、`coarse`、`longfit`、`resolved`、前两个追加顺序的 `resolved_<种子>`，以及事后事件分析用的 `test/resolved`。主实验起点由 `paired_q1_e24.npz` 的 SHA-256 唯一指定，只读旧目录。所有 pickle 均须是仓库校验过的原始文件或自己生成的状态。不要加载来源不明的状态。计算集群上用 `sbatch` 提交耗时作业。

共享机器上每次提交前检查当前分配、排队和显卡占用。下面的命令展示依赖关系，一次只运行已确认有余量的一组。当前实验在 256 个逻辑核上多数批次控制在 80 核以内。补充复验按实际空闲资源调整，其他作业已用 96 个逻辑核时，本项目最多分配 104 个，并至少保留 56 个空闲。统计要包括在其他工作目录提交的同项目任务。显卡有人用或等候时暂缓提交，单卡分批串行运行。可随时用 `scontrol listpids 作业号` 配合 `taskset -pc 进程号` 核对实际子进程的亲和性。

```bash
sinfo -h -o '%C'
squeue -h -o '%j %T %C %b'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv
```

## 窗口、任务梯度与选模

```bash
run_torax_gpu() { sbatch --wait --time=00:37:00 --gres=gpu:rtx4090:1 four/job.slurm gpu "$@"; }
run_torax_cpu() { sbatch --wait four/job.slurm cpu "$@"; }
run_torax_gpu python -m four.pilot "$p" "$f/pilot"
run_torax_cpu python -m four.pilot "$p" "$f/pilot-cpu" --backend cpu
run_torax_cpu python -m four.audit "$f/pilot" "$f/checks" --replica "$f/pilot-cpu"
# 示范一个短批次。六组采样、五个顺序均完成后再执行 freeze。
seed=20261210
run_torax_gpu python -m four.train "$p" "$f" --seed "$seed" --sampler A
run_torax_cpu python -m four.freeze "$f" --check-state
run_torax_gpu python -m four.evaluate "$f" --backend gpu --max-new 48
run_torax_cpu python -m four.evidence "$f" "$f/results"
run_torax_cpu python -m four.sensitivity "$f" "$f/robustness"
```

训练按顺序 `20261210 20261311 20261412 20261513 20261614` 与采样 `A B C D E U` 的组合分批执行，单批次可再用 `--strategy` 细分。用相同参数续跑评测，直到 `evaluation/done.json` 写入再进行后续分析。

`train` 会校验前三个旧顺序。每个顺序跑 42 组，每组 120 次参数更新。只试跑时可以限定 `--sampler A --strategy mean --stop 1`，随后用相同配置继续。第 1 步和此后每 10 步写入一次优化器及抽样状态，首顺序 A 会比较续跑和直跑的下一步。不同主实验训练作业共用一把目录锁，请串行执行。验证选择在全部数据通过校验后写入 `selection/lock.json`。评测以完整功率为单位，失败的轨迹不按部分时长评分。

```bash
# 每个顺序先做 A B C，下一批再做 D E U。全部完成后执行 adam_test。
run_torax_gpu python -m four.adam_control "$p" "$f" --seed "$seed" --sampler A B C
run_torax_gpu python -m four.adam_test "$f" --backend gpu
```

如在最后一个顺序中途需要让出显卡，参考[同顺序 CPU 复算](ADAM_DEVICE.zh-CN.md)。以上补充实验独立保存，只有逐步等长对照读入投影组的位移长度。两组都使用主实验等权组真实取到的训练窗口。各组已保存的完整结果会在重启时核验并跳过。

## 启动过程与时间积分

```bash
run_torax_cpu python -m four.steps "$model" "$f/steps" validation
run_torax_cpu python -m four.steps "$model" "$f/steps" test --all-test
run_torax_cpu python -m four.efficiency "$f/steps" "$f/timing"
run_torax_cpu python -m four.event "$p" "$f/event"
run_torax_cpu python -m four.onset "$model" "$f/onset"
```

`--all-test` 评估所有预先定义的阈值，便于分析灵敏度。验证选择存放在 `validation/choices.csv`。记录文件中 `calls` 每行依次是起止时间、步长上限、内外层迭代次数和路径角色。角色 0 为主尝试，1 为两半步路径。`attempts` 每行依次是起点、上限、实际整步、三个无量纲变化量或误差估计、接受标记、调用数和接受的子步数。`internal_t` 和 `internal_state` 只包含接受的状态。`targets` 直接索引 41 个共同节点。细轨迹另用接受状态做分段线性插值，再按真实时间积分。两台机器的拒步路径可能不同，可在 `four.efficiency` 中用 `--replica` 比较。

逐点预热的配对控制需先导出相同起点。然后对 `paired-warm.qlknn` 用独立目录重复前三条命令。

```bash
JAX_PLATFORMS=cpu python - "$p" "$f" <<'PY'
import sys
from pathlib import Path
from four.scenario import archived
from qlk711.stock import export_plain
export_plain(*archived(Path(sys.argv[1]))["warm"], Path(sys.argv[2])/"paired-warm.qlknn")
PY
```

## 按时间拆分 RMSE 差值

主实验完成时可用 `python -m four.outcomes "$f" "$f/outcomes"` 导出[独立复算包](OUTCOMES.zh-CN.md)。运行 `python "$f/outcomes/audit_outcomes.py"`，仅需 NumPy 就能重算全部 19 MW 验证分数、选择与后续复验结果。该程序要求主实验每项均成功完成，遇到失败即停止。含组内模拟输入与预测的数值文件请保留在单独目录。

补充核对使用 `python -m four.contributions "$f" "$f/contributions"`。它复读正式评估的完整轨迹。每个功率、每个训练顺序和每个物理量分别算 40 帧的 RMSE。若两种方法的逐帧体积加权均方误差是 a 和 b，全程误差是 A 和 B，则单帧对 A − B 的贡献为 (a − b) / [40 (A + B)]。两边都完美时贡献为零。每条轨迹的贡献加和后等于其 RMSE 差，再依次平均功率和训练顺序。正值表示新方法降低误差。此处的符号与 `contrasts.csv` 的 `difference` 相反。

在 `bands.csv` 中，六段依次为 2 秒、4–20 秒、22–68 秒、70–74 秒、76–78 秒、80 秒。`frames.csv` 的 `without_time` 表示只在计分时从各功率去掉同一帧，用其余 39 帧重算的配对差值。轨迹不重启，分析不参与选模。这个加法分解成立于既定预测，不能单凭分段的贡献推断误差最初产生的时刻。

## 单独复算原生模型

在独立进程使用可信的 `.qlknn` 文件和原版 TORAX，可直接指定所需的功率和积分规则。命令从匹配的初态自由推进，读取后续参考值仅用于计分。此入口不会重新训练、选模或搜索步长。输出目录需要放在仓库之外。

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
python -m four.replay "$weights/primary.qlknn" ../primary-check \
  --powers 19 17 21 23 --rules resolved short
```

将 `weights` 设为解压后的权重目录。`resolved` 和 `short` 分别将前 2 秒的步长上限设为 1/8 和 1/32 秒，此后上限均为 2 秒，保留回退。可在同一命令添加 `speed4` 和 `double3`。先查看 `cost.csv`，逐步剖面在同名功率与规则的 NPZ 文件中。数组 `internal_state[targets]` 为含初态的 41 帧，列依次为 Ti、Te、ne。每次本地复算沿用相同的参数和目录即可断点继续。更换权重、规则或功率时另建目录。

## 物理求解

`four/mpi.sh` 适用于已具备运行时依赖和 GNU Fortran 的 Ubuntu 24.04 amd64 节点。它校验 Ubuntu 的四个 Open MPI 包并解到新前缀，使用仓库源码重新编译系统所需的两个程序。编译探针和全量模拟在分配到的节点执行，不要求 root 权限。若机器已有兼容的 MPI 环境，可直接用仓库中的 `tools/build_qualikiz.py` 和 `tools/check_qualikiz.py`。重新生成的二进制文件限在兼容的 CPU 上使用。

```bash
sbatch --wait --cpus-per-task=17 four/job.slurm cpu bash four/mpi.sh "$TQ_MPI_PREFIX"
build="$TQ_MPI_PREFIX/build"
sbatch --wait --cpus-per-task=12 four/job.slurm mpi python -m four.probe_fortran "$build" "$f/fortran20" --cores 12
```

每条轨迹使用一个持久 MPI 进程组，17 面全轮廓。一个进程组只运行一个工况和一个分辨率，运行目录独占。下面以基本网格的 20 MW 对照为例。第 1、2 级分别用 6、12 个逻辑 CPU。也可换用不同核数，但要为每个分辨率从头建立新目录。原始时间表和变更项由 [regimes.py](regimes.py) 固定。

```bash
sbatch --wait --cpus-per-task=6 --time=23:50:00 four/job.slurm mpi \
  python -m four.reference "$f/ref/control-1" control --level 1 --cores 6 --build "$build"
sbatch --wait --cpus-per-task=12 --time=23:50:00 four/job.slurm mpi \
  python -m four.boundary reference "$f/ref/boundary-2" --level 2 --cores 12 --build "$build"
```

其余原始工况为 wave、location、width、temperature、density、current、circular 和 jprofile。`boundary` 始终走独立的边界匹配入口。运行时目录包括物理配置与网格、`spectra` 每次真实通量计算、`blocks` 配对状态及多步积分历史、`status` 求解日志。只从已提交且摘要可复核的状态恢复。每个 2 秒时刻一定提交状态，额外重启计算的谱不重复作为独立训练状态。完成后由 `evolution.npz` 和 `done.json` 保存完整演化并确认结束。

## 数据扩充

`ref` 设为所比较的同一组物理运行根目录。`four.physical_data` 重建并检查每一个状态和配对的通量文件，随后 `four.features` 只处理五个扩充工况。保留 19 MW 验证集和主实验训练尺度。

继续预热采用[成对的逐点排列](MIXED_BATCHES.zh-CN.md)。发布测试清单前，逐个顺序重建两套网格的抽样索引，检查每个池的遍历次数和配对样本。修复前的试运行存放在另一个目录。复现本轮扩充时从空的 `rewarm`、`transfer` 和 `transfer_test` 目录开始，不混用两种批次顺序。

```bash
ref="$f/ref"
run_torax_cpu python -m four.physical_data "$ref" "$f/physical"
run_torax_cpu python -m four.features "$ref" "$f/physical" "$f/features"
run_torax_gpu python -m four.rewarm "$p" "$f" old
run_torax_gpu python -m four.rewarm "$p" "$f" mix
run_torax_gpu python -m four.transfer "$p" "$f" --reference "$ref"
run_torax_gpu python -m four.transfer_test "$f" --backend gpu
```

`four.transfer --stage early` 可以在追加轨迹完成前执行两个纯旧数据对照，再以 `--stage rest` 跑其余四组。它们都使用 D 分层的原有时间顺序。新的预测模型清单由 `transfer_test/catalog.json` 提供，路径相对于清单所在目录。

## 数值复核与单独续算

[数值约定](NUMERICS.zh-CN.md)给出调整依据。前两秒末尾的配对状态是断点。基本网格为第 191 步，细网格为第 382 步。后段保留同一个时间表、更换稳定化项系数。仅初始前缀和输入来自原目录，之后不再读入原轨迹。

```bash
run_torax_cpu python -m four.forecast "$f/ref" "$f/blind" --old "$p"
run_torax_cpu python -m four.matched "$f/ref" "$f/matched" --old "$p" --keys original
run_torax_cpu python -m four.mesh "$p" "$f/ref" "$f/matched" "$f/mesh2" \
  --chi 30 15 20 45 60 45 30 60 22 75 --diffusion 15 8 10 22 30 15 25 15 15 45
run_torax_cpu python -m four.mesh "$p" "$f/ref" "$f/matched" "$f/mesh3" \
  --chi 10 6 3 12 8 10 15 13 6 10 --diffusion 5 3 1 6 4 8 5 4 1 2
sbatch --wait --cpus-per-task=17 four/job.slurm mpi \
  python -m four.interval "$build" "$f/interval26" --cores 17 --start 26 \
  --variants 10-5-32 30-15-32 3-1-32 10-5-64
run_torax_cpu python -m four.calibration "$f/checks" --mesh "$f/mesh2" "$f/mesh3" \
  --probe "$f/fortran20" --interval "$f/interval26"
run_torax_cpu python -m four.choose_mesh "$f/checks/stability.csv" "$f/interval26" "$f/checks"
```

单纯复现本轮轨迹时，原参数分支可以直接使用 `--stop 191` 或 `--stop 382`。保留 `setup.json`、`blocks`、`spectra` 和 `geometry.json`。边界匹配工况还需 `intervention.json`。后段用原来的构建目录和核数。以下给出一条示例，替换工况名和级别即可运行其他分支。

```bash
name="control-1"
sbatch --wait --cpus-per-task=6 --time=22:00:00 four/job.slurm mpi \
  python -m four.continue_ref "$f/ref/$name" "$f/revised/$name" --cores 6 --build "$build" \
  --chi 10 --particle 5
ref="$f/revised"
```

接着用这里的 `ref` 执行上述数据扩充步骤。主实验和扩充实验先保存模型清单再计算留出轨迹。计算 `four.forecast` 时，新的初态来自 TORAX 配置，工况目录只提供输入校验和初始时刻的交叉检查。使用 `four.matched` 时保持原 SBDF2 参数，`four.matched_change` 则逐网格读取已确认的调整。解析几何的对照为 jprofile，较低电流的规定密度对照为 boundary。

```bash
run_torax_cpu python -m four.boundary forecast "$ref" "$f/boundary_prior" --old "$p"
run_torax_cpu python -m four.boundary matched "$ref" "$f/boundary_grid" --old "$p" --keys original
run_torax_cpu python -m four.matched_change "$p" "$ref" "$f/revised_grid" --levels 1 2 4
run_torax_cpu python -m four.mesh_review "$ref" "$f/checks" "$f/matched" "$f/boundary_grid" "$f/revised_grid"
run_torax_cpu python -m four.forecast "$ref" "$f/locked" --new "$f"
run_torax_cpu python -m four.boundary forecast "$ref" "$f/locked_bc" --new "$f"
catalog="$f/transfer_test/catalog.json"
run_torax_gpu python -m four.fast "$ref" "$f/mixed" --catalog "$catalog" --backend gpu
run_torax_gpu python -m four.fast "$ref" "$f/mixed_bc" --catalog "$catalog" --backend gpu --boundary
run_torax_cpu python -m four.regime_score "$f/physical" "$f/regimes" "$f/blind" "$f/matched" \
  "$f/boundary_prior" "$f/boundary_grid" "$f/revised_grid" "$f/locked" "$f/locked_bc" "$f/mixed" "$f/mixed_bc"
```

## 训练与推理交叉复验

等权组完成后，另用[训练步长与 PCGrad 联合检查](SHORT_PROJECTION.zh-CN.md)核对这两种干预能否叠加。这里的所有补充结果与第 120 次的主选择分开。

主推荐模型仍然以 19 MW 的选择文件为准。积分方案对已选模型的影响由 `joint_steps` 检查。另将训练中的启动上限调到 1/32 秒，只在固定 A、D 等权组训练，内部步数上限放宽到 96，物理时长、辅助批次和 120 次更新不变。交叉测试两种训练步长和两种推理步长，分开报告每个功率和顺序。此组是根据已观察到的积分敏感性开展的事后检查。

```bash
run_torax_cpu python -m four.joint_steps "$f"
run_torax_gpu python -m four.startup_fit "$p" "$f" train
run_torax_gpu python -m four.startup_fit "$p" "$f" test
run_torax_cpu python -m four.influence "$f/steps" "$f/timing" --warm "$f/warm_steps"
run_torax_cpu python -m four.weights "$p" "$f" "$f/weights"
```

`warm_steps` 是前述预热权重的时间步实验目录。权重包里的 `primary` 指按预定验证条件选定的组，`native` 限定为可直接导出标准 7_11 文件的组。两者以第一个固定顺序作便捷示例，同时保存其他顺序、来源摘要和验证结果。不要将单个权重文件的评分与五个顺序的均值混用。

## 同一状态上的通量复核

对于十个工况均完成的双网格数据，可单独导出不含 pickle 的数值包。运行 `python -m four.numeric_bundle "$f/portion80" "$f/research-data" --end 80 --features "$f/features"`。短轨迹检查用 `"$f/portion"` 与 `--end 18`，不传特征目录。各工况划分、数据列和质量标记见[数值包说明](DATASET.zh-CN.md)。在导出目录运行 `python audit_dataset.py` 可独立检查两网格的全截面时间细化差异与逐点对齐情况。

当扩充权重目录已经封存，使用相同参考状态提取特征，与同一时空点的 Fortran 通量比较。每个工况分别检查两级网格，每级 40 个输出时刻、每时刻 17 个面，包括 ρ = 0.92 的最后一个有效通量面。剖面评分仍然只使用 16 个网格单元。这里的条件预测不引入未来状态到自由推进中。输出的三通道分别是主离子热通量、电子热通量和电子粒子通量。反双曲正弦误差使用最初的三个训练功率确定的每面尺度。

```bash
run_torax_cpu python -m four.flux_test "$p" "$f" "$ref" "$f/flux_test"
```

## 末段重启和通道替换

[条件重启](RESTARTS.zh-CN.md)将参考状态输入与实际部署时的自由推进分开。[逐通道替换](CHANNELS.zh-CN.md)在每个正在演化的状态上调用对应闭合。四个功率的三档轨迹都完成后，可以用[同网格通量对照](CHANNEL_PATHS.zh-CN.md)分别检查前一秒、后一秒、全段与 80 秒的电子温度误差，核对密度耦合项。以下 `old_package` 为上一轮保存的 `recommended` 目录。重新运行请新建目录，完成记录会核对代码和参数摘要。

```bash
run_torax_cpu python -m four.restarts "$p" "$f/tail_baseline"
run_torax_cpu python -m four.restarts "$p" "$f/tail_new" --new "$f"
run_torax_cpu python -m four.restart_results "$f" "$f/tail_results"
for mw in 19 17 21 23
do
  for n in 64 128
  do
    for cell in NN FF NF FN
    do
      sbatch --wait --cpus-per-task=17 four/job.slurm mpi python -m four.channels \
        "$p" "$old_package/resolved.npz" "$build" "$f/exchange" \
        --power "$mw" --cores 17 --counts "$n" --cells "$cell"
    done
  done
done
run_torax_cpu python -m four.channel_results "$f/exchange" "$p" \
    "$old_package/resolved.npz" "$f/channels"
```

## 上一轮的补充对照

`eight` 是上次追加的强化八步在第 100 次更新的第一个顺序。`average` 是这一组在同一个更新次数对三个顺序进行参数平均的单一模型。`full` 是从两步正式权重继续做 60 次全轨迹更新的末次模型，验证未入选。三者都作为历史对照单列，不参与本轮选模。`experimental-8step.qlknn` 对应 `eight`，`terminal.qlknn` 对应 `full`。另用 `qlk711.stock.export_plain` 和 `average_val.json` 指向的快照导出 `average.qlknn`。对这三个文件分别复用上述 `four.steps` 与 `four.efficiency` 流程，每份使用自己的新目录。新工况用原始快照进行复核，`old_horizon` 指上次全轨迹实验的工作目录。

```bash
run_torax_cpu python -m four.strong "$p" "$old_horizon/fit" "$f/history_controls"
run_torax_cpu python -m four.fast "$ref" "$f/history_free" \
    --catalog "$f/history_controls/catalog.json" --rules resolved sharper short --backend cpu
run_torax_cpu python -m four.fast "$ref" "$f/history_bc" \
    --catalog "$f/history_controls/catalog.json" --rules resolved sharper short --backend cpu --boundary
```

将 `history_free`、`history_bc` 同时传给 `four.regime_score` 即可一起计分。

## 选择稳定性与 210 份权重的场景复核

[复验设计](REPLICATION.zh-CN.md)另行说明用途。每个优化顺序训练完成后可立即生成该顺序的盲预测。这里不仅读取入选的几组。等全部训练和物理轨迹完成后，逐个对照主分析的锁定记录。外部工况各自在本工况内作配对比较。保留锁定模型在另一执行方式下的结果，独立复算只用于检查并另表计数。

```bash
for seed in 20261210 20261311 20261412 20261513 20261614
do
  part="$f/factor/$seed"
  run_torax_cpu python -m four.factor "$f" --seed "$seed"
  run_torax_cpu python -m four.fast "$ref" "$part/regular" --catalog "$part/catalog.json" \
      --backend cpu --cases control current circular jprofile
  run_torax_cpu python -m four.fast "$ref" "$part/boundary" --catalog "$part/catalog.json" \
      --backend cpu --boundary
done
run_torax_cpu python -m four.factor "$f" --report "$f/factor_results"
run_torax_cpu python -m four.order_test "$f" --stage select
run_torax_cpu python -m four.order_test "$f" --stage test
```

## 固定主干的粒子读出补充实验

具体规则见[线性读出](READOUT.zh-CN.md)。`old_package` 中的可移植权重与上轮两步正式快照逐层核对，校验等效线性设计矩阵、冻结的热通量和档案签名。先在 19 MW 固定候选，再用独立进程复验原测试功率。

```bash
for stage in fit validation test
do
  run_torax_cpu python -m four.readout "$p" "$old_package/resolved.npz" "$f/readout" "$stage"
done
run_torax_cpu python -m four.fast "$ref" "$f/readout_free" \
    --catalog "$f/readout/catalog.json" --backend cpu
run_torax_cpu python -m four.fast "$ref" "$f/readout_bc" \
    --catalog "$f/readout/catalog.json" --backend cpu --boundary
```

`readout_free` 和 `readout_bc` 也可直接传给 `four.regime_score`。其中的 `pr0` 和上轮正式模型使用相同参数，不重复计作一次训练。

## 超限时段的条件细化

初次发现圆形几何在 4 至 6 秒段超限后，另加局部复核。在每一对出现超限的新物理轨迹上，选取跨过 1% 的首个两秒区间。从细网格的区间起点重启，带入上一时间层的守恒量、右端项、步长和原后处理量。区间内将实际步长再减半，通过每一步实际的 QuaLiKiz 求值推进。与同一起点的原细解在所有共同节点与终点比较。收到的初始物理状态与重算通量都记录以便核验。可以改变 MPI 进程总数并使用同版本的本地构建，但须报告入口通量的差异。这类试验只检验特定初始状态之后的时间误差。不会改写原解，不能恢复已被标记的整条轨迹的资格。

```bash
sbatch --wait --cpus-per-task=2 four/job.slurm mpi python -m four.local_refine \
    "$ref" "$build" "$f/local_refine" --case circular --start 4 --cores 2
```

`--start` 必须对应第一个超限区间的左端点。输出保留逐次谱、区间剖面和 `assessment.json`。

若同初态的 L2 与 L4 仍在任一共同节点达到 1% 的差异，可按[首个超限区间的进一步细化](FIRST_FINER.zh-CN.md)另算 L8。程序先重建首次超限时刻并逐项核验 L4，两个等级都从相同的 L2 起点和多步历史独立推进。

## 固定时间样本数的局部粒子支路

[局部修正](LOCAL_HEAD.zh-CN.md)使用 306 条训练观测作为固定样本库。在临时的可训练 TORAX 环境中启用。验证和测试分开，运行后保留各自的求解记录。`head_free` 包含全部十个场景，会单独核对启动状态和约束。

```bash
run_torax_cpu python -m four.local_head "$p" "$f/local_head" validation
run_torax_cpu python -m four.local_head "$p" "$f/local_head" test
run_torax_cpu python -m four.local_head "$p" "$f/local_head" transfer \
    --reference "$ref" --folder "$f/head_free"
```

`kr0` 为零修正对照。传入 `four.regime_score` 可检验不同物理场景。使用该支路必须同时提供固定的上轮参数与样本库，不应将已知参考重启或 Fortran 替换试验的数值视为支路的预测结果。

## 汇总跨工况对照

```bash
run_torax_cpu python -m four.grouped_transfer "$f/regimes" "$f/flux_test" "$f/paired"
```

在每个工况、每一级网格、每个步长策略中，分别保留绝对剖面误差、相对对照的响应误差与相同状态上的局部通量误差。固定五个顺序后逐一作差，`difference` 为候选减基线。对照用的原模型和单个补充模型只作单列。不能用同一模型在不同求解步长或不同网格上的复算增加独立样本数。

## 固定支路的配对复验

[复验范围与冻结时间](LOCAL_REPLICATION.zh-CN.md)给出提前固定的带宽和增益。要求先完成局部支路的样本库、相应顺序的 A 和 D 训练，并已取得 `four.strong` 的历史快照清单。零修正对照另用 1/8 秒启动和 1/32 秒启动的未改动模型预测核对，即 `$f/steps` 中的同名记录。每个顺序的两项计算可以独立运行。

```bash
for fold in 0 1 2 3 4 history
do
  run_torax_cpu python -m four.recheck_head "$p" "$f" "$fold" prior
  run_torax_cpu python -m four.recheck_head "$p" "$f" "$fold" external --reference "$ref"
done
```

## 局部支路封装与验证

```bash
bundle="$TQ_ROOT/results/new-four/local-particle"
run_torax_cpu python -m four.bundle_head "$p" "$old_package" "$f" "$bundle" export
cp four/RUNTIME.zh-CN.md "$bundle/README.md"
run_torax_cpu python "$bundle/particle_runtime.py"
run_torax_cpu python -m four.bundle_head "$p" "$old_package" "$f" "$bundle" benchmark
run_torax_cpu python -m four.bundle_head "$p" "$old_package" "$f" "$bundle" check
run_torax_cpu python -m four.head_results "$f" "$f/head_report"
```

[加载和复验](RUNTIME.zh-CN.md)说明普通 NumPy 接口与 TORAX 接口的差异。局部支路的模型包只包含已经按 19 MW 锁定的一套候选和上轮控制。构建额外数据时，应在独立的空目录中操作。

## 重复调用的不一致与独立复核

在本地 19 MW 通道替换实验中，连续运行的 MPI 工作进程在第 454 次求值时给出一次异常。该次恰好是 128 步 FN 组的起始状态。同一组输入此前已进入其他处理。17 个径向面中有一个面的输出改变，离子热、电子热和粒子通量向量的相对二范数差分别约为 0.00351、0.00058、0.00014，超过既定标准。比较所有保存的扫描输入，没有发现不同。保留第一次失败，以新进程重新执行该分支，仍用原阈值。新进程入口与此前通过的分支相符。剩余通道替换试验每个分支单独启动 MPI 工作进程。仅据这一次异常无法定位原因。

因此，新增参考另行复核全部两秒输出节点，包括 t = 0。每条轨迹在新进程中按时间倒序重算。先从已提交的状态和几何重构输入，再逐列检查，实际传给 Fortran 的是存档的原浮点输入。版本、进程数、二进制、数值模式与原计算一致。保留逐项相同数量、严格比较标志、最差通道相对差、警告和新的谱文件，复算结果不替换训练目标或预测参考。

```bash
sbatch --wait --cpus-per-task=6 four/job.slurm mpi python -m four.revisit \
    "$ref" "$build" "$f/revisit" --case circular --level 1 --cores 6
```

对所有十种物理设置和两级计算各运行一次。粗网格用 6 个进程，细网格用 12 个进程。独立重算的 820 个时刻覆盖 41,820 个通量分量，不能证明其余每个内部节点逐位可复现。

## 两个短时段的复核

[时段与判据](CONDITIONAL.zh-CN.md)在查看 22 秒及之后的新工况前确定。新目录 `$f/condition` 存神经闭合计算，`$f/horizons` 存 Fortran 条件计算。这里沿用上文的 `$ref`、`$build` 和 `$p`。Fortran 条件续算读取已经提交的第二级网格的状态和完整 SBDF2 历史。每种工况、每个时段在独立进程中运行，以下顺序命令可按本地调度情况拆开。神经模型只使用给定的初态和后处理量。

```bash
for case_id in control current boundary circular jprofile
do
  for t in 22 78
  do
    sbatch --wait --cpus-per-task=12 four/job.slurm mpi python -m four.conditional \
      "$ref" "$build" "$f/horizons" --case "$case_id" --start "$t" --cores 12
  done
done

for kind in old head locked extra
do
  run_torax_cpu python -m four.conditional_nn "$p" "$f" "$ref" "$f/condition" --group "$kind"
done

run_torax_cpu python -m four.conditional_results "$p" "$f" "$ref" "$f/condition" \
    "$f/horizons" "$f/conditional_results"
run_torax_cpu python -m four.revisit_audit "$ref" "$f/revisit" "$f/repeat_results"
```

对于两个相邻层级未通过的区间，可以增加 `--level 8` 或 `--level 16` 分别重跑。每一级均从同一个 L2 归档状态启动。复核会分列各级同一时刻的计算结果。检查点不随这些结果改变。

## 固定样本库的计算成本

运行验证需先完成本页的局部支路导出及原生复验。训练与独立通量校验保留原始公式。以下实验仅用于固定样本库时的推理及状态灵敏度。先对比状态值、雅可比向量积和反向梯度，再进入完整模拟。每个方法独立驻留一个进程，正序、反序各执行一次。计时在预热后开始，逐状态核对在计时后进行。

```bash
run_torax_cpu python -m four.speed_check "$p" "$bundle" "$f/accelerate" verify
for trial in ordinary analytic matrix
do
  run_torax_cpu python -m four.speed_check "$p" "$bundle" "$f/accelerate" "$trial"
done
for trial in matrix analytic ordinary
do
  run_torax_cpu python -m four.speed_check "$p" "$bundle" "$f/accelerate" "$trial" --order -1
done
```

## 电子热通量与粒子通量的联合核对

[热通量支路](HEAT.zh-CN.md)先在三个训练功率中逐一留出，再进入独立的 19 MW 选择。使用上文按原样导出的旧正式 `resolved.npz`，以及经过验证的 `local_head`。下面三个阶段各自使用全新的 Python 进程。状态导数已包含归一化核分母的导数，训练表本身保持固定。

```bash
run_torax_cpu python -m four.heat_fit "$p" "$old_package/resolved.npz" "$f/heat"
run_torax_cpu python -m four.heat "$p" "$f" validation --archive "$old_package/resolved.npz"
run_torax_cpu python -m four.heat "$p" "$f" test
run_torax_cpu python -m four.heat "$p" "$f" transfer --reference "$ref" --folder "$f/heat_free"
```

将 `$f/heat_free` 同其他工况目录一起传给 `four.regime_score`。名字前缀 `eh` 保留原粒子通量，`ep` 加入固定末段粒子支路，后缀为电子热通量样本方案，`zero` 表示关闭热修正。

## 如何理解样本数

五个顺序共用预热参数，三个旧测试功率也来自相近的模拟条件。汇总时先逐功率计算 RMSE，再平均功率，最后平均配对顺序。比较表给出逐对差、胜出次数与删除一个顺序后的范围。对五对差枚举 32 个符号组合只用于描述敏感性，不能据此宣称对独立实验放电或更大参数域具有统计显著性。窗口起点、输出时刻和径向面均存在相关性。

## 参考误差能否改变两个预测的名次

新工况已经出现两级网格在部分时段相差超过 1% 的情况。除了实际更换参考网格，还要问在评分区域内，至少需要多大的参考变化才可能使两个预测打平。单独比较每个工况、每个优化顺序。此诊断不参与模型选择。

令 a 为原预测，b 为候选，y 为细网格参考。向量均先乘相同的时间和体积权重的平方根，并按单位换算。记 Δ = ‖a − y‖² − ‖b − y‖²。把参考换成 y + e 后，差值恰好变成 Δ − 2⟨a − b, e⟩。两项预测不同时，到打平所需的最小扰动范数为 |Δ| / (2‖a − b‖)，沿着 a − b 的适当方向取得。对完全相同的预测不定义此半径。密度用 10¹⁹ m⁻³，温度用 keV。归一化综合指标的距离为综合均方误差的平方根。

`same_winner` 检查实际改用粗参考后的胜负。`ratio` 等于上述半径除以粗细参考间距离，若大于 1，两者在这一尺度内向任意方向扰动都不会交换名次。比值小于 1 只说明存在能逆转结论的方向。两级之差没有严格界定物理误差，不能把这个诊断解释成置信区间。对于权重成组的对照，仍分别列出每次配对，不把逐次的半径套在跨功率的均值上。

```bash
python -m four.rank_stability "$f" "$f/ranking"
python -m four.rank_stability "$f" "$f/ranking" --regimes \
    "$f"/{blind,boundary_prior,locked,locked_bc,mixed,mixed_bc,head_free}
```

第一条命令复核存档功率的训练、积分和粒子支路，要求将对应的原生积分实验放在 `$f/fansteps`。如果只需检查积分和粒子支路，可加 `--quick`。第二条复核新增物理工况，输入目录为已经完成相应对照的自由预测。

## 共用计算节点上的分批运行

训练可以按单个顺序、单个策略分别申请算力。示例中 `python -m four.train "$p" "$f" --seed 20261412 --strategy pcgrad` 仅运行六种采样，相同目录内已完成的实验会复核后跳过。中断时读取最后写完的优化器、历史和优先级存档。保持单一写入者。选模前由 `four.freeze` 对全部 210 个组合统一复核。

主实验评分 `four.evaluate` 和启动步长实验的 `four.startup_fit train` 接受可选的 `--max-new N`。前者按模型、后者按训练任务限制一次作业的新增数量。用相同目录再次运行即可继续。部分批次结束时只有逐项记录，最后一批才重新读取所有已完成项并生成总表或选择文件。不同机器的运行库及 MPI 计算历史可能不同，复算时请保留不同来源的目录与数值核验。

## 同一时间范围的跨工况核对

考虑到完整时间积分耗时较长，另提取各工况均已计算到的真实区间。该检查在看到早期网格差异之后新增。所有十个工况的共同前缀取 0 至 18 秒，在此之内单列所有粗细网格共同节点尚未出现 1% 差异的 0 至 4 秒。同时检查两级网格，不把缺失区间插值到 80 秒。0 秒只检查起始条件。前者有 9 个评分时刻，后者只有 2 个。

```bash
run_torax_cpu python -m four.portion "$ref" "$f/portion" --end 18
run_torax_cpu python -m four.portion_results "$p" "$old_package/resolved.npz" \
    "$f" "$f/portion" "$f/early_check" --end 18 --cut 4 18 \
    --forecasts "$f"/{blind,boundary_prior,head_free}
```

`four.portion` 检查每段状态和通量的对应关系。每个评分时刻从 TORAX 全状态重建十维输入，复核可从实际谱输入直接对应的八列。相同状态上的局部预测与自由演化的剖面误差分开计算。若已验证主实验和扩充实验，可在评分时加 `--include main extra` 并补充相应自由预测目录。在 `--levels 2` 和指定 `--cases` 下也可独立核对细网格。没有另一档时，不会给出通过网格检查的标记。

实际运行建议按计算资源分批放行。包括校验作业在内的后台任务共用额度，避免在共享机器上把所有独立复验同时提交。

可在各个实际达到的终点独立进行汇总。下面的第一条处理上述早期检查。第二条在全部五个训练顺序和相应复验齐备后单列旧功率结果。第三条与第四条展示如何检查需要完整配对的新增工况数据。

```bash
python -m four.portion_tables "$f/early_check" "$f/early_check/summary"
python -m four.head_results "$f" "$f/head_prior" --prior-only
python -m four.portion_results "$p" "$old_package/resolved.npz" \
    "$f" "$f/portion" "$f/early_all" --end 18 --cut 4 18 --include main extra \
    --forecasts "$f"/{blind,boundary_prior,head_free,locked,locked_bc,mixed,mixed_bc} \
    "$f"/head_check/{0,1,2,3,4,history}/external
python -m four.portion_tables "$f/early_all" "$f/early_all/summary" --expect main extra head
```

每行比较固定工况、终点、网格、积分规则和对照。只有实现和参数对应的五个训练顺序才构成一组。结果中的 `mesh` 是数值细化检查，`pass` 表示从 0 秒到该终点，任一共同节点的三场相对误差均低于 1%，`sensitive` 表示有超限，`unchecked` 表示只有细网格。物理变化量的判定取两个参与工况中较差的一项。该判定不检验实验数据与仿真是否吻合。局部通量使用给定状态上的直接调用，输出至 `flux` 表，和自由推进的 `forecast` 表分开。单独检查某一终点时应给出实际完成的 `--cases` 与 `--levels`。不以失败或缺失部分估算更晚时刻。

### 旧强化权重的粒子支路复验

若需要重现三个旧权重的补充实验，可分别在新进程中运行以下命令。三个模型一并导出，不按此次的测试误差挑选。完整运行要求 `history_controls` 和 `head_check/history/prior` 已通过复核。输出中的 `base.qlknn` 只含该目录所指的冻结主干。粒子修正还需同目录的 `head.npz` 及接口，使用方式见[推理说明](RUNTIME.zh-CN.md)。每次均比较 19 MW 的局部通量和两种启动步长下的 41 帧状态。

```bash
for name in eight average full
do
  python -m four.history_kit "$p" "$f" "$f/history_kit" "$name"
  python "$f/history_kit/$name/particle_runtime.py"
done
```

### 单独检查最后一个时刻的影响

事后检查的缘由和设计见[局部支路复验](LOCAL_REPLICATION.zh-CN.md)。以下第一条在五个顺序的局部复验完成后，按时段分解平方误差。第二条可以按顺序分批，读取相应的 `head_check` 数据和冻结参数。第三条要求主实验和所有配对均已完成。

```bash
python -m four.head_timing "$f" "$f/particle_timing"
python -m four.particle_gain "$f" --order 0 1 2 3 4
python -m four.particle_gain "$f" --report
```

`parts.csv` 给出截至 74、78 和 80 秒的剖面 RMSE。各时段的平方误差净下降除以原模型全程平方误差，四个区间依次为 2 至 68、70 至 74、76 至 78、80 秒。负值为该段误差增加。增益曲线写入 `particle_gain/effects.csv`，仍按功率先开方再平均。

## 共享 GPU 忙碌时的单独复算

主实验是一套固定的采样、优化和验证方案。默认计算环境随训练设计一起记录。可将首组等权训练在 CPU 的独立目录重新完整运行，核对全部七个参数快照和 19 MW 全部状态。以下流程用相同的 117 个训练窗先验。两次训练分别初始化参数和优化器。

```bash
mkdir -p "$f/device-check"
cp -a "$f/pilot" "$f/device-check/"
run_torax_cpu python -m four.train "$p" "$f/device-check" --backend cpu \
    --seed 20261210 --strategy mean --sampler A
python -m four.cpu_order "$p" "$f" compare
```

若首四个顺序已在 GPU 完成，最后一个还未启动，且共享卡持续在用，可将第 5 个顺序的 42 种配置全部改用 CPU。此路径要求双精度和依赖版本相同。已知复算差异后设定的工程检查范围为参数绝对差低于 10⁻¹⁰，状态逐点相对差低于 10⁻⁶。首组复算本身不能保证其他配置也逐项一致。

```bash
for method in mean pcgrad gradnorm uncertainty shared heads sparse
do
  run_torax_cpu python -m four.cpu_order "$p" "$f" "$method"
done
run_torax_cpu python -m four.freeze "$f" --check-state
```

选择这条路径时，不再对最后一个顺序使用普通的单卡训练入口。每个 CPU 作业只处理一个策略，有独立工作目录与互斥锁。各组保留共同的实验设计标识和实际执行环境。`train/final_order_cpu.json` 记录覆盖默认设备的顺序、原训练程序、复算凭据和 CPU 环境，`selection/lock.json` 的 `final_order_cpu` 字段绑定该顺序全部执行记录。未启用此选项时该字段为空。若使用两类硬件，应额外对照前四个顺序的结果。

成对效应表另给出前四个顺序的候选值、基准值和平均差值（`first_four_value`、`first_four_baseline`、`first_four_difference`），以及第五个顺序的差值（`fifth_difference`）。用于检查去掉最后一个优化顺序后方向是否改变。该顺序本身也不同，二者之差不可直接解释成硬件效应。

## 小规模 CPU 评测

当共享卡忙碌时，可以在同一 CPU 环境按模型拆分评测。`--part 1 3` 表示固定列表以步幅 3 取第 1 份，另外两份分别用 `--part 2 3` 和 `--part 3 3`。编号从 1 开始，同一评测目录的份数保持不变。每份可以单独暂停并续跑。各份结束后再去掉 `--part`，按原命令重新核验所有轨迹并输出完整分数。单份不会写入总结果。分份与整批的目录锁互斥。

`four.adam_control` 支持相同参数，但总是将同一个采样方案和顺序的两种位移对照放在同一份。使用 `--part` 时保留所有顺序和采样方案。全部完成后运行 `four.adam_test`。调整同时执行的份数时注意合计 CPU 和内存，避免在共享队列中积压任务。

## 终点、局部加密与交互式复验

主模型、所有固定更新数的模型与评分轨迹封存后，使用下列命令。密度终点统计固定第 120 次更新。分别截到 68、74、78、80 秒，在每个功率与顺序内先开方，再平均。细网格还会从每帧径向误差独立复算。各采样策略只与相同更新方法的 A 组比较。

```bash
python -m four.endpoints "$f/robustness" "$f/endpoints"
run_torax_cpu python -m four.midpoint "$f"
```

[中段加密](MIDPOINT.zh-CN.md)依赖 `four.joint_steps`，必须与之使用相同的 CPU 环境和控制组。此项旨在诊断时间步影响，不得根据这些旧测试功率重新选模。

补充比较用[相邻几档步长与错开时段](TIME_SWEEP.zh-CN.md)检查峰值所在区间的敏感性。[固定步长组合](FIXED_GRID.zh-CN.md)则从 2 秒起对后续 78 秒使用同一上限，比较代价和表现。两项均在 `midpoint` 完成后执行。固定后段上限的[跨工况验证](CAP_CASES.zh-CN.md)将十个不同的物理设置分别作为单独批次，并核对前 2 秒的实际接受路径。训练步长和 PCGrad 的进一步交叉复验见[加密训练](SHORT_PROJECTION.zh-CN.md)。

```bash
run_torax_cpu python -m four.time_sweep "$f"
run_torax_cpu python -m four.sweep_results "$f" "$f/time_review"
run_torax_cpu python -m four.fixed_grid "$f" run
run_torax_cpu python -m four.fixed_grid "$f" report --dest "$f/fixed_summary"
```

完成加密训练的 320 条旧功率预测和上述固定网格实验后，可用[五因素交叉复核](STARTUP_LATER.zh-CN.md)分开比较采样、梯度投影、训练和预测的启动步长、后段上限。每个功率另算 120 条，按原始清单复用 40 条。全部完成后用 `four.later_effects` 对照已有预测的全剖面、子步和三项误差。

[单一参数平均模型的后段步长核对](POOLED_GRID.zh-CN.md)使用相同的十个物理设置，把平均参数后的一次求解与五条预测先平均剖面进行比较。

[相同启动步数的比较](STARTUP_SHAPE.zh-CN.md)在后段上限 1 秒时对照均布、前密、后密三种时序，额外检查均布步数加倍和四倍。在十个设置的固定上限和全交叉结果完成后，可[对照相同代码在两台机器上的步长、迭代与耗时](DEVICE_PATHS.zh-CN.md)。

`four.explorer` 根据现有数值生成单个离线页面，保留 42 种配方每个功率和时刻的真实复验结果。第一个路径为主实验根目录，随后分别是证据表、两步和预热的积分统计、事件扫描和输出目录。最后两项可选数据依赖完整的参数位移检查与粒子支路结果。每个 `--panel` 传入一个已由 `four.portion_tables` 汇总至其 `summary` 子目录的评分目录，以及相应物理数据的目录。不同时间区间可以来自不同的数值包。

```bash
python -m four.efficiency "$f/warm_steps" "$f/timing_warm"
python -m four.explorer "$f" "$f/results" "$f/timing" "$f/timing_warm" "$f/event" "$f/report" \
  --panel "$f/prefix_scores" "$f/portion" --panel "$f/full_scores" "$f/portion80" \
  --post "$f/post_test" --particles "$f/particle_timing"
```

若同一目录已完成等权启动步长对照，离线页面自动显示“步长与训练”。选择一个组合，实线框显示当前数值，虚线框只改变一个因素。误差差值按每个顺序单独计算，保留功率与网格。若已完成 PCGrad 联合检查，追加参数 `--cross "$f/projected_scores" --cross "$f/projected_transfer"`。外推结果来自 `four.short_effects` 的实算表。即使只有一个顺序缺失，也不对剩下的顺序取均值。

如果 `--post` 对应目录有完整的位移实验，“任务梯度”页还会核对当前训练窗的损失变化与独立训练后的 80 秒误差。损失变化在同一起点、同一位移长度上统计。全程结果来自各自的自由推进，按选择的功率与采样方案逐个顺序配对。调整训练窗阈值不会改变全程评分。

### 补充模型的导出与核验

完整保留加密训练的 20 份、工况扩充的 30 份以及 Adam 位移对照的 60 份终点权重。先完成相应的训练和固定清单，再执行下列命令。封装和使用方法见[补充模型说明](RESEARCH_MODELS.zh-CN.md)。仅在组内工作目录存放模型文件。

```bash
run_torax_cpu python -m four.research_models "$p" "$f" "$f/research-models"
OPENBLAS_NUM_THREADS=1 python "$f/research-models/model_check.py"
```

### 加密训练的跨设备检查

等权训练的启动步长对照在 GPU 上完成。如加密的 PCGrad 试验转用 CPU，可独立重做同预算的等权组，检查设备变化对结果的影响。这里直接使用原训练函数，在新目录 `startup_cpu` 保存全部十份等权权重和 160 条预测。自始至终按第 120 次更新比较。不跨设备移动优化器状态，不增加训练顺序的计数。

```bash
run_torax_cpu python -m four.startup_replica "$p" "$f" train
run_torax_cpu python -m four.startup_replica "$p" "$f" test
python -m four.startup_replica "$p" "$f" compare --report "$f/startup_comparison"
```

`fits.csv` 列出权重与训练损失的最大绝对差，以及两步内部接受步数不同的更新次数。`eval.csv` 逐项保留训练与推理的启动设置、功率、两端 RMSE、完整性及预测值最大相对差。已完成的等权 GPU 数据仍可按原协议复算。

[在 CPU 或 GPU 上直接载入原生权重](NATIVE_PROFILE.zh-CN.md)说明如何用一份文件复算 80 秒，并检查启动步长和后段上限。

[启动阶段的密集评分](STARTUP_TRACE.zh-CN.md)核对稀疏输出时刻、实际共同节点和时间积分是否给出相同判断。

[单模型设置的跨工况复算](PROFILE_CASES.zh-CN.md)对照首顺序与参数平均模型在三档启动步长下的轨迹与计算量。

[扩充训练对积分步长的敏感性](TRANSFER_STEPS.zh-CN.md)保持 30 份参数不变，再用两档加密规则检查原功率扫描。

### 在离线图册中比较单份模型

给 `four.explorer` 添加 `--native-files`。要求四个 [原生模型复算目录](NATIVE_PROFILE.zh-CN.md) 均已生成，每个目录使用 19、17、21、23 MW 以及 64、128、256 三档启动步数，分别保存在 `$f/native_profile/{reference-20261210,primary,reference-average,primary-average}`。对应导出目录为 `$f/native_check/weights` 和 `$f/average_check/weights`。图册会根据文件与预测记录重新评分。若另有[单模型跨工况对照](PROFILE_CASES.zh-CN.md)的同一设备重跑版，可用 `--file-scores "$f/profile80"` 追加物理工况。保留全部十项和两级参考。图册不会在线调用求解器。

### 单模型和扩充训练的独立审计

可用 `python -m four.series_package "$f" "$scores" "$delivery/trajectory-audit"` 打包 [528 条预测与 24 份参考](SERIES.zh-CN.md)。`scores` 下需要 `profile80` 和 `transfer_step_summary`，分别是同设备三档步长的跨工况评分和扩充训练的两档加密复算。打包程序核对已保存的来源，并逐条重算 888 种评分组合。包内脚本只依赖 NumPy。包含模型输出的数值包只放入组内目录。

### 对照输出校正

完成[训练功率校正](PROFILE_OFFSET.zh-CN.md)后，可在 `--native-files` 后增加 `--offset-scores "$work/offset-old"`。如已加入物理工况，改为同时传入 `--file-scores "$work/profile80" --offset-scores "$work/offset-all"`。在“单模型复算”中选择 128 步列，可对照校正前后的 Te、Ti、ne。功率扫描能切换评分参考，也可去掉第 2、20、22 秒重算 Te。新工况仅检查从旧 20 MW 迁移的固定修正。所有校正只作用于输出剖面。

从一条已成功的原生预测得到校正剖面时，下面的 `bundle` 是压缩包解压目录，`work` 是仓库外的输出目录。通过 [四模型复算](NATIVE_PROFILE.zh-CN.md) 生成 128 步启动的预测后，在仓库根目录运行。

```bash
python -m four.apply_offset "$bundle/averages/reference-average.qlknn" \
  "$work/avgA-19" "$bundle/profile-offset/anchors/avgA.npz" \
  "$work/corrected-19.npz" --power 19
```

该程序验证模型、积分、已完成的预测和评分单元。计算校正时只读已有的原生输出和三个训练功率的校正文件，不调用求解器。新 NPZ 中 `raw`、`linear`、`offset20`、`residual`、`shrink` 均为 41 × 16 × 3。最后一维依次为 Ti、Te、ne，单位 keV、keV、10¹⁹ m⁻³。初始帧保持原值。输出文件须为新路径。四种模型代号和文件名见[逐时数据说明](SERIES.zh-CN.md)。

### 数据扩充后只加载一份网络

[六组平均参数的实际推理](TRANSFER_AVERAGES.zh-CN.md)比较先对每个模型评分、先平均输出剖面、先平均参数再单次求解的差别。保留六种组合的全部五个训练顺序。

在完成六个原生模型时可先核查原功率组。物理工况全部补齐且生成两档 80 秒参考后，另用空目录输出完整包。解压后核对 `audit_transfer.py` 只需 Python 3.11 以上和 NumPy。

```bash
python -m four.transfer_average_scores "$f" "$work/average-power"
python -m four.transfer_average_scores "$f" "$work/transfer-averages" --with-cases
python "$work/transfer-averages/audit_transfer.py"
```

在六份模型的功率和工况记录上追加[训练功率校正](TRANSFER_CALIBRATION.zh-CN.md)后，给 `four.explorer` 再加 `--native-files --file-scores "$work/profile80" --transfer-averages "$work/transfer-averages"`。离线页面的“扩充训练”页提供六种组合和四个原生对照。改变物理设置时，六份追加网络只运行过 128 步启动，页面保留这个限制。仅有原四功率时用已追加校正的 `"$work/average-power"`。主模型的校正结果另用 `--offset-scores` 指定。

### 检查训练收益对时间积分的依赖

- [同步后段时刻](PAIRED_CLOCK.zh-CN.md)让两份网络各用独立的原版 TORAX 进程。若同一上限下接受的步长不同，撤回两侧试算，以较短者同时重试。保留额外开销。
- [改变启动步长后重新校正](CALIBRATION_STEPS.zh-CN.md)只补做训练功率的预测，复用独立的原生复验，分别核对训练剖面、预测剖面和系数的变化。
- [19 MW 通量重复性](REPEATABILITY.zh-CN.md)逐文件核验相同扫描的 53 项实际输入，再单独改变 MPI 分配方式。保留两组所有输出，不覆盖最初的模拟。

### 训练步长与单模型部署的补充对照

- [三因素匹配训练](MATCHED_FIT.zh-CN.md)把 D 分层下的继续预热、PCGrad 与训练时间步交叉。用相同的五组起点和辅助批次，分别做 120 次更新。两段连续推进的梯度可在单张 RTX 4060 Laptop 上分开编译正向和反向。每批在同一训练设置下只做一个或两个模型即可。
- [单模型独立限步](SINGLE_CLOCK.zh-CN.md)直接在原版 TORAX 中比较四种后段步长，检验共用实际时刻时观察到的效果能否保留。
- [交叉训练复算包](FIT_PACKAGE.zh-CN.md)在运行完交叉训练的评分命令后生成。下列命令中的 `dest` 指向训练目录，`out_full` 指向包含工况复验的独立评分目录。记录中包含组内轨迹，不随公开代码分发。

```bash
python -m four.fit_package "$dest" "$out_full"
python "$out_full/audit_fit.py"
```

### 加热变化下的短时响应

[两路加热输入](POWER_RESPONSE.zh-CN.md)从同一份 22 秒状态出发，单独预测升功率与降功率，核对电子温度对输入变化的响应及其网格敏感性。使用预先固定的 16 份平均模型，全部在同一后端运行。初始剖面和历史来自既有模拟。两秒结果与全程自由预测分开报告。

图册支持两个额外的可选页面。在 `four.explorer` 中传入 `--matched-fit "$out_full"` 可逐项比较同一配对下的步长、预热和梯度方法。若再传入 `--response "$out/summary"`，可在两个 22 秒起点上切换权重、径向位置、参考等级和预测步长，核对升降功率后的响应。两项功能均只读取已有结果，完整运行所需证据见对应的实验说明。

[加热响应的离线核验](RESPONSE_ARCHIVE.zh-CN.md)提供两种物理时间网格、全部模型的接受步和独立的 NumPy 计分程序。

[三个训练功率的直线、二次插值与剖面分解](POWER_CONTROLS.zh-CN.md)把功率直线和输出校正作为同系列诊断单列。

[训练容差的机理检查](SOLVER_TOLERANCE.zh-CN.md)使用已存档的 53 组参数，定位个别时间点没有变化的损失跳变。

[牛顿迭代的两种初值](NEWTON_START.zh-CN.md)在同一批固定提案和 80 秒预测上分别检查。

[全部更新的牛顿初值比较](GUESS_COHORT.zh-CN.md)不按原有异常筛选，检查全体 3,600 个起点是否出现新的损失上升。

### 单文件复现与校正

从一份 7_11 原生权重运行一个功率，可用[单文件预测](PREDICT_CAPS.zh-CN.md)。四种后段上限共用相同的 128 步启动。只重跑一份原生文件无需生成校正量。

[按后段上限重算校正量](LATER_CALIBRATION.zh-CN.md)使用[独立限步](SINGLE_CLOCK.zh-CN.md)的目录结构和设备。每个模型只运行一次第一行。用 `model` 指定原生文件，`key` 必须对应 `avgA` 或六种扩充训练的平均权重。示例在分配好的 CUDA 卡上运行。使用 CPU 时，独立限步、1 秒对照和本步骤均需采用同一环境与后端。后两行只需 CPU，在七个模型都跑完后依次执行。

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python -m four.later_calibration "$model" "$key" "$home/later_calibration" --backend gpu
python -m four.later_scores "$home" "$averages" "$results/tables/calibration-all.csv" "$results/later_calibration"
python four/audit_later.py "$results/later_calibration"
```

第二行使用已有 1 秒评分作数值复核。输入表由 `profile-offset/scores.csv` 与 `transfer-averages/calibration/scores.csv` 按相同列名合并，使用其中 A 平均和六份扩充模型在原四个功率上的 280 行双网格结果。第三行可在组内材料包解压后用 `python checks/audit_later.py results/later_calibration` 运行，仅需 NumPy。所有拟合值只来自 18、20、22 MW。复核与选择的规则见试验说明。

在同一设备、环境上，若已经用 [predict_caps](PREDICT_CAPS.zh-CN.md) 生成了一条原始预测，还可单独应用本表的同限步校正。以下命令在仓库根目录运行。`run` 指向该条预测的输出目录，`model` 是实际使用的原生文件，输出目标须为新文件。

```bash
python -m four.apply_later "$model" "$run" "$results/later_calibration" "$work/corrected-later.npz"
```

该程序核对权重内容、启动方案、功率、后段限步、设备及求解记录。校正时从资料包中只取训练功率数组与网格。输出中 `shrink` 为缩小修正后的 41 × 16 × 3 剖面，`fraction` 依次是 Ti、Te、ne 的保留系数。校正不进入 TORAX。组内材料包的这批校正量来自笔记本 RTX 4060，其他设备可在对应环境用上面的命令重建。

## 新增验证的运行次序

以下复核使用组内已有的受信任重启状态与权重。命令中的 `f` 是本轮运行目录，`p` 是上一轮 7_11 运行目录，`study` 是三因素试验的已核验模型目录，`results` 是本轮汇总目录。所有输出目录均应在仓库外。实际执行使用相应的 CPU 双精度和 MPI 环境，在独立、低优先级 Slurm 作业中运行。每次只计算一项。先查看他人的任务和排队情况，按可用配额分批提交。

- [跨工况响应](EXTERNAL_CONTRASTS.zh-CN.md)使用原 10 项的三组数值包，区分剖面绝对误差与逐项相减的误差。
- [第 26 秒的参考差异](CONTROL26.zh-CN.md)从相同 24 秒状态及历史出发，更换积分时刻和稳定化，在 12 个进程上每次只执行一项。七项分别指定 `u64 30`、`u128 10`、`u256 10`、`a122 10`、`a122 30`、`a244 10`、`a244 30`。汇总在七项运行后执行。

```bash
python -m four.control_window run "$f/revised" "$f/control26" "$f/env/build" u64 30
python -m four.control_window report "$f/revised" "$f/control26" "$results/control26"
```

- [热源位置与第二因素组合](HEAT_LOCATION.zh-CN.md)包括 wave、width、current、boundary、circular、jprofile。每个组合分别运行第 1 和第 2 级物理推进，对应 6、12 个 MPI 进程。每级的两个阶段使用相同目录和分配数，分别启动新的 Python 进程，实际数据在第 4 秒截止。神经预测只用第 2 级的初态核对，六项分别在 CPU 上运行。

```bash
python -m four.heat_location "$f/heat-location" "$f/env/build" wave 2 initial
python -m four.heat_location "$f/heat-location" "$f/env/build" wave 2 later
python -m four.location_nn "$f" "$study" "$f/heat-location" wave
```

- [磁几何响应](GEOMETRY.zh-CN.md)按原热源位置 standard 和移动后的 displaced，分别指定 circular、jprofile，做四项 CPU 计算。原位置还要用原来的 `quad` SBDF2 结果做逐步复核。最后导出[独立数值包](LOCATION_BUNDLE.zh-CN.md)。第一条命令只列一项，后两条在全部物理和神经预测都完成后运行。

```bash
python -m four.geometry_solver "$f" "$p" "$study" "$f/geometry" circular standard
python -m four.location_bundle "$f" "$study" "$results/location-study"
python "$results/location-study/audit_location.py"
```

### 17 MW 为什么没有胜过功率直线

这是复核 28 种校正后新增的诊断。它用到了评价剖面，只用于解释结果，不参与系数估计或方案选择。执行前先完成单文件预测一节的后段校正与数值核验。

```bash
python four/correction_direction.py "$results/later_calibration" "$work/direction"
```

以相邻功率直线为原点，记参考相对它的偏离为 y，缩小修正相对它的偏离为 x。内积采用相同的逐时体积与 40 个输出的权重。平方误差变化为 ‖x‖² − 2〈x,y〉。两部分除以新旧 RMSE 之和得到对 RMSE 变化的贡献，再按时刻或单元相加。输出为 `directions.csv`、`time.csv`、`radial.csv`。

若 x 不为零，`zero_crossing` 为 2〈x,y〉/‖x‖²，表示将已给出的修正再乘一个因子时，与功率直线同分的另一个根，内积为零时两根重合。只有该根为正时才存在优于直线的正因子。位于 0 和 1 之间时，现有修正过大。该数依赖目标真值，不能在预测时使用。

### 在离线图册核对这些差异

- 在基础模型、原生预测、`--offset-scores`、`--transfer-averages` 之外，传入 `--later-calibration "$results/later_calibration"` 可对照 128 步启动下的四种后段上限。图册会核对两个 1 秒档案的对照，分别显示原生、功率直线和训练锚点修正的逐时误差。三功率均值按功率等权，不包含验证功率。
- 生成[热源位置组合包](LOCATION_BUNDLE.zh-CN.md)后，可在 `--matched-fit` 的完整平均模型包之外传入 `--location-study "$results/location-study"`。核对全部 18 份权重与 14 组数值输入。相互作用曲线先按同一背景求热源移位造成的响应，再减去对照背景的响应。曲线可以切换第 2 秒和第 4 秒，表中绝对误差和相互作用均用两个时刻。这里不使用七功率的输出校正。

### 物理重启与通量重放的复核

[离线核验](WINDOW_AUDIT.zh-CN.md)说明如何从既有的第 26 秒对照、两秒条件重启和倒序重放中导出纯数值记录。解压组内材料后，只需 NumPy 即可独立检查这三组结果。

### 神经通量交叉替换

[三通道诊断](NEURAL_CHANNELS.zh-CN.md)取两份固定网络，每次只运行一个组合。需要原来的 `weights`、`transfer-averages/weights`、`evaluation` 与 `single_clock`。例中 `weights` 指主模型目录，`warm` 指扩充模型目录，`root` 是新的运行目录。每个组合都从 0 秒推进，固定两种积分设置。例中第一条为第一个训练顺序只替换电子热通量，第二条为扩充模型只替换粒子通量。

```bash
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python -m four.neural_channels "$weights" "$warm" "$root" 0 010 --backend gpu
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python -m four.neural_channels "$weights" "$warm" "$root" warm 001 --backend gpu
```

首个参数组为 0 至 4 或 `warm`，最后一项取 000、001、010、011、100、101、110、111。三个位置依次为离子热、电子热、粒子。0 取前一份权重，1 取后一份。所有 48 组均完成后汇总。重放与验算均无需再次运行物理模型。

```bash
python -m four.score_neural "$weights" "$warm" "$root" "$evaluation" "$single_clock" "$results/neural-channels"
python four/audit_neural.py "$results/neural-channels"
```

`controls.csv` 将两端重算与原记录核对。`effects.csv` 的正数表示误差减少。单路替换量为 `only_*`，六种替换顺序的平均边际差分别为 `ion`、`electron`、`particle`。`frames.csv` 的 `direct` 直接比较 000 和 111，`path_sum` 逐次计算沿途三次替换后取平均。二者对 40 帧求和都等于总降幅。各次替换所用分母不同，逐帧可有差异。

`sites.csv` 是交叉组合开始运行后的附加诊断。复用先前标出的 20、22 秒及 ρ = 0.26、0.30、0.34 三个单元，逐项核对三路边际差的空间位置。分解先在 40 × 16 个评分点上完成，再取两帧，另保留这两帧的其余单元。每帧的径向和必须与 `frames.csv` 对应。按六次序求均值的分解在每个中间环节分别开方，六处贡献之和不要求与只用 000 和 111 得到的局部贡献相同。

交叉通量的全程评分也可加入离线图册。在 `four.explorer` 原命令后追加 `--neural-channels "$results/neural-channels"`。如同时提供末帧粒子支路的记录，打开“通量替换”，选择“三路通量替换”。用三个通量按钮切换网络，可按积分规则、功率、参考网格、物理量和训练顺序查看。全程 RMSE 在每条模拟上分别开方后再平均。逐帧曲线展示同一时刻的径向误差均值，贡献柱则按每条模拟先算可加的全程降幅再平均。

## 两套训练权重能否在相同网格复现差异

[主方案的共同时间网格对照](COMMON_TRAINING.zh-CN.md)对五个训练顺序逐一比较 A 等权与 D 分层加 PCGrad。从零时刻起比较双方各自运行和共同缩步，使用相同的两个 CPU 进程。两档上限都包含 19 MW 验证和三个复验功率。该对照在通量替换之后提出，结果不参与选择。复核时可同时给出通量替换目录，检查两台设备上未交叉的原生预测是否一致。

```bash
python four/audit_common.py "$summary" --routing "$neural_channels"
```

## 热源移位后未通过网格检查的两项

[第三档参考](LOCATION_REFINEMENT.zh-CN.md)从零时刻用 924 步重算慢电流和相应密度边界两项。原始两级比较、追加网格对比和同一批网络的评分分开保存。检查程序需要 `audit_refinement.py` 和同目录的 `audit_location.py`，只依赖 NumPy。

## 圆截面数据迁移与固定输入复算

在查看早期组合和给定初态的结果之后，另做了[四秒通量迁移](GEOMETRY_TRANSFER.zh-CN.md)。这会改变原有的数据划分，训练与预测放在单独目录。参数均值保留为可直接导入的原生模型。

```bash
root="$base/geometry-adaptation"
python -m four.geometry_pool "$base" "$root"
python -m four.geometry_fit "$old" "$base" "$root" --backend "$backend"
for target in restart displaced p19 p17 p21 p23
do
  python -m four.geometry_predict "$old" "$base" "$root" "$target" --backend "$backend" || break
done
```

这里的 `old` 是已核验的上一轮 7_11 目录，`base` 是本轮运行目录。提取用 CPU，训练和预测的 `backend` 在 `cpu` 或 `gpu` 中选择，在已有配额内一次运行一批。复验功率的四个作业使用相同设备。所有旧结果需保留。

[固定扫描的进程数对照](RANK_REPEAT.zh-CN.md)单独检查同一通量输入在两种 MPI 进程数与分配方式下的差异。计算结束后首次用 `python four/audit_rank_repeat.py "$dest" --write` 创建核验表。以后去掉 `--write` 就能从数值重新检验。

## 推理限步、圆截面与参考网格的追加核查

原结论对实际积分设置有依赖。先固定权重，再复验所有组合的执行方式见[完整交叉](DEPLOYED_CROSS.zh-CN.md)。第 26 秒的同起点对照还做了[三组额外细化](CONTROL_MESH.zh-CN.md)。这两部分都不参与原始训练和选模。

`$f` 为主实验目录，`$weights` 为解压后的原生权重目录，`$results` 为已有公共时间网格、条件预测与热源试验的组内目录。以下两条 GPU 命令分别使用一台机器，核查每一功率首个训练顺序的 42 份模型。将结果置于同一个 `gpu` 目录，保留各自的设备记录。两台机器的软件环境与输入需和主实验一致。没有运行 GPU 核查时可在 `score_deployed` 末尾用 `--gpu` 指定已完成的复核功率列表或留空。主对照只用 CPU 的完整计算，不能用 GPU 结果填补缺失。

```bash
python -m four.deployed_cross "$f" "$f/deployed/gpu" 19 0 --backend gpu
python -m four.deployed_cross "$f" "$f/deployed/gpu" 23 0 --backend gpu
python -m four.score_deployed "$f" "$f/deployed" "$weights" "$results/common-clock" "$results/deployed-cross"
python four/audit_deployed.py "$results/deployed-cross" --paired "$results/common-clock"
```

组内四秒标签的原始实验完成后，先汇总已有预测。再按[三种监督时段与两种旧目标](GEOMETRY_HISTORY.zh-CN.md)独立复验，单独使用 `circular-history` 目录。每次在对应的计算资源内执行。特征还原使用 CPU。训练和预测的 `backend` 取 `cpu` 或 `gpu`，四个旧功率必须在同一设备上预测。前 18 秒的局部标签来自数值模拟，长程结果须同时看两套时间网格。

```bash
python -m four.geometry_report "$p" "$f" "$f/geometry-adaptation" "$results" "$results/geometry-transfer"
study="$f/circular-history"
JAX_PLATFORMS=cpu python -m four.circular_windows "$f" "$study"
python -m four.circular_fit "$p" "$f" "$study" --backend "$backend"
for target in restart displaced free p19 p17 p21 p23
do
  python -m four.circular_predict "$p" "$f" "$study" "$target" --backend "$backend" || exit 1
done
python -m four.circular_report "$p" "$f" "$study" "$results/geometry-transfer" "$results/circular-history"
python four/audit_circular.py "$results/circular-history" --prior "$results/geometry-transfer"
```

下游独立核验程序仅需 Python 3.11 以上和 NumPy。程序不会将处理过的预测写回物理参考。首次组内汇总使用新目录，重跑时会核查已存结果。

### 任务进入次数与显式重置

[20 MW 计数](TASK_COVERAGE.zh-CN.md)与[原七条功率轨迹每两秒的复算](SNAPSHOT_COVERAGE.zh-CN.md)在单独的工作目录完成。沿用已验证的编译器、源码、目标文件及 MPI 环境。这里构建的两份程序都是诊断副本。原程序和历史材料保持不动。运行使用六个 MPI 进程，主进程另有分发线程。只在已分配的计算资源内运行。

```bash
set -e
# runs 包含 revised/control-1 和 revisit/control-1，previous 为上面的进程数对照目录
python -m four.dispatch_inputs "$runs" "$previous" "$build" "$work/inputs"
python -m four.dispatch_build "$build" "$work/trace" trace
python -m four.dispatch_build "$build" "$work/checked" checked
python -m four.dispatch_probe "$build" "$work" "$previous" "$work/nine"
mkdir -p "$results/task-coverage"
cp "$work/nine"/{plan.json,evidence.json,coverage.npz} "$results/task-coverage/"
python four/audit_dispatch.py "$results/task-coverage" --previous "$previous" --write
python -m four.dispatch_snapshots "$build" "$work" "$previous" "$work/seven" "$results/snapshot-coverage"
python four/audit_snapshots.py "$results/snapshot-coverage" --write
```

`trace` 记录每个径向面与波数对的任务进入次数，用于定位。`checked` 在每次调用进入并行区前重置就绪标志，核查应算任务一次、域外任务零次，出错时中断进程组。可在独立目录中调用这个 `qlk_repeat` 检验新生成数据。完成计数不会检查根是否收敛，也不能替代时间网格和物理设置的验证。两条 `audit` 命令去掉 `--write` 即为只读复查。

[对评分的影响](SAMPLED_SHIFT.zh-CN.md)按原项目的真实接受时刻重算三对 80 秒轨迹。每两秒只改抽样通量，其余内部时刻读取同一份存档系数。144 条既有预测保持不动，检查三场评分及模型比较。

[保持原模型输出](CIRCULAR_PENALTY.zh-CN.md)继续使用相同两批输入和0 至 18 秒与 14 至 18 秒两种窗口，将旧输入的损失权重改为 1、16、256，核对保持原功率精度和改善圆截面能否同时实现。

### 冻结后加热响应

[圆截面加热响应](CIRCULAR_RAMP.zh-CN.md)固定上一项的 `late256_avg` 和未更新起点。分别计算圆截面的两种新加热历史。另外两种起点沿用已有的[响应物理轨迹](POWER_RESPONSE.zh-CN.md)。主指标为上限 1/32 秒下的两路温度误差和响应误差。三种起点、两种驱动、所有权重的预测独立保存。物理作业与预测只共用起始状态和输入。

```bash
set -e
new="$f/circular-ramp"
python -m four.dispatch_build "$f/env/build" "$new/checked" checked
for drive in up down
do
  for level in 8 4
  do
    python -m four.circular_ramp "$f/revised" "$f/env/build" "$new" "$drive" "$level"
  done
  for branch in circular control current
  do
    python -m four.ramp_predict "$p" "$f" "$branch" "$drive" --backend gpu
  done
done
python -m four.ramp_report "$p" "$f" "$results"
python four/audit_ramp.py "$results/circular-ramp" --weights "$results/circular-penalty"
```

编译和四项物理作业须在与原重启记录一致的环境中运行，每次物理求解用 12 个 MPI 进程。预测可以分成六个独立短作业。最后的核对还需 `results/response` 中的旧响应数值。
