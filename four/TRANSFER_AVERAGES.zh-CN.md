# 六种预热和窗口组合的单模型复算

本项使用 [扩充训练的六个组合](MIXED_BATCHES.zh-CN.md)。在查阅五顺序的[步长对照](TRANSFER_STEPS.zh-CN.md)后补充。按单个模型分别求 RMSE 再取均值时，混合预热并保留旧窗口的 128 步启动在原三个复验功率为 0.043682 keV，但 19 MW 验证较纯旧通量高 7.64%。这个均值不能直接加载到 TORAX。因此对六个组合都导出参数平均，不选择顺序或舍弃不利的结果。主实验锁定的模型保持不变。

第一段 None、Old、Mix 指只保留 24 遍预热、追加旧通量预热、追加混合通量预热。第二段 Old、Mix 指两步训练用原功率窗口或替换一半窗口。六组都采用 D 分层和等权更新，保留全部五个顺序的第 120 次参数。逐层、逐坐标取五份训练参数的等权算术平均。共享冻结的归一化常数，按原版 7_11 架构导出。用 19 MW 的 7,133 个输入位置比较 NumPy 实现、JAX 模型与重新载入的原生模型。

## 运行方式

完成扩充训练、冻结及单模型复验后，在实验分支根目录运行。沿用前一轮环境，使用 JAX 双精度、低优先级的 CPU 作业。相同输入可在同一目录继续，读写的工作目录必须在仓库外。模型文件供已获授权的组内环境使用。只加载可信来源的权重与初态。

```bash
python -m four.transfer_average "$f" --export "$p"
python -m four.transfer_average "$f" --native MixOld
python -m four.transfer_average "$f" --case current
```

- 首行先计算全部六份平均参数。第二行每次运行一个模型，依次指定 NoneOld、NoneMix、OldOld、OldMix、MixOld、MixMix。每份原生权重各启动一个新进程，计算 19、17、21、23 MW，共 72 条。前 2 秒启动上限为 1/32、1/64、1/128 秒，随后上限 1 秒。对 64 和 128 步启动，同时列出各自五个原始成员的平均 RMSE 和先平均预测剖面后的 RMSE。参数平均只需推一次。256 步只检查单文件预测的数值变化。
- 第三行按物理设置运行，依次指定 control、wave、location、width、temperature、density、current、boundary、circular、jprofile。使用与六个导出文件逐值一致的网络检查点。固定 128 步启动以及后段 1 秒上限，共 60 条。分别按两级参考计分。前 4 秒同时比较两帧与按时间积分的 Te。更长结果只作数值敏感性检查。
- 用 `four.transfer_average_scores` 汇总，失败会保留且不以其他预测补齐。19 MW 验证与三个旧复验功率分开。平均每个功率的 RMSE，保留单项。所有功率均属同一组已查看的模拟，比较不能当作全新的盲测。本组不给预测另加输出剖面校正。

## 在原生 TORAX 中使用

同名 `.qlknn` 和 `.npz` 分别为原生权重和 NumPy 点模型。清单 `models.json` 可查五份来源、训练端参数与两种导出文件的摘要。NumPy 文件含特征与归一化参数。示例将一份权重加载到原版 TORAX。参数示例用 128 步启动。

```bash
python -m four.native_profile "$bundle/transfer-averages/weights/MixOld.qlknn" \
    "$work/mix-old-19" --powers 19 --steps 128 --backend cpu
```

独立复算包可在解压目录执行 `sha256sum -c SHA256SUMS` 和 `OPENBLAS_NUM_THREADS=1 python audit_transfer.py`。无需 JAX 或 Fortran。脚本核对全部点模型、模拟评分及配对键。数值剖面按两个输出之间的实际节点记录，Ti、Te 为 keV，ne 用 10¹⁹ m⁻³。物理坐标限制为 0.25 ≤ ρ < 0.90 的 16 个评分单元。
