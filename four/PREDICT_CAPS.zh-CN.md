# 固定一份 7_11 权重，复算不同的后段限步

这个入口直接用原生模型文件预测 19、17、21 或 23 MW 中的一项。它只读可信的 7_11 权重、训练时确定的评分尺度和物理初态。所有功率都用前 2 秒上限 1/64 秒，后段上限为 0.25、0.5、1 或 2 秒之一，保留求解器回退。目标时刻为间隔 2 秒的全部输出。推理独立进行，不需要另一个同步求解器。没有输出偏差校正。

## 两组实例

代码仓库和发布数据需在原位置。模型从组内 `transfer-averages.zip` 解压。运行时把 `bundle` 指向解压得到的 `transfer-averages`，`dest` 指向仓库外的新目录。两个命令分别是独立进程。在共享服务器上以低优先级 CPU 作业运行，示例均使用 TORAX 2.0.0、fusion_surrogates 0.4.8 和双精度。

```bash
srun --nice=10000 --cpus-per-task=2 --mem=6G --time=00:25:00 \
  env JAX_ENABLE_X64=true JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m four.predict_caps "$bundle/weights/OldOld.qlknn" "$dest/old19" \
  --power 19 --later 0.25 --backend cpu

srun --nice=10000 --cpus-per-task=2 --mem=6G --time=00:25:00 \
  env JAX_ENABLE_X64=true JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m four.predict_caps "$bundle/weights/MixOld.qlknn" "$dest/mix23" \
  --power 23 --later 0.25 --backend cpu
```

使用已配置 CUDA 的 JAX 时，可在分配好的单卡上用 `JAX_PLATFORMS=cuda,cpu`、`XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `--backend gpu`。运行时要求实际后端和传入值相同，拒绝静默回退到 CPU。首次编译也需要 CPU 和主机内存。

## 读结果

- `profiles.csv` 每行一个时间与径向单元，共 41 × 16 行。列名前缀 reference 表示组内细网格，raw 为原生预测，温度单位 keV，密度用 10¹⁹ m⁻³。初态保留但不参与 RMSE。
- `errors.csv` 为直接从 16 个单元体积加权计算的三项误差。另用原有计分流程复核。每次只算一个功率，复验均值先在 17、21、23 MW 分别算 RMSE 再作算术平均。
- `scores.csv` 另含相对原基础网格的 Te、时间积分误差、实际调用数和迭代数。时间列不含初次编译探测。使用 `trajectory.npz` 可复查全部 25 单元的内部轨迹，密度存为 m⁻³。
- `setup.json` 记录权重和输入摘要、求解后端以及时间设置。只有完全成功才写 `verified.json`。若曾中断，另选新目录执行，原输出可供排查。该入口的输出不能作为 1 秒上限的校正锚点。
- 上述两种用法来自已查看过旧功率的追加研究。同一实验的所有启动和后段组合见[独立积分设计](SINGLE_CLOCK.zh-CN.md)。不要用观察到的最低复验误差替换主实验的验证选择。
