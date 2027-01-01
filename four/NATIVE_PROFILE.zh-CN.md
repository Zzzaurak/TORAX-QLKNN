# 直接用一份原生 7_11 文件做 80 秒预测

固定 [TORAX 2.0.0](../qlk711/README.md) 及原版输运模型、fusion_surrogates 0.4.8 和 JAX 双精度。使用原功率扫描的已验证初态，前 2 秒采用均匀步长上限，之后上限 1 秒。每两秒落在实际节点，保留 TORAX 自动回退。只读一个已导出的参数文件，平均参数模型同样只需一次预测。请只载入可信来源的模型和初态。

```bash
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu
python -m four.native_profile "$weights/primary.qlknn" "$work/run1" \
  --powers 19 17 21 23 --steps 64 --backend cpu
```

- 从实验分支仓库根目录运行，`weights` 指向解压后的模型目录，`work` 使用仓库之外的工作目录。一个 Python 进程加载一份权重。设置 `--steps 64 128 256` 分别使用 1/32、1/64、1/128 秒的启动上限。回退可能使实际步数增多。
- CUDA 环境中可将平台改成 `JAX_PLATFORMS=cuda,cpu` 并传入 `--backend gpu`。程序核对实际设备和试算得到的电子温度数组的所在设备。不会悄悄回到 CPU。共享机器使用调度器资源，在个人电脑上先设置可用内存限制并禁用预分配。适用的具体额度取决于机器和工作负荷。
- `scores.csv` 的 `te_keV` 是 40 个时刻、16 个径向评分单元上的体积加权 RMSE。`dense_te` 使用接受的内部节点做分段线性插值，再按参考时间积分。每个 `功率_名义步数.npz` 中 `internal_state[targets]` 为含初始帧的 41 × 25 × 3 剖面，末轴是 Ti、Te（keV）、ne（m⁻³）。`internal_t` 是实际时刻。每次用时不计模型载入和预编译。
- 同一设置可重跑以复查并跳过已完成的轨迹。失败记录保留。更换模型、功率列表、步数列表、设备或程序后请用新目录。

## 本次实测的解释范围

先前已看过[非平均权重的启动对照](STARTUP_SHAPE.zh-CN.md)与[平均参数在不同后段上限下的表现](POOLED_GRID.zh-CN.md)。这次追加核验只用已导出的 A 等权和 D 加 PCGrad 的首顺序、五顺序参数均值，四个文件分别在四个功率和三种启动上限上运行。每份模型以 64 步组和服务器原生推理逐点核对，首顺序另与训练框架的三种均布时序核对。比较 128 与 256 步带来的边际改善，报告全部功率及真实工作量。使用旧功率组作验证和同系列复算，不据此选定新的正式模型。
