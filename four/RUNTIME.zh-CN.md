# 局部粒子修正的使用说明

这是独立的机制实验。基准部分来自已发布的上轮 QLKNN 7_11 两步正式权重，`head.npz` 保存 306 个来自训练功率的输入向量及其粒子通量比值修正。带宽、增益和选用的样本组见 `manifest.json`。权重库中含有训练数据派生值，只在已获授权的项目环境中使用。

## 局部通量

在解压出的模型目录内运行以下命令。只需要 Python 3.13 和 NumPy。第一条会检查 17 行输入与预先计算的预期值。第二条处理自有的 `N × 10` 输入，输入文件中的数组键为 `X`。

```bash
python particle_runtime.py
python particle_runtime.py my_inputs.npz --save prediction.npz
```

特征顺序依次为 `Ati, Ate, Ane, Ani, q, smag, x, Ti_Te, LogNuStar, normni`。使用 TORAX 7_11 实际接口的输入，径向特征含长宽比修正。局部输出文件的 `flux` 为无量纲的离子热、电子热和粒子通量，包含 ETG 的 1/3 修正，尚未换算成输运系数。另存 `modes` 的 8 项依次为 `qi_itg, qe_itg, pfe_itg, qe_tem, qi_tem, pfe_tem, qe_etg, gamma_max`。不要把通量数组直接当温度或密度。

## 在 TORAX 中使用

需要项目固定的 TORAX 2.0.0、fusion_surrogates 0.4.8 和双精度 JAX。请在新的单独 Python 进程中使用一个模型目录。模型构建、编译和运行都放在同一个上下文内。下面使用本项目的原生步进函数，运行时将模型目录加入 `PYTHONPATH`，从仓库根目录启动。

```python
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import particle_runtime
from four.integrators import controller, SCHEMES
from four.steps import create_step, score
from multistep.files import EX, read

cfg = read(EX / "checks/training_windows.json")
bundle = Path(particle_runtime.__file__).resolve().parent
with particle_runtime.with_torax(bundle) as model:
    state, advance = create_step(model)(19)
    prediction = controller(
        state,
        advance,
        SCHEMES["resolved"],
        np.array(cfg["weight"]),
        np.array(cfg["scales"]),
    )
    print(score(19, prediction)["te_keV"])
```

适配器只在当前进程的上下文内为给定绝对路径分派模型，在退出时还原 TORAX 的载入函数。磁盘上的依赖包不变。为防止 JIT 缓存混用，切换到原模型或另一个样本库时请使用新进程。在程序外直接给 TORAX 加载 `base.qlknn` 只能使用原始网络。该文件不含局部支路。使用本仓库的 `four.bundle_head` 可以同时复验完整轨迹与轻量接口。

## 使用范围

在 18、20、22 MW 的仿真状态上构造样本库。验证只使用 19 MW，原测试功率过去已多次评估。不同的电流、边界、几何或初态会改变输入分布。即使同一输入下的热通量保持不变，耦合演化也可能改变温度。应先核对对应工况及其网格敏感性。

## 可选的解析状态导数

在上面的完整示例中增加 `import particle_fast`，将上下文改成 `with particle_fast.with_torax(bundle, matrix=True) as model:`。其余代码和模型文件相同。这个接口只用于已经固定的粒子支路，不能用它对样本位置、带宽、标签或增益求导。要重新训练时，请使用原始公式。参数 `matrix=False` 保留原始距离计算，只替换状态导数。

`derivatives.csv` 给出 2,703 个输入的前向、切向和反向梯度复查。`timings.csv` 给出 19、17、21、23 MW 在 1/8 与 1/32 秒启动下的双向配对计时。每种实现单独启动新进程，计时前已经预热。每一步的时刻、输出位置、调用数和剖面均与普通实现核对。`speed.csv` 中 `all` 行汇总两次顺序的 16 条轨迹。校验各文件可以在解压目录运行 `sha256sum -c SHA256SUMS`。

本次 Linux CPU 双精度复测中，普通粒子修正共用时 702.1 秒。使用解析导数为 419.7 秒，同时启用矩阵距离计算为 380.3 秒。后者在 16 对计时中均较快，最大逐状态相对差为 5.79 × 10⁻¹³。此处的基准包含粒子修正。机器并行运行了其他实验，用时只作示例。实际开销取决于设备、求解器回退和编译配置。

另做了服务器四个逻辑 CPU 上的配对测试，比较加入粒子修正相对上轮两步模型的额外开销。每种实现重新测量基准模型，在 4 个功率、2 种启动步长下各取一对。详见 `paired-server.csv` 和 `cost-server.csv`。

| 实现 | 原两步模型总时间 | 加入粒子修正的总时间 | 总耗时增幅 |
|---|---:|---:|---:|
| 直接自动微分 | 123.70 s | 179.76 s | 45.3% |
| 解析导数与矩阵距离 | 118.29 s | 138.44 s | 17.0% |

两种实现的 41 个输出时刻之间最大逐点相对差为 1.35 × 10⁻¹³ 以内。两次试验的机器和配对方式不同，请在各自的表内比较。表中的耗时包含耦合求解器的迭代与回退，不能直接用来推断单次网络调用速度。
