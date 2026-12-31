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
