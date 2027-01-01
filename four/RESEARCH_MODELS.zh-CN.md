# 7_11 补充实验的模型文件

这组文件用于复算对照，每种配置的五个训练顺序全部保留。主实验选定的方案见单独的 `weights.zip`。这里研究训练步长、额外工况和 Adam 更新，它们不替代原选择。三个测试功率在该系列中已多次使用。模型只在模拟输出上比较，不能推断对真实放电的精度。

## 目录与计数

| 目录 | 内容 | 参数文件对数 |
| --- | --- | ---: |
| `startup` | A 或 D 采样，等权或 PCGrad，0 至 2 秒训练上限 1/32 秒 | 20 |
| `transfer` | 3 种继续预热 × 2 种轨迹训练，D 等权 | 30 |
| `displacement` | 六种采样，投影 Adam 位移或逐步等长，重放等权训练所取窗口 | 60 |

在 `index.csv` 中查 `family` 目录和 `key` 文件名。`order` 是随机种子。前两个目录的末位数字 0 至 4 分别表示 20261210、20261311、20261412、20261513、20261614。它们共用同一份最初的 24 遍预热起点。每个模型保留第 120 次轨迹更新后的参数。训练使用两步，步间隔 2 秒。表中 `startup_s` 是训练时 0 至 2 秒的内部步长上限。预测时的上限由运行命令独立设置。

- `transfer` 的第一个词表示是否继续训练局部通量。None 为直接使用初始预热模型，Old 为在原数据再训，Mix 为将每批一半换成新增工况通量。第二个词表示轨迹窗口的选择。Old 为沿用原 120 次抽样，Mix 为将其中 60 个起点换成五个新增工况。波形、热源位置、热源宽度、初温、初密度在此阶段可作训练数据。电流与几何两类及其对照不参与训练。
- `displacement` 的 projected 约束 Adam 给出的参数位移。length 保留自己的 Adam 方向，并把每步改成与配对的 projected 相同的长度。两份权重对应各自独立演化的训练历史。
- 成对文件包含原生 `.qlknn` 与 NumPy `.npz`。两者来自同一检查点。原生模型使用 fusion_surrogates 0.4.8 的 qlknn_7_11_v1。许可证见随附文件。仅在已获授权的组内环境使用可信权重。

## 检查导出

在解压目录执行下面的命令。第一行核对文件完整性。第二行只需要 Python 3.11 或更高版本及 NumPy。它会逐个核对 110 个模型的文件摘要和 17 个径向面的三项通量，不解析原生文件。最后一行只计算指定模型。

```bash
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python model_check.py
python point.py startup/DMeanShort0.npz example.npz result.npz
```

`example.npz` 来自 19 MW 的第 2 秒。模型导出时用 19 MW 输出位置和内部节点抽样核对原生读回、NumPy 与 JAX。各行的 `checked_rows`、`gap_modes` 和 `gap_total` 对应输入行数、八个重建量和三项合成通量的最大绝对差。这只检查格式，不验证物理正确性。

## 在原版 TORAX 中重算

按[实验分支的环境说明](https://github.com/Zzzaurak/TORAX-QLKNN/tree/experiments/qlknn-four/four)准备仓库。把 `models` 设置为解压目录的绝对路径，在仓库根目录使用独立的输出目录。例如用同一个 D 等权加密训练模型，交叉核对两种预测启动上限。

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true
python -m four.replay "$models/startup/DMeanShort0.qlknn" ../check-d-mean-short \
  --powers 19 17 21 23 --rules resolved short
```

更换模型时也要更换输出目录。各模型的计算成本随内部回退次数变化。模拟应在已分配的计算资源内串行运行。
