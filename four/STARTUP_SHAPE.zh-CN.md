# 固定启动步数能否降低 Te 误差

### 为什么只调启动段

在已完成的 7_11 固定步长实验中，D 加 PCGrad 用 1/32 秒启动、启动后上限 1 秒时，三个旧复验功率的平均 Te 为 0.04652 keV。使用同样的启动规则加密训练也可能影响结果。这次不训练。只把启动的 64 步重新分配，检验开始时用小步长是否比均布更合适。此时已经知道原测试功率和部分新物理设置的结果。这些诊断不选权重，不改变主实验协议。

| 方案 | 0 至 2 秒内依次使用的上限 | 不回退时的启动步数 |
| --- | --- | ---: |
| uniform | 全段 1/32 秒 | 64 |
| early | 前 1/4 秒用 1/128 秒，接着 1/4 秒用 1/32 秒，剩余 1.5 秒用 1/16 秒 | 64 |
| late | 前 1.5 秒用 1/16 秒，接着 1/4 秒用 1/32 秒，剩余 1/4 秒用 1/128 秒 | 64 |
| twice | 全段 1/64 秒 | 128 |
| fourfold | 全段 1/128 秒 | 256 |

- 主要对照是 early 与 uniform。late 用相同的步长集合并反转时序。最后两项估计增加启动成本能有多大影响。每段都落在实际节点上。2 秒后统一上限 1 秒。保留求解器回退。单列实际调用、内部迭代以及发生回退的次数。
- 固定 A 等权、D 加 PCGrad 五个顺序的第 120 次权重，在 19、17、21、23 MW 从原始初态自由推进到 80 秒，共 200 次。每个功率在同一后端上配对。在已有的 uniform CPU 轨迹上逐一核对。19 MW 另列，不用于这次选择。其余功率先单独计算 RMSE，再等权平均。在第 2 秒、4 至 80 秒和全程分别比较，补充对真实时间积分的高频 Te。数值相近不代表物理模型已收敛。
- 额外对照用新增的 20 MW 匹配设置、整类留出的电流和几何，以及对应边界和磁通初始化对照。只用三个相同启动步数的方案，共 150 次，前 4 秒单列。两套实际的 QuaLiKiz 参考分开计分，18 和 80 秒另给网格敏感性。完整比较不使用参考解确定步长，出现失败保留记录。采用已知的步长上限是在原功率复验之后，结论属于事后数值检查。

### 分批执行

```bash
python -m four.startup_shape "$f" "$ref" "$f/startup_shape" --case 19 --backend cpu
python -m four.startup_shape "$f" "$ref" "$f/startup_shape" --case current --backend cpu
python -m four.shape_scores "$f" "$f/shape_power"
python -m four.shape_scores "$f" "$f/shape_early" --observed "$f/portion" --end 18
python -m four.shape_scores "$f" "$f/shape_full" --observed "$f/portion80" --end 80
```

两个运行命令各示范一种设置，另做 17、21、23 和 control、boundary、circular、jprofile。可按机器内存串行运行，支持 GPU 双精度。对单个设置的续算保持原后端。
