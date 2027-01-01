# 顺序敏感性与独立物理场景的交叉复验

第一训练顺序的部分验证结果和原来两步权重的积分敏感性已知，新增训练权重尚未在测试功率上计分。以下复验不改变主约定的选择。时间或网格异常按原要求标注。

## 留出一个训练顺序

每次拿走一个顺序，在剩余四个顺序上完全重复 19 MW 护栏与综合评分选模。分别允许全部 7 个检查点，以及固定第 120 次的 42 种配方。只从验证表生成选择清单。将每次选择用于被拿走的顺序，同时复算该顺序的 A 等权第 120 次。统计 19 MW 护栏仍然满足的次数及旧测试功率上的配对差。各折共享训练轨迹和四个顺序中的三个，结果只说明对优化顺序的敏感性，不能据此估计未见物理分布的置信区间。

## 平均权重复算

五个顺序共用相同起点和输出连接。用主选择、原 A 等权以及保留原生读出的选择分别计算五个顺序对应参数的算术平均，再从初态自由推进。与五次单模型指标的平均值分别报告。参数平均为派生的独立检查，不能当作第六个随机顺序。历史比较另列强化八步的第一个顺序、三顺序参数平均、全 80 秒继续训练的第 60 次。

## 在物理留出类上比较 42 种方法

固定第 120 次的 210 份权重全部运行，不根据 17、21、23 MW 选择子集。在 20 MW 对照、current、boundary、circular、jprofile 工况上采用主实验的 1/8 秒启动和 1/32 秒启动，随后恢复 2 秒上限。合计 2,100 次，包含与独立执行路径重合的复算。为避免重复计数，单独汇总这组比较。在每个工况内分别按训练顺序配对，基于两套 Fortran 参考测算各方案的差，分别给出按采样策略、梯度策略的平均效应。所有工况都保留，未通过共同节点 1% 检查时仅作敏感性诊断。对应的对照工况共享驱动，不能用它们增加独立样本数。

## 实际时间范围

共享机器缩减资源后，各物理工况的两级参考进度不同。完整的 2,100 条预测可在同一模型目录内用以下方式复算。每份均检查全部 210 份检查点、试算收据和两套初态，保留失败项。同一工况、同一时段内先在相同训练顺序之间配对。效应表的 `difference` 为考察方法减对照方法，负值表示误差降低。一个窗口出现失败就不给该组的五次均值，也不利用剩余顺序填补对比。

```bash
python -m four.factor_windows "$f" "$f/portion" "$f/factor_early" --end 18 --cut 4 18
python -m four.factor_windows "$f" "$f/portion80" "$f/factor_end" \
  --end 80 --cut 80 --cases current circular
```

`--end` 是已核验的物理数据终点。`--cut` 是实际计分的截止时刻。两张网格使用相同的物理配置与初值。报告按工况和网格分开，各时段的 `pass_all` 会检查该段所有细化共同节点。单独列出训练顺序和留出工况，避免按组数或相邻时间点夸大重复数。

## 复算参数平均模型

完成 `four.order_test` 后，可在 CPU 双精度环境导出参考与主方案各自的五顺序参数平均。导出核对每一层平均值、全部来源与原生读出。对这两份平均权重再运行四项积分规则属于额外的事后检查，不重选主模型。

```bash
python -m four.pooled_weights "$p" "$f" "$f/averages"
python -m four.replay "$f/averages/reference-average.qlknn" "$f/average_reference" \
  --powers 19 17 21 23 --rules resolved short speed4 double3
python -m four.replay "$f/averages/primary-average.qlknn" "$f/average_primary" \
  --powers 19 17 21 23 --rules resolved short speed4 double3
```

## 从平均剖面与训练顺序的差异拆分误差

观察到 21 MW 与 23 MW 在少数训练顺序中出现大幅温度误差后，增加以下事后诊断。权重、训练顺序和 19 MW 选择均不改变。单个模型独立推进 80 秒，随后才在相同输出时刻按成员等权平均剖面。对 1 至 5 个模型的所有 31 个非空子集都计算误差。各功率固定同一组成员，逐功率先开方，再平均三个功率。每种规模同时给出所有组合的平均、最小和最大值。这里的最小值不能用于选择测试模型。

对固定功率和时刻，将第 i 次预测记为 xᵢ，参考为 y，平均预测为 m，范数按体积加权。五次单模型的平均平方误差正好等于 ‖m − y‖² 加上五次 ‖xᵢ − m‖² 的均值 V。对大小为 k 的全部子集平均相应的平方误差，第二项缩小为 (5 − k) V / (4k)。程序在每个时刻核对这两个恒等式。平均 RMSE 的变化另算，不能直接用平方误差下降比例替代。按组合遍历后平均误差下降也有范数凸性的影响。

```bash
python -m four.order_spread "$f" "$f/spread"
python -m four.order_spread "$f" "$f/spread_steps" --joint
```

第一条使用主评估中所有固定预算方案，另含不同更新数的主方案与对照（如有）。第二条用 `four.joint_steps` 的两种权重和四种积分规则。细参考与基础参考均检查。输出平均剖面可以用来研究顺序波动，需要运行多条模拟。参数平均只需一次模拟，且混合发生在非线性求解之前。两种平均的效果分别报告。

## 平均模型的跨工况复算

旧功率上观察到平均参数和平均输出的排序不同后，将原定的两套参数平均模型也放到全部十种物理设置中。使用与五个独立顺序相同的 1/8、1/32 秒启动与两种自适应方案。这项补充诊断保留主实验的选择。五条预测先取平均剖面所需的求解开销不能当作单次模型推理。涉及参考网格敏感的时段仍单列。

```bash
python -m four.order_cases "$f"
catalog="$f/pooled_cases/catalog.json"
run_torax_cpu python -m four.forecast "$f/revised" "$f/avgfree" --catalog "$catalog"
run_torax_cpu python -m four.boundary forecast "$f/revised" "$f/avgbc" --catalog "$catalog"
python -m four.order_cases "$f" --observed "$f/portion80" --dest "$f/pool_report" \
  --forecasts "$f"/{locked,locked_adaptive,locked_bc,avgfree,avgbc}
```

上述命令假设 `locked` 含两种固定启动，`locked_adaptive` 含另外两个控制器。如果 `locked` 已含四种规则就只传一次。输出的 `single` 是逐模型计分后平均，`profile` 是剖面先取平均再计分，`params` 是将逐层参数均值带入求解器后计分。两个均值网络并未参与混合训练或选模。
