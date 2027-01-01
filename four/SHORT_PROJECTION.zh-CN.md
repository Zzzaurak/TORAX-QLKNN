# 联合检查训练启动步长、梯度投影和预测启动步长

## 起因

在原先等权的交叉实验中，A 和 D 的十个加密训练顺序已完成。D 等权训练和推理都加密后，在三个原测试功率上的 Te 平均 RMSE 由 0.05857 降至 0.04809 keV。仅相对推理加密，多出的收益在 23 MW 明显，但在 17 MW 五次都变差。此时已知道主实验、四种积分规则、部分外推时段的结果。以下是事后机制检查，不更改主协议的选择和权重。

## 固定设计

- 保留 A 与 D 两种窗口、等权与 PCGrad 两种更新、1/8 与 1/32 秒两种训练启动上限、1/8 与 1/32 秒两种预测启动上限。除实际时间 0 到 2 秒外，内部步长上限为 2 秒并保留回退。只有恰从 0 秒抽到的训练窗口直接改变启动上限。在其他窗口上，训练可能通过此前更新后的权重间接受到影响。
- 补充训练只需前述两种采样的 PCGrad 加密训练，共十次。按相同顺序重用主实验训练内核和逐点预热参数，第 120 次更新固定计分。通过原日志逐项确认配对的训练功率、起点、辅助批次的计划和投影顺序。按原 PCGrad 实现重新计算每次投影矩阵。投影不使用先验误差来决定起点或任务权重。中间验证仅核验保存和恢复，不执行选择。
- 旧功率增加 160 次完整评估，覆盖十次新训练及对应的十次原 PCGrad 训练。合并原等权交叉试验的 160 次评估。分功率、顺序、训练方法报告 Te、Ti、ne，与 2 秒和 4 至 80 秒子区间。对任意固定采样和推理规则，比较 PCGrad 与等权的 Te 差在两种训练步长之间的变化。若先平均 RMSE 再比较，仍需按功率和顺序分别配对。
- 同一组权重在新的 20 MW 对照以及 current、boundary、circular、jprofile 四个物理设置上运行。全部使用同一自由求解器入口，共 40 份权重 × 2 种启动 × 5 个设置。已有盲预测的重合结果只作执行路径校验。先看通过原网格检查的 0 至 4 秒，另列 0 至 18 秒和完整 80 秒的网格敏感性。两套 Fortran 参考各自计分，不把相近的设置当成独立放电。
- 这些试验不修改训练池、辅助项、梯度预算、预热参数、随机种子与功率划分。五次训练共用同一预热参数。计算量随抽中 0 秒的次数而变化，等更新次数不等于等耗时。保留失败，不将部分时长当作完成轨迹。

## 复算

先完成 `four.startup_fit` 的训练与交叉评测，随后在相同的双精度环境下新增 PCGrad 组。训练可按 `--seed 20261210` 这样的单个顺序分别提交，恢复时复用同目录。下面的命令只表示依赖顺序，实际按可用配额分批运行。

```bash
python -m four.short_projection "$p" "$f" train
python -m four.short_projection "$p" "$f" test
catalog="$f/short_projection/catalog.json"
python -m four.fast "$f/revised" "$f/projection_free" --catalog "$catalog" \
    --cases control current circular jprofile --backend gpu
python -m four.fast "$f/revised" "$f/projection_bc" --catalog "$catalog" --boundary --backend gpu
python -m four.short_effects "$f" "$f/projected_scores"
python -m four.short_effects "$f" "$f/projected_transfer" --reference "$f/portion80" \
    --forecasts "$f/projection_free" "$f/projection_bc"
```
