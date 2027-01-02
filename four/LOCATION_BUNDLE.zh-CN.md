# 六项热源位置组合与两组磁几何对照的数值包

组内复核材料，保留数值数组、输入和脚本摘要及汇总表。没有运行时对象和可执行权重。先读本目录两份实验约定。采用原生 7_11 架构，但不同训练和参数平均的权重不同。18 个模型中存在两组对应的重复训练对照。

## 怎么查

安装 NumPy 和 Python 3.11 或更高版本后，运行 `python audit_location.py`。程序以只读方式按输入清单检查源文件，复算以下各表并核对字段。

- `quality.csv` 对全部 25 个单元计算网格差。每个工况取两套积分全部共同节点、Ti 和 Te 及 ne 的最大体积相对二范数差，分母为细网格。只把低于 1% 的算例标作通过。
- `profiles.csv` 记录移动热源后的六个组合。raw 是原预测，corrected 是加上仅移动热源时的细参考残差，static 是仅移动热源时的细参考本身。dense 列只用于原始预测。Ti 和 Te 单位为 keV，ne 为 10¹⁹ m⁻³。
- `interactions.csv` 记录各对照间的热源响应之差。signal 是参考差的体积加权均方根，prediction 是预测差的均方根。error 为两者相减后的均方根，relative 为 error 与 signal 之比。grid 为两套参考响应之间的距离。gain 为沿参考方向的投影系数。signal 极小时相对值留空。
- `geometry.csv` 中以磁通初始化相同为条件，计算圆截面相对原几何的响应。first 和 last 分别是第 2 秒和第 4 秒。frames 对这两帧平方误差取平均，integral 按全段时间求积分。sbdf 在对应物理网格上运行，implicit 为原生预测。to_zero_gain 和 to_equal_error 为把增益变为零、或把模型误差变为零响应基线误差所需的最小参考扰动范数。它们都在当前时空加权下计算。
- `time.csv` 和 `cells.csv` 给出几何响应的 Te 逐时刻和逐单元值。dot 为加权内积或其单元贡献，error2 为单元加权平方误差。在准确输出时刻可以直接比较，原生路径内部在相邻接受时刻间线性插值。

## 数据结构

每个文件用位置和背景命名。standard 是原热源中心，displaced 是 0.32。control 表示只有对应的热源中心设置。输入清单的 names 给出从 0 编号的模型顺序。每个 NPZ 用 `numpy.load(path, allow_pickle=False)` 读取。后缀 1 和 2 表示物理网格。

- t 为真实时刻，y 是全部 25 单元的三种剖面，最后一维依次为 Ti、Te、ne。volume 为对应体积。温度和密度单位同上。rho 是归一化半径。评分为 0.25 ≤ ρ < 0.9 的 16 单元。
- raw 和 flux 为同一状态下 17 个径向面上的输入与 QuaLiKiz 三路通量。raw 的最后一维依次为 Ati0、Ate、Ane、Ani0、q、smag、x、Ti0、Te、ne、ni0、alpha。通量按原项目顺序为离子热、电子热和电子粒子通量，采用原模型的 gyro-Bohm 归一化。
- clock0 和 i0 分别为编号 0 的原生预测时间和三个物理量的 16 单元输出，依次类推。s1_0 和 s2_0 为其在两档 SBDF2 网格上的 16 单元预测，仅存在于磁几何对照。缺失路径在输入清单标记。

在项目仓库中，`four.heat_location` 生成新物理参考，`four.location_nn` 计算组合预测，`four.geometry_solver` 进行磁几何数值复验，`four.location_bundle` 从校验过的四秒数据生成此包。仅用原热源位置和磁几何两项作先期核对时，有单独的 pilot 标志，省略 profiles 和 interactions 表。
