# Ascend 算子性能问题参考手册

本手册在完成概览、算子和序列分析后使用。一个问题可以有多个影响因素，不要强行归纳成单一根因；每条发现都应说明证据强度和时间影响。

## AI Core 流水线效率不足

**信号：** AI Core 算子占用时间高但 ratio 不高；同 Shape 耗时不稳定；Cube、MatMul 或 FA 位于 Top 算子但未表现出计算饱和。

**核对：** 同 Shape 的平均/最大/波动、`mac_ratio`、`mte2_ratio`、Block Dim、核数量、Dtype/Format，以及算子前后的转换和同步。

**优化方向：** 调整 Shape、Batch、Head、Tile、序列长度或 TP 切分；减少数据搬运；只有在序列证据支持时再考虑融合。

## Shape 亲和性问题

**信号：** 热点 AI Core 算子存在持续较慢的 Shape 分组，或尾轴/TP 切分导致搬运效率差。

**核对：** 输入输出 Shape、Format、NZ 使用情况、尾轴对齐、热点 Shape 的次数和累计时间。

**注意：** 缺少 Shape 时不要推断对齐问题；低累计时间的单次 Shape 不应优先处理。

## 数据搬运压力

**信号：** `mte2_ratio` 较高，热点周围出现 `TransData`、`Transpose`、`Cast`，或小 M MatMul 重复搬运权重。

**核对：** ratio、转换序列、权重/激活重复加载、Shape 和 Format 兼容性。

**优化方向：** 减少格式和 Dtype 往返转换，调整微批和切分策略，减少重复权重搬运。

## AI Vector 密集表达式

**信号：** AI Vector 时间占比较高，Vector 算子调用频繁或累计时间高。

**核对：** 调用次数、累计/平均耗时、重复热点序列及是否在关键路径上。

**优化方向：** 重写稀疏/索引表达式，向 AI Core 友好的计算形式调整，或融合重复 Vector 序列。

## AICPU 回退

**信号：** `AI_CPU` 累计耗时有明显占比，且位于关键路径。

**核对：** AICPU 算子名称、次数、平均/最大耗时、Shape/Dtype 和是否属于通信辅助任务。

**优化方向：** 替换不友好算子，调整 Dtype/Shape，追溯到框架算子并重写。

## 动态 Shape 或图开销

**信号：** 热路径存在很多 Shape 变体，逻辑算子反复出现不同 Shape，或算子数量和推断开销偏高。

**核对：** Shape 分组、次数、动态 Shape 字段和热点路径。

**优化方向：** 收敛热点 Shape，使用静态 Shape，减少 Shape 变化。

## Block Dim 或并行度不足

**信号：** Block Dim 较低或与可用 AI Core 数不匹配，同 Shape 反复表现出并行度不足。

**核对：** `block_dim`、`mix_block_dim`、核数量、Shape、Batch、Head、Tile 和 TP 切分。

**注意：** 很小的算子不一定需要高并行度，缺少硬件核数时降低置信度。

## 冗余 Cast、TransData、Transpose

**信号：** 转换累计时间明显，反复出现在热点计算前后，或 Dtype/Format 来回变化。

**核对：** 前后序列、Dtype/Format 转换、非连续 Tensor 的重复消费、ND/NZ 转换成本。

**优化方向：** 减少格式抖动和重复 Dtype 转换；让相邻算子使用兼容格式；对被多次消费的非连续 Tensor，评估提前一次 `.contiguous()` 的收益。必须比较整段序列成本，不能只看单个计算 kernel。

## 跨 Stream 等待

**信号：** 主计算 Stream 等待辅助 Stream，`EVENT_WAIT` 或 Wait Time 明显，短任务导致主流程串行化。

**核对：** Stream ID、等待关系、等待时长及附近的 AICPU、转换、同步或通信任务。

**优化方向：** 移除不必要同步，减少辅助 Stream 转换，合并阻塞的小任务。

## 频率或运行状态

频率下降应与热点时间窗口和采样证据相关联。不要把频率作为首要根因，除非已经排除 Shape、搬运、融合和主机发射问题。

## No-Bound 算子

没有单一资源 ratio 占主导时，应转向序列分析，检查转换、融合、等待和启动开销。No-Bound 是改变分析角度的提示，不是最终根因。
