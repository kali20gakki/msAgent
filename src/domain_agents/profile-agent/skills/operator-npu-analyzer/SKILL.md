---
name: operator-npu-analyzer
description: 分析单卡 Ascend NPU 算子性能 profiling 数据，结合 kernel 明细、算子统计和 Step 时间定位计算瓶颈、低利用率、数据搬运、启动开销和融合机会。
---

# Ascend 算子性能分析

本 skill 用证据优先的方式分析 Ascend NPU 计算侧 profiling 数据，输出性能问题、影响因素和可验证的优化方向。性能候选是初筛结果，不代表已经确认根因或一定可以加速。

## 适用范围

适用于：

- 单卡计算 profiling 分析；
- 单卡 profiling 中的算子和 Step 性能分析；
- AI Core、AI Vector、AICPU、动态 Shape、Block Dim、数据搬运、跨 Stream 等问题；
- 重复小算子、低流水线占用、格式转换和融合机会分析。

不作为主要流程用于通信矩阵、HCCL 链路或临时 SQL 设计。

## 输入文件

本 skill 只读取以下三个 profiling CSV 文件，分析单卡数据：

1. `kernel_details.csv`：提供 kernel 名称、执行时间、Wait Time、Accelerator Core、Shape、Dtype、Block 信息和流水线 ratio，是 kernel 性能与序列分析的主要输入；
2. `op_statistic.csv`：提供算子级调用次数、耗时和统计汇总，用于补充算子排序、聚合和影响范围判断。
3. `step_trace_time.csv`：提供 Step 级时间分布，用于识别 Step 总耗时、计算阶段时间和关键路径背景。

三个文件都存在时联合分析。只有 `kernel_details.csv` 时可以完成 kernel 级分析；只有 `op_statistic.csv` 时只能输出算子统计；只有 `step_trace_time.csv` 时只能输出 Step 级时间概览。其他 profiling 文件不作为本 skill 的分析输入。

## 工具边界

本 skill 负责 CSV 输入路由、证据选择、假设构建、影响因素分析和建议排序，分析过程只基于这两个 CSV 文件。

目录中的 `scripts/analyze_npu_kernel_utilization.py` 是可复现的 kernel CSV 分析脚本，用于聚合调用次数、累计耗时、平均耗时、Wait Time、PMU 流水线比例和候选状态。PMU ratio 只作为流水线活动证据，不能解释为整机 NPU 利用率。

## 工作流程

按以下顺序执行：

1. 校验三个 CSV 输入；
2. 建立 Step、算子和 kernel 计算概览；
3. 使用内置脚本生成并读取 kernel 聚合结果；
4. 深入分析算子和同一 Stream 内的时间序列；
5. 按需阅读性能和融合参考；
6. 排序发现并给出下一步建议。

不要在建立概览前直接依据单个 Top 算子下结论，也不要强行归纳成唯一根因。

## 第一步：校验并路由输入

确认 `kernel_details.csv`、`op_statistic.csv` 和 `step_trace_time.csv` 的存在、编码、表头和有效行数。记录缺失文件、缺失字段、无法解析的行和字段限制。

`kernel_details.csv` 缺失时不能进行流水线、Wait Time 和 kernel 序列分析；`op_statistic.csv` 缺失时仍可完成 kernel 级分析，但算子级统计补充不完整；`step_trace_time.csv` 缺失时仍可分析算子，但无法提供 Step 级关键路径背景。

## 第二步：建立计算概览

结合三个 CSV 至少统计：

1. 算子类型：累计耗时、调用次数、平均耗时和 Top 类型；
2. 加速器核类型：`AI_CORE`、`AI_VECTOR`、`AI_CPU`、`MIX_AIC`、`MIX_AIV` 等时间占比；
3. Top 算子：累计耗时、调用次数、平均耗时和最大耗时；
4. `kernel_details.csv` 中的 Stream、任务类别和等待时间（字段存在时）。

从 `step_trace_time.csv` 补充 Step 总耗时、计算阶段耗时、空闲/等待阶段和可用的关键路径比例。Step 级时间只用于确定算子影响背景，不替代 kernel 级耗时证据。

概览用于产生观察和后续深入分析候选，不直接等同于根因判断。

## 第三步：深入分析算子和序列

### 算子分析

可用时检查：名称、Op Type、累计/平均/最大耗时、Shape、Dtype、Format、Accelerator Core、Block Dim、ratio 和 PMU 指标。

- 高 `mac_ratio` 可能表示计算侧压力；
- 高 `mte2_ratio` 可能表示数据搬运压力；
- 各 ratio 都低时，重点检查 Shape、启动、融合和序列开销；
- 小 M MatMul/Cube 不能只按 FLOPs 判断，还要检查权重重复搬运和分块。

### 序列分析

同一计算 Stream 内分析相邻算子，不要把不同 Stream 的时间戳全局排序后当作一条序列。重点观察：

- `Cast -> TransData -> Compute`；
- `Transpose -> Compute`；
- 重复 `Cast`；
- 高频短 Vector 算子；
- AI Core kernel 前后的格式转换；
- 辅助 Stream 上的同步和等待。

序列证据通常比单个算子名称更适合判断启动、依赖、搬运和融合问题。

## 内置 kernel 分析脚本

```bash
python scripts/analyze_npu_kernel_utilization.py <kernel_details.csv> --output kernel_utilization.json
```

脚本按 kernel 名称、Accelerator Core、输入 Shape 和输入 Dtype 聚合。默认将高频短 kernel 和累计耗时达到门槛但非 scalar 流水线未形成高占用 bound 的分组列为复核候选。

`cube_utilization(%)` 只保留为证据，不参与候选判定；任何单个 PMU ratio 都不能单独证明整机利用率低或证明根因。脚本输出仍需结合 Stream、Shape、依赖、关键路径和源码复核。

单卡数据直接对该卡的 `kernel_details.csv` 执行脚本。`op_statistic.csv` 的算子统计用于交叉核对调用次数和累计耗时；`step_trace_time.csv` 用于核对候选算子是否位于主要 Step 时间段。

### 脚本结果的使用要求

执行脚本后必须读取生成的 JSON，并将 `kernels` 列表作为后续算子分析的输入。至少检查：

- `status`：筛选 `repeated_short_kernel_candidate` 和 `pipeline_balance_candidate`；
- `calls`、`total_duration_us`、`duration_share_pct`：判断时间影响和优先级；
- `mean_duration_us`、`total_wait_time_us`：判断微小 kernel、排队和等待开销；
- `mean_pmu_pipe_ratios`、`top_non_scalar_pmu_ratio`：判断流水线活动证据；
- `input_shapes`、`input_dtypes`、`accelerator_core`：定位 Shape、Dtype 和核类型相关因素；
- `reason`：作为启发式候选的初步解释。

脚本筛出的候选必须继续结合两个 CSV 中可用的 Stream、算子统计、Shape、调用次数和耗时字段复核。CSV 不包含完整依赖图时，不得声称已经确认数据依赖或融合合法，也不要把 `not_flagged` 理解为算子绝对没有优化空间。

## 第四步：阅读参考规则

- 发现计算瓶颈、Shape、数据搬运、AICPU、Block Dim、跨 Stream 等问题时，阅读 `references/failure_handbook.md`；
- 发现重复短算子、格式转换、Vector 序列或融合机会时，阅读 `references/fusion_rules.md`。

参考文档用于解释证据，不替代实际 profiling 数据。

## 第五步：排序发现并给出建议

优先级依次考虑：

1. 时间影响；
2. 证据强度；
3. 建议的可执行性；
4. 变更风险。

建议写成可验证的下一步实验：要改什么、哪个指标应改善、什么结果可以证实或否定假设。

## 输出格式

最终报告包含：

1. 结论摘要和置信度；
2. 关键耗时、次数、ratio、Stream 和算子证据；
3. 可能的多个影响因素；
4. 按影响排序的优化建议；
5. 缺少文件、字段限制或不完整 Step 数据等限制。

避免输出完整原始表、SQL 转储、没有时间影响证据的建议，或把启发式候选写成已确认根因。

## 降级模式

- 只有 `kernel_details.csv`：完成 kernel 和流水线分析，说明缺少算子级统计和 Step 背景；
- 只有 `op_statistic.csv`：完成调用次数和耗时排序，说明无法分析流水线、Wait Time、kernel 序列和 Step 背景；
- 缺少 `step_trace_time.csv`：继续分析两个主要 CSV，并说明缺少 Step 级关键路径证据；
- 字段缺失或 CSV 行无法解析：继续使用可用字段，并降低对应结论置信度。
