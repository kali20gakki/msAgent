# Profiler 性能分析与调优

## 1. 简介

`Profiler` 是面向 Ascend NPU 训练、推理和强化学习场景的性能分析 Agent。你可以用自然语言查询单卡或集群的 Profiling 数据，找出耗时集中的阶段，再追问哪些算子、通信操作或调度事件值得优先排查。

| 采集与校验 → | 查询与拆解 → | 专项诊断 → | 优化与验证 |
|---|---|---|---|
| 数据是否完整？ | 时间花在哪个阶段？ | 哪些证据能解释耗时？ | 改动后性能有何变化？ |

已有性能数据时，可以直接从查询或诊断开始。

## 2. 核心能力

### 2.1 功能分类

Profiler 提供以下 9 类专项能力，涵盖 18 个 Skill。提问时无需指定 Skill 名称。点击表中的链接可查看适用场景和输入要求。

| 一级分类 | 二级能力 | Skill 名称 | 功能说明 |
|---|---|---|---|
| 性能数据采集 | 采集代码适配 | [ascend-profiler-collect-adaption](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-profiler-collect-adaption/SKILL.md) | 在训练或推理代码中接入 `torch_npu.profiler`，设置采集范围。参见[SGLang 与 slime-ascend 采集适配](../best_practices/ascend-profiler-collect-adaption-practice.md) |
| | 数据质量检查 | [ascend-profiler-data-validation](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-profiler-data-validation/SKILL.md) | 检查采集状态、文件完整性和关键配置 |
| 性能数据解析与查询 | 自然语言查数 | [ascend-profiler-db-explorer](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-profiler-db-explorer/SKILL.md) | 将问题转换为 SQL，查询 Profiling 数据库并按需导出 CSV |
| | 分析工具调用 | [ascend-msprof-analyze-cli](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-msprof-analyze-cli/SKILL.md) | 调用 `msprof-analyze` 进行性能统计、比对和诊断 |
| | 场景化性能拆解 | [msagent-profiler-breakdown](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/msagent-profiler-breakdown/SKILL.md) | 基于 DB 识别业务阶段，拆解阶段和单次执行的耗时 |
| 计算性能分析 | 计算瓶颈分析 | [ascend-computation-analysis](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-computation-analysis/SKILL.md) | 定位算子热点，排查数据搬运、动态形状开销和融合机会 |
| | 算力利用率计算 | [op-mfu-calculator](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/op-mfu-calculator/SKILL.md) | 根据算子形状、执行时间和硬件峰值算力计算 MFU |
| | 算力利用率实测 | [op-mfu-profiler](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/op-mfu-profiler/SKILL.md) | 运行程序采集数据，分析实际算力和 MFU。参见[MindSpeed-LLM 算子 MFU 实测](../best_practices/op-mfu-profiler-practice.md) |
| 调度性能分析 | Host 调度分析 | [ascend-schedule-analysis](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-schedule-analysis/SKILL.md) | 结合设备空闲区间和算子下发时序，排查 Host 侧瓶颈 |
| | CPU 绑核分析 | [mindstudio-cpu-binding](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/mindstudio-cpu-binding/SKILL.md) | 检查 CPU 亲和性、NUMA 位置、线程配置和绑核冲突 |
| 通信与集群分析 | 集合通信分析 | [ascend-communication-analysis](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-communication-analysis/SKILL.md) | 分析通信耗时、带宽及计算与通信的重叠情况 |
| | 快慢卡分析 | [ascend-cluster-fast-slow-rank-detector](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-cluster-fast-slow-rank-detector/SKILL.md) | 对比各 Rank 的耗时，定位异常 Rank 和负载不均衡现象 |
| 显存分析 | 显存占用分析 | [memory-analysis](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/memory-analysis/SKILL.md) | 使用 msMemScope 拆解显存占用，对比不同 Step，排查泄漏和 OOM |
| | 显存快照分析 | [ascend-npu-snapshot-analyzer](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-npu-snapshot-analyzer/SKILL.md) | 分析 PyTorch 内存快照中的峰值、碎片和分配记录，生成交互式 HTML 报告 |
| 性能对比分析 | 单卡性能对比 | [ascend-prof-compare](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-prof-compare/SKILL.md) | 对比 GPU 与 NPU 或两次 NPU 运行的数据，生成差异报告 |
| | 集群性能对比 | [ascend-cluster-compare](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-cluster-compare/SKILL.md) | 对比两组集群 Profiling 数据，定位性能变化 |
| 推理服务分析 | 服务指标诊断 | [prometheus-metrics-analyzer](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/prometheus-metrics-analyzer/SKILL.md) | 结合 Prometheus 历史指标，分析 vLLM、vLLM-Ascend 或 SGLang 的时延和吞吐变化 |
| 性能优化 | 融合算子替换 | [ascend-fusion-op-replace](https://gitcode.com/Ascend/msagent/blob/master/skills/profiler/ascend-fusion-op-replace/SKILL.md) | 识别可融合的 PyTorch 代码，替换为 `torch_npu` 融合算子并验证性能和精度。参见[DeepSeek-V4 融合算子替换](../best_practices/op-fusion-replace-practice.md) |

> 数据校验、DB / CSV / Trace 分析与导出、阶段拆解、算子热点与 MFU 分析、Host 调度分析、通信与快慢卡诊断以及官方资料核验目前处于 Beta 阶段。

### 2.2 专业工具与知识支持

| 工具 | 使用场景 |
|---|---|
| `msprof-mcp` | Profiler 优先通过该工具读取 Profiling 数据，统计算子耗时、查询 DB、分析 Trace 或导出结果。 |
| `ascend-doc-mcp` | 咨询 msprof、CANN 等工具和接口时，Profiler 可委派 `ascend-knowledge` 子代理查询官方文档与开源仓库，核对来源和适用版本。 |

## 3. 快速上手

### 3.1 启动 Profiler

按[快速入门](../quick_start/msagent_quick_start.md)完成安装和模型配置后，在能够访问性能数据的环境中运行以下命令。

```bash
msagent -a Profiler
```

### 3.2 准备性能数据

根据要解决的问题选择输入。将下文示例中的 `/path/to/` 替换为实际路径。

| 想解决的问题 | 建议提供的数据 |
|---|---|
| 还没采集数据，如何接入采集接口？ | 训练或推理脚本路径、框架名称和希望采集的阶段 |
| 采集是否成功？各阶段分别耗时多久？ | 完整的 `*_ascend_pt/` 目录，阶段拆解需包含对应阶段的 `ascend_pytorch_profiler_*.db` |
| 哪类算子最耗时？具体是哪组输入形状？ | `op_statistic.csv` 用于类型汇总，`kernel_details.csv` 或 DB 用于查看明细 |
| 设备为什么空闲？ | 包含 Host 和 Device 事件的 `trace_view.json` 或 Profiling DB |
| 哪张卡慢？通信是否异常？ | 同一次采集的多 Rank 数据目录、并行策略和异常时段 |
| 显存峰值在哪里？ | msMemScope 数据或由 `_dump_snapshot()` 导出的可信内存快照 |
| 推理服务的时延为什么升高？ | Prometheus 数据源、服务名称、异常时间段和对照时间段 |
| 优化是否有效？ | 标明基线和实验组的两份 Profiling 数据，以及两次运行的负载和配置差异 |

### 3.3 推荐提问方式

分析已有数据时，给出**数据路径、关注的问题和期望的输出**。如果有多张卡或多个阶段，再指定 Rank、Step 或阶段名称。

> 请分析 `/path/to/rank0_ascend_pt/ASCEND_PROFILER_OUTPUT/op_statistic.csv`，按累计耗时列出前三类算子，用表格展示调用次数、累计耗时和占比。

拿到结果后，可以在同一会话中继续追问。

> 请结合同目录的 `kernel_details.csv`，按输入形状拆解排名第一的算子。平均单次耗时最高和累计耗时最高的是同一组吗？

| 其他常见需求 | 示例提示词 | 效果展示 |
|---|---|---|
| 导出统计结果 | 查询 `/path/to/ascend_pytorch_profiler_0.db`，按算子类型汇总耗时，降序导出为 CSV。 | [查看 DB 导出示例](../figures/db-export.png) |
| 查询工具用法 | msprof 如何编译出 run 包？请注明参考资料和适用版本。 | [查看 msprof 咨询示例](../figures/msprof-build.png) |

## 4. 典型场景与效果展示

### 4.1 性能数据采集与校验

首次采集时，可以先让 Profiler 在训练脚本中标出采集位置。采集完成后，检查数据是否足以支持后续分析。

> 请查看 `/path/to/train.py`，给出只采集预热后 3 个 Step 的方案，先不要修改代码。

> 请检查 `/path/to/xxx_ascend_pt/` 的采集状态和关键配置，列出缺失的文件及受影响的分析项。

<img src="../figures/profiler-data-check.png" alt="Profiling 采集状态和数据完整性检查结果" width="800">

### 4.2 性能拆解与瓶颈定位

以 verl 强化学习为例，先比较各阶段耗时，再检查最耗时阶段内的计算、通信和设备空闲时间。

> 请分析 `/path/to/verl_profiling/` 下的多份 DB，拆解 rollout、actor 更新和 log_prob 计算等阶段的耗时，生成报告并说明数据覆盖范围。

<img src="../figures/profiling_breakdown.png" alt="verl 强化学习阶段耗时、计算与通信时间及设备空闲时间拆解报告" width="800">

示例中，`actor_update` 占已拆解的四个阶段总耗时的 53.2%。下一步可以从设备空闲区间入手。

> 请找出 `actor_update` 中最长的 3 段设备空闲区间，结合 Host 下发和集合通信事件，说明下一步应排查什么。

### 4.3 集群快慢卡分析

当多个 Rank 的执行进度不一致时，比较相同步骤中的计算和通信耗时，区分执行慢与等待时间长的情况。

> 请分析 `/path/to/cluster_profiling/` 中是否存在快慢卡，列出异常 Rank、与其他 Rank 的耗时差异及可能原因。

<img src="../figures/slow-rank-detect.png" alt="集群快慢卡检测与异常 Rank 分析结果" width="800">

### 4.4 算子 MFU 分析

计算矩阵乘法的算力利用率（MFU）时，需要核对输入形状、执行时间、计算精度及对应的硬件峰值算力。

> 请基于 `/path/to/kernel_details.csv` 计算 Ascend 910B3 上 MatMulV3 的 MFU，说明峰值算力取值和计算公式，按输入形状汇总结果，并列出有效样本数。

<img src="../figures/kernel-details-mfu-file.png" alt="MatMulV3 的 MFU 分布、有效样本数及不同输入形状的对比" width="800">

### 4.5 性能对比分析

以 Qwen2.5-7B 单卡推理为例，基线组全程使用 Eager，对比组仅在 Decode 阶段启用 ACL Graph。两组使用相同的输入和 BF16 精度，均预热 5 次后采集一次 Prefill 和一步 Decode。

> 请以 `/path/to/eager_ascend_pt/` 为基线，对比 `/path/to/aclgraph_ascend_pt/` 的性能数据。分别列出端到端耗时、设备计算时间和空闲时间的变化，找出累计耗时增减最多的算子，并生成 HTML 对比报告。

<img src="../figures/profiler-performance-compare.png" alt="Eager 与 ACL Graph 总体性能对比，端到端耗时减少 9.90 ms，设备空闲时间减少 9.95 ms" width="800">

本次采集的端到端耗时从 735.51 ms 降至 725.61 ms。设备空闲时间减少了 9.95 ms，计算时间仅增加了 0.05 ms。报告提示采集开销可能放大耗时，实际推理收益还需关闭 Profiling 后多次复测。

查看算子明细时，先核对两组的调用次数和算子名称。本例中，`vllm::unquantized_gemm` 仅出现在基线组，`npu_fx_compiler inference` 仅出现在对比组。图执行可能改变耗时的归属，不能仅凭某一行耗时降为零判断计算已消除。
