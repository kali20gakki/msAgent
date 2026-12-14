# msOpProf 使用与数据分析

按用户请求填写。只生成命令时，填写分析范围和执行信息。查询指标时可补充指标含义。执行采集、仿真或离线解析后，按实际产物填写后续小节。

## 分析范围

- **输入**　〈应用程序、引用算子 `.o` 的配置、仿真 dump、`OPPROF_*` 目录或单个文件〉
- **分析对象**　〈算子名称（`Op Name`）、设备（`Device Id`）和输入规格〉
- **分析问题**　〈要查询的指标与用法，或要回答的性能问题〉
- **指标与范围**　〈所选 Set 或指标组，完整 Kernel、`KernelScale` 代码区间或 MSTX 区间〉

## 执行信息

- **用户意图**　〈查询指标、生成命令、上板采集、运行仿真、导出仿真 dump 或分析已有结果〉
- **执行环境**　〈工作目录、msOpProf 与 CANN 版本〉
- **命令与参数**　〈建议命令或实际执行命令。采集时记录算子筛选条件、重放模式、预热和 L2 设置〉
- **执行状态**　〈实际退出状态和重要日志。失败时记录阶段、路径和报错〉
- **输出路径**　〈实际生成或用户提供的采集、仿真或导出目录〉

仅生成命令时，记录建议命令及需提供的输入。分析已有文件时，记录实际执行的离线检查命令与已知的采集配置。

## 产物检查

| 结果目录 | 实际存在的文件 | 算子名与 `Device Id` | 解析状态或异常 |
| --- | --- | --- | --- |
|  |  |  |  |

上板结果按实际 `OPPROF_*` 路径检查 `dump/op_basic_info.txt`、`OpBasicInfo*.csv`、指标 CSV、`trace.json` 和 `visualize_data.bin`。用落盘的 `Op Name` 与 `Device Id` 对应算子和设备。同一设备的同名算子有多条记录时，记录各自的文件路径和行号。仿真与 `msopprof simulator --export` 结果按输出目录检查逐核指令、源码热点和流水文件。

## 硬件环境

| 项目 | 实际值 | 来源和对分析的影响 |
| --- | --- | --- |
| 机型和设备 ID |  | `dump/op_basic_info.txt` 的 `Run Soc Version` 与 `Device Id` |
| 当前、额定频率（MHz） |  | `Current Freq` 和 `Rated Freq`，记录两者比例及偏差对本次判断的影响 |
| 逻辑启动规模 |  | `Block Dim` 与适用时的 `Mix Block Dim` |
| 逐核采集覆盖 |  | 按指标 CSV 的 `block_id` 和 `sub_block_id` 统计逻辑 Block 及 AIC/AIV 子核记录 |
| 设备物理 AI Core 数 |  | 引用明确记录物理核数的元数据。字段缺失时填写 `NA` |

## 主要发现

- **任务耗时**　〈来自 `OpBasicInfo*.csv` 或 `summary/summary.csv` 的 `Task Duration(us)`、目标记录和样本数〉
- **关键现象**　〈指出相关算子、设备、核或区间，写出联合指标读数及其支持的判断〉

## 证据

| 相对路径 | 行号、核或事件标识 | 字段或事件 | 观测值和单位 | 联合判断与可能原因 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

逐核指标写明 `block_id` 和 `sub_block_id`，聚合值注明选核范围、样本数、统计方式与 `NA` 的处理。跨文件组合指标时匹配同一执行记录和适用的核类型。

## 指标含义

| 字段 | 含义 | 单位 | 计算口径或数据来源 | 适用机型及核类型 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

填写报告引用的字段。采用参考范围时注明适用的机型、算子类型及来源。

## 数据可用性

| 涉及的文件、字段或核 | 可用状态 | 缺失、不适用、解析异常或来源冲突的已知原因 | 对结论的影响 |
| --- | --- | --- | --- |
|  |  |  |  |

保留 `0`、`NA` 和缺失字段各自的状态。覆盖范围按实际采到的指标行、流水轨道或热点记录说明。

## 数据比较

有多次采集或优化版本时填写。核对算子名、输入规格、设备、频率、重放、预热和统计口径。

| 结果或版本 | 可比条件与样本数 | 任务耗时和关联指标读数 | 差异与解释 |
| --- | --- | --- | --- |
|  |  |  |  |

占比变化结合绝对时间或次数解释。优化前后给出相同统计口径的完整目标耗时，注明数值是绝对差还是相对变化。

## Summary 摘要

上板采集产生两条及以上有效算子记录时，支持汇总的 msOpProf 版本会生成 `summary/summary.csv`。本节按实际汇总产物填写，单条算子记录查看 `OpBasicInfo*.csv`。

- **路径与记录数**　〈汇总 CSV 路径和有效执行记录数〉
- **目标记录**　〈行号、`Op Name` 和 `Device Id`〉
- **对应产物**　〈实际结果目录、`OpBasicInfo*.csv` 与可用于逐核分析的指标文件〉
- **汇总读数**　〈目标记录的任务耗时、Block Dim、频率等实际存在的字段〉

## 专项结果

填写与问题相关且有实际输入的项目。导出后可用 `timelines.json` 查找对应轨道文件及原始来源。

### 上板专项

| 专项 | 使能方式 | 支持场景 | 填写的证据与分析问题 |
| --- | --- | --- | --- |
| **PipeTimeline** | `--aic-metrics=PipeTimeline` | A5 | 从 `trace.json` 或 `visualize_data.bin` 记录采样核、各 Pipe 的活跃区间、空档与重叠。注明 `MarkStamp` 或 `TRACE_START` / `TRACE_STOP` 标记对应的代码阶段。 |
| **InstrTimeline** | `--aic-metrics=InstrTimeline`。用 `--instr-timeline-pipe` 选通路，编译加 `-g` 查看 PC 和调用栈。 | A5，覆盖 SIMT VF 和 SIMD VF 之外的指令。 | 从 `trace.json` 或 `visualize_data.bin` 记录采样核、Pipe、PC、指令起止、耗时及调用栈。每条 Pipe 最多记录 1024 个 PC，注明数据丢失日志。 |
| **WarpTimeline** | 独立插桩重放。 | A5 SIMT 算子。 | 从 `trace.json` 或 `visualize_data.bin` 按 `block_id`、`core_id`、`warp_id` 记录起止和耗时，比较同次重放的 Warp 长尾。注明插桩和轨道对齐方式。 |
| **PcSampling（上板 Warp Stall 热点）** | `--aic-metrics=PcSampling` | A5 SIMT 算子。 | 从 `visualize_data.bin` 记录热点函数、PC 或源码行、采样范围、`active` 及 Stall 原因的样本数或占比。 |
| **Roofline** | `--aic-metrics=Roofline` | A2/A3/A5 | 从 `visualize_data.bin` 记录计算类型与位宽、存储层级、算术强度、实测吞吐、理论上限及计算输入。 |
| **Source（源码热点）** | `--aic-metrics=Source`。编译加 `-g` 关联源码。 | A2/A3/A5 | 从 `visualize_data.bin` 记录设备、核、热点指令或源码行、计数与耗时。 |
| **通算流水** | 上板采集。自定义通算区间用 `PrintTimeStamp` 打点。 | A2/A3/A5 的 AI CPU 通信型 MC²、LCCL 或带通算打点的算子。 | 从 `trace.json` 或 `visualize_data.bin` 记录各设备或 rank 的通信与计算区间、关键等待、合图来源与时间对齐方式。 |

`PipeTimeline` 和 `InstrTimeline` 分次采集，全核运行时各展示 6 个采样核。`WarpTimeline` 可与其他上板流水合图。
### 仿真

- **来源**　〈`msopprof simulator` 运行应用或 `.o` 配置、`msopprof simulator --export` 解析已有 dump，或上板 `TimelineDetail` 随采生成的仿真结果。记录输入与结果目录〉
- **运行条件**　〈仿真目标机型、算子和构建、所选指标、`--core-id`、实际解析的 AIC/AIV 核，以及是否因 `--timeout` 得到部分流水。A5 独立运行仿真时记录 `--soc-version`〉
- **源码映射**　〈导出 dump 时记录是否包含对应的 `aicore_binary.o`，以及能否关联到源码行〉

| 专项 | 使能方式 | 支持场景 | 填写的证据与分析问题 |
| --- | --- | --- | --- |
| **指令流水与同步** | 默认启用。显式指定时用 `--aic-metrics=PipeUtilization,ResourceConflictRatio`。 | A2/A3/A5 仿真。 | 从 `simulator/` 内的 `trace.json` 或 `visualize_data.bin` 记录核、Pipe、指令起止、计算搬运空档和同步等待。 |
| **逐核指令与源码热点** | 仿真逐核输出。算子编译加 `-g` 关联源码。 | A2/A3/A5 仿真。 | 从 `core*_instr_exe*.csv` 记录 `instr`、`addr`、`pipe`、`call_count`、`cycles`、`running_time(us)` 及 `detail`，结合 `core*_code_exe*.csv` 或 `visualize_data.bin` 定位热点行。 |
| **GPR Count（活跃通用寄存器数）** | 随仿真源码热点生成。 | A2/A3。A5 以工具版本和实际产物为准。 | 从 `visualize_data.bin` 记录核、PC 或源码行的活跃寄存器数。源码行取关联指令的最大值，结合耗时定位寄存器压力。 |
| **Process Bytes（GM 搬运量）** | 随仿真源码热点或指令流水生成。 | A2/A3 仿真中涉及 GM 的搬运指令。 | 从 `visualize_data.bin` 的 `Process Bytes` 或 `trace.json` 事件的 `process_bytes` 记录字节数，注明指令或源码行、搬运方向及统计粒度。与 GM 无关的热点项记为 `NA`。 |
| **A5 UB Bank 冲突** | 随仿真指令流水展示。 | A5，仿真 dump 含 UB Bank 日志。 | 从指令流水的 `ub_bank_conflicts` 与 `ub_bank_conflict_locations` 记录读写冲突次数和位置，关联 Vector 指令、UB 布局或 stride。 |
| **PMSampling（内存通路吞吐率波形）** | 默认关闭。加 `--aic-metrics=PMSampling`。 | A2/A3 仿真，按全核统计，独立于 `--core-id` 筛选。 | 从 `trace.json` 或 `visualize_data.bin` 记录通路、时间区间和吞吐率变化。 |
| **Overhead（Scalar 头开销）** | 默认关闭。加 `--aic-metrics=Overhead`。 | A2/A3 仿真，Insight 展示需 26.1.0 或更新版本。 | 从仿真流水分别记录 `cache_time`（ICache 发出到进入 IQ）与 `ccu_time`（进入 IQ 到出队），关联到指令或代码阶段。 |

用仿真流水定位指令、同步与数据依赖，用上板 `Task Duration(us)` 评估算子的实际运行耗时。引用仿真程序运行时间时，单独标明其来源和口径。

## 结论

- **结果**　〈回答分析范围中的问题，引用关键证据〉
- **优化方向**　〈针对实际瓶颈，指出可调整的代码、Tiling 参数或搬运与同步策略〉
- **适用范围**　〈结论覆盖的输入、执行记录和仍需补充的数据或比较标准〉
