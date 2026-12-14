# 上板摘要与专项数据说明

`summary-catalog.json` 是按采集项查找上板产物的目录。查算子耗时、频率和启动规模时看 `fields`，查 Roofline、核间负载、热点或流水时看 `record_types` 下对应采集项的 `sources`。[摘要目录](../assets/summary-catalog.json)

## 目录字段怎么读

| JSON 键 | 用法 |
| --- | --- |
| `schema_version` | 目录格式版本。 |
| `native_sources` | 算子基础信息的原生来源和各来源能提供的内容。 |
| `output_file`、`format` | 已有离线摘要的文件名与结构说明。输入中已有 `summary.json` 时，`native_summaries` 对应原生汇总 CSV，`operator_records` 对应各算子结果目录的基础记录。 |
| `fields` | 摘要键与原始 CSV 列名的映射，包括类型、单位和含义。 |
| `record_types` | 各采集项的适用平台、数据粒度、读取位置和分析方法。 |
| `record_types.<采集项>.sources[]` | `file` 定位文件，`section_id` 定位 `visualize_data.bin` 的区段，`field` 定位区段里的键。 |

当前上板脚本直接读取原始产物。目录扫描脚本返回文件清单，CSV 和可视化区段脚本将各自的读取结果以 JSON 写到标准输出。从 `OPPROF_*/` 开始分析时，可直接按下文查原始记录。

## 查算子任务摘要

优先打开目标算子结果目录的 `OpBasicInfo*.csv`。多次执行时用算子名、逻辑设备编号和原始行号确认目标。支持汇总的版本在获得至少两条有效上板记录时写出 `summary/summary.csv`，可用于检索多条执行。基础 CSV 缺失时查同目录的 `visualize_data.bin` 区段 5，再用 `dump/op_basic_info.txt` 补充机型、设备和启动规模。

| 摘要键 | CSV 列 / 区段 5 字段 | 含义与用途 |
| --- | --- | --- |
| `op_name`、`op_type` | `Op Name`、`Op Type` / `name`、`op_type` | 算子名与核类型。按 Cube、Vector 或 MIX 选择逐核指标。 |
| `device_id`、`pid` | `Device Id`、`Pid` / `device_id`、`pid` | 逻辑设备编号与进程 ID。用于区分同名结果。 |
| `task_duration_us` | `Task Duration(us)` / `duration` | 任务耗时，单位为微秒。Kernel 重放看对应设备任务，range 重放结合采集命令确认该读数覆盖的任务或区间。 |
| `block_dim`、`mix_block_dim` | `Block Dim`、`Mix Block Dim` / `block_dim`、`mix_block_dim` | 逻辑启动规模与落盘的 MIX Vector Block 数。 |
| `current_frequency_mhz`、`rated_frequency_mhz` | `Current Freq`、`Rated Freq` / `cur_freq`、`rated_freq` | 实际采集频率与额定频率，单位为 MHz。用于核对跨次采集条件。 |

MIX 的 Cube 与 Vector 活动时间可以重叠，算子耗时取同一条任务记录的 `Task Duration(us)`。机型、设备和逐核覆盖的查法见 [上板设备信息](hardware-info.md)。

## 查专项指标

| 采集项 | 读取位置及分析用途 |
| --- | --- |
| `Default` | 逐核指标读对应 CSV。分 Block 比较计算和搬运时按 `block_id`、`sub_block_id` 对齐。区段 6、7 提供计算负载，区段 8、9 提供存储访问图表。[上板逐核指标](metrics.md) |
| `Occupancy` | 区段 12 的 `op_detail`。按同类子核比较周期，结合 GM 读写量和 L2 命中率检查负载长尾。 |
| `Roofline` | 区段 13 的 `multiple_rooflines`。按计算类型和存储通路匹配实测点，`point` 依次为算术强度和实测吞吐。 |
| `MemoryDetail` | 区段 8、9 查看存储访问，区段 14 的 `Cacheline Records` 查看有效的 Cache Line 热点。MTE1/MTE2 活跃带宽读 `PipeUtilization*.csv` 中实际存在的列。 |
| `Source`、`PcSampling` | 区段 3、4 查源码行和指令 PC。A5 的 `PcSampling` 可在区段 15 的 `top_stall_reason_table` 查有效的未发射样本统计。 |
| `PipeTimeline`、`InstrTimeline`、`WarpTimeline`、通算流水 | 读 `trace.json` 或区段 2。A5 的 Pipe 流水记录各通路忙碌区间，指令流水记录上板指令时序。Warp 和通算按各自的轨道与时间基准分析。[上板流水读取](timeline.md) |
| `KernelScale` | 用 `OpBasicInfo*.csv` 定位算子，在所选指标 CSV 中读取指定代码区间的指标。比较前核对标记区间和耗时口径。 |

区段 ID 和字段名描述可查的位置。报告引用实际文件中的值。多个采集项共用区段时，结合采集命令和实际字段确认对应的读数。

## 离线查询示例

在 `msopprof-onboard-profiling/` 下执行，替换为实际结果路径。

```bash
python3 scripts/inspect_csv.py /path/to/OpBasicInfo.csv --field 'Task Duration(us)' --max-rows 10
python3 scripts/inspect_visualization.py /path/to/visualize_data.bin --feature OpBasicInfo --field duration
python3 scripts/lookup_metric.py --source visualization --section Roofline --field point
```

CSV 读数在 `rows[].values`，原始行号在 `rows[].line`。区段字段查询返回 `matches[]`，其中 `value` 是读数，`section`、`offset` 和 `path` 用于追溯来源。查看完整区段时加 `--include-payloads`，原生内容在 `sections[].payload`。目录查询返回字段定义，实测值从实际结果读取。
