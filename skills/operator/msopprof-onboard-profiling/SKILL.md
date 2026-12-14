---
name: msopprof-onboard-profiling
description: 使用 msOpProf（msprof op 或 msopprof）采集昇腾 NPU 上运行的算子性能数据。适用于选择上板采集项、生成或执行采集命令，以及解读上板生成的 OPPROF_* 目录、指标 CSV、visualize_data.bin 和 trace.json。
license: MulanPSL-2.0
---

# msOpProf 上板采集与数据分析

根据用户意图选择流程。结论依据实际命令输出、输入文件和适用的字段定义。

## 触发条件

加载本技能的请求包括以下情况：

- 明确要求使用 `msprof op` 或 `msopprof` 在昇腾 NPU 上采集算子性能数据。
- 在 msOpProf 上板采集语境下询问支持的档位、指标、命令参数或重放方式。
- 分析已确认来自 msOpProf 上板采集的 `OPPROF_*`、指标 CSV、`visualize_data.bin` 或 `trace.json`。

仿真采集和其他工具的产物按对应流程处理。泛化的算子性能分析和瓶颈定位不单独触发。

## 请求分流

- **查询档位或指标。** 用本机帮助和 `--list-sets` 确认可用参数与档位。离线查字段定义使用 [指标查询脚本](scripts/lookup_metric.py)，标明结果来自内置目录。
- **询问用法或只要命令。** 按[上板采集](references/onboard-collection.md)选择采集项、输入和重放方式，给出命令及必要说明。
- **执行上板采集。** 按[上板采集](references/onboard-collection.md)确认工作目录、目标设备、运行参数和算子筛选条件。采集后用落盘的算子名、设备 ID 和实际产物验证目标是否命中。
- **分析已有结果。** 检查实际文件，按下文的结果分析流程处理。

## 结果分析

1. 使用 [采集结果检查脚本](scripts/inspect_collection.py) 列出 `OPPROF_*` 中的实际产物，按 [上板摘要](references/summary.md#查算子任务摘要) 定位设备和算子记录。
2. 指标 CSV 先运行 [CSV 检查脚本](scripts/inspect_csv.py)，再按[逐核指标](references/metrics.md)核对字段、产品口径和逐核维度。
3. `visualize_data.bin` 用 [查看可视化文件中的区段、字段和值](scripts/inspect_visualization.py) 对应的脚本检查，结合[算子耗时、Roofline 和核间负载数据存在哪些文件](assets/summary-catalog.json)核对采集项。
4. 机型和频率按[设备信息](references/hardware-info.md)核对。原生 `trace.json` 和可视化容器中的流水区段按[流水读取](references/timeline.md)解读。
5. 使用 [分析报告模板](../msot-msopprof-operator-profiler/references/analysis-report-template.md) 交付实际命令、关键读数、证据及判断。

指标比较前对齐设备、输入、目标算子、重放方式和核维度。`NA` 表示不可用或不适用。优化建议写明对应的验证指标。

## 目录输入

检查目录中的 README、运行脚本、可执行文件和已有采集结果。已有结果适用时直接分析。需要新增采集时先定位目标应用或配置，缺少必要参数时列出具体缺项。

## 失败和权限边界

- 按用户要求执行查询、采集或分析。采集输出使用独立目录，避免覆盖已有结果。
- 命令失败、算子未命中、指标缺失或数据为空时，报告实际阶段、错误和已有产物。
- 缺少 NPU 或无法确认工具版本时，注明结论来自离线检查或文档。

## 资源路由

采集和结果说明：

- [上板采集](references/onboard-collection.md)
- [上板摘要与专项数据说明](references/summary.md)
- [逐核指标](references/metrics.md)
- [设备信息](references/hardware-info.md)
- [流水读取](references/timeline.md)

字段说明：

- [各核性能指标的 CSV 列名和计算公式](assets/metric-catalog.json)
- [机型、设备编号、频率和 Block 数据](assets/hardware-info-catalog.json)
- [流水文件的位置、轨道和事件字段](assets/timeline-catalog.json)
- [算子耗时、Roofline 和核间负载数据](assets/summary-catalog.json)

检查工具：

- [按平台查询指标定义和公式](scripts/lookup_metric.py)
- [列出 OPPROF 目录中实际生成的文件](scripts/inspect_collection.py)
- [查看指标 CSV 的原始行、有效值和缺失值](scripts/inspect_csv.py)
- [查看可视化文件中的区段、字段和值](scripts/inspect_visualization.py)

## 验证与维护

维护字段目录或解析脚本后，在仓库根目录运行：

```bash
python3 -m pytest -q tests/skills/msopprof-onboard-profiling
```

修改指标目录后，分别查询受影响平台的字段，核对返回的公式和依赖。例如在仓库根目录查询 A5 的 Cube 活跃占比：

```bash
python3 skills/operator/msopprof-onboard-profiling/scripts/lookup_metric.py \
  --section PipeUtilization --field aic_cube_ratio --platform A5
```

字段覆盖多个平台时，确认每个平台都能从 `platform_details` 或字段的通用定义中读取所需的依赖。
