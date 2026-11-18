---
name: ascend-msprof-analyze-cli
description: 使用 msprof-analyze 分析 Ascend profiling 数据；包含工具检查、pip 安装、集群分析模式选择和结果处理要求。
---

# msprof-analyze 使用说明

## 工具用途

MindStudio Profiler Analyze（`msprof-analyze`）对已采集的 AI 训练与推理 profiling 数据进行统计、比对和诊断，用于定位计算、通信、调度及集群性能瓶颈。本工具负责离线分析，数据需提前采集和解析。

本文面向 agent，主要说明通过 `-m` 选择分析能力的集群进阶分析（Recipe）流程。数据组织见 [data_guide.md](data_guide.md)，事件级 SQL 查询见 [db_queries.md](db_queries.md)。

## 1. 检查与安装

在实际执行分析的 Linux/Ascend 环境中运行，检查与安装必须使用同一 Python 环境：

```bash
command -v msprof-analyze
msprof-analyze --help
```

命令路径存在且帮助命令退出码为 0，才视为工具可用；从帮助中确认所需模式及参数。工具已可用时直接使用，无需重复安装或升级。

若命令不存在，在目标 Python 环境中通过 pip 下载并安装：

```bash
python3 -m pip install msprof-analyze
# 需要固定版本时，将 <version> 替换为与采集工具/CANN 匹配的版本号
python3 -m pip install 'msprof-analyze==<version>'
```

以上安装命令二选一。安装后重新执行路径检查及 `msprof-analyze --help`，并用 `python3 -m pip show msprof-analyze` 确认安装版本和位置。若包已安装但命令不存在，检查虚拟环境是否激活、该环境的可执行文件目录是否在 `PATH` 中。若命令启动失败，按实际报错排查依赖；安装或验证失败时停止分析并报告原因。

## 2. 准备输入

- `-d` 指向同一次采集的集群数据根目录，包含各 Rank 的 profiling 子目录，保留原有目录结构。
- 本文列出的 Recipe 模式需要 DB 数据；Ascend PyTorch Profiler 可在离线解析时指定 `export_type=["db"]`。
- 通信带宽和通信矩阵分析建议采集时设置 `profiler_level` 为 `Level1` 或更高；缺失的采集信息无法通过分析补齐。

## 3. 选择分析模式

按用户问题选择最相关的 `-m` 模式，支持范围以当前版本帮助为准。

| 分析目标 | `-m` 模式 |
| --- | --- |
| 拆解迭代耗时，定位整体瓶颈 | `cluster_time_summary` |
| 汇总 Device 计算算子 | `compute_op_sum` |
| 检查 AI Core 频率及空闲情况 | `freq_analysis` |
| 汇总通信时间和带宽 | `communication_time_sum` |
| 汇总通信算子 | `hccl_sum` |
| 识别慢 Rank 及其影响 | `slow_rank` |
| 汇总 CANN API | `cann_api_sum` |
| 分析 Device 大块空闲时间及原因 | `free_analysis` |

## 4. 执行与结果处理

```bash
msprof-analyze -m <mode> -d <cluster_data_path> -o <output_path>
```

例如：

```bash
msprof-analyze -m cluster_time_summary -d ./cluster_data -o ./output
msprof-analyze -m free_analysis -d ./cluster_data -o ./output
```

- 若当前模式支持 `--agent`，追加该参数以获取面向 agent 的输出；否则读取生成的结果文件。
- 不同版本的进阶分析与 `cluster` 子命令支持的模式不同，不要直接互换。执行前以本地 `--help` 确认，不依赖省略 `-m` 的默认行为。
- 仅在模式支持且数据中存在对应 ID 时使用 `--rank_list`、`--step_id`。不要默认添加 `--force`，该参数会跳过部分文件检查。
- 检查退出码和实际输出文件，报告所用模式、数据范围、结果路径、关键指标及结论。失败或输出为空时报告原因，不生成分析结论。
- 时间单位以结果字段或工具说明为准；需要换算时明确原单位和目标单位，不将所有时间字段直接视为毫秒。

官方参考：[安装指南](https://github.com/Ascend/msprof-analyze/blob/master/docs/en/getting_started/install_guide.md)、[进阶分析及参数说明](https://github.com/Ascend/msprof-analyze/blob/master/docs/zh/advanced_features/README.md)。
