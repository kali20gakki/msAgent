# Ascend Profiling Data Guide

## 1. 文档目的与范围

本文档用于帮助 Profiling Analyst 快速理解昇腾 Profiling数据的组织方式、各数据源提供的信息粒度，以及应该如何选择数据源。

本文只回答三个问题：

1.  Profiling 结果中有哪些数据文件和数据库？
2.  每类数据提供什么层级、什么粒度的信息？
3.  应该先使用现成的 CSV 数据视图，还是进一步查询 SQLite DB？

本文不展开数据库的完整 Schema、表间 JOIN 和具体
SQL。需要进行事件级查询或跨层关联时，统一参考 `db_queries.md`。

## 2. Profiling 数据组织

### 2.1 典型目录结构

一个 Rank 的 Profiling 输出通常组织在独立目录下。示意结构如下：

``` text
<uuid>_<pid>_<timestamp>_ascend_pt/
├── ASCEND_PROFILER_OUTPUT/
│   ├── step_trace_time.csv
│   ├── operator_details.csv
│   ├── api_statistic.csv
│   ├── op_statistic.csv
│   ├── kernel_details.csv
│   ├── analysis.db
│   └── ascend_pytorch_profiler_0.db
├── FRAMEWORK/
├── PROF_*/
├── profiler_info_<rank_id>.json
└── profiler_metadata.json
```

这是用于说明数据类别的示意结构，不代表每次采集都会生成全部文件。文件名、数量和目录内容可能随 CANN 版本及采集配置变化。


## 3. 数据源与信息粒度

### 3.1 CSV：预先整理的数据视图

CSV 是 Profiling 数据分析的优先入口。它们已经按 Step Trace、PyTorch API、CANN API、NPU Kernel 等维度整理，可以用于快速建立性能画像、发现热点和确定后续下钻方向。

| 文件                   | 信息层级 / 粒度               | 主要提供的信息                                                                  | 典型用途                       |
|------------------------|-------------------------|--------------------------------------------------------------------------|----------------------------|
| `step_trace_time.csv`  | Step Trace / 整体执行       | Computing、Communication、Overlapped、Free、Stage、Bubble、Preparing 等时间统计     | 了解整体执行时间构成                 |
| `operator_details.csv` | PyTorch API 明细          | API/Operator 名称、输入 Shape、Call Stack，以及 Host/Device Self/Total Duration 等 | 查看框架侧调用明细及其 Host/Device 耗时 |
| `api_statistic.csv`    | CANN/ACL Host API 统计    | 按 `Level` 和 API Name 汇总调用次数、总耗时、平均/最小/最大耗时等                              | 了解 CANN/ACL API 调用开销分布     |
| `op_statistic.csv`     | NPU Kernel 基于 OpType 统计 | 按 OP Type、Core Type 汇总调用次数、总耗时、平均/最小/最大耗时及占比                             | 初步识别 NPU Kernel 热点         |
| `kernel_details.csv`   | Device Kernel 执行明细      | Kernel 名称、Task/Stream、开始时间、Duration、Wait Time、Shape，以及可用的 AIC/AIV PMU 指标 | 下钻到具体 Kernel 执行及硬件活动       |

### 3.2 SQLite DB：细粒度事件数据

`ascend_pytorch_profiler*.db` 提供了单卡中全量的执行信息，`analysis.db` 提供了当前卡的通信算子细粒度信息。
CSV 适合快速查看预先整理的信息；当分析需要精确定位某次调用、关联不同执行层级的记录或进一步下钻时，应使用 SQLite DB。

#### `ascend_pytorch_profiler*.db`

该数据库提供细粒度的 Profiling 事件记录，涉及：

- PyTorch API 调用；
- CANN API 调用；
- Device Task；
- 计算任务描述；
- 通信大算子及其内部通信任务；
- 与上述记录相关的连接标识、时间信息和其他元数据。

主要用途是进行事件级查询和跨层执行关联，例如从一次 PyTorch API 调用追踪到相关 CANN API 和 Device Task，或从通信大算子下钻到内部通信任务。

具体表、字段、关联键、JOIN 条件及已验证 SQL 统一维护在 `db_queries.md`。

#### `analysis.db`

该数据库用于通信相关的专项分析。根据采集版本和实际Schema，提供通信矩阵、传输量、带宽等信息。

使用前必须检查当前数据库实际包含的表和字段。不要假设每份 Profiling 数据都包含相同的通信表。

通信域级分析可能需要结合多个 Rank 的数据。

### 3.3 元信息文件

常见元信息文件包括：

- `profiler_info_*.json`
- `profiler_metadata.json`

它们用于辅助确认 Profiling 采集信息、数据来源和运行环境。只有在需要确认采集范围、Rank 或环境信息时才读取，并以实际 JSON 内容为准。

### 3.4 不建议直接读取的数据

| 文件或目录                                             | 定位                 | 使用原则                                                                                 |
|---------------------------------------------------|--------------------|--------------------------------------------------------------------------------------|
| `trace_view.json`                                 | 大规模时间线事件数据         | 不建议 Agent 直接读取完整文件。常规分析优先使用 CSV 和 DB；只有在现有数据不足以回答明确的时间线问题时，才通过脚本按时间范围和事件类型过滤、提取必要片段。 |
| `communication.json`, `communication_matrix.json` | 单卡通信数据             | 默认不读取，和 `analysis.db` 数据一致，优先读取 `analysis.db`。                                       |
| `FRAMEWORK/`                                      | Framework 原始数据     | 默认不读取。只有在现有结构化数据无法回答问题且明确需要原始框架数据时才进一步检查。                                            |
| `PROF_*/`                                         | CANN / Device 原始数据 | 默认不读取。只有在 DB、CSV 等已生成数据不足且有明确分析目标时才进一步处理。                                            |


## 4. 两种数据获取方式及使用策略


### 4.1 方式一：CSV——利用预生成的数据视图

CSV 提供已经整理好的统计信息或执行明细，适合快速回答：

- 整体执行时间主要分布在哪些部分？
- 哪些 PyTorch API 调用较多或 Host/Device 耗时较高？
- 哪些 CANN/ACL API 的累计调用耗时较高？
- 哪些 NPU Operator 是主要耗时项？
- 具体 Kernel 的执行时间、Wait Time 和硬件活动表现如何？

根据问题选择必要的 CSV，不要求每次读取全部文件。CSV
的价值是快速建立性能画像、发现值得进一步调查的现象。

### 4.2 方式二：SQLite DB——精确查询与事件级关联

当 CSV 提供的信息不足以回答具体问题时，再查询 DB，例如：

- 需要定位某一次 PyTorch API 调用，而不只是查看 API 统计；
- 需要追踪 PyTorch API、CANN API 与 Device Task 之间的关联；
- 需要从某个通信大算子下钻到内部通信任务；
- 需要检查任务标识、时间区间和关联记录；
- 需要获取 CSV 未提供的数据试图、统计信息。


## 5. 数据使用边界

1.  **先检查文件是否存在。** 不同采集配置和版本可能缺少部分 CSV、DB 或可选表。
2.  **以实际文件为准。**
    字段、单位、数据粒度和可用内容应通过当前文件表头、Schema 和样例记录确认。
3. **保留数据来源和范围。** 分析结果应能说明来自哪个
    Rank、哪个文件或数据库、哪个时间范围及何种统计口径。
