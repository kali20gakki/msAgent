# Ascend PyTorch Profiler 基础 SQL

## 1. 使用约定

- **只读访问**：以只读方式打开 SQLite，例如：

  ``` python
  import sqlite3

  conn = sqlite3.connect(
      "file:/absolute/path/ascend_pytorch_profiler_0.db?mode=ro",
      uri=True,
  )
  ```

- **时间单位**：当前已验证样例中的时间戳及 `duration_ns` 均以 ns 为单位。`PYTORCH_API.startNs/endNs` 在已验证样例中为 TEXT，进行时间计算时应显式转换为 INTEGER。
- **查询范围**：基础 SQL 不固定Rank、设备、时间窗口或结果数量。实际执行大表查询时，根据分析目标增加过滤、聚合或合理的`LIMIT`，不要将全库记录直接输出到上下文。
- **Schema 检查**：执行前先确认目标库存在所需表和字段。可使用 SQLite 的  `sqlite_master`、`PRAGMA table_info(...)`等方式检查；不要假设不同采集配置包含完全相同的表。

## 2. 主要数据表及关联关系

本节只说明基础 SQL 涉及的主要表及已确认的关联键，不列出每张表的完整字段 Schema。需要字段细节时，Agent 应根据当前目标数据库自行检查。

### 2.1 计算任务

| 数据表              | 关联关系                                             | 用途                                      |
|---------------------|------------------------------------------------------|-------------------------------------------|
| `TASK`              | `TASK.globalTaskId = COMPUTE_TASK_INFO.globalTaskId` | 将 Device Task 执行记录与计算任务描述关联 |
| `COMPUTE_TASK_INFO` | `name`、`opType` 通过 `STRING_IDS.id` 映射           | 还原计算任务名称和类型                    |
| `TASK`              | `taskType` 通过 `STRING_IDS.id` 映射                 | 还原 Device Task 类型                     |

### 2.2 Host API 与 Device Task

| 数据表                                 | 关联关系                                                                    | 用途                                             |
|----------------------------------------|-----------------------------------------------------------------------------|--------------------------------------------------|
| `CANN_API` ↔ `TASK`                    | `CANN_API.connectionId = TASK.connectionId`                                 | 关联 CANN API 与 Device Task                     |
| `PYTORCH_API` → `CONNECTION_IDS`       | `PYTORCH_API.connectionId = CONNECTION_IDS.id`                              | 将 PyTorch API 的连接标识映射为下游 connectionId |
| `CONNECTION_IDS` → `CANN_API` / `TASK` | `CONNECTION_IDS.connectionId = CANN_API.connectionId` / `TASK.connectionId` | 从 PyTorch API 继续追踪 CANN API 或 Device Task  |

注意：`PYTORCH_API.connectionId` 不能直接等同于 `TASK.connectionId` 或
`CANN_API.connectionId`，需要经过 `CONNECTION_IDS`
映射。关联可能是一对多，不能默认一条 Host API 只对应一条 Device Task。

### 2.2.1 PyTorch API → CANN API → Task 关联示例

以下 SQL 从 `TASK` 出发，反向关联 CANN API 和 PyTorch API，展示 `PYTORCH_API → CONNECTION_IDS → CANN_API / TASK` 的连接关系，并通过 `STRING_IDS` 还原名称与任务类型。时间字段及耗时单位均为 ns。

```sql
SELECT
    t.globalTaskId AS global_task_id,
    t_str.value AS task_type,
    ROUND(t.startNs) AS task_start_ns,
    ROUND(t.endNs) AS task_end_ns,
    ROUND(t.endNs - t.startNs) AS task_duration_ns,

    c_str.value AS cann_api_name,
    ROUND(c.startNs) AS cann_start_ns,
    ROUND(c.endNs) AS cann_end_ns,
    ROUND(c.endNs - c.startNs) AS cann_duration_ns,

    p_str.value AS pytorch_api_name,
    ROUND(p.startNs) AS pytorch_start_ns,
    ROUND(p.endNs) AS pytorch_end_ns,
    ROUND(p.endNs - p.startNs) AS pytorch_duration_ns

FROM TASK t
LEFT JOIN CANN_API c ON t.connectionId = c.connectionId
LEFT JOIN CONNECTION_IDS conn ON conn.connectionId = t.connectionId
LEFT JOIN PYTORCH_API p ON p.connectionId = conn.id
LEFT JOIN STRING_IDS c_str ON c.name = c_str.id
LEFT JOIN STRING_IDS p_str ON p.name = p_str.id
LEFT JOIN STRING_IDS t_str ON t.taskType = t_str.id;
```

`LEFT JOIN` 保留未匹配到上游 API 的 Task，对应 API 字段为 `NULL`；一对多关联可能使同一 Task 出现多行，不应直接累加关联结果中的 Task 耗时。实际执行时按需增加过滤条件或 `LIMIT`。本例保留 `ROUND` 写法；若时间字段为 TEXT，按使用约定显式转换为 INTEGER 后计算。

### 2.3 调用栈与 MSTX 辅助表

| 数据表                                 | 关联关系                                          | 用途                        |
|----------------------------------------|---------------------------------------------------|-----------------------------|
| `PYTORCH_API` → `PYTORCH_CALLCHAINS`   | `PYTORCH_API.callchainId = PYTORCH_CALLCHAINS.id` | 定位 PyTorch API 的调用栈   |
| `PYTORCH_CALLCHAINS` → `STRING_IDS`    | `PYTORCH_CALLCHAINS.stack = STRING_IDS.id`        | 还原栈帧字符串              |
| `MSTX_EVENTS` → `STRING_IDS`           | `domainId`、`message` 分别关联 `STRING_IDS.id`    | 还原 MSTX Domain 和事件名称 |
| `MSTX_EVENTS` → `ENUM_MSTX_EVENT_TYPE` | `eventType = ENUM_MSTX_EVENT_TYPE.id`             | 还原 MSTX 事件类型          |

