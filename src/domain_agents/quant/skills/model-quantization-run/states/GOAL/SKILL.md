# GOAL

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：把目标说清楚——模型、设备、落盘位置、每个数据集允许的精度损失。

| 项 | 内容 |
|---|---|
| 执行者 | human |
| 辅助技能 | — |
| 交付物 | 无文件——目标事实就是本状态提交的 observation |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：human。** Agent 只解析、补问、回显，不替人定目标。

## 字段

必填六个：`model_path`、`model_type`、`save_path`、`device_type`、`device_indices`、`accuracy_requirement`。
选填两个：`quant_spec`、`fp_baseline`。

**别的字段一律不要写。**（模板里另有 `status` / `state_failure` / `evidence` 三个固定信封，照模板的默认值填即可，不用向用户问。）

### 必填

| 字段 | 语义（要从用户那里拿到什么） | 规则 |
|---|---|---|
| `model_path` | **待量化的模型目录**：用户给的、原始（未量化）权重所在路径 | 只校验存在与路径可解析，不检查目录内容 |
| `model_type` | **模型身份**：模型叫什么，如 `Qwen3-8B`、`Qwen3.5-0.8B`；用户没给名字就先问，不要从路径或 config 猜 | HuggingFace 官方模型名或用户指定名字 |
| `save_path` | **量化权重写到哪**：跑完后量化模型落盘的目录，不是工作目录 | 每轮各占一个目录、不覆盖历史轮：写模板 `round_<N>/quantized`（`<N>` 由量化步骤换成当前轮），或给固定目录（会在其下建 `round_<N>`）；必须落在 `workdir` 内；GOAL 不创建它 |
| `device_type` | **用什么设备跑量化**：`npu` 或 `cpu` | 只这两个值；没有默认值，必须由用户给 |
| `device_indices` | **用哪几张卡**：本地卡索引列表，不是全局卡号 | `npu` 必填非空；`cpu` 允许 `[]`；没有默认值，必须由用户给 |
| `accuracy_requirement` | **精度门槛**：每个数据集允许比 FP 基线低多少 | 见下面「精度门槛」；它的 key 就是数据集清单 |

> `workdir` 由引擎给（run 的工作目录，见 `context.workdir`），**不写进 goal**；`save_path` 是它下面的子目录，
> 量化权重落在这里。两者别混。

### 选填

给了就照实记录，没给就留空、交给后续状态；**不要替用户编一个**。

| 字段 | 语义（要拿到什么） | 给了 / 没给 |
|---|---|---|
| `quant_spec` | 用户指定的**量化方案**：要哪种量化、哪些层不动等；格式照用户原话记录，不强行规范化 | 给了：STRATEGY 优先遵守；若含平滑/旋转/`anti_cfg` 这类精度恢复参数，策略侧不执行并在 `strategy.decision` 写明冲突。没给：不填 |
| `fp_baseline` | 用户**已有的浮点基线分数**：`{"datasets": {"<数据集>": {"score": <数字>}}}`，数据集名与 `accuracy_requirement.per_dataset` 的 key 一致 | 可以只给一部分数据集；没覆盖到的由浮点测评补齐。 |

### 精度门槛（`accuracy_requirement`）

| 字段 | 类型 | 必填 | 含义 |
|---|---|---|---|
| `per_dataset` | object | 是，且非空 | **它的 key 就是数据集清单**，不许再写 `eval_datasets` |
| `per_dataset.<ds>.max_loss` | number | 是 | 该数据集**允许的精度损失**，单位跟该数据集 `score` 一致：score 按 0–100 记，允许掉 1 分就写 `1.0`；score 按 0–1 记，允许掉 1% 写 `0.01`。必须 > 0 |

判定：`FP 基线 - 本轮分数 <= max_loss` 即达标；没有基线判不了，先补基线。
没有 `mode`、没有 `target`（绝对目标分）、没有全局 `max_loss`，这些都不接受。
`per_dataset` 里列了的数据集，`eval_result` 里必须都有分数与证据，缺一个都不算完成。

## 提交

模板见 [`templates/observation.json`](templates/observation.json)，六个目标字段直接平铺在顶层。
下面三个是模板自带的固定信封，照模板填，不用向用户确认：

| 字段 | 值 |
|---|---|
| `status` | `ok` |
| `state_failure` | `null` |
| `evidence` | `[]`（本状态没有产物文件） |

人放弃写 `decision=abort`。提交前把全部字段回显给人确认。

## 执行要点

- 用户只说“自动量化/精度调优”时，不追问实现细节；必填项缺任何一个都要向用户确认，不许自己猜或拿默认值顶上。
- 只写本文件列出的字段；用户多给的键不要塞进 observation，在回显里说明没采用。

## 失败码

| 码 | 什么时候写 |
|---|---|
| — | 本状态不写失败码：字段不合规由流程判定，人放弃写 `decision=abort` |
