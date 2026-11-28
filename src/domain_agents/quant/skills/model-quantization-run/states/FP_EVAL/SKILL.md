# FP_EVAL

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：补出量化前的浮点基线（缺哪个数据集测哪个，整 run 只测一次），作为后续损失判定的参照。

| 项 | 内容 |
|---|---|
| 执行者 | subagent |
| 辅助技能 | 按需自选（按技能描述找） |
| 交付物 | [`templates/fp_baseline.json`](templates/fp_baseline.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent（浮点基线模式）。**

## 输入

全部从 context 取，不读文件：

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 要评测的浮点模型 |
| `device_type` | `context.states.GOAL` | 起什么服务 |
| `device_indices` | `context.states.GOAL` | 用哪几张卡 |
| `accuracy_requirement.per_dataset` | `context.states.GOAL` | 要测哪些数据集；key 就是清单 |
| `fp_baseline` | `context.states.GOAL`（选填，可只给一部分） | 已有的直接沿用；只补缺的数据集 |
| `workdir` | `context.workdir` | 输出根；基线写 `fp_baseline.json`，原始输出写 `eval/fp/` 下 |

## 输出

### 交付物 `fp_baseline.json`（run 级，不按轮分目录）

| 字段 | 含义 |
|---|---|
| `model_kind` | 固定 `fp` |
| `model_path` | 被评测的浮点模型路径 |
| `datasets.<数据集>.score` | 该数据集基线分 |
| `datasets.<数据集>.config_digest` | 评测配置摘要 |
| `datasets.<数据集>.evidence` | 原始输出/日志的 `path` + `sha256` |
| `state_failure` | 失败码；成功为 `null` |
| `source` | 失败来源（`kind` / `code` / `message`）；成功为 `null` |

### observation

| 字段 | 值 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `fp_baseline_path` | 交付物相对路径，固定 `fp_baseline.json` |
| `baseline` | `{"<数据集>": <分数>}`，后续判定直接用它 |
| `evidence` | 指向 `fp_baseline.json` 的 `path` + `sha256` |

## 执行步骤

1. 按「输入」取齐事实；只测 `per_dataset` 里还缺的数据集，已有的不重测；
2. 组装评测配置，起 FP 服务或批量推理；
3. 逐个缺失数据集评测，原始输出存 `eval/fp/<dataset>/`；
4. 算 `score`、`config_digest`、evidence 的 sha256；
5. 写 `fp_baseline.json`，每测完一个数据集就落盘，不要攒到最后；
6. 停掉 FP 服务并确认卡已释放（后面量化要用同一张卡）；
7. 提交 observation，`baseline` 里给出每个数据集的分数。不要自己写 `passed`。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `fp_eval_env_failed` | 起服务或跑推理失败，基线测不出来 |
| `fp_eval_unknown` | 排查不出原因 |

基线本身不完整、证据缺失、分数缺失这类问题由流程判，会打回重测，不写失败码。
