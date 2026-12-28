# ESCALATE

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：在受阻时把现场说清楚，交人决定继续还是中止。

| 项 | 内容 |
|---|---|
| 执行者 | human |
| 辅助技能 | — |
| 交付物 | [`templates/exception_decision.json`](templates/exception_decision.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：human。** agent 只准备现场与候选，不代填 `decision`。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `state_failure` | `agfsm status` 的 `observation.state_failure` | 说明为什么停在这里 |
| `source` | `agfsm status` 的 `observation.source` | 原始错误码与信息，供人判断 |
| 门禁原因 | `agfsm status` 的 `verdict.gate_reason` | 为什么被挡在这里 |
| `resume_candidates` | `agfsm status` 的 `edges` 里 `resume_*` 的 `to` | 人只能从里面选一个 |
| 已走过的状态 | `{run_dir}/audit.jsonl` | 现场与轮次 |
| `workdir` | `agfsm status` 的 `context.workdir` | `evidence` 的路径基准 |

## 输出

### 交付物 `exception_decision.json`

按 [`templates/exception_decision.json`](templates/exception_decision.json) 填：

| 字段 | 含义 |
|---|---|
| `state_failure` | 触发本次升级的失败码，照 `status.observation.state_failure` 抄 |
| `decision` | `resume` 或 `abort`，只能这两个值 |
| `resume_to` | 恢复目标状态；`decision=resume` 必填，且必须取自候选 `resume_*` |
| `reason` | 人为什么这么选，必填 |
| `human_actor` | 谁做的决定；只作提示，不是认证 |

### observation

| 字段 | 含义 |
|---|---|
| `status` | `ok` |
| `state_failure` | `null`：失败码由决定文件带着，观测层不再报一次失败 |
| `decision` | 与决定文件一致；路由按它选边 |
| `resume_to` | 与决定文件一致；`abort` 时为空 |
| `resume_candidates` | 本次给出的候选目标清单，供路由与复盘 |
| `evidence` | 指向 `exception_decision.json` 的 `path` + `sha256` |

## 执行步骤

1. 取齐现场：失败码、来源、当前状态与历史；
2. 按失败码给出 `resume_candidates`；
3. 请人给 `decision`，`resume` 时还要给 `resume_to`；
4. 按人的决定填 `exception_decision.json`；
5. 交 observation。

## 执行要点

- 人说“继续/重试”，落成 `decision=resume` + 具体 `resume_to`，不能只写“继续”；
- 人说“放弃”，写 `decision=abort`；
- 不替人改 goal、不自动清理磁盘、不自动重跑；
- 决定不合法会被打回重填，不需要自己写失败码。
