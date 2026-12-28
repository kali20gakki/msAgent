# FP_EVAL

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：补出量化前的浮点基线（缺哪个数据集测哪个，整 run 只测一次），作为后续损失判定的参照。

| 项 | 内容 |
|---|---|
| 执行者 | agent（主角色亲自起服务、派评测、写交付物） |
| 辅助技能 | `aisbench-agent`（`deploy_and_eval` 的 `acc`；清理未释放时再派 `release_only`） |
| 交付物 | [`templates/fp_baseline.json`](templates/fp_baseline.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent（浮点基线模式）。** 起服、精度评测和释放交给 `aisbench-agent`
（`deploy_and_eval` 只派 `acc`；清理未释放时再派 `release_only`）。
报告只是 claim，本状态据原始件复核后才写 `fp_baseline.json`。

## 输入

目标事实从 context 取。数据集的 `id` 与 `task` 另读 `workdir/goal.json`，不从对话里猜：

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 要评测的浮点模型 |
| `device_type` | `context.states.GOAL` | 起什么服务 |
| `device_indices` | `context.states.GOAL` | 用哪几张卡 |
| `accuracy_requirement.per_dataset` | `context.states.GOAL` | 要测哪些数据集；key 就是清单 |
| `accuracy_datasets` | `workdir/goal.json` | 每个 key 的 `id`、`task` 与可选 `api_mode`，原样写入精度工单；没有 `api_mode` 时由 AISBench 按 tokenizer 能力软选择（无 chat_template 的 base 模型走 completion） |
| `trust_remote_code` | `workdir/goal.json` | 写入 `evaluation.tester.trust_remote_code`；自定义 tokenizer（如原始 ChatGLM）为 true 时 AISBench 才能加载 |
| `eval_modes` | `workdir/goal.json` | 只有 `acc`；按精度派单 |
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

1. 按「输入」取齐事实。只测 `per_dataset` 里还缺的数据集，已有的不重测；
2. 按 `agent.md` 第 5 节派单，拓扑是单机混部、单机 PD 或双机 PD，模型路径用 GOAL 的浮点路径，`on_idle=release_owned`，`eval_mode=acc`。
   每个数据集各派一次，`evaluation.dataset.id`、`tester.datasets.<id>.task`、可选的 `tester.datasets.<id>.api_mode` 与 `tester.trust_remote_code` 取 `accuracy_datasets` / `trust_remote_code`，原样写入。
   派单前 `deploy-eval-v2 validate-top-input`；缺 CLI 交 `needs_input`，运行中不安装；
3. 验收只读该任务的 `task-summary`。部署没到 `deployment.ready` 记 `fp_eval_env_failed`，
   不把冒烟当精度。精度看 `accuracy_validity`，原始输出存 `eval/fp/<数据集 id>/`；
4. 从报告取百分制 `accuracy`，算 `config_digest` 与 evidence 的 sha256；
5. 写 `fp_baseline.json`，每测完一个数据集就落盘，不要攒到最后；
6. `task-summary` 的清理不是已释放时，用原 `task.id`、原 `top_input.json` 和 `control.json`
   再派 `release_only`，以 `get-status` 的 `RELEASED` 为准。确认卡已释放（后面量化要用同一张卡）；
7. 提交 observation，`baseline` 里给出每个数据集的分数。不要自己写 `passed`。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `fp_eval_env_failed` | 部署没到 `deployment.ready`，或推理失败，基线测不出来 |
| `fp_eval_unknown` | 排查不出原因 |

基线本身不完整、证据缺失、分数缺失这类问题由流程判，会打回重测，不写失败码。
