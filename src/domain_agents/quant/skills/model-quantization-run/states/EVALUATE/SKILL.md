# EVALUATE（主流程状态）

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：测出本轮量化后各数据集的分数。

| 项 | 内容 |
|---|---|
| 执行者 | agent（主角色亲自起服务、派评测、写交付物） |
| 辅助技能 | `aisbench-agent`（`deploy_and_eval` 的 `acc`；清理未释放时再派 `release_only`） |
| 交付物 | [`templates/eval_result.json`](templates/eval_result.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 起服、精度评测和释放交给 `aisbench-agent`（权重取本轮 `quantized/`；
`deploy_and_eval` 只派 `acc`；清理未释放时再派 `release_only`）。
报告只是 claim，本状态据原始件复核后才写 `eval_result.json`。本状态只交评测事实，不判断达标。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| 本轮轮次 `N` | `{workdir}/round_<N>/strategy.json` 的 `round`（= 目录名里的 N） | 定位本轮产物、写结果 |
| `quantized/` | `{workdir}/round_<N>/quantized/` | 要评的量化权重 |
| `accuracy_requirement.per_dataset` 的 key | `context.states.GOAL` | 要评哪些数据集 |
| `accuracy_datasets` | `{workdir}/goal.json` | 每个 key 的 `id`、`task` 与可选 `api_mode`，原样写入精度工单；没有 `api_mode` 时由 AISBench 按 tokenizer 能力软选择（无 chat_template 的 base 模型走 completion） |
| `trust_remote_code` | `{workdir}/goal.json` | 写入 `evaluation.tester.trust_remote_code`；自定义 tokenizer（如原始 ChatGLM）为 true 时 AISBench 才能加载 |
| `eval_modes` | `{workdir}/goal.json` | 只有 `acc`；按精度派单 |
| `device_type` | `context.states.GOAL` | 推理服务用什么设备 |
| `device_indices` | `context.states.GOAL` | 推理服务用哪几张卡 |
| `workdir` | `context.workdir` | 输出根；结果写 `round_<N>/eval_result.json`，原始输出写 `eval/<dataset>/` |

## 输出

### 交付物 `round_<N>/eval_result.json`

| 字段 | 含义 |
|---|---|
| `runtime_load.ok` | 推理运行时（vLLM）能否加载量化权重并起服务；`false` 就不必继续评 |
| `runtime_load.evidence` | 加载证据（`path` + `sha256`） |
| `runtime_load.canary` | canary 结果：样本数 + 原始输出路径 |
| `datasets.<数据集>.score` | 该数据集分数 |
| `datasets.<数据集>.config_digest` | 本轮的评测配置摘要，用于跨轮可比 |
| `datasets.<数据集>.evidence` | 原始输出/日志的 `path` + `sha256` + `size_bytes` |
| `state_failure` | 失败码；成功为 `null` |
| `source` | 失败来源（`kind` / `code` / `message`）；成功为 `null` |

原始输出与日志留在 `eval/<数据集>/`。

### observation

| 字段 | 值 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `round` | 本轮轮次（数字） |
| `eval_result_path` | 交付物相对路径，如 `round_<N>/eval_result.json` |
| `eval.datasets.<数据集>.score` | 与交付物一致的分数 |
| `eval.datasets.<数据集>.config_digest` | 与交付物一致的配置摘要 |
| `eval.datasets.<数据集>.evidence` | 与交付物一致的 `path` + `sha256` + `size_bytes`。收口读的是这份投影，缺 `path` 就不认 |
| `evidence` | 指向 `eval_result.json` 的 `path` + `sha256` |

## 写 history/accuracy

评测结果写完后、交 observation 前，必须运行：

```text
python ../../model-quantization-run/scripts/record_round.py \
  --workdir <workdir> --round <本轮轮次，同 strategy.json> \
  --quant-config <round_N/quant_config.yaml> \
  --quantized <round_N/quantized> \
  --log <logs/round_N-quant.log> \
  --eval-result <round_N/eval_result.json>
```

生成：

- `history/history.yaml`
- `history/accuracy.yaml`

本轮结果要写进 `history/history.yaml` 与 `history/accuracy.yaml`（用 `record_round.py`）。

## 执行步骤

1. 按「输入」取齐事实；
2. 按 `agent.md` 第 5 节派单，拓扑是单机混部、单机 PD 或双机 PD，模型路径用本轮 `quantized/`，`on_idle=release_owned`，`eval_mode=acc`。
   每个数据集各派一次，`evaluation.dataset.id`、`tester.datasets.<id>.task`、可选的 `tester.datasets.<id>.api_mode` 与 `tester.trust_remote_code` 取 `accuracy_datasets` / `trust_remote_code`，原样写入。
   派单前 `deploy-eval-v2 validate-top-input`；缺 CLI 交 `needs_input`，运行中不安装；
3. 验收只读该任务的 `task-summary`。部署没到 `deployment.ready` 就记 `runtime_load_failed`，
   不把冒烟当精度。精度看 `accuracy_validity`，写入 `eval_result.json`（只含分数、配置摘要与证据）；
4. 调用 `record_round.py` 写 history/accuracy；
5. `task-summary` 的清理不是已释放时，用原 `task.id`、原 `top_input.json` 和 `control.json`
   再派 `release_only`，以 `get-status` 的 `RELEASED` 为准。确认卡上无残留（否则下一轮量化会 OOM）；
6. 交 observation，不做适配诊断、不生成量化产物。

## 执行要点

- 部署须到 `deployment.ready` 才跑全量精度；冒烟和 canary 不能代替 `accuracy`，加载不过记 `runtime_load_failed`；
- `per_dataset` 里的每个数据集都要测，缺一个都不算完成；
- 不设样本数门槛，数据集有多少测多少；
- 评测后立即调 `record_round.py`；history 没写就等于本轮没交；
- 不诊断适配、不重跑量化、不改量化配置。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `runtime_load_failed` | 部署没到 `deployment.ready`，或量化权重加载失败，本轮没法测 |

评测结果本身是否可用由流程判；不可用会打回重测，不写失败码。
