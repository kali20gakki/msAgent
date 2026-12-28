# SUMMARY

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：汇总过程与结论，并留下可回溯的索引。

| 项 | 内容 |
|---|---|
| 执行者 | main |
| 辅助技能 | — |
| 交付物 | [`templates/review_report.md`](templates/review_report.md)、[`templates/review_index.md`](templates/review_index.md) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 只整理材料、写报告。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| 本轮结论 | `verdict.run_outcome` | 报告结论必须与它一致 |
| 每轮分数与配置 | `{workdir}/history/history.yaml`、`history/accuracy.yaml` | 写每轮变化与分数趋势 |
| 各轮产物 | `{workdir}/round_<N>/{quant_config.yaml, quant_manifest.json, eval_result.json}`、`logs/round_<N>-quant.log`、`round_<N>/quantized/` | 填索引、写报告 |
| 浮点基线 | `{workdir}/fp_baseline.json` | 报告的基线一节 |
| 环境与版本 | `{workdir}/env_quant.json` | 容器、设备、msmodelslim 版本与 commit |
| 审计链 | `{run_dir}/audit.jsonl` | 索引里的 `audit_ref` 行（可选） |
| `workdir` | `context.workdir` | 输出根 |

## 输出

### 交付物 `{workdir}/review_report.md`

章节与写法按 [`templates/review_report.md`](templates/review_report.md)，门禁只核三件事：

- 有一行 `结论: pass` 或 `结论: fail`，与 `verdict.run_outcome` 一致；
- 正文引用 `review_index.md`；
- 每个数字都能在 `history/accuracy` 或 `round_<N>/eval_result.json` 里找到。

### 交付物 `{workdir}/review_index.md`

结构与填法按 [`templates/review_index.md`](templates/review_index.md)，门禁核两件事：

- `goal`、`env`、`rounds/quant-config`、`adapt`、`quant`、`eval` 六类都有行且不为 `MISSING`；
- 每一行的 `path` 指向真实文件、`sha256` 与文件实际哈希一致。

### observation

| 字段 | 值 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `evidence` | 指向 `review_report.md` 与 `review_index.md` 的 `path` + `sha256` |

## 执行步骤

1. 按「输入」取齐事实；
2. 写 `review_report.md`；
3. 按模板填 `review_index.md`；
4. 交 observation；不要自己写 `passed`。

## 执行要点

- 结论只认 `verdict.run_outcome`：报告写不出与它不同的结论，写不一致会被拒；
- 报告里的每个数字都要能在 `history/accuracy` 或 `eval_result.json` 里找到；
- 报告与索引是否合格由流程按文件内容判；写坏了只会触发 SUMMARY 重试，不改 `verdict`，也不需要自己写失败码。
