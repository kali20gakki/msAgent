# STRATEGY（主流程状态）

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：定本轮量化方案与量化配置。

| 项 | 内容 |
|---|---|
| 执行者 | subagent |
| 辅助技能 | 按需自选（按技能描述找） |
| 交付物 | [`templates/quant_config.yaml`](templates/quant_config.yaml)、[`templates/strategy.json`](templates/strategy.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 状态契约在本文件；策略方法按技能描述自行选。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 要量化的模型 |
| `model_type` | `context.states.GOAL` | 模型身份 |
| `accuracy_requirement.per_dataset` | `context.states.GOAL` | 每个数据集的损失门槛 |
| `quant_spec` | `context.states.GOAL`（选填） | 用户指定了方案就遵守 |
| `device_type` | `context.states.GOAL` | 配置里的设备类型 |
| `device_indices` | `context.states.GOAL` | 配置里可用的卡 |
| `baseline` | `context.states.FP_EVAL` | 各数据集浮点基线（判定参照） |
| `workdir` | `context.workdir` | 输出根；本轮产物写 `round_<N>/` |
| 历史轮次 | `{workdir}/history/history.yaml`、`{workdir}/history/accuracy.yaml`（全量） | 各轮分数趋势、每轮用了什么配置 |
| 各轮产物 | `{workdir}/round_<1..N-1>/{quant_config.yaml, quant_manifest.json, eval_result.json}`（全部已有轮次，不是只看最近一轮） | 对比哪类改动带来什么变化 |

**本轮轮次**：`history/accuracy.yaml` 里最大的 `round` 加 1；还没有历史就是 `1`。
同一轮重试时轮次不变——在原来那个 `round_<N>/` 里改，不新开一轮。

## 输出

### 交付物 `round_<N>/quant_config.yaml`

本轮量化配置，能通过 `PracticeConfig` 校验即可。

### 交付物 `round_<N>/strategy.json`

| 字段 | 含义 |
|---|---|
| `round` | 本轮轮次，数字，与目录名一致 |
| `quant_config.path` | 本轮量化配置的相对路径 |
| `quant_config.sha256` | 该配置文件的 sha256 |
| `inputs.history_refs` | 这轮参考过的历史文件；首轮可为空数组 |
| `decision` | 为什么选这个配置、与上一轮差在哪 |

### observation

| 字段 | 值 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `round` | 本轮轮次（数字），与交付物目录一致 |
| `quant_config_path` | 配置文件的相对路径 |
| `quant_config_sha256` | 该配置文件的 sha256 |
| `strategy_path` | `strategy.json` 相对路径 |
| `continue_tuning` | 达标后是否还要继续优化（`true`/`false`） |
| `continue_reason` | 继续或收口的业务理由 |
| `evidence` | 指向 `strategy.json` 的 `path` + `sha256` |

## 执行步骤

1. 按「输入」取齐事实，算出本轮轮次；
2. 综合全部历史：分数趋势、各轮配置差异、哪类改动有效或无效；
3. 同时按技能描述找到「量化调优策略」这类能力 skill，本轮方案按它的方法定，不自己发明；
4. 生成或修改 `round_<N>/quant_config.yaml`；
5. 需要时用 `python ../../scripts/validate_quant_config.py round_<N>/quant_config.yaml` 自查字段（可选）；
6. 写 `round_<N>/strategy.json`，带 `quant_config` 的 sha256 与 `decision`；
7. 提交 observation；不要自己写 `passed`。

## 执行要点

- 用户给了 `quant_spec` 或校准集，就照用户的；没给由策略侧定；
- 策略方法与取舍以对应能力 skill 为准，照它执行，并在 `decision` 里写明依据；不要在量化配置里写死策略选择；

## 失败码

| 码 | 什么时候写 |
|---|---|
| `strategy_no_solution` | 按策略查完仍没有可行方案（门禁能纠的配置问题不写字，由流程打回） |
