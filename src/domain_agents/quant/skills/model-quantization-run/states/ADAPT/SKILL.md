# ADAPT（主流程委托）

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：确认模型能被量化，必要时补适配。

| 项 | 内容 |
|---|---|
| 执行者 | subagent |
| 辅助技能 | 按需自选（按技能描述找） |
| 交付物 | [`templates/adapt_result.json`](templates/adapt_result.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：subagent。** 本状态把活交给适配子 agent，适配怎么做、走哪个子阶段由它按技能描述自己选；本状态只收结果。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 要适配的模型 |
| `model_type` | `context.states.GOAL` | 要在 `--model_type` 下解析得到的名字 |
| `{workdir}/msmodelslim` | ENV_QUANT 装到工作目录的源码 | 看 `config/config.ini` 的适配注册与 `model/<名字>/` 下的适配代码 |
| `quant_config.yaml` | `{workdir}/round_<N>/quant_config.yaml` | 决定适配要实现哪些接口 |
| `device_type` | `context.states.GOAL` | 适配验证用什么设备 |
| `device_indices` | `context.states.GOAL` | 适配验证用哪几张卡 |
| 本轮轮次 `N` | `{workdir}/round_<N>/strategy.json` 的 `round` | 产物写哪个 `round_<N>/` |
| `workdir` | `context.workdir` | 输出根 |

## 输出

### 交付物 `round_<N>/adapt_result.json`

| 字段 | 含义 |
|---|---|
| `status` | `ok` 或 `failed` |
| `adapter.key` | `config.ini` 里 `[ModelAdapter]` 的键 |
| `adapter.source` | `builtin`（框架自带）或 `added`（本次新增） |
| `adapter.code_path` | 适配代码目录，如 `msmodelslim/model/<名字>/` |
| `adapter.registered` | 是否已写进 `[ModelAdapter]` 与 `[ModelAdapterEntryPoints]` |
| `protocols` | 实现了 `interface_hub` 的哪些接口（可以一个都不实现） |
| `evidence` | `adapt_evidence.json` 的 `path` + `sha256` |

### 证据文件 `round_<N>/adapt_evidence.json`

内容与格式由适配子流程决定，这里只要求它存在、非空、`sha256` 对得上。

### observation

| 字段 | 值 |
|---|---|
| `status` | 本次结果 |
| `state_failure` | 失败码；成功为 `null` |
| `round` | 本轮轮次（数字） |
| `adapt_result_path` | 交付物相对路径，如 `round_<N>/adapt_result.json` |
| `evidence` | 指向 `adapt_result.json` 的 `path` + `sha256` |

## 执行步骤

1. 按「输入」取齐事实，算出本轮轮次；
2. 把模型、量化配置、设备范围交给适配子 agent，由它决定做哪一步；
3. 收 `adapt_result.json` 与 `adapt_evidence.json`；
4. 交 observation；不要自己写 `passed`。

## 执行要点

- 适配要动代码或注册时，由适配子流程做；本状态只收结果，不重做验证；
- `adapter.registered` 必须为 `true`：`config.ini` 的 `[ModelAdapter]` 与 `[ModelAdapterEntryPoints]` 都要有对应键；
- `protocols` 里每个名字都要能在 `interface_hub` 找到且适配器真实现；
- 本状态不重试；子流程失败时按实际原因交代。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `adapter_or_model` | 适配解决不了的问题：模型结构或权重本身不可用，需要改模型或换模型 |

适配产物不合契约（代码缺失、注册不上、接口没实现）由流程判定并打回重来，不写失败码。
