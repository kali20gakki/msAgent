# ADAPT（主流程委托）

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：确认模型能被量化，必要时补适配。

| 项 | 内容 |
|---|---|
| 执行者 | subagent（`quant-adapt`，**必须派发**） |
| 辅助技能 | 按需自选（按技能描述找） |
| 交付物 | [`templates/adapt_result.json`](templates/adapt_result.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：subagent（`quant-adapt`）。** 本状态是委托状态，见文末「执行者与转交边界」。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_path` | `context.states.GOAL` | 要适配的模型 |
| `model_type` | `context.states.GOAL` | 要在 `--model_type` 下解析得到的名字 |
| `{workdir}/msmodelslim` | ENV_QUANT 装到工作目录的源码（模型仓根） | 看 `config/config.ini` 的适配注册与 `msmodelslim/model/<名字>/` 下的适配代码 |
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
| `adapter.code_path` | 适配代码目录，如 `msmodelslim/model/<名字>/`（相对模型仓根 `{workdir}/msmodelslim` 解析；也可写绝对路径） |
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
2. 把事实写成 `{workdir}/round_<N>/sub_ctx.json`，用它起适配子 run（`init --context-file`），
   由子 agent 决定做哪一步：

   | 键 | 取值 |
   |---|---|
   | `model_type`、`model_path` | 同「输入」同名行 |
   | `practice_path` | `{workdir}/round_<N>/quant_config.yaml` 的绝对路径 |
   | `main_workdir` | `{workdir}` |
   | `round` | 本轮轮次 `N` |

   只放这五个键：父 `context` 不要整份拷——`states`、`history`、`workdir` 是引擎维护的键，
   带进子 run 会让子流程读到别的 run 的历史。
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

## 执行者与转交边界（硬约束）

**本状态由子 agent 执行，主 agent 只转交产物。**

- 每进入本状态一次，都必须用 Task 派发 `subagent_type=quant-adapt`，把本文件「输入」列的事实原样交给它；
  任务卡里的 `executor: subagent` 就是这个意思，**不是建议**。
- 子 agent 交付后，主 agent 只做三件事：核对它给出的文件路径存在、把路径与内容**原样**写进 observation、
  `submit` 并 `advance`。`round_<N>/adapt_result.json` 的内容**必须由子 agent 产出**。
- 禁止：主 agent 自己写 `round_<N>/adapt_result.json`；拷贝/改写上一轮的同类产物顶替本轮；把子 agent 的结论加工成自己的判断；
  因为「更省时间」「更稳」而跳过派发。
- 派发失败、子 agent 超时或交付不合格：按本状态失败码收口（必要时走 ESCALATE），**不得自己接手完成**。
- **每轮都要派发**。适配结论没变，也必须由子 agent 判定「未变」并给出判定依据（adapter 版本 / 配置 sha 对比），
  主 agent 不得 `cp` 上一轮的 `adapt_result.json` 顶替本轮。
- 需要补适配代码时，代码由子 agent 写；主 agent 不得代写 adapter / pipeline。
