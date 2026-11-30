# 总业务轮数控制（旧版本归档）

> 本文是原先“精确配额、必须跑满”的实现说明，只用于恢复旧 version1 任务。新任务默认不限，轮次与时间均为上限，使用 budget-plan.json／budget-usage.json，详见 [当前实现](budget_control.md) 与 [角色接入流程](role_budget_integration.md)。

本功能控制整个优化任务的轮次分配，并实现 Kernel 内部的强制执行。其他角色的内部搜索循环不在本次范围内。

## 配置

在 `e2e_config.yaml` 增加：

```yaml
round_budget:
  total_rounds: 3
```

也可以在已有启动命令上追加 `--total-rounds 3`。优先级是 CLI > YAML > 默认 10。

kernel、serving、quant、hyperparam 的默认相对权重均为 **0.25**，在已接入且未跳过的角色之间平均分配；不能整除时按固定链序（**quant → kernel → serving → hyperparam**，11-25 量化前置）分配余数。只有实现 `round_budget/v1` 的角色参与分配；当前 Kernel 与 Quant 已接入，故两者的默认分配按 1:1 拆分（总量 3 → 2/1，总量 10 → 5/5）。已有 serving 桩和 OptiX 不参与新模式的分配。

例如 10 轮分给四个角色是 3、3、2、2；分给两个角色各 5 轮。用户覆盖权重或指定固定轮数时按配置分配。已冻结的旧 run 保持原分配，新默认仅用于新计划。

全部角色接入后，可以覆盖权重或固定分配数：

```yaml
round_budget:
  total_rounds: 10
  weights:
    kernel: 0.25
  exact_rounds:
    kernel: 3
```

固定配额优先，剩余数量按参与角色的权重归一化，用最大余数法分成整数；余数相同时按 kernel → serving → quant → hyperparam 排序。Kernel 至少分到 1 轮。显式给未接入或被跳过的角色分配正权重／正配额会报错；剩余数量没有角色承接也会报错。

显式配置旧 `kernel.max_rounds`／`kernel.no_gain_rounds` 或使用旧 CLI `--max-rounds` 时继续走旧模式。它们不能与新配额配置混用。旧 run 缺少 `round_budget` 时不自动补建计划。

## Kernel 分到 3 轮意味着什么

一次拉起 Kernel，在内部依次完成：

1. 定位热点 A → 优化 → 合入 → 整网复测 → 保留或验证回退 → 保存完成数 1。
2. 根据当前有效实现定位另一个热点 B，完成同样流程，保存完成数 2。
3. 定位热点 C 并完成流程，保存完成数 3，然后交付累计结果。

首轮达到目标、某轮没有收益，都不会取消剩余配额。局部改代码、编译或算子测试失败，不算完成一轮；完成可比的集成验收并验证回退，可以计一轮。同一热点不能重复计数。

时间、SDK turns、正确性和资源边界仍然有效。确实无法继续时保留已完成数，报告不足原因，不把“尝试过”写成“完成”。Kernel 的累计候选尝试上限为 `max(3, 2 × 分配轮数)`，防止局部失败无限循环；它与业务轮数是两种计数。

## 保存位置

新增的两个文件都属于整个 run：

| 文件 | 内容 |
|---|---|
| `state/round-plan.json` | 冻结总量、分配数、业务单位版本、验证器和计划校验码；恢复不重新分配 |
| `state/round-usage.json` | workflow 根据角色已发布状态核验出的汇总；可重建 |

Kernel 不新增每轮结果单或完成标记目录，而是在已有文件中扩展字段：

| 已有文件 | 扩展内容 |
|---|---|
| `.kernel-checkpoints/latest.json` | `round_budget`，包含配额身份、分配数、完成数、累计尝试数、当前尝试和累计 turns |
| `evidence/workflow/operator-attempts.json` | 任务条目的 `business_round_no` 和 `operator_identity`；继续引用已有 trial 和模型测量 |

计数与代码、任务记录和证据一起发布到已有检查点。任务记录写了但检查点没发布，不算完成；发布后汇总尚未更新，可以重建汇总。后续局部检查点不能删除已完成轮次或改写其测量和证据。

`status`、`follow` 和最终报告显示总轮数及各角色完成数。运行中 collect 定期核验已发布状态；进程中断也保留可核验进度。配额模式只走一次已分配角色链，不自动重新拉起一个新配额。

重试使用原 brief、工作区、配额与时间记录。Kernel 中断在候选过程中时恢复同一候选。SDK 调用前暂时封住尚未确认的 turns，调用返回实际用量后更新；如果宿主在等待 SDK 时被强杀，无法确认用量，则不重新授予这段 turns。

## 后续角色接入协议

在 `BUILTIN_AGENTS` 登记三个字段：

```python
"round_protocol": "round_budget/v1",
"round_unit": "your_business_unit/v1",
"round_validator": "your_package.round_budget:verify_usage",
```

注册即声明模块已经能够执行并持久化自己的业务轮。只添加这些字段而未实现内部控制，不符合接入条件。

配额 brief 使用 schema **1.5**，在 `process.round_budget` 中传入：

```json
{
  "plan_id": "rb-example",
  "plan_sha256": "<计划校验码>",
  "allocation_id": "rb-example:kernel",
  "unit": "kernel_operator_e2e/v1",
  "assigned_rounds": 3,
  "attempt_limit": 6
}
```

`attempt_limit` 是可选的角色策略参数，Kernel 必须有。角色不能修改配额。旧 brief 继续使用 schema 1.4。

配额 result 使用 schema **1.4**，增加必需的 `round_usage`：

```json
{
  "allocation_id": "rb-example:kernel",
  "assigned_rounds": 3,
  "completed_rounds": 2,
  "quota_status": "unfulfilled",
  "shortfall_reason": "candidates_exhausted",
  "state_ref": ".kernel-checkpoints/latest.json"
}
```

完成时 `quota_status=fulfilled`，原因是 null。不足原因统一为 `time_exhausted`、`candidates_exhausted`、`needs_input`、`execution_failed`、`attempt_limit`、`cancelled`。其中 `failed` 结果对应 `execution_failed`，`needs_input` 对应同名原因；正常结束但有不足时只接受时间、候选或尝试次数耗尽。旧 result 使用 schema 1.3。

验证器接口：

```python
def verify_usage(brief: dict, run_root: Path, claimed: dict | None = None) -> dict:
    ...
```

- `claimed` 非空：读取角色已经发布的持久化状态和证据，独立重算完成数、核验停止原因，返回相同格式的数据；不一致时抛出 `ValueError`。不能原样返回模型声明。
- `claimed=None`：用于运行中的进度查询和中断后重建。核验已发布状态，返回当前完成数；未跑满时返回 `unfulfilled/execution_failed`，workflow 会按实际运行状态转成汇总的 `running`、`pending` 或终态。
- 验证器不能改变源码、业务状态或原始证据。每个 allocation 只能绑定一份原始逻辑调用，重试沿用该调用。

Kernel 通过现有 `operator-start`／`operator-finish` 命令接入，不要求新命令。候选须提供 `operator_identity={entrypoint, implementation_scope}`；试验记录增加 `integration`，包含 `load_verified`、`comparable`、`final_state_verified`、`decision=keep|rollback`、`effective_implementation` 和非空 `artifacts`。三个验证标志必须为 true，采纳决定必须符合实际测量；`operator-finish` 验证通过后自动发布完成数。

在算子还未结束时，`workflow-evaluate` 可以先返回采纳／回退指令，并标记 `finish_operator_required=true`。执行指令、验证最终状态，再运行 `operator-finish` 和 `workflow-evaluate`。这种预判不能用来交卷。

## 验证范围

自动测试覆盖整数分配、配置兼容、brief 协议、Coordinator 路由、连续热点、达标后继续、回退计轮、局部失败、去重、提前交卷拒绝、检查点中断恢复、汇总重建及虚报数字拒绝。测试使用录制的集成证据，不调用模型 API，也不替代 Ascend 真机整网验收。
