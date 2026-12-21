# Workflow 与 Kernel 轮次、时间控制

默认不设轮次和时间上限。配置两者时同时生效，先达到一个就停止继续优化；达标、收敛等可以提前结束。上限不要求跑满。

另有一维 **token 预算**（`--token-budget` / `token_budget.total_tokens`）：input+output+thinking 累计口径的 run 级消耗预算，编排器实时计量并在看板/pane 展示；与本文的时间/轮次预算相互独立（token 账不冻结、可修订，超限停牌与改预算续跑见 [token_budget_design.md](token_budget_design.md)）。

本次实现 workflow 的配置、分配、持久化、传递和进度汇总，以及 Kernel 内部消费。OptiX／量化等其他角色内部没有改动，负责人按 [角色接入说明](role_budget_integration.md) 后续接入。未接入的角色仍收到预算，完成轮数显示“未核验”。

## 怎么配置

在 `e2e_config.yaml` 顶层填写，可只配置一项：

```yaml
round_budget:
  total_rounds: 12
  # 默认 kernel 0.25、quant 0.50、hyperparam 0.25
  # weights: {kernel: 0.25, quant: 0.50, hyperparam: 0.25}
time_budget:
  total_minutes: 240
  # 默认参与的三个角色均分时间
  # weights: {kernel: 1, quant: 1, hyperparam: 1}
```

只在已注册、未跳过的 kernel／quant／hyperparam 间分配，serving 不执行也不分配。未接入角色所占份额按剩余权重重新归一化。当前内置 registry 是 Kernel 和 OptiX（hyperparam），因此总轮数12默认各6轮，时间各一半；未来量化注册后才恢复 3／6／3 的默认轮数。

也可给某些角色固定上限，剩余部分按其他角色的权重分配：

```yaml
round_budget:
  total_rounds: 12
  exact_rounds: {kernel: 3}
time_budget:
  total_minutes: 240
  exact_minutes: {kernel: 60}
```

固定值可不配置总量，此时其他角色在该维度不限。一个角色不能同时显式配置该维度的固定值和权重。固定值不会被默默缩小；分给不可用或已跳过角色的配置报错。显式0跳过角色，另一维不能为它指定正分配。整数轮数用最大余数法分配，同余数按 kernel → quant → hyperparam 排序；分得0轮的角色跳过。

CLI `--total-rounds`、`--budget-minutes` 覆盖 YAML 的总量，保留权重／固定值。旧 `--max-rounds` 是 workflow 调起层的旧参数，不是本次业务轮配置，不要和 `round_budget` 混用。旧 `kernel.max_rounds` 不可和 `round_budget` 同时配置；`kernel.no_gain_rounds` 仍可用于收敛。

## 时间怎么算

总时间从 run 首次创建开始，恢复不重置。基线完成后才冻结角色时间池：

```text
角色时间池 = 总时间 − 模型准备和基线已耗时间 − 终测测量预留 − 10分钟收尾预留
各角色时间 = 时间池 × 归一化时间权重
```

终测测量预留是**常量单源**（`domain_agents.common.budget.MEASUREMENT_RESERVE_S`，域侧
`domain_machine.MEASUREMENT_ROUND_SEC` 同值）：3×3 口径下由 20 分钟上调到 **90 分钟**
（预热 1 + 计量 3 + 精度至多 3 轮），等真机 D12 跑出实测耗时后再评估是否改成按轮估算。

例如总240分钟，准备和基线耗60分钟，角色池150分钟：三个角色各50分钟；只有两个角色则各75分钟。

固定 `exact_minutes.kernel: 60` 从 Kernel 首次发车开始算60分钟，模型准备和基线不占它的60分钟。若还配置总时间，这些前置开销仍占任务总时间。程序先检查“固定值总和＋30分钟”能否放进总量，基线后再检查实际剩余池；放不下返回 `budget_insufficient` 和缺口，保留基线，不缩小固定值、不启动新角色。

角色实际截止时间取较早者：首次发车＋分配秒数、任务截止时间−30分钟。前一个角色超时收尾，后一个角色可用的实际时间会因此变短；不重新分配计划。这里的时间是停止优化的上限，不保证整个进程准时退出。

## 到上限后谁结束

由角色内部检查、停止新优化、保存／回退、停服、总结并返回。workflow 不因预算发送 TERM／KILL，不在活角色仍运行时验收其结果或启动下一角色。进度保持 running，显示超过预算和超出秒数，继续等待。显式用户取消、实际崩溃仍按原有流程处理。

Kernel 开下一轮前同时检查业务轮数和时间；有时间限制时必须提交带证据的耗时预估，程序取：

```text
预计所需 = max(agent估算, 最近3个完整业务轮最长耗时) × 1.25 + 至少120秒角色收尾
```

不足就正常收尾，估算未知先补估算。该判定在 `workflow-evaluate` 和 `operator-start` 生效，进度工具也返回当前预算提醒。Kernel SDK 会话不再由这些预算硬截断，单条实验命令仍保留其自身超时，防止单次工具挂住。

## 一轮如何保存

业务轮是“热点优化 → 集成 → 整网复测 → 保留或验证回退”。同一热点内部多次候选测试不算多轮。局部失败、中途中断没有完成整网闭环则不增加完成数。

Kernel 沿用已有记录：

| 文件 | 保存什么 |
|---|---|
| `.kernel-checkpoints/latest.json` | `round_budget` 中的分配、完成数、累计尝试、当前尝试、累计 turns，以及原时间配置 |
| `evidence/workflow/operator-attempts.json` | 每次尝试的开始／结束时间、算子身份、business_round_no、trial 和模型测量引用 |
| 原 trial JSON | integration 中真实的加载、可比性、keep／rollback、最终状态及证据 |
| 原 decision.json / decision-receipt.json | 继续／结束原因、时间余量、下一轮估算及其证据校验码 |

`operator-finish` 验证闭环后和代码、证据一起发布到原检查点，成功后完成数才增加。`operator-abort` 要求真实验证回退，只保存尝试，不增加轮数。终止判定同样进入已有检查点，以便独立核验。

## run 级文件案例

只使用原来两份文件，改名为 `state/budget-plan.json` 和 `state/budget-usage.json`。下面省略部分公共字段；真实计划包含校验码。

`budget-plan.json`：三个角色、总12轮、准备60分钟、总240分钟。

```json
{
  "version": 2,
  "plan_id": "budget-example",
  "total_rounds": 12,
  "allocations": {
    "kernel": {"allocation_id": "budget-example:kernel", "assigned_rounds": 3, "max_s": 3000, "semantics": "cap", "skipped": false},
    "quant": {"allocation_id": "budget-example:quant", "assigned_rounds": 6, "max_s": 3000, "semantics": "cap", "skipped": false},
    "hyperparam": {"allocation_id": "budget-example:hyperparam", "assigned_rounds": 3, "max_s": 3000, "semantics": "cap", "skipped": false}
  },
  "time": {"total_s": 14400, "started_epoch": 1800000000, "allocation_frozen_epoch": 1800003600, "deadline_epoch": 1800014400, "measurement_reserve_s": 5400, "closing_reserve_s": 600, "role_pool_s": 9000}
}
```

`budget-usage.json`：Kernel 正在第2个热点，已核验完成1轮。其他角色未接入或未开始时不编造完成数。

```json
{
  "version": 2,
  "plan_id": "budget-example",
  "completed_rounds": 1,
  "all_rounds_verified": false,
  "domains": {
    "kernel": {"status": "running", "started_epoch": 1800003610, "deadline_epoch": 1800006610, "completed_rounds": 1, "verified": true, "attempts_started": 2, "active_attempt": {"attempt": 2, "candidate_id": "hotspot-B", "identity": "<算子身份hash>"}, "turns_used": 38},
    "quant": {"status": "pending", "completed_rounds": null, "verified": false},
    "hyperparam": {"status": "pending", "completed_rounds": null, "verified": false}
  }
}
```

余量由固定截止时间现算，无须每秒落盘。第一次发车、collect 读取检查点、结束时更新汇总。汇总丢失可从原 handoff brief、spawn 和角色检查点重建；计划冻结后不能换配置或重新分配。旧 `round-plan.json`／`round-usage.json` 自动改名，原签名和旧任务精确轮次语义保留。
