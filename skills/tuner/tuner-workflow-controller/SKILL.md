---
name: tuner-workflow-controller
description: >
  Tuner 模型级优化循环控制：让"采集 profiling → 归因热点 → 算子优化 → 回灌复测"的多轮
  循环转起来并可靠停止。定义轮次产物目录契约（baseline / round-N / final_report）、
  每轮的回退与保留纪律、跨轮生效态锚定，以及停止判定（tuner_workflow_eval.py，产物即状态，
  零独立状态文件）。当 Tuner 进入 D 阶段建立模型基线后、以及每轮 Q 阶段 E2E 复测完成后，
  必须按本 skill 的产物契约落盘并调用判定脚本。不重复 vllm-operator-e2e-test /
  ops-performance-tuning / ascend-op-rebuild 的执行细节，只管循环控制与产物。
keywords: [tuner, workflow, round, rollback, verdict, 产物, 循环, 多轮优化]
---

# Tuner 模型优化循环控制

## 目标语义（先读）

Tuner 是长程多轮迭代优化系统：`采集 profiling → 归因热点 → 算子优化 → 回灌复测` 循环推进，
**用户预期吞吐指标（或默认 5%）衡量的是生效态累计收益 vs Baseline**（多轮 kept 轮收益累积），
不要求单轮达标——单轮即达标则提前交付（stop_goal_reached）。禁止把"单轮增量未达目标"误读为
失败而终止循环。

## 循环骨架（对应 Tuner.md 现有阶段名）

```
D 基线 → [ 每轮 N：E 采集（对当前生效代码态）→ F/G 归因（优化能力映射：Operator skills +
           cannbot MCP 双来源，任一覆盖即准入；hotspots.json 选 TOP1）
           → H–L 算子调优（委托 ops-performance-tuning；机制/策略可结合能力映射命中的
           cannbot 优化 skill）
           → O 回灌（redeploy.log）
           → Q 同口径 E2E 复测 → 填 round-N.json → 跑判定脚本 → verdict ]
```

**无人值守循环（强制）**：verdict = `continue` / `rollback_then_continue` 时**直接开始下一轮 E，无需询问用户是否继续**——每轮产物（round-N.json / report.md / hotspots.json）已落盘可随时审计，循环推进由 verdict 驱动而非用户驱动。**全流程仅两处用户交互**：

- **G 阶段 TOP1 为 CANN 候选时的源码克隆授权**（唯一保留的确认点）；
- 用户显式中断。

其余一律自动执行、产物落盘供事后审计：**回灌（O 阶段 diff 落盘 redeploy.log 后直接合入）**、全局安装（config.ini 备份与回退路径记录进 redeploy.log）、profiling 原始数据清理（保留摘要指针，清理记录入 round-N 产物）、进入下一轮、停止与 final_report 生成。

verdict = `stop_*` → 生成 final_report.md（frontmatter 引用通过判定的轮次）后结束；`blocked` → 先补产物再判定，不问用户。

- verdict = `continue` → 下一轮 E（**基于当前生效代码态**，不回 baseline 重来）
- verdict 带 `rollback` → 先回退到上一生效态（见回退纪律），再按 verdict 继续/停止

## 产物目录契约

```
<工作目录>/
|-- e2e_config.yaml                          # 用户放置（可选）；首轮解析后快照进产物目录
`-- tuner-<模型名>-<时间戳>/                  # 一个任务一个根目录，多任务天然隔离
    |-- baseline/
    |   |-- resolved.json                    # B: 环境解析（serve_command / bench_args / 卡号）
    |   |-- serve.log                        # C: 服务启动（含口径锁定参数快照）
    |   |-- e2e/{accuracy,perf}/             # D: golden + ≥3 轮 perf（中位数口径）
    |   `-- baseline.json                    # 摘要（schema 见下）
    |-- round-N/
    |   |-- profiling/                       # E: 本轮整网采集（对当前生效代码态）
    |   |-- hotspots.json                    # F/G: 热点清单（schema 见下；候选池存这里）
    |   |-- tuning/<op>/                     # H–L: 完整沿用 ops-performance-tuning 契约
    |   |-- redeploy.log                     # O: 回灌 diff/编译/三层生效验证；或回滚记录
    |   |-- e2e/{accuracy,perf}/             # Q: 与 baseline 完全同口径复测
    |   |-- round-N.json                     # 轮摘要 = 状态载体（schema 见下）
    |   `-- report.md                        # 本轮报告（人读）
    `-- final_report.md                      # frontmatter: stop_reason + based_on_round
```

**磁盘策略（自动执行）**：`round-N/profiling/` 原始数据只保留最近 2 轮；更早轮次自动删除并
保留 `hotspots.json` 与 profiling 摘要（TOP 算子表）作为指针，清理动作记录入该轮 report.md
（事后审计，不中断循环）。

## 关键 schema（宽松校验：字段齐全即合法）

**baseline.json**：
```json
{
  "model": "...",
  "base_commit": "...",
  "throughput_median": 100.0,
  "ttft_median_ms": null,
  "itl_median_ms": null,
  "bench_lock": {
    "seed": 0,
    "temperature": 0,
    "num_prompts": 0,
    "...": "D 阶段锁定的完整口径"
  },
  "golden_baseline_consistency": 0.97,
  "user_goal": {
    "throughput_pct": null,
    "max_rounds": null,
    "no_gain_rounds": null,
    "no_gain_pct": null,
    "op_gain_threshold_pct": 0
  }
}
```
`user_goal` 各字段 = A 阶段用户指标 / e2e_config.yaml `tuning` 段（优先级：对话显式 > yaml > 默认），
由 agent 在 D 阶段落盘，R 阶段判定脚本读取：`throughput_pct`（null → 默认 5%）、`max_rounds`
（null → 默认 10）、`no_gain_rounds`（null → 默认 3）、`no_gain_pct`（null → 默认 2%）。
`op_gain_threshold_pct` 为 L0→O 回灌门槛（默认 0：算子净收益 >0% 即回灌，正向收益不设
噪声带下限），判定脚本不消费，agent 在 L0 执行。

**round-N.json**（追加式，不可变历史；最新轮 `action` 允许 null = 待判定）：
```json
{
  "round": 1,
  "selected_op": "aclnnXxx",
  "effective_commit_before": "c0", // 本轮开始时代码态（E 采集前核对 = 上一生效态）
  "effective_commit": "c1", // O 回灌验证后的本轮生效态（keep 后回填）
  "tuning": {
    "comparison": "tuning/<op>/comparison.md",
    "op_speedup": 2.24
  },
  "e2e": {
    "throughput_median": 107.3,
    "gain_vs_baseline_pct": 7.3, // vs D 基线（口径锁定）
    "gain_vs_last_effective_pct": 7.3, // vs 上一生效态（回退判定用；首轮两者相等）
    "precision_pass": true,
    "golden_consistency": 0.98,
    "service_stable": true
  },
  "action": "keep|rollback|null", // 判定脚本 directive 执行后回填
  "rollback_to": null, // rollback 时 = 上一生效态 commit
  "status": "active|aborted",
  "abort_reason": null, // aborted: "infra"|"candidate"
  "candidates_remaining": 3, // ★ 整数：剩余可落地候选数（勿写数组；exhausted 判定依赖 int==0）
  "verdict": null // 判定脚本输出回填（审计用）
}
```

**hotspots.json**（F/G 产物，候选池唯一载体）：
```json
{
  "round": 1,
  "effective_commit": "c0",
  "candidates": [
    {
      "op": "aclnnXxx",
      "source": "vllm-ascend|vllm|cann",
      "dsl": "ascendc|triton|torch",
      "capability": "operator:ops-performance-tuning|cannbot:ops/<skill>|both|none",
      "score_pct": 6.2,
      "shapes_topn": [
        [
          "2048,4096",
          "fp16"
        ]
      ],
      "status": "selected|pending|exhausted|blocked",
      "blocked_reason": null,
      "prior_rounds": []
    }
  ]
}
```
**候选重复准入**：同算子再次 `selected` 必须有新证据（score_pct 变化 >2pp 或出现新 shape），
否则记 `exhausted`——防止 A/B 轮流当热点导致候选池永不空。

## 判定脚本（每轮 Q 完成后强制调用）

```bash
python3 <skill_dir>/scripts/tuner_workflow_eval.py --root <产物根目录> \
    [--max-rounds N] [--goal-throughput-pct P] [--no-gain-pct P] [--no-gain-rounds N]
```

- **循环参数三层来源（优先级从高到低）**：CLI 显式参数 > `baseline.json` 的 `user_goal`
  （agent 在 D 阶段按「对话显式 > e2e_config.yaml `tuning` 段 > 默认值」落盘）> 内置默认
  （goal 5% / max_rounds 10 / no_gain_pct 2% / no_gain_rounds 3）。**agent 常规调用时不传
  循环参数**，让脚本从 baseline.json 读取；CLI 参数仅供人工补跑时覆盖。
- **verdict 语义**：`stop_goal_reached`（生效态累计 > 目标，默认 5%）/ `stop_no_gain`（连续
  `no_gain_rounds` 轮增量 ≤ `no_gain_pct`%，默认 3 轮 ≤2%，回退轮也计入）/
  `stop_exhausted`（最新轮 candidates_remaining=0）/
  `stop_max_rounds`（完成轮数 ≥ 上限，默认 10）/ `continue` /
  `rollback_then_continue` / `rollback_then_stop` / `blocked`（产物缺失，先补再判）
- **回退触发**（round_directive=rollback）：增量收益 <0% **或** 精度回归 **或** 服务不稳
  ——三条任一，不只看吞吐
- 0%~2% 的轮：**改动保留（keep）但计入无进展计数**（保守累积无害收益，同时防死循环）
- 优先级：goal > no_gain > exhausted > max_rounds；待决回退遇停止类 verdict 输出
  `rollback_then_stop_*`（先回退再停）

## 回退规则（对应 Tuner.md O 阶段回滚路径）

1. 回退目标 = **上一生效态**（判定脚本给出 `rollback_to`），不是 baseline；
2. 回退动作沿用 ascend-op-rebuild 的回退链路（git checkout / 删隔离目录 / 恢复 config.ini），
   全过程与复验（回滚干净性确认）记入 `redeploy.log`；
3. **round-N 产物保留**（含负收益数据与归因），`action` 回填 `rollback`——负结果是下一轮
   归因的证据输入；
4. 回退后下一轮 E 采集前，核对代码态 == 判定脚本推导的 `current_effective_commit`。

## 生效态锚定与断点续跑

- 当前生效态 = 最新一个 `action=keep && status=active` 轮（脚本自动推导，不落盘状态文件）；
- 每轮 E 采集前核对 `git rev-parse HEAD`（或副本 diff 指纹）与推导值一致，不一致先对齐再采集；
- 会话中断后新会话：找到 `tuner-<模型>-<时间戳>/` 目录，跑一次判定脚本即恢复上下文
  （产物即状态），从中断轮继续，不重做 baseline。

## final_report.md 规范

头部 frontmatter：`stop_reason`（verdict action）+ `based_on_round` + `cumulative_gain_pct` +
`rollback_history`（各回退轮一句话归因）。**必须引用通过判定的最后一轮**——防止未达
停止条件就提前收工；报告正文含 vs baseline 的吞吐/延迟/精度对比与各轮 keep/rollback 全history。
