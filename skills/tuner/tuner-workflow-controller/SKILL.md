---
name: tuner-workflow-controller
description: >
  Tuner 模型级优化循环的**产物与字段契约说明**：run 目录结构（baseline / round-N /
  final_report）、各产物的 schema（baseline.json / round-N.json / hotspots.json /
  tuning_result.json / redeploy_result.json）、回退语义与生效态锚定、停止判定的 verdict
  词表。循环的推进、判定调用与回退执行已由 `msagent tuner` 控制面（Python）承担，
  本 skill 不再是执行指引——需要知道"某份产物该写哪些字段、某个 verdict 是什么意思"
  时读它。不重复 vllm-operator-e2e-test / ops-performance-tuning / ascend-op-rebuild
  的执行细节。
keywords: [tuner, workflow, round, rollback, verdict, 产物, 契约, schema, 多轮优化]
---

# Tuner 模型优化循环：产物与字段契约

> **定位**：本文件是**契约说明**，不是执行指引。流程推进由 `msagent tuner`
> 控制面负责（`tuner run` / `status` / `resume` / `replay`），判定由控制面调用
> `tuner_workflow_eval.py` 执行并把裁决写回 `round-N.json`。
>
> 读本文件的两种场合：**一是**你要写一份回传产物，需要确切的字段名与词表；
> **二是**你要读懂控制面产出的产物或排查阻塞原因。
>
> 字段定义与 `src/msagent/tuner_orchestrator/state/schema.py` 的校验规则同源，
> 两处必须同改——不一致时校验说的才算，而你会按本文件写，于是两头都对不上。

## 独立 CC Kernel 的使用边界

本技能随 `tuner:*` 装载，但在独立 Kernel 会话中**仅用于理解旧产物**。下文阶段推进、`msagent tuner run/resume/replay`、旧目录/输出 schema、默认目标/阈值、自动安装与历史数据清理均只属于旧 Tuner，不能作为独立会话的执行授权。独立会话不创建 coordinator.db，不触发 resume，不删除调用方历史 profiling；按冻结 brief 和 Kernel 角色契约读写与交付。

`scripts/tuner_workflow_eval.py` 直接导入 `msagent.tuner_orchestrator.state.decision`，**不是可脱离 msagent 的脚本**。独立 Kernel 不执行它，使用自身停止适配器与 `ops-performance-tuning/scripts/stop_condition_eval.py`；后者为独立脚本，但旧默认目标也不覆盖本次预算/目标。旧 Tuner 继续使用原判定器与流程。

## 目标语义（先读）

Tuner 是长程多轮迭代优化系统：`采集 profiling → 归因热点 → 算子优化 → 回灌复测` 循环推进，
**用户预期吞吐指标（或默认 5%）衡量的是生效态累计收益 vs Baseline**（多轮 kept 轮收益累积），
不要求单轮达标——单轮即达标则提前交付（stop_goal_reached）。禁止把"单轮增量未达目标"误读为
失败而终止循环。

## 循环骨架与执行归属

```
tuner run → INIT(A) → PREFLIGHT(B) → BASELINE(C+D) → PROFILE(E)        [控制面]
          → 交接 1：ATTRIBUTION(F/F0+G) → 回传 hotspots.json           [AI 会话]
          → 交接 2：OPERATOR_TUNING(H–L0) → 回传 tuning_result.json    [AI 会话]
          → 交接 3：REDEPLOY(O) → 回传 redeploy_result.json            [AI 会话]
          → E2E_VALIDATE(Q/Q0) → DECIDE(R) → CLOSE(Z/Y)                [控制面]
          → verdict=continue：回到 PROFILE 开下一轮
```

三个交接阶段由 AI 会话承担（P1 分期接入），其余由控制面执行。**交接以"产物即信号"驱动**：
AI 把回传产物落在 run 目录里，执行 `msagent tuner resume <run 目录>`，控制面读到合规产物即
自行继续，无需额外的"我做完了"通知。产物不合规时 resume 会列出具体的字段错误，并把错误清单
写入 `events/events.jsonl` 的 `handoff_product_rejected` 事件。

**无人值守（强制）**：verdict = `continue` / `rollback_then_continue` 时控制面直接开下一轮，
不询问用户。**全流程仅两处用户交互**：

- **G 阶段 TOP1 为 CANN 候选时的源码克隆授权**（唯一保留的确认点）；
- 用户显式中断。

其余一律自动执行、产物落盘供事后审计：回灌（diff 落盘 `redeploy.log` 后直接合入）、全局安装
（config.ini 备份与回退路径记录进 `redeploy.log`）、profiling 原始数据清理（保留摘要指针）、
进入下一轮、停止与 final_report 生成。

## 产物目录契约

```
<工作目录>/
|-- e2e_config.yaml                          # 用户放置（可选）；首轮解析后快照进产物目录
`-- tuner-<模型名>-<时间戳>/                  # 一个任务一个根目录，多任务天然隔离
    |-- state/                               # 控制面单写，AI 会话不得改
    |   |-- coordinator.db                   #   控制态（run / 阶段历史 / 任务 / 事件）
    |   |-- intent.json                      # A: 意图（目标、预算、模式）
    |   |-- phase.json                       #   阶段游标 + 阻塞来源 + 迁移历史
    |   `-- effective_state.json             #   当前生效态（四组指纹；由回灌结论转录）
    |-- events/events.jsonl                  # 控制面单写：阶段迁移与任务生命周期
    |-- baseline/
    |   |-- resolved.json                    # B: 环境解析（serve_command / aisbench_args / 卡号）
    |   |-- preflight_report.json            # B: 预检结论（模型路径/工具/端口/数据集/AISBench）
    |   |-- serve.log · serve.pid            # C: 服务启动
    |   |-- service_lease.json               # C: 服务登记（PID 命名空间身份 + 终止命令）
    |   |-- e2e/{accuracy,perf}/             # D: golden 底座 + ≥3 轮 perf（中位数口径）
    |   `-- baseline.json                    # D: 摘要 + 度量口径锁定（schema 见下）
    |-- round-N/
    |   |-- profiling/<负载>/                # E: 本轮整网采集（对当前生效代码态）
    |   |-- profile_manifest.json            # E: 采集窗口、负载形状与各 rank 交付件清单
    |   |-- hotspots.json                    # ★ F/G 回传：候选池（schema 见下）
    |   |-- tuning/<op>/                     # H–L: 完整沿用 ops-performance-tuning 契约
    |   |-- tuning/tuning_result.json        # ★ L0 回传：调优结论（schema 见下）
    |   |-- redeploy.log                     # O: 回灌 diff/编译/三层生效验证（人读）
    |   |-- redeploy_result.json             # ★ O 回传：回灌结论（schema 见下）
    |   |-- e2e/{accuracy,perf}/             # Q: 与 baseline 完全同口径复测
    |   |-- projection_report.md             # Q: 四级证据投射报告
    |   |-- round-N.json                     # Q/R: 轮摘要 = 状态载体（schema 见下）
    |   `-- report.md                        # 本轮报告（人读）
    `-- final_report.md                      # frontmatter: stop_reason + based_on_round
```

**★ 标记的三份由 AI 会话在交接阶段回传**，其余由控制面产出。

**磁盘策略（自动执行）**：`round-N/profiling/` 原始数据只保留最近 2 轮；更早轮次自动删除并
保留 `hotspots.json` 与 profiling 摘要（TOP 算子表）作为指针，清理动作记录入该轮 report.md
（事后审计，不中断循环）。

## 关键 schema

校验原则：**字段缺失、类型不符、取值不在词表内一律判错并报出字段名**；不替缺失字段推测
默认值。三份回传产物的校验结果会在 `tuner resume` 时直接打印，含截断提示与修正命令。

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
（null → 不设上限〔90f10ca skill 对齐〕）、`no_gain_rounds`（null → 默认 3）、`no_gain_pct`（null → 默认 2%）。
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

**hotspots.json**（★ ATTRIBUTION 回传，候选池唯一载体）：
```json
{
  "round": 1,
  "non_operator": false,
  "effective_commit": "c0",
  "candidates": [
    {
      "op": "aclnnXxx",
      "source": "vllm-ascend|vllm|cann",
      "dsl": "ascendc|triton|torch",
      "capability": "operator:ops-performance-tuning|cannbot:ops/<skill>|both|none",
      "score_pct": 6.2,
      "source_path": "/path/to/kernel.py",
      "shapes_topn": [
        [
          "2048,4096",
          "fp16"
        ]
      ],
      "status": "selected|pending|exhausted|blocked|under_threshold",
      "blocked_reason": null,
      "prior_rounds": []
    }
  ]
}
```

**字段纪律（最常写错的几处，校验会逐项拦住）**：

| 必须这样写 | 不要写成 | 为什么 |
|---|---|---|
| 顶层 `round`（整数，须等于目录轮号） | `round_no` | 轮号写错比写缺更危险：产物会被当作另一轮的事实消费，而目录名与内容不符本身不报错 |
| 候选的 `op` | `name` | 与 `round-N.json` 的 `selected_op`、生效态记录同用一个算子标识 |
| `score_pct`（数值，**必填**） | 省略 | 它是 E2E 天花板预估的基数，缺了无从排序 |
| `selected` 候选的 `source_path` 非空、`shapes_topn` 非空 | 留空待后续补 | 它们是 H 阶段的目标用例（AT-5/AT-6），禁止 smoke shape 替代 |
| 一轮**只有一个** `selected` | 多选以备不时之需 | "一次一个算子"纪律：复验后热点分布会变，按过期清单批量优化等于浪费整轮 |
| `non_operator`（布尔） | 省略 | 纯策略层瓶颈的分流信号；省略时控制面无从区分"还在归因"与"已判非算子" |

`source` / `dsl` 允许写成取自词表的数组（跨来源候选），但 `selected` 的那个必须是单值——
回灌要确定改哪个代码仓、编译要确定用哪条工具链。

**候选重复准入**：同算子再次 `selected` 必须有新证据（score_pct 变化 >2pp 或出现新 shape），
否则记 `exhausted`——防止 A/B 轮流当热点导致候选池永不空。上一轮杠下（`under_threshold`，
条目带实测读数与 patch 定位）与 env_or_build 的候选属可复活类：有新证据（基线重建、
量具更换、占比变化 >2pp、新 shape）可直接重新 select。

**tuning_result.json**（★ OPERATOR_TUNING 回传，落在 `round-N/tuning/` 下）：
```json
{
  "round": 1,
  "op": "aclnnXxx",
  "converged": true,
  "build_failed": false,
  "precision_pass": true,
  "op_speedup_pct": 12.4,
  "gain_threshold_pct": 0.0,
  "critic_verdict": "approve|advise|reject",
  "comparison": "round-1/tuning/aclnnXxx/comparison.md"
}
```

- 全部字段必填。`converged` 为 `false` 表示子状态机仍在迭代，控制面据此**继续等待**而非判
  失败——"尚未完成"与"完成后不合格"必须可区分。
- `build_failed` 为真时控制面直接转次候选，不追究收益与精度字段。
- `op_speedup_pct > gain_threshold_pct` 是回灌门槛（OT-7）。门槛随轮次可变（来自
  `baseline.json` 的 `user_goal.op_gain_threshold_pct`），**两个数都要写**，判定才可离线重放。
- `critic_verdict` 是三道门禁的最终合入结论，取值封闭。缺失即判错——控制面不会默认为通过。
  `precision_pass: false` 却给 `approve` 同样判错（结论门禁要求前后 `precision=pass`）。
- `comparison` 是相对 run 目录的路径，**文件须真实存在且非空**：写了路径不等于文件在。

**redeploy_result.json**（★ REDEPLOY 回传，与人读的 `redeploy.log` 并存）：
```json
{
  "round": 1,
  "applied": true,
  "effective_verified": true,
  "source": "vllm-ascend|vllm|cann",
  "repo": "/vllm-workspace/vllm-ascend",
  "commit": "c1a2b3d",
  "diff_sha256": "...",
  "rollback_path": "git checkout -- <file> && 清 JIT 缓存后重启",
  "verification": {
    "binary_mtime_ok": true,
    "maps_path_ok": true,
    "no_jit_fallback": true
  },
  "binaries": [{"path": "...so", "sha256": "..."}],
  "service_pid": 12345,
  "port": 8004
}
```

- `verification` 三项对应 `ascend-op-rebuild` 的三层确认，**逐项给出**。`effective_verified`
  是总结论，三项才是依据——三项未全真而总结论为 `true` 判错。只给总结论无从审计，而"说通过了"
  与"三项都过了"在回灌这件事上不是同一个断言。
- `rollback_path` 必填：回灌前就要备好回退手段，否则负收益轮无法回到上一生效态。
- `source` 须为单值（回退要确定恢复哪个代码仓）。
- `commit` / `diff_sha256` / `binaries` 供控制面组装生效态记录（`state/effective_state.json`，
  **由控制面单写**）；已合入而未记 `commit` 只告警，但下一轮对账会因此失去代码态锚点。
- 三层确认未全过时写实际情况：控制面会据此走回退路径（RD-3 真而 RD-5 假 → ROLLBACK），
  这是正确结果而非失败。

## 停止判定（由控制面在 DECIDE 阶段调用）

```bash
python3 <skill_dir>/scripts/tuner_workflow_eval.py --root <产物根目录> \
    [--max-rounds N] [--goal-throughput-pct P] [--no-gain-pct P] [--no-gain-rounds N]
```

- **循环参数三层来源（优先级从高到低）**：CLI 显式参数 > `baseline.json` 的 `user_goal`
  （控制面在 BASELINE 阶段按「对话显式 > e2e_config.yaml `tuning` 段 > 默认值」落盘）>
  内置默认（goal 5% / max_rounds 不设〔90f10ca 与 skill 模式停止条件对齐，上限须显式配置
  才生效〕/ no_gain_pct 2% / no_gain_rounds 3）。**常规调用不传
  循环参数**，让脚本从 baseline.json 读取；CLI 参数仅供人工补跑时覆盖。
- **verdict 语义**：`stop_goal_reached`（生效态累计 > 目标，默认 5%）/ `stop_no_gain`（连续
  `no_gain_rounds` 轮增量 ≤ `no_gain_pct`%，默认 3 轮 ≤2%，回退轮也计入）/
  `stop_exhausted`（最新轮 candidates_remaining=0）/
  `stop_max_rounds`（完成轮数 ≥ 上限——缺省不设，仅显式配置了上限才会出现）/ `continue` /
  `rollback_then_continue` / `rollback_then_stop` / `blocked`（产物缺失，先补再判）
- **回退触发**（round_directive=rollback）：增量收益 <0% **或** 精度回归 **或** 服务不稳
  ——三条任一，不只看吞吐
- 0%~2% 的轮：**改动保留（keep）但计入无进展计数**（保守累积无害收益，同时防死循环）
- 优先级：goal > no_gain > exhausted > max_rounds；待决回退遇停止类 verdict 输出
  `rollback_then_stop_*`（先回退再停）

## 回退规则（由控制面的 ROLLBACK 阶段执行）

1. 回退目标 = **上一生效态**（判定脚本给出 `rollback_to`），不是 baseline；
2. 回退动作沿用 ascend-op-rebuild 的回退链路（git checkout / 删隔离目录 / 恢复 config.ini）
   ——路径取自该轮 `redeploy_result.json` 的 `rollback_path`，这是它必填的原因；全过程与复验
   （回滚干净性确认）记入 `redeploy.log`；
3. **round-N 产物保留**（含负收益数据与归因），`action` 回填 `rollback`——负结果是下一轮
   归因的证据输入；
4. 回退后下一轮采集前，控制面核对代码态 == 推导的 `current_effective_commit`。

## 生效态锚定与断点续跑

- **判定口径**：当前生效态 = 最新一个 `action=keep && status=active` 轮（判定脚本按产物推导）。
- **控制面记录**：`state/effective_state.json` 存四组指纹（代码 commit 与工作树 diff、服务
  PID/端口/启动命令、算子二进制 sha256、度量口径 bench_lock），由控制面从回传的
  `redeploy_result.json` 转录。每轮开始前拿现实观测值与它对账，三种结论——一致可继续；
  不一致但可自动校准则停服务、恢复代码、重新部署；**无法判定（典型是 patch 只装了一半）
  则拒绝继续**，因为后续所有性能数字都会建立在未知的代码状态上。
- **断点续跑**：会话中断后不必重建上下文——`msagent tuner status <run 目录>` 给出当前阶段、
  阶段历史与失败任务，`msagent tuner resume <run 目录>` 从中断处继续（恢复前先经校准清理
  死任务、过期租约、孤儿服务），不重做 baseline。
- 阻塞态必须显式解除：`resume` 遇阻塞态直接拒绝，须加 `--unblock`——阻塞意味着需人工处置，
  默默继续会让同一问题再撞一次。解除后回到**被阻塞的那个阶段**，不从头开始。

## final_report.md 规范

头部 frontmatter：`stop_reason`（verdict action）+ `based_on_round` + `cumulative_gain_pct` +
`rollback_history`（各回退轮一句话归因）。**必须引用通过判定的最后一轮**——防止未达
停止条件就提前收工；报告正文含 vs baseline 的吞吐/延迟/精度对比与各轮 keep/rollback 全 history。
