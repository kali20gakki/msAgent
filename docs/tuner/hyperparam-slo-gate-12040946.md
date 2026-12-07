# hyperparam SLO 门禁拦截分析 — qwen3.5-0.8b run 12040946

- 日期：2026-12-07
- 产物：`1.95.50.146:/data1/luchang/msagent/runs/qwen3.5-0.8b-12040946`（PD 部署，P 2 卡 + D 2 卡 + 路由）
- 现象：hyperparam 域找到 +523.9% 的吞吐收益，但 verification 轮被 SLO 相关门禁拒绝，域按 `needs_input` 交卷，run 停在 `BLOCKED`（`state.json`：`DOMAIN_HYPERPARAM` / `blocked_needs_input`），无提案交付。
- 分析码面：1.95 装机（deployed HEAD `9d0c13c9`，tuner-orchestration 血脉）+ `/opt/msmodeling`（optix 包与 optix-assistant skill）。装机 tip 不在本仓本地分支内，本文所有行号以装机码面为准。

## 一句话结论

**本 run 从头到尾没有任何用户声明的延迟 SLO；拦住它的 50ms TPOT SLO 是容器环境变量的缺省值，被 agent 建配置时抄进实验、被 `pd_round` 的 env 回退逻辑背书，然后被 optix 侧两道门当成硬约束执行——而冻结基线本身就是 78~81ms，永远过不了这道自己都没同意过的约束；同时调参把 TPOT 从 78ms 压到 12ms 后，灵敏度门禁的判据反而变差，把 verification 轮永久锁死。**

## 1. 收益核实（先对数，收益是真的）

| 数源 | 侧 | 输出吞吐 tok/s | TPOT | TTFT |
|---|---|---|---|---|
| `baseline.json`（搜索锚） | baseline | 113.3543 | 78.3ms | 613.9ms |
| `results.round-1.json#trials[0]` | baseline | 111.6313 | 79.6ms | 607.9ms |
| 手动同管线复测 ×2（verify/baseline-1,2） | baseline | 113.4072 / 112.57 | 78.5 / 79.2ms | ~596ms |
| **baseline 四样本中位** | | **112.96**（σ_rel 0.74%） | | |
| `results.round-2.json#trials[0]`（capture8） | winner | 710.3842 | 12.1ms | 445.5ms |
| `results.round-3.json#trials[0]`（capture8+async-sched） | winner | 713.8251 | 12.1ms | 420.8ms |
| 手动同管线复测 ×2（verify/winner-1,2） | winner | 699.1965 / 698.922 | 12.3 / 12.4ms | 438.5 / 419.6ms |
| **winner 四样本中位** | | **704.79**（σ_rel 1.09%） | | |

- 噪声带（`noise_band.json`）：generate_speed σ≈1.06%（同配置对实测）；效应 523.9% ≈ 494σ，真实性无争议。
- 我直接读了 verify 目录下每轮 AISBench 原生产物（`synthetic.json` / `synthetic.csv`，bench_rc=0，72/80 成功请求）核对，上表数字与盘上产物一致。
- 轮 3 相对轮 2 的 +0.48%（async-scheduling 的独立贡献）在噪声带内（`metrics_gate` 判 within_noise）——**未证不保留**：可验收的参数差异只有 `cudagraph_capture_sizes [1,2,4]→[1,2,4,8]`（禁改项 tp_degree 两侧都是 2，未触碰）。
- 小瑕疵：verify/winner-1 的 `repeat.json` 自身 `outcome` 标了 `benchmark_failed`（脚本 metrics 字段解析为空），但同目录原生 AISBench 产物齐全且数字成立，summary 里的值取自原生 json——材料成立，标注有瑕疵。

## 2. 拦截机制还原

### 门 1：config_preflight 灵敏度门禁（optix-assistant skill 侧，/opt/msmodeling）

位置：`/opt/msmodeling/.agents/skills/optix-assistant/scripts/config_preflight.py`
- `SLO_MIN_ELASTICITY = 0.5`（:83）
- `check_slo_provenance()`（:992 起）：`elasticity = penalty × 实测TPOT中位 / tpot_slo`（:1039），低于 0.5 判 error。
- 原生 PD 轮的 `run_pd_round.py --prepare-only` 每轮都会调 `config_preflight.py --check-only`，**不带 `--slo-ack-wide`**，门一旦触发即硬失败，无逃生通道。

触发实况（events.jsonl，12-04 17:01:16，round-4 verification_baseline prepare-only）：

```
ERROR: tpot_slo=0.05s 相对本 run 实测中位数 0.0121s（3 个成功 trial）的灵敏度只有 0.24
（= penalty 1 × 实测/SLO），低于下限 0.5 …… 追加 --slo-ack-wide "<确认人/依据>" 复跑
FAIL: 1 项 SLO 来源/松弛度问题，校验未通过
```

我在 lc-tuner 容器里直接 import 该脚本、对盘上的 `config.round-4.toml` 重放了 `check_slo_provenance`，复现出同一条 error（elasticity 0.24、3 个 trial、中位 0.0121）——判据与现场完全对上。

**为什么前三轮没拦、第四轮才拦**——中位数楼梯：

| prepare 时刻 | 已归档成功 trial 的 TPOT 池 | 中位 | elasticity=1×中位/0.05 | 结果 |
|---|---|---|---|---|
| round-2 prepare | [0.0796] | 0.0796 | 1.59 | 放行 |
| round-3 prepare | [0.0796, 0.0121] | 0.0459 | 0.92 | 放行 |
| round-4 prepare | [0.0796, 0.0121, 0.0121] | 0.0121 | **0.24** | **拒绝** |

池子来自 `results.round-*.json` 全部成功 trial。胜选 trial 一旦在池中占多数，中位被拉到 12.1ms，门即触发。**这是对成功收益的正反馈惩罚：延迟轴优化做得越好，门越拦。**

**触发一次后永久锁死**：prepare-only 拒绝发生在执行前，round-4 产生不了新 trial；之后任何轮的 prepare 读到的都是同一个三值池，elasticity 恒 0.24——门再也不会放行。手动同管线复测写的是 `verify/` 目录，不进池子，解不了锁。

### 门 2：复测硬合规（optix 侧）

- `summarize_pd_search.py:52-53`：复测 trial 必须 `slo_violated is False`，否则 `"PD repetitions must be successful and SLO-compliant"`。
- `slo_violated` 由 `/opt/msmodeling/optix/optimizer/agentic/strategies.py:108`（`compute_slo_violated`）计算：`tpot > tpot_slo` 即 True，作硬阈值。
- 本 run 基线 TPOT 78.3~79.6ms（手动复测 78.5/79.2，脊柱基线 81.3）恒大于 50ms → **基线侧任何复测 trial 永远 `slo_violated=True`** → `pd_search_summary.verification` 永远 pending（盘上实况就是 `"status": "pending", "reason": "No independent repetition evidence supplied"`）。
- 胜选侧没有问题（12.1ms < 50ms）。

### 交付门（msagent 侧）

`src/domain_agents/optix/pd_delivery.py:229-231`：`verification.get("status") != "verified"` 即抛 `"OptiX independent PD verification is incomplete"`，拒绝产出提案。这是 11-25 `4b9845d4 feat(optix): deliver verified PD configuration changes` 引入的交付契约，本身合理；它只是忠实地暴露了上游两道门的死锁。

### 两门联合无解（一小段代数）

设 penalty=1（本 run config 实值）。门 1 要求 `实测中位 ≥ 0.5 × SLO`；门 2 要求 `基线 TPOT ≤ SLO`。本 run 基线 ≈ 0.078s，胜选 0.0121s：

- 门 2 要 SLO ≥ 0.078；门 1 要 `中位 ≥ 0.5×SLO ≥ 0.039`。但胜选 trial 进池后中位 = 0.0121 < 0.039。**矛盾，无解。**
- 唯一能同时满足的魔法组合是改 penalty（如 penalty=4 + SLO=0.09 → elasticity 0.538），但那是骗门不是修门，且 verification 阶段 fitness 不参与胜选，改惩罚系数毫无语义，不推荐。

agent 报告里的选项 B（「放宽 TPOT SLO ≥0.08s 重跑 verification」）**只修门 2，会让门 1 更糟**（SLO 越大 elasticity 越小：0.0121/0.08=0.15 < 0.24）——选项 B 按原样执行不可行。

## 3. 50ms 是哪来的（注入链，根因）

正确的声明路径（本 run 每一环都是空的）：

```
tuner run --tpot-limit-ms → baseline.json latency_slo 段 → brief objective.constraints.latency_slo
                          → pd_round.validate_slo_document 优先采用
```

实际发生的事：

1. 发车 argv（`run.proc.json`）没有 `--ttft-limit-ms` / `--tpot-limit-ms`；`baseline/baseline.json` 的 `user_goal` 是空 `{}`、无 `latency_slo` 段；brief `objective.constraints.latency_slo = {}`。**用户从未声明延迟约束——脊柱自己的判卷（throughput_qps > 109.2362）里也没有任何延迟门。**
2. lc-tuner 容器 `/workspace/env.sh:10-12`：`TUNER_OPTIX_TPOT_SLO="${TUNER_OPTIX_TPOT_SLO:-0.05}"`（TTFT 同款 5.0）——**运维缺省值**。
3. agent 的建配置脚本 `scratch/build_base_config.py:58-62` 把 env 值写进 config.toml（`tpot_slo=0.05`，penalty 1.0），注释自称 "Tuner SLO ... validated by the PD guard"。
4. msagent 侧 `pd_round.py:53-77`（`validate_slo_document`）：brief 没声明时**回退读 env** 并与 config 比对放行——env 缺省值在这里拿到了「约束」的合法性。
5. optix 侧两道门随后把它当硬约束执行（门 1 灵敏度、门 2 硬合规）。

即：`agent.md` 写着「SLO 是获用户授权的调试假设，须报告」「不得猜测 SLO」，但 env 缺省值 + env 回退背书让一条没人声明的 50ms 变成了实验的硬约束。**这不是哪一 sbírka 代码写错了判据，而是「未声明的缺省值冒充用户约束」穿透了整条链。**

顺带：50ms 若真是用户给的，与本负载也是自相矛盾的——冻结基线 81.3ms（brief `baseline_reference.metrics.tpot_ms`）在发车前就知道恒超 50ms，这个矛盾本可以在 round 0 就暴露，而不是烧完 2 小时搜索后在 verification 前夜炸出来。

## 4. 处置建议

### 本 run 怎么解（推荐 C，即选项 C 的具体化）

**脊柱用自己的 pair 流程验收 `cudagraph_capture_sizes [1,2,4]→[1,2,4,8]`，不依赖 OptiX native verified 状态。**

理由与材料：
- brief 的判卷契约是「same-window same-machine pair, median of 3, candidate vs baseline」，对延迟轴无要求（`latency_slo={}`）——脊柱验收本来就不需要 OptiX 的 SLO 合规结论。
- 证据已在盘上：每侧 4 次同管线实测（§1 表）、`best_deployment/` 可直接复现、参数差异不触碰禁改项、负载同一冻结 spec。σ_rel ≤ 1.1%，效应 494σ。
- 更干净的做法：脊柱若不想采信 agent 的手动复测，可用自己的 post-run-verification 通道亲自跑一对（2×baseline + 2×candidate，约几十分钟），把验收做成完全脊柱原生的。
- async-scheduling（轮 3 的 +0.48%）在噪声带内，按「未证不保留」不随本差异交付；若要保留须专门配对证明。

不走选项 B 的原因见 §2（数学不可行）；不走选项 A 的原因：改 `pd_delivery` 放宽 verified 前置是动 11-25 定下的交付契约，收益面不如脊柱 pair 验收直接。

若同事仍想走重派（`events.jsonl` 尾注：移走/改名 `domains/hyperparam/c0-r1/result.json` 后 `resume --unblock`）：**在同一 run 目录重跑 verification 走不通**（trial 池已锁死，§2）；必须整段新 workspace 重派，且重派前先把 SLO 声明清楚（见下），否则会在 round-3 prepare 的同款楼梯上以约 13% 的余量再次贴线。

### 代码面修什么（防再犯，按归属分层）

**msagent 侧（本仓，推荐先做）**

1. **prepare 期守卫**：`pd_inputs.prepare_inputs`（PD 路径）与 `prepare.py`（单机路径）在起搜前核对——brief `latency_slo` 未声明某轴、而 env 缺省 SLO 低于 brief `baseline_reference.metrics` 里的基线实测值时，直接按域契约交 `needs_input`（秒级失败，附人话：「env 缺省 TPOT SLO 50ms 低于冻结基线实测 81.3ms；请用 --tpot-limit-ms 声明真实上限，或明确豁免延迟约束」）。这把矛盾从「2 小时搜索 + 17:01 才炸」提前到发车前，且把裁决权还给用户。
2. （契约级，可后置）`validate_slo_document` 的 env 回退目前让缺省值与用户声明同权；可考虑在 brief/约束面带上 SLO 来源（用户声明 vs env 缺省），让下游门禁能区分对待。涉及 brief schema 词表，需按契约流程走。

**optix / optix-assistant 侧（/opt/msmodeling，MindStudio 侧维护，提上游）**

3. 门 1 作用域收窄：elasticity 判据的语义是「fitness 的惩罚项有无区分力」，这只对 search/bootstrap 有意义；verification 轮是原样重放冻结配置、fitness 不参与胜选，`--check-only` 对它豁免灵敏度门（或让 `run_pd_round` 能透传 ack）。
4. 门 2 分侧豁免：复测硬合规对胜选侧有意义（不许验证一个超硬约束的胜选方案），对基线侧是范畴错误——基线是参照物不是候选；当 SLO 非用户声明、或冻结基线本身超 SLO 时，基线侧 trial 不应因 `slo_violated=True` 被拒。
5. round-0 预检加一条：env SLO 与基线实测延迟矛盾时显式告警（与 msagent 守卫二选一即可，双保险也行）。

**运维侧**

6. `/workspace/env.sh` 的 `TUNER_OPTIX_TPOT_SLO=0.05` / `TTFT_SLO=5.0` 缺省值建议去掉或改名成显式的 smoke 假设标注——它与 `agent.md`「不得猜测 SLO」的契约精神相悖，本次事故的直接源头就是它。

## 附录：证据清单

| 事实 | 位置 |
|---|---|
| 弹性门拒绝始末（17:01:16 ERROR 全文） | `agent-sdk/invocations/dd226cc6c80ff0f2f105f8d5/events.jsonl` |
| 门 1 判据与阈值 | `/opt/msmodeling/.agents/skills/optix-assistant/scripts/config_preflight.py:83,992-1051` |
| 门 2 硬合规 | 同目录 `summarize_pd_search.py:52-53`；`/opt/msmodeling/optix/optimizer/agentic/strategies.py:108` |
| 交付门 | msagent `src/domain_agents/optix/pd_delivery.py:229-231`（装机版） |
| SLO env 注入 | lc-tuner 容器 `/workspace/env.sh:10-12` |
| agent 抄 env 入 config | `domains/hyperparam/c0-r1/scratch/build_base_config.py:58-62` |
| env 回退背书 | msagent `src/domain_agents/optix/pd_round.py:53-77`（`validate_slo_document`） |
| 无用户声明 | `run.proc.json` argv；`baseline/baseline.json`（user_goal 空）；`handoff_brief.json`（latency_slo={}） |
| 手动复测汇总 | `domains/hyperparam/c0-r1/evidence/manual-verification-summary.json` |
| 复测原生产物 | `.agent_optimizer/runs/run-hyperparam-c0r1-pd/verify/{baseline,winner}-{1,2}/`（synthetic.json/csv，逐个核过） |
| verification pending 实况 | 同 run 目录 `pd_search_summary.json` |
| 噪声带 | 同 run 目录 `noise_band.json`（generate_speed σ 1.06%） |
|  elasticity 重放验证 | lc-tuner 容器内 import config_preflight 对 `config.round-4.toml` 重放 → 复现同条 error |
