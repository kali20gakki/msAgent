# 量化前置与"量化模型作为新底座"需求设计

> 状态：设计稿 v5（D1–D6 定案；B1–B4 落码；v5 为两路独立评审后的加固）
> 变更记录：v2 依据"现役无 loop（直线推进）"的核实结果简化 R1；R3 改为整段删除达标门；延迟段改名 `latency_slo`。v3 记录 D2＝回落 FP、D6＝新增 `stop_chain_completed`。v4 记录落码实现（`tuner/delivery.py`、brief 替换面、IN-2 修正、判卷库保留可选 goal）。v5 收入评审修复（跳域边、visited 跳过、completed-only、交付重建、tokenizer 键名、量化旗标注入、报告段）。
> 范围：编排层 `src/tuner/**` + 插件参数面 + 文档；`src/domain_agents/**` 零改动（D1 的共享常量 `ORDER` 除外）

---

## 0. 结论摘要

| 需求 | 可行性 | 关键约束 |
|---|---|---|
| R1 量化前置 | 可纯编排层完成 | 链序三处单源 + **链遍历的周期边界判据**必须一起改；该判据在**直线推进**下就会误触发（§3.3） |
| R2 模型底座替换 | 可纯编排层完成 | brief **零 schema 变更**（复用已有键），但需处理 tokenizer/量化开关两个数据依赖 |
| R3 删除 `--goal` | 可纯编排层完成 | 该门在现役架构**已经失效**；整段删除（参数＋判据＋快通道＋声明面），词表字符串保留供历史事件兼容 |

**现役执行形态（已核实）**：`INIT → PREFLIGHT → BASELINE → 域链一次 → CLOSE`，**直线推进、无 loop**。理由见 §3.3；代码里的 reloop 机制仍在但结构上不可达。

**非目标**：不改 `resolved.json` 冻结件（量具/起服单源）、不引入脊柱侧逐提案复测、不改 role 的基线/精度口径、不动 `bench_spec.json`。

---

## 1. 先澄清一个事实问题：`--goal` 设 5%，量化提升 20%，会不会就此收口？

### 1.1 设计语义（看起来会）

1. CLI 落 intent：`intent.goal.target_gain_pct`（`src/tuner/cli.py:451-455`）。
2. BASELINE 写进 `baseline/baseline.json` 的 `user_goal.goal_throughput_pct`（`src/tuner/phases/handlers.py:455-496`）。
3. 两个消费方：判卷达标门（`cumulative_gain > goal_pct` → `stop_goal_reached`，`src/tuner/state/decision.py:797-803`）＋域弧快通道（`goal_reached → CLOSE(TARGET_REACHED)`，`src/tuner/phases/domain_machine.py:536-542`）＋tick 头快通道（`src/tuner/coordinator.py:420-445`）。

### 1.2 现役实际（不会）

达标判据读 `round-N/round-N.json`（`decision.collect`，`src/tuner/state/decision.py:240-307`），其唯一生产者 `report.round_summary`（`src/tuner/executors/report.py:256-382`）**没有任何相位派发**。于是 `evaluate()` 在"无任何已完成复测的轮"返回 `blocked`（同文件 `:551`）→ `objective_attained()` 恒 `None` → `goal_reached` 恒 `False`。

### 1.3 半死参数的活影响（删除理由）

| 活影响 | 位置 | 后果 |
|---|---|---|
| 打印"目标 +5%" | `cli.py:410`、`_goal_text` `cli.py:469-478` | 看板/日志误导 |
| 折成 brief 的 `objective.user_goal` 判式下发 | `handlers.py:884-891`、`kernel_slot.py:86-93` | **role 会拿到 `基线×(1+5%)` 当目标**，可能自行判停（本次不改 role） |
| 判卷默认值仍埋着 | `decision.py:349`（`DEFAULT_GOAL_PCT`） | 接回轮摘要即变雷 |

---

## 2. 需求总览

### R1：量化域前置

```
INIT → PREFLIGHT → BASELINE → DOMAIN_QUANT → DOMAIN_KERNEL → DOMAIN_SERVING → DOMAIN_HYPERPARAM → CLOSE
```

### R2：量化模型作为新底座

```
quant 交付（result.json 的恰一支 config_snapshot）
   → 提取路径 + 脊柱独立核账
   → 落 run 级稳定位置 + 写 state/delivered-model.json
   → 后续每个 role 的 handoff_brief.json：identity.model.path / launch.argv / read_only_paths 同源替换
```

### R3：删除 `--goal`

参数、声明面、判据、快通道整段删除；延迟 SLO 两轴保留并改名 `latency_slo`。

---

## 3. R1 详细设计

### 3.1 链序三处单源

| 文件 | 现状 | 改为 |
|---|---|---|
| `src/tuner/domains/registry.py:64` | `("kernel","serving","quant","hyperparam")` | `("quant","kernel","serving","hyperparam")` |
| `src/domain_agents/common/round_budget.py:8` | `ORDER`（配额分配序兼 tie-break） | 同上（**D1：允许直接改**；纯常量、无 role 逻辑） |
| `src/tuner/phases/model.py:71-76` | `DOMAIN_PHASE_NAMES` 字典 | 键顺序同步 |

### 3.2 迁移表（`src/tuner/phases/model.py:177-214`）

| 源 | 新出边 | 说明 |
|---|---|---|
| `BASELINE` / `PROFILE` | 四域相位（保持） | 入口由 `_entry_domain_phase()` 动态取链首，无需改 |
| `DOMAIN_QUANT` | `{KERNEL, SERVING, HYPERPARAM, CLOSE, BLOCKED}` | **必须覆盖到链上任意后位域**：`--skip-domains` 可跳中间槽（跳 kernel 时 quant 的下一域是 serving、跳 kernel+serving 时是 hyperparam）——只写 `KERNEL` 会让这些组合在首个域交卷后抛 `IllegalTransition` |
| `DOMAIN_KERNEL` | `{KERNEL, SERVING, HYPERPARAM, CLOSE, BLOCKED}` | **删 `DOMAIN_QUANT`**（禁回跳）；自环边保留"再调一次"语义 |
| `DOMAIN_SERVING` | `{HYPERPARAM, KERNEL, CLOSE, BLOCKED}` | `KERNEL` 是 reloop 回边（现役不可达） |
| `DOMAIN_HYPERPARAM` | `{KERNEL, CLOSE, BLOCKED}` | 同上 |

> 链序本身仍由 `_domain_next_phase` 单源决定，表只管"边合法"。测试
> `test_every_skip_combination_keeps_the_chain_edges_legal` 对全部 16 种跳过组合
> 逐边核合法性（入口边＋链内每条前进边）。

### 3.3 链遍历与"周期边界"（**本需求的技术核心**）

#### 3.3.1 现役无 loop：证据

- 域 CONTROL 的第一判序：`round_budget_active` → 直接 `CLOSE`（`src/tuner/phases/domain_machine.py:597-601`）；非配额模式走三闸（`:603-652`）。
- 三闸的"衰减门"输入为 `cycle_gain_pct`，而该值在冻结面**硬编码为 `None`**（`src/tuner/coordinator.py:1147` 及其注释）；`reloop_gates` 对 `None` **判关门**（`src/tuner/phases/domain_machine.py:281-304` 文档与实现）。
- 因此 `all(gates.values())` 永不为真 → `RELOOP_SELF` 不可达 → 每条域弧**只走一次**。

**结论**：你是对的，现在是直线推进。`macro_cycle`、`_domain_visited_slots`、`reloop_gates` 这三套机件在现役是**休眠代码**，不是活的行为。

#### 3.3.2 但"周期边界"判据在直线推进下就会误触发

`Coordinator._domain_visited_slots()`（`src/tuner/coordinator.py:832-853`）反向扫 history，遇「域相位 → `DOMAIN_KERNEL`」即 `break`，其文档明确把这条边定义为"宏周期边界"。

新链序下 `QUANT → KERNEL` 就是**普通的链内前进边**，仍会命中该条件并 `break`。逐步推演（链序 quant→kernel→serving→hyperparam）：

1. 从 BASELINE 进 quant：`_domain_visited_slots` 扫到 `BASELINE → DOMAIN_QUANT`，得 `visited={quant}`，`_domain_next_phase` → `DOMAIN_KERNEL`（正确）。
2. quant 收卷，进 kernel。kernel 的 CONTROL 调 `_domain_next_phase`：反向扫到 `DOMAIN_QUANT → DOMAIN_KERNEL`，**先收 kernel 进 visited，随即 `break`** → `visited={kernel}`。
3. 于是 `slots_in_order()` 里第一个未访者＝`quant` → `SWITCH_DOMAIN` 回 `DOMAIN_QUANT`。
4. quant 再来一轮，又切回 kernel …… 直到 `PINGPONG_LIMIT=3` 拦下并落 blocked。

**所以：不改这个判据，直线链路在第二个跳点（quant→kernel）就会死循环。** 这与有没有 loop 无关。

#### 3.3.3 改法（位置化 + 已跑槽位跳过）

1. `_domain_next_phase()` 改为：取当前槽位在 `slots_in_order()` 的下标＋1 起，返回**第一个未在 `history` 里进过的**槽位；链尾/无注册返回 `None`。
   - 位置化解决"旧边界判据把 `QUANT → KERNEL` 误当周期边界而回跳"；
   - "已跑跳过"额外挡住**跨链序 resume**：旧链序停在 serving 的 run 用新代码续跑时，不会回跑已完成的 kernel（代价：位置在 serving 之前的 quant 不会补跑——按"存量 run 不跨版承诺"处理）。
2. 删除 `_domain_visited_slots()`（旧边界版），改为 `_domain_run_slots()`（全量历史，不切周期；reloop 休眠期间等价）。
3. `PhaseMachine.advance()` 的 `macro_cycle += 1` 判据从 `target == DOMAIN_KERNEL` 改为 `reason == ExitReason.RELOOP_SELF`。

替代方案（保守）：保留 visited 集合，仅把两处边界判据改成 `reason == RELOOP_SELF`。缺点：直线上 `visited` 一直累积，若将来开 loop，仍需额外特例。建议位置化。

### 3.4 kernel 缺位（`--skip-domains kernel`）

链路直线化后，`kernel` 缺位只需两处保底：

| 位置 | 现状 | 改为 |
|---|---|---|
| `src/tuner/phases/domain_machine.py:620` | reloop 目标硬编码 `DOMAIN_KERNEL` | 不可达分支，保持即可；若将来开 loop，需按"链内下一个在场域"解析 |
| `src/tuner/domains/kernel_slot.py:130-138` | `registry.entry_for("kernel").min_run_window_s` 直接解引用 | 加 None 守卫：kernel 不在场时不参与 reserve 计算 |
| `src/tuner/round_budget.py:46` | `kernel requires at least one round` | 已有 skip 放宽，复核即可 |

链尾仍是 `CLOSE`，无需特殊处理。

### 3.5 配额与预算预留

- 缺省权重四域各 0.25，顺序调整不影响分配算法；
- `src/tuner/coordinator.py:1104-1108` 的后续域预留按 `chain.index(slot)+1` 自动跟随；
- `src/tuner/domains/kernel_slot.py:130-138` 按新链序复核（kernel 不再首位）。

### 3.6 展示与出口

- `PHASE_LETTERS`（`model.py:156-168`）与看板映射（`progress.py:85-86`）无需改；
- 终报"KERNEL agent 交付"段只读 `run_dir/kernel`（`report.py:566,640`），顺序变化不影响取数；
- **收口理由语义**：见 §11 D6（直线链路走完时，现役会以 `stop_exhausted`/`stop_no_gain` 收口，R3 删除达标门后没有任何"成功"词）。

### 3.7 验收

- `--skip-domains kernel,serving,hyperparam` 可只跑 quant 并正常 close；
- 全链事件流相位序正确，**不出现 `DOMAIN_KERNEL → DOMAIN_QUANT`**；
- 连续多次 tick 后 `PINGPONG` 事件为零；
- `macro_cycle` 全程为 0（无 loop）。

---

## 4. R2 详细设计

### 当前执行接口（2026-11-28 修订）

模型选择发生在任务规划时。`tuner.execution.freeze_recipe` 用纯函数
`domain_agents.common.model_service.inputs.bind_model` 生成阶段配置，写入
`state/execution/<配置指纹>.json`；原始 `baseline/resolved.json` 保留。
后续 brief 的 `launch.recipe_ref` 与 `effective_config.launch_recipe` 都指向该阶段配置，
`launch.argv/env` 和模型身份由同一输入生成。

编排层通过 `ServiceManager.start_resolved(resolved)`，kernel 通过共享模型服务 CLI
消费显式配置，两者使用同一 `from_resolved → DeploymentManager` 生命周期。
执行器和 CLI 不查找 `delivered-model.json`，也不硬编码 `--quantization ascend`。
量化加载方式取交付元数据，支持 `--model PATH`、`--model=PATH` 和 `vllm serve PATH`；
tokenizer 独立保留，可由 `model.tokenizer_path` 或 `model.nodes[node_id].tokenizer_path`
显式指定。多节点挂载不同时，用 `model.nodes[node_id].model_path` 指定各节点权重。
PD 只调整模型服务，router 配方保留；无法识别模型参数时拒绝猜测，应提供完整部署配方。

编排层基准任务与 kernel 的 AISBench 脚本共用 `benchmark_inputs` 解析端点、tokenizer
和测试负载；kernel 脚本通过 `--brief ... --run-root ...` 消费阶段配置。
多服务图与 brief 不一致、命令行测试参数与冻结配置冲突时拒绝执行。
服务参数变化时停止旧实例再启动；参数一致且全图健康时允许复用。

域租约与服务 supervisor 的执行时限已取消：旧 lease 字段仅兼容读取，不驱动截断；
新记录写 `null`，旧域超时环境变量不再注入或消费。显式业务预算仍用于下一轮准入和
协作收尾；启动就绪、RPC、清理等单次操作保留超时。量化内部起服与评测流程保持原状。

### 4.1 交付现状

quant 的 `result.json` 交付恰一支 `config_snapshot`（`src/domain_agents/quant/mapping.py:454-486`）：

```json
{
  "kind": "config_snapshot",
  "change": {
    "serving_flags": { "...基线整份继承..." },
    "env": {"QUANT_MODEL_PATH": "<工作区内绝对路径>"},
    "files": [{"path": "<quant_config.yaml>", "sha256": "..."}]
  },
  "artifacts": ["<量化权重目录>"],
  "expected_effect": {"metric": "throughput_qps", "delta_pct": 0.0, "confidence": "low"}
}
```

权重路径是 `change.env` 的**约定键**，不是契约字段；`delta_pct` 是声明（0.0＝未测），不入判。

### 4.2 提取与独立核账

在 `domain.collect` 成功后（`src/tuner/executors/domain.py:1421-1455` 已在此装载提案）：

| 步骤 | 判据 | 失败处置 |
|---|---|---|
| 定位 | `change.env.QUANT_MODEL_PATH` 优先，缺席回退 `artifacts[0]` | 无路径＝未交付（§4.6） |
| 存在性 | 目录存在且非空 | 拒收该交付 |
| 归属 | 必须落在该次调起工作区内（复用 `contained()`） | 拒收 |
| 形态 | 至少一个 `*.safetensors` + `config.json` | 拒收 |
| 指纹 | `change.files[].sha256` 与盘上一致 | 拒收 |

核账结果写 `state/delivered-model.json`（原子写，run 级单源）：

```json
{
  "slot": "quant", "macro_cycle": 0, "invocation": 1,
  "delivered_at": "2026-11-25T…Z",
  "result_path": "domains/quant/c0-r1/result.json",
  "model_path": "<run 级稳定路径>", "source_path": "<工作区内原路径>",
  "quant_config": {"path": "...", "sha256": "..."},
  "quantization": "ascend", "tokenizer_path": "...",
  "artifact_mode": "hardlink",
  "files_sha256": {"config.json": "...", "*.safetensors": "..."}
}
```

resume 只读这份文件，不回溯 history 猜。

### 4.3 稳定落点与生命周期

现状在 `domains/quant/c0-r1/work/round_<N>/quantized`（某次调起的隔离工作区，重试会新建）。

设计：`<run_dir>/delivered/quant-c<macro>-r<invocation>/`

- `*.safetensors` **hardlink**（同盘零拷贝；跨盘降级 copy 并记事件）；
- `config.json` / `generation_config.json` / `tokenizer*` 等小文件 copy；
- 记录逐文件 sha256。

不直接引用工作区路径（重试/清理会使其失效）。

### 4.4 brief 替换面（零 schema 变更）

只改**已有键的值**（`handoff.py:80` 的 `_MODEL_KEYS`、`:108` 的 `_LAUNCH_KEYS` 均不需扩）：

| 面 | 键 | 改法 |
|---|---|---|
| 模型身份 | `identity.model.path` | → 稳定路径 |
| 量化态 | `identity.model.quantization` | → 配置项值（缺省 `ascend`） |
| 起服命令行 | `baseline_reference.launch.argv` | 替换等于 `resolved.model_path` 的 token；找不到＝装配期 fail-closed |
| 起服 env | `launch.env` / `effective_config.env` | 需要时注入量化 env |
| 只读白名单 | `process.read_only_paths` | 追加稳定路径；**保留**原 FP 模型目录 |
| 目标判式 | `objective.user_goal` | R3 后恒 `{"declared": false}`（现成合法形态） |

实现落点：`DomainBriefSources` 增 `model_override` / `model_quantization` / `deliverable_refs`，在 `build_domain_brief()` 内**同一处**改上表五面；`kernel_slot.py` 同步 `read_only` 与透传。

> 为什么 role 不用改：kernel 的提示词把 `baseline_reference.launch.argv/env/recipe_ref` 定为起服单源（`src/domain_agents/kernel/agent.md:13`），`identity.model` 的形状校验在 `domain_contract.py`，键表与编排层同源。

### 4.5 兼容面

| 情形 | 行为 |
|---|---|
| quant 被 `--skip-domains` 跳过 | `delivered-model.json` 缺席 → 全链用 `resolved.model_path` |
| 存量 run resume | 同上，不补写、不迁移 |
| 多机（`resolved.deployment`） | 逐服务 argv 内的模型 token 同步替换；无法可靠替换＝拒绝该组合（fail-closed） |
| quant 重试/二次交付 | `delivered-model.json` 以最新一次成功交付为准；旧目录保留不删 |

### 4.6 量化未产出时怎么办（**D2 的准确含义**）

不是"回到量化重跑"，而是：**量化的这一轮调起结束了，但没交出可用的量化权重**。三种真实情形：

| 情形 | quant 的 result.json | 有没有新模型 |
|---|---|---|
| 量化进程/环境失败 | `status=failed`，零提案 | 没有 |
| 找不到满足精度损失的配置 | `status=exhausted`，零提案 | 没有 |
| 声称 `completed`，但 §4.2 核账不过（缺 config/缺 safetensors/sha 不符/路径越界） | 有提案但被脊柱拒收 | 没有 |

此时链上还剩 kernel→serving→hyperparam，它们必须有模型才能起服。两条路（**已定 A 并落码**）：

- **方案 A（已采用并实现）回落 FP**：链路继续用 `resolved.model_path`（等于本次 run 没做量化），collect 任务的 metrics 记 `model_delivery: {ok: false, reason: ...}`，终报点名"未启用量化底座"。好处：run 仍有产出，不会因为一个域失败而颗粒无收；坏处：终报的"量化"承诺落空，需靠记账与报告说清。
- **方案 B 停车等人**（未采用）：`BLOCKED`（新增具名 `BLOCKED_DOMAIN_DELIVERY`），人工修环境/流程后 `resume --unblock` 续跑。

> 落码实现：未"落事件"而落 **collect 任务 metrics** + `state/delivered-model.json` 缺席——事件面不加新类型（避免与既有事件词表/看板耦合），记账件本身就是判定与终报的单源。

> 这条与 loop 无关；resume 回量化相位是"停泊恢复"机制，不是运行时 loop。

### 4.7 报告与口径

终报新增「量化底座」段（`src/tuner/executors/report.py::_quant_base_lines`）：

- 有记账件 → 模型路径、量化方式、落地方式（hardlink/copy/mixed）、分词器来源、量化配置 sha；
- 无记账件但 `domains/quant/` 在场 → **点名"未启用量化底座"，后续 role 已回落 FP**（回落是静默的，报告必须说清）；
- quant 根本没跑 → 不提这一段。

`current_best`/`optimization_stack` 仍只由 kernel 交付驱动（`kernel_best.py:13-16`），本批不动；终报口径注明"累计收益以原始 FP 基线为参照、含量化增益"。

### 4.9 评审修复记录（v5）

两路独立评审后加固：

| 问题 | 修法 |
|---|---|
| **P0** 跳过中间槽位时迁移表无对应边（`--skip-domains kernel` → `quant → serving` 非法，run 在首域交卷后死） | `DOMAIN_QUANT` 出边扩到链上任意后位域；新增全 16 种跳过组合的逐边合法性测试 |
| **P0** 同坐标重试交付不同权重时稳定目录留旧字节、记账却记新来源 | `promote` 改为**整棵重建**（大件仍 hardlink），并配"重交付刷新"用例 |
| **P0** brief 装配失败只落 `{"assembly_error": …}`，spawn 报"缺少 brief"，真因不可见 | spawn 执行器具名转述 `assembly_error`（ERROR_CONTRACT，带"补齐/重跑"指引） |
| **P1** 跨链序 resume 会回跑已完成域 | `_domain_next_phase` 增"已跑槽位跳过"（history 全量） |
| **P1** 链尾 `partial` 被当成"完成"，吞掉 max_rounds/衰减闸理由 | 只用 `completed` 报 `stop_chain_completed`；partial 按首关闸 |
| **P1** tokenizer 键名错（resolver 落 `tokenizer`，代码读 `tokenizer_path`） | 两键双读（brief 与 kernel 只读白名单同修） |
| **P1** 原 argv 已有 `--tokenizer=` 时重复追加 | 两形态归一判存在 |
| **P1** 量化旗标只写 identity、不进 argv（role 按 argv 复起服会丢量化态） | `_ensure_flag` 同步 `--quantization`，原值冲突时以底座为准 |
| **P1** `tokenizer_included` 缺键默认 True（fail-open） | 默认 False，并要求真正的分词器实体（`tokenizer.json`/`vocab.json`/`merges.txt` 等） |
| **P1** env 路径坏即判未交付，不再试 artifacts | 两条通道逐个试，原因串去重合并 |
| **P1** 只扫顶层，分子目录的权重被判"没有权重" | 递归枚举并保持相对层级 |
| **P1** quant_config 取 `change.files` 第一个存在的文件（可能命中权重分片） | 只认配置后缀、工作区内、声明 sha 核对 |
| **P1** `load_base` 只判 `is_dir`（部分删除也算可用） | 要求 `config.json`＋权重在场；记账加 `model_path_rel`，run 目录整搬后重锚 |
| **P1** 未交付只进 metrics、终报不说 | 终报新增「量化底座」段（§4.7） |
| **P1** 交付门槛看 status（与"负结果零提案"两套判据） | 改看"有 config_snapshot 提案"，与交付纪律同源 |
| **P2** `--model=/path`/尾斜杠形态不识别；同名非模型参数被误换 | 识别 `--model=`、路径归一；只换**第一处** |
| **P2** 异常面只捕三类 | 补 `TypeError/KeyError` 并带异常类名 |

**已知限制（照录，不在本批修）**：

1. **多机部署**：`resolved.deployment` 在场时 brief 装配 fail-closed 拒绝（逐服务 argv 替换未实现）；
2. **软链权重**：交付路径经 `resolve()` 后须仍在工作区内；把权重软链到工作区外的大盘会被判"越界"→ 回落 FP（安全侧有意）；
3. **`macro_cycle` 记账时点**：reloop 边记的是自增前的值、工作区名用自增后的值（休眠代码，开 loop 前要一起改）；
4. **跨链序 resume**：位置在当前位置之前的未跑域不会补跑（按"存量 run 不跨版承诺"处理）；
5. **`delivered/` 不进产物账**：retire 只报告不删；若要纳入退役清理需另批。

### 4.8 验收

- 交付正例（env 键/artifacts 两形态）→ 下游 brief 五面同源替换；
- 四类负例各自具名告警、不污染链；
- hardlink 模式 `du` 不增长；
- 真机判读：下游起服命令回显里模型 token 为新路径。

---

## 5. R3 详细设计：删除 `--goal`（整段删除）

### 5.1 删除清单

| 层 | 位置 | 动作 |
|---|---|---|
| CLI | `src/tuner/cli.py:71` | 删 `--goal` |
| CLI | `cli.py:451-455` | 删 `intent.goal.target_gain_pct`；目标段改名 `intent.latency_slo`（**D3**） |
| CLI | `cli.py:457,469-478` | `_goal_text` 改为 `${latency_text}`；无声明则不写该键 |
| CLI | `cli.py:410`、`cli.py:578` | 删"目标 +x%"打印与参数透传项 |
| 编排 | `handlers.py:473,480-496` | `_declared_user_goal` 删 `goal_throughput_pct`；产出段改名 `latency_slo` |
| 编排 | `handlers.py:884-891`、`kernel_slot.py:86-93` | 删吞吐目标折算；`user_goal=None` → brief `{"declared": false}` |
| 编排 | `coordinator.py:420-445` | 删 tick 头 objective 快通道整块 |
| 编排 | `coordinator.py:1043-1048`、`:1141` | 删 `_goal_reached` 与冻结输入键 `goal_reached` |
| 域机 | `domain_machine.py:536-542` | 删 `goal_reached → CLOSE(TARGET_REACHED)` 分支 |
| 判卷 | `decision.py:349`、`:797-803`、`:714-717`、`:885-905` | 删 `goal_pct` 字段与达标门①、`user_goal_pct` 派生、`declared_goal_pct`；删 `DEFAULT_GOAL_PCT` |
| 报告 | `report.py:119`、`:846` | 删"用户目标 +x%"行；`user_goal` 段改延迟口径 |
| 文档 | `docs/tuner/tuner_cli_reference.md`、`domain_plugin_guide.md` 等 | 同步 |

### 5.2 延迟 SLO 改名（D3）

- CLI 旗标名不变（`--ttft-limit-ms` / `--tpot-limit-ms`）；
- `intent.goal` → **`intent.latency_slo`**，两键保持 `ttft_limit_ms` / `tpot_limit_ms`；
- `baseline.json` 的 `user_goal` 段 → **`latency_slo`**；读侧（`decision.declared_latency_slo`、schema 校验）**双读兼容**：新键优先、旧键（仅两延迟键）作为存量 run 回退，不迁移不重写；
- brief 的 `objective.user_goal` **键名不改**（role 侧 `domain_contract.py` 校验该键存在），恒写 `{"declared": false}`——改名只到编排器内部声明面，不牵动 role 契约。

### 5.3 保留面与词表兼容

- `ExitReason.STOP_GOAL_REACHED` / `TARGET_REACHED` 两个**字符串常量保留在词表中**（历史事件、终报、`replay` 读旧 run 需要），但编排器不再有生产者；
- **判卷函数库保留可选 goal**（落码实现时的取舍）：`decision.evaluate` 的 `LoopParams.goal_pct` 与达标门仍在——skill 线 `tuner-workflow-controller` 的 legacy 壳子以 `cli_params.goal_throughput_pct` 调用同一模块（role 侧不改），删除会让那条链与差分基线失衡。编排器自身**从不传该键**，故编排器 run 里该门恒静默；`--goal` 旗标、intent 目标段、baseline 目标键、objective 快通道（tick 头＋域弧）全部删除；
- `baseline` schema 对 `latency_slo`／存量 `user_goal` 两段同规则校验（延迟两键正数）；
- `decision.evaluate` 其余停止条件（`max_rounds`/`no_gain`/`exhausted`）不动。

### 5.4 附带修正：INIT 的 IN-2 不能再依赖 goal

删除 `--goal` 后新 run 的 intent 不再带 `goal` 段，而 IN-2 原式
`resolved_present or intent_has_goal` 会死锁（`resolved.json` 由 PREFLIGHT 的
env.resolve 产出，INIT 永远等不到）。落码改为 **intent 在场即放行**（键名不变，
兼容存量 run 的冻结判定输入）：`src/tuner/phases/predicates.py::_init`。

### 5.4 副作用与补偿：新增 `stop_chain_completed`（D6 已定并落地）

删除达标门后，直线链路正常走完会以 `stop_exhausted`（末域 `exhausted`）或 `stop_no_gain`（末域 `partial`，衰减门关门）收口（`domain_machine.py:626-652`），语义上都不是"成功"。

落地：新增 `ExitReason.STOP_CHAIN_COMPLETED = "stop_chain_completed"`（进 `STOP_REASONS` 与 `NORMAL_STOP_REASONS`）；`control_decision` 在**链尾（`next_domain_phase is None`）＋末域 status ∈ {completed, partial}** 时用它收口，且排在 `failed`/`exhausted` 判定之前、三闸之后（reloop 三闸若真开则仍走 reloop，语义优先）。

### 5.5 验收

- `--goal` 不可用；误传退出 2；
- `intent.latency_slo` 在场、`intent.goal` 消失；`baseline.json` 写 `latency_slo` 段；
- brief `objective.user_goal == {"declared": false}`；
- 存量 run（旧 `user_goal` 段）resume 正常，延迟两轴仍生效；
- `decision` 无 `goal_pct` 相关测试残留，其余判卷用例全绿。

---

## 6. 交叉影响

1. **R1 × R2**：量化前置是底座替换的前提。
2. **R1 × R3**：R1 先落而 R3 未落时，goal 仍会下发到 brief（role 可能自行判停），但不会导致编排器收口（§1.2）。同批最稳。
3. **R2 × 报告**：`current_best`/`cumulative_gain_validated` 仍以 FP 基线为参照（`workflow.py:96-111` 钉死 contract 与 `baseline_tput`）→ 终报须注明"累计收益含量化增益"。

---

## 7. 数据与环境依赖（真机确认项）

| 依赖 | 风险 | 编排层处置 |
|---|---|---|
| 量化目录是否含 tokenizer | 不含则 `vllm serve <dir>` 起不来 | 稳定落点补拷 tokenizer；或 argv 注入 `--tokenizer` |
| 量化加载开关 | W8A8 通常需显式声明 | 配置项 `quant.delivery.quantization_flag`（缺省 `ascend`） |
| 权重体积/磁盘 | 跨盘 copy 翻倍 | 同盘校验，跨盘需显式允许 |
| 多机部署计划 | 逐服务 argv 内嵌模型路径 | 全量替换或拒绝 |

---

## 8. 测试计划

| 面 | 用例 |
|---|---|
| 链序 | 三处常量一致；`slots_in_order()`；`_entry_domain_phase == DOMAIN_QUANT` |
| 链遍历 | quant→kernel→serving→hyperparam 顺序推进；**不得出现 kernel→quant**；`macro_cycle` 恒 0 |
| kernel 缺位 | `--skip-domains kernel` 全链可跑、链尾 CLOSE、无 AttributeError |
| 交付提取 | 正例两形态；负例四类 |
| brief 替换 | 五面同源断言；argv 找不到 token 时 fail-closed |
| 降级/停车 | 依 D2 决策取一，另建负例 |
| R3 | `--goal` 移除、`latency_slo` 改名双读、`objective.user_goal=declared:false`、判卷无 goal 门 |
| 回归 | 全量 `pytest tests/`；`storage_layout` 族既知失败逐名一致 |

---

## 9. 实施批次

| 批次 | 内容 | 状态 |
|---|---|---|
| B1 | 链序三处 + 迁移表 + 位置化遍历 + kernel 缺位保底 + `stop_chain_completed` | **已落码** |
| B2 | R3 整段删除 + `latency_slo` 改名（双读） + IN-2 修正 | **已落码** |
| B3 | `tuner/delivery.py`（提取/核账/hardlink 落点/记账件）+ collect 接线 | **已落码** |
| B4 | brief 五面替换（含 tokenizer 注入、多机 fail-closed）+ kernel 槽 | **已落码** |
| B5（可选） | 终报量化底座段、`current_best` 口径说明 | 未做 |

回归：`tests/tuner` **1340 passed** / 13 failed、`tests/domain_agents` 339～340 passed / 4～5 failed、
`tests/pane` 137～138 passed / 11～12 failed、`tests/skills` 282 passed / 1 failed——失败**逐名一致**于改动前
基线（`storage_layout` 族、`process/cli`、`retire_tree`、pane watcher 等预存项），零新增。
两个抖动项已单独复核：`tests/domain_agents/kernel/test_distributed.py::…pack_and_restore` 单跑通过；
`tests/pane/test_watcher.py::test_the_live_count_takes_the_newest_round_only` 的失败落在**未改动**的
`bridge/watcher.py` mtime 并列上（同秒目录取首），与本次改动无关。
新增测试：`tests/tuner/test_model_delivery.py` 16 例、链路侧 3 例（跳过组合/已跑跳过/三方链序）。
本机 ruff 未安装（`python -m ruff` 无模块），故 lint 面只做了导入/测试验证。

装机纪律：每批"装 → `code-id` 验装 → 起"，mid-run 不装机。

---

## 10. 风险登记

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| 1 | 周期边界判据未改 → quant→kernel 后回跳死循环 | 高 | B1 专项用例 + `PINGPONG` 零事件断言 |
| 2 | 只改 identity 未改 argv → 静默用回 FP | 高 | 五面同源断言 + 真机起服回显 |
| 3 | 量化目录缺 tokenizer → 下游全线起不来 | 高 | §7 预确认 + 稳定落点补拷 |
| 4 | 量化开关缺失 | 中 | 配置项 + 首轮真机验证 |
| 5 | `--skip-domains kernel` 的 None 解引用 | 中 | B1 用例 |
| 6 | 多机 argv 替换不全 | 中 | fail-closed 拒绝 |
| 7 | 删达标门后终报无"成功"词 | 中 | D6 决策 |

---

## 11. 决策记录

| # | 问题 | 结论 |
|---|---|---|
| D1 | 共享常量 `ORDER` 是否可改 | **已定：允许直接改** |
| D2 | quant 未产出时的处置 | **已定：A 回落 FP**（事件 `delivered_model_missing` + 终报点名） |
| D3 | 延迟段键名 | **已定：改名 `latency_slo`**（intent + baseline，双读兼容；brief 键不动） |
| D4 | 是否有 loop | **已核实：无**（直线推进）；R1 按位置化遍历实现，reloop 机件保留为休眠代码 |
| D5 | 判卷达标门 | **已定：整段删除** |
| D6 | 链尾正常收口的理由词 | **已定：新增 `stop_chain_completed`**（已落码） |

---

## 12. 整体验收标准

1. `quant → kernel → serving → hyperparam` 一条 run 无干预跑通；相位序正确、无回跳、`macro_cycle` 恒 0。
2. 下游所有 `handoff_brief.json` 的 `identity.model.path` 与 `launch.argv` 指向同一量化目录（`<run_dir>/delivered/` 下，sha 记账完整）。
3. `--goal` 不可用；`intent.latency_slo` / `baseline.latency_slo` 生效；三处无吞吐目标声明。
4. `src/domain_agents/**` 除 `common/round_budget.py` 的 `ORDER` 外零改动；`resolved.json`、`bench_spec.json` 不变。
5. 全量回归零新增失败；`tuner replay` 对新迁移一致。
