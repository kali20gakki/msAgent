# msagent 状态管理方案

本文说明 msagent Workflow 与 Kernel 两层状态的字段、阶段、写入规则与恢复约束。状态协议复用已有阶段机和 Kernel Role 进度机制，实现参考 Hyperloom 的集中存储与原子发布方式。

## 1. 两份状态文件

| 文件 | 用途 | 写入方 |
|---|---|---|
| `<run_dir>/state.json` | 整个 Workflow 的合同、阶段、基线和最优结果 | Coordinator |
| `<kernel_workspace>/state.json` | 一次 Kernel Agent 调用的内部阶段和候选进度 | Role 运行时 |

两份文件都是**最新快照**。完整历史和原始证据保留在现有数据库、事件和 evidence 中，不全部复制进 JSON。

外层回答“整个调优任务进行到哪里、当前全局最优是什么”；内层回答“本次 Kernel 调用正在处理什么、哪个候选最好、是否正常收尾”。外层的 `inner` 是原有阶段机字段，不是内层 Kernel state 文件。

## 2. Workflow 的 state.json

Workflow 快照以 `contract` 和 `current_best` 为主体，同时记录现有阶段机字段、原始基线和优化栈。

| 字段 | 内容 | 更新规则 |
|---|---|---|
| `schema_version` | 文件结构版本 | 按协议升级 |
| `contract` | 初始模型、框架、精度、负载和并行度 | 创建后冻结 |
| `phase`、`outer`、`inner` | 当前外层/内层阶段 | 从现有 PhaseState 同步 |
| `current_step` | 正在执行的任务类型，如 `service.start`、`bench.perf`、`domain.collect` | 读取原任务账本；无运行任务、阻塞或结束时为 null；并发时展示最新创建的运行任务 |
| `round_no`、`slot_round`、`macro_cycle` | 候选轮、槽位调用轮、宏周期 | 沿用现有定义 |
| `history`、`blocked_from`、`blocked_reason`、`blocked_detail`、`stop_reason` | 阶段历史、阻塞与停止原因 | 从现有 PhaseState 同步 |
| `baseline_tput`、`baseline_accuracy`、`baseline_config_path` | 原始基线及配置引用 | 建立后保留；口径变化不能直接覆盖旧基线 |
| `current_best` | 已确认最优的吞吐、精度及对应 launch | 同步正常交付中已有的模型 best，指标与配置一起更新 |
| `optimization_stack` | 已同步模型 best 的完整提案与证据引用 | 按收账顺序记录，不重复追加 |
| `cumulative_gain_validated` | 当前整套改动相对原始基线的实测收益 | 整网可比测量后更新，不累加单项百分比 |

主体结构：

```text
contract
  model / framework / precision
  isl / osl / conc / max_model_len
  parallel: nodes / tp / dp / pp / ep
current_best
  throughput / accuracy
  launch
    parallel: nodes / tp / dp / pp / ep
    args / env / pd
```

吞吐单位为 token/s；精度在有评分定义时使用 0～1，未知或未测写 `null`。现有指标须核实单位、精度定义后再映射，不因字段名相似直接转换。

`contract.parallel` 是最初配置的记录；优化后的配置写入 `current_best.launch.parallel`。是否允许改变并行度，仍服从冻结 brief 的 `objective.constraints.forbidden_changes` 等约束，不由“初始记录不改”推导出“候选可以任意改”。

### 合同和最优配置的字段含义

| 字段 | 含义 |
|---|---|
| `contract.model / framework` | 模型路径和推理框架，例如 Qwen3-32B 与 vLLM |
| `contract.precision` | 计算数据类型，例如 bfloat16；不是准确率评分 |
| `contract.isl` | Input Sequence Length，输入长度，单位 token |
| `contract.osl` | Output Sequence Length，输出长度，单位 token |
| `contract.conc` | Concurrency，并发请求数 |
| `contract.max_model_len` | 服务允许的单条序列总长度上限，通常包含输入和输出 |
| `parallel.nodes` | Nodes，机器节点数，不是缩写 |
| `parallel.tp` | Tensor Parallelism，张量并行度，将层内计算拆到多卡 |
| `parallel.dp` | Data Parallelism，数据并行度，多组副本处理不同请求 |
| `parallel.pp` | Pipeline Parallelism，流水线并行度，将不同模型层分组部署 |
| `parallel.ep` | Expert Parallelism，专家并行度，用于 MoE 专家分布 |
| `current_best.throughput / accuracy` | 同一最佳配置的实测吞吐与精度评分；未测写 null |
| `current_best.launch.parallel` | 产生最佳结果的并行配置，和合同中的初始并行配置分开 |
| `current_best.launch.args` | 服务启动参数，例如 max-num-batched-tokens；空对象表示未记录额外参数 |
| `current_best.launch.env` | 影响运行行为的环境变量；空对象表示未记录额外变量 |
| `current_best.launch.pd` | Prefill/Decode 分离配置；null 表示不采用 PD 分离 |

这些 parallel 字段在 contract 和 launch 中含义相同。单机 TP=8、DP=1、PP=1 通常是单机 8 卡的一组模型；EP 可能复用已有并行组，不能把所有数相乘当作卡数。无法从实际配置确认的数值写 null，不默认填 1。isl/osl/conc 交给压测客户端，launch 用于复现服务配置。

`current_best` 中吞吐、精度、launch 必须绑定到同一份测量与采用证据，并一次原子更新；不能出现“吞吐来自候选 A、启动配置来自基线 B”。例如 TP=4、DP=2 的配置通过验证并被采用后，这套配置和对应实测数一起替换 current_best，contract 仍保留最初 TP=8 的记录。是否更好沿用现有目标、精度及约束判定。

### Workflow 阶段

Workflow 沿用现有阶段机：

```text
PRELUDE：INIT → PREFLIGHT → BASELINE
       → DOMAIN_KERNEL → DOMAIN_SERVING → DOMAIN_QUANT → DOMAIN_HYPERPARAM
       → CLOSE
```

`BLOCKED` 为阻塞状态；域链可跳过未接入的域、提前结束或回到 Kernel 开启新宏周期。目前 quant 未注册，serving 是参考桩。`PROFILE` 仅兼容旧检查点，不再派发任务；整网 profiling 在 Kernel 内部执行。

### 各阶段记录什么、何时更新

所有阶段：进入/退出时同步 `phase / outer / inner` 和 `history`；执行中的任务及其状态仍从 `coordinator.db` 查询。任务开始、完成、失败和重试后刷新快照，不从 Agent 自然语言推断阶段。

`current_step` 在同步任务派发执行前写入任务类型，执行返回后立即按账本刷新，避免等 tick 结束才更新而漏掉执行中状态。同一类型任务连续执行时值可保持不变，它不是心跳。

| 阶段 | 必须记录的内容 | 数据来源和更新时机 |
|---|---|---|
| `INIT` | 用户初始 contract；缺少的输入 | 创建时冻结；缺料进入 BLOCKED 并写原因 |
| `PREFLIGHT` | 配置解析、环境和量具检查的任务状态、版本与产物索引 | 现有 env 任务每步完成/失败后入账并刷新；细节留在任务和产物中 |
| `BASELINE` | 原始吞吐、精度及配置引用 | 基线汇总成功后填 `baseline_*`，同时初始化 `current_best`；未测为 null |
| `PROFILE`（旧检查点） | 保留旧阶段语义用于恢复 | 新任务不经过，不派发采集；实际 profiling 见 DOMAIN_KERNEL 内部进度 |
| `DOMAIN_KERNEL` | 调用轮次、域子状态、Kernel 工作区与执行身份、result/proposal 引用 | 沿用 spawn/collect 账本；内部阶段从对应 Kernel state 读取 |
| `DOMAIN_SERVING` | 服务优化域的调用、收账及提案记录 | 同一域协议；当前参考桩不能显示成已完成真实寻优 |
| `DOMAIN_QUANT` | 量化域的调用、收账及提案记录 | 接入后沿用域协议；未注册时不生成虚假执行记录 |
| `DOMAIN_HYPERPARAM` | 参数寻优域的调用、收账及配置快照引用 | 沿用域协议，不把自报指标直接晋升为全局 best |
| `BLOCKED` | `blocked_from / blocked_reason / blocked_detail` | 阻塞时记录；解除后按现有状态机恢复，旧原因保留在历史 |
| `CLOSE` | `stop_reason`、最终 best、清场任务与报告产物记录 | 进入时记录停止原因；清场任务结束后更新其真实结果，进入 CLOSE 不冒充清场成功 |

域内部的机器子状态继续用现有 `DOMAIN_YIELD → DOMAIN_SPAWN → DOMAIN_COLLECT → DOMAIN_CONTROL`：让渡资源、启动、收账、路由。它们由原有 `state/domain-rN.json` 和账本承载；看板关联读取，不在新文件维护第二套副本。

本方案只把上述阶段摘要汇入 Workflow state；表中任务、版本、工作区和产物详情复用已有索引，不据此新增任意 JSON 字段。

### Workflow 示例

以下为结构示例，数值不代表实际运行结果。全局最优仍是原始基线，Kernel 正在尝试候选；局部算子改善尚未计入整网收益。省略的任务与产物详情由现有账本提供。

```json
{
  "schema_version": 1,
  "contract": {
    "model": "/models/Qwen3-32B",
    "framework": "vllm",
    "precision": "bfloat16",
    "isl": 1024,
    "osl": 1024,
    "conc": 64,
    "max_model_len": 4096,
    "parallel": {"nodes": 1, "tp": 8, "dp": 1, "pp": 1, "ep": 1}
  },
  "phase": "DOMAIN_KERNEL",
  "current_step": "domain.collect",
  "outer": "DOMAIN_KERNEL",
  "inner": null,
  "round_no": 1,
  "slot_round": 1,
  "macro_cycle": 0,
  "history": [],
  "blocked_from": null,
  "blocked_reason": null,
  "blocked_detail": {},
  "stop_reason": null,
  "baseline_tput": 1500.0,
  "baseline_accuracy": null,
  "baseline_config_path": "baseline/resolved.json",
  "current_best": {
    "throughput": 1500.0,
    "accuracy": null,
    "launch": {
      "parallel": {"nodes": 1, "tp": 8, "dp": 1, "pp": 1, "ep": 1},
      "args": {},
      "env": {},
      "pd": null
    }
  },
  "optimization_stack": [],
  "cumulative_gain_validated": 0.0
}
```

`history` 为精简展示留空，实际转录现有迁移历史。基线路径为示例，实际采用已登记产物路径；`args/env` 初始即应包含用户给定且需要重启复现的参数，不能无条件清空。当前 Kernel 不测整网精度，accuracy 留 null，不能把算子精度门禁转成整网评分。

最优结果晋升时，吞吐、精度、完整 `launch` 与其证据一起绑定更新。例如整网从 1500 测到 1650 token/s，累计收益为 10%；失败或尚未测完则保持旧 best。

### 启动配置

- 保留文档中的 `launch.parallel / args / env / pd`；`pd=null` 表示不分离。
- 模型和精度取自 `contract`，请求形状交给压测客户端；启动参数由程序组装，不靠 Agent 重建。
- PD 分组沿用文档的覆盖规则；布尔值、参数删除和 env 继承语义需在启动适配器实现前补齐。EP 到实际启动参数的映射须按目标 vLLM/Ascend 版本验证。
- 端口、实际卡号、缓存目录和凭据由运行时注入，不写进可移交的最优配置；资源约束和实际使用证据仍由原有账本保存。

PD 配置结构示例：

```json
{
  "parallel": {"nodes": 2, "tp": 8, "dp": 1, "pp": 1, "ep": 1},
  "args": {"gpu-memory-utilization": 0.85},
  "env": {},
  "pd": {
    "kv_transfer": "mooncake",
    "prefill": {
      "parallel": {"nodes": 1, "tp": 8, "dp": 1, "pp": 1, "ep": 1},
      "args": {},
      "env": {}
    },
    "decode": {
      "parallel": {"nodes": 1, "tp": 4, "dp": 1, "pp": 1, "ep": 1},
      "args": {"max-num-seqs": 64},
      "env": {}
    }
  }
}
```

这是 `current_best.launch` 的结构示例，不代表当前 msagent 已支持该部署；可执行性、资源与合同约束须由目标部署适配器校验。

## 3. 算子优化的 state.json

沿用仓库 Role 进度方案的字段，不另造嵌套结构。文件位于本次 Kernel 调用的工作区；一次调用可能优化多个热点，不按算子名称共用同一个文件。

| 字段组 | 沿用字段 | 用途 |
|---|---|---|
| 身份 | `workflow`、`run_id`、`role_id`、`brief_id`、`execution_id`、`parent_execution_id`、`cycle`、`attempt` | 绑定本次执行，防止重试状态混淆 |
| 生命周期 | `revision`、`execution_status`、`domain_status`、`started_at`、`updated_at`、`heartbeat_at` | 执行状态及存活信息 |
| 当前进度 | `current_stage`、`current_step`、`iteration`、`candidate_id`、`best_candidate_id`、`message`、`step_progress` | 当前阶段、候选和测试进度 |
| 阶段列表 | `stages` | 每阶段的状态、visit、来源及证据引用 |
| 收尾 | `finalization`、`error` | 清场、交付检查与异常 |

阶段目录沿用已有方案：

```text
intake → source_mapping → baseline → analysis
       → optimization → e2e_self_test → delivery
```

| 阶段 ID | 中文含义 | 记录的主要工作 |
|---|---|---|
| `intake` | 输入与环境检查 | 任务、授权、资源、预算和依赖核对 |
| `source_mapping` | 热点与源码定位 | 模型启动、整网基线核对、profiling、热点归因和源码定位 |
| `baseline` | 算子基线 | 原始实现及算子精度、性能基线 |
| `analysis` | 瓶颈分析与优化选型 | 瓶颈证据、优化机制、风险和验证方案 |
| `optimization` | 算子优化与验证 | 多轮改码、编译、生效、精度、性能、保留或恢复 best |
| `e2e_self_test` | 整网自测 | 回灌、集成检查和整网性能复验；跳过须说明原因 |
| `delivery` | 整理与交付 | 整理 best 和证据，交付正结果或明确的负结果 |

内层字段的读法：`current_stage/current_step` 是当前业务位置，`iteration/candidate_id` 是当前轮次和候选，`best_candidate_id` 是现有选择或模型循环判定产生的 best 标识；完整读数及历史通过证据引用查询。`stages[].visit` 是阶段进入次数，`source/verification` 区分模型报告与运行时观察。`heartbeat_at` 表示运行时心跳，`updated_at` 表示业务更新；`finalization.cleanup/delivery_check` 分别记录清场和交付检查，`error` 保存异常类型与原因。

`optimization` 的子步骤：

```text
plan → edit → build → effective → align → accuracy → performance
     → evaluate → restore（需要时）
```

阶段允许重复进入、回退和有原因地跳过；`visit` 记录重入。完整 Kernel 流程的模型启动、整网 profiling、回灌和复验应显式映射到对应阶段/子步骤，不能用这七个展示阶段替代现有 `agent.md` 的完整执行流程；整网复验是否可跳过仍由任务范围决定。

### 内部过程如何记录

| 实际工作 | 记录方法 | 谁报告、何时更新 |
|---|---|---|
| 输入、环境、预算核对 | `intake`；任务书和环境检查证据 | launcher 创建状态；模型报告核对结果，脚本记录实际检查 |
| 模型启动、基线核对、整网 profiling、热点与源码定位 | 在 `source_mapping` 下显示当前子步骤，引用模型基线、画像、hotspots 和加载链 | 语义阶段由模型上报，实际命令开始/结束由运行时上报 |
| 算子基线建立 | `baseline`，引用原始源码、精度与性能验证 | 测试脚本检查完成后写 observed；不能用 smoke 代替全集 |
| Bound 与机制分析 | `analysis`，引用分析和诊断依据 | 模型报告假设；采集/验证脚本报告事实；证据被推翻可重入 |
| 单变量改码、编译、生效、精度、性能 | `optimization` + `current_step / iteration / candidate_id` | 开始/结束各记录一次；精度失败不继续性能测试 |
| 候选比较、保留或恢复 | `optimization` 的 evaluate/restore，更新 `best_candidate_id` 并引用 selection/validation | 采用现有选择与停止脚本；恢复后还须记录生效和精度复验 |
| 回灌、构建/加载验证、整网性能复验 | `e2e_self_test`，引用 redeploy、e2e、decision 证据 | 运行时记录操作；算子全集精度和集成验证先通过，整网精度标为未测；判定走 Kernel 的 workflow-evaluate 命令 |
| 恢复最终 best、整理结果与清场 | `delivery` + `finalization` | 模型准备交付，launcher 完成契约检查、独立审查和清场后写终态 |

上述 `source_mapping` 覆盖模型准备、`e2e_self_test` 覆盖回灌复验，是本方案为保留原七阶段所作的展示映射；这些动作必须在 `current_step` 和证据中显式呈现。新增子步骤名称应在实现时统一注册，不能伪称当前已有固定词表。模型复验后继续下一个热点时，重入 source_mapping/analysis，保留已完成事件，而不是提前结束本次调用。

算子 profiling 按 agent.md 优先使用 device，条件不具备时按工具支持选择 simulator 作机制分析。状态通过 evidence_refs 引用实际 profiling 证据，不新增 simulator 专用字段；仿真时间不替代板端性能。

### 算子优化示例

沿用 Role 进度方案的字段，示例为第 2 个候选正在精度验证：

```json
{
  "schema_version": "1.0",
  "workflow": "kernel/v1",
  "run_id": "tuner-example",
  "role_id": "kernel",
  "brief_id": "kernel-c0-r1",
  "execution_id": "exec-002",
  "parent_execution_id": null,
  "cycle": {"macro_cycle": 0, "invocation_no": 1},
  "attempt": 2,
  "revision": 18,
  "execution_status": "running",
  "domain_status": null,
  "started_at": "2025-01-01T02:00:00Z",
  "updated_at": "2025-01-01T02:05:00Z",
  "heartbeat_at": "2025-01-01T02:05:05Z",
  "current_stage": "optimization",
  "current_step": "accuracy",
  "iteration": 2,
  "candidate_id": "op-001-candidate-002",
  "best_candidate_id": "op-001-candidate-001",
  "message": "正在验证第 2 个候选的精度",
  "stages": [
    {"id": "intake", "status": "completed", "visit": 1, "source": "runtime", "verification": "observed"},
    {"id": "source_mapping", "status": "completed", "visit": 1, "source": "model", "verification": "reported"},
    {"id": "baseline", "status": "completed", "visit": 1, "source": "runtime", "verification": "observed", "evidence_refs": ["evidence/tests/baseline/validation.json"]},
    {"id": "analysis", "status": "completed", "visit": 1, "source": "model", "verification": "reported"},
    {"id": "optimization", "status": "running", "visit": 1, "source": "runtime", "verification": "observed", "evidence_refs": ["evidence/selection.json"]},
    {"id": "e2e_self_test", "status": "pending", "visit": 0},
    {"id": "delivery", "status": "pending", "visit": 0}
  ],
  "step_progress": {"completed": 12, "total": 20, "unit": "cases"},
  "finalization": {"cleanup": "pending", "delivery_check": "pending"},
  "error": null
}
```

每个阶段还支持 `started_at / finished_at / message / reason / evidence_refs`，示例省略部分值。时间用于计算阶段耗时；只对有真实分母的 cases 显示百分比，不用“完成几个阶段”计算总任务百分比。

- `baseline` 在这里指算子本地基线，与 Workflow 的整网基线区分。
- 多个热点的候选标识在本次执行内唯一；详细算子身份、测量和历史通过 `stages[].evidence_refs` 引用。
- 算子 best、验证结果和模型循环判定继续使用 `selection.json`、`validation.json`、`model-history.json`、`decision.json` 等已有产物，不重复维护第二套判定。
- `execution_status=completed` 只表示执行与收尾结束；`domain_status` 转录实际 result，可能为 partial、exhausted 或 needs_input，不等于有正收益。

阶段状态沿用 `pending / running / completed / skipped / failed / interrupted`；执行状态沿用 `starting / running / finalizing / completed / failed / timed_out / cancelled / interrupted`。跳过要有原因；候选失败并成功恢复后，可以继续 optimization，不把整次调用直接标为 failed。

## 4. 写入和更新规则

1. **冻结输入**：首次创建 contract；续跑读取原值。写入组件只提供进度更新和最优结果提交等专用接口，不接受任意 JSON 覆盖。合同修改需新建任务。与原合同/brief 比对，不能仅靠同文件哈希声称不可篡改。
2. **职责固定**：Coordinator 写 Workflow；RoleStateStore 写 Kernel 状态。模型只通过进度工具报告；运行时报告真实测试事实。工具限制不等于阻止同账号直接改文件，需要宿主限制 Agent 的直接写入路径。
3. **来源明确**：阶段沿用 `source=model|runtime`、`verification=reported|observed`。observed 表示运行时观察到操作，不自动代表全局验收通过。
4. **安全提交**：Role 跨进程更新持锁，核对 execution_id 和 revision；同目录临时文件 flush/fsync 后原子替换。旧执行迟到更新拒绝写入。
5. **一致性**：Workflow 阶段由现有账本投影，可重建；数据库与 JSON 不假设跨存储原子提交。最优配置、测量与采用记录绑定到同一版本，依据不齐就保持旧 best。

## 5. 两份文件如何衔接

```text
Coordinator 派发冻结 brief
  → Kernel 更新自己的 state.json
  → 交付 result、完整配置快照和 evidence
  → Coordinator 收账并更新 Workflow 的进度与结果引用
```

**只记录，不改变原流程。** 原收账成功后，读取 Kernel 已有 decision/decision-receipt、model-history、调用回执和唯一完整 config_snapshot；正常正结果且模型 best 非基线时，将对应吞吐、配置与证据同步到外层。没有新 best、本地 op_best、暂留候选、未交付或记录缺失时保留旧值。复用原判定，不新增测量参数、评测、门禁或拒收条件；观察失败仅告警，原收账结果不变。外层记录模型已验证 best，不表示框架另做过一次部署采用。

Kernel 的正常模型循环保留/回退/停止使用 `python -m domain_agents.kernel --brief <brief> --run-root <run> workflow-evaluate`；固定读取 model-history、candidates、operator-attempts 和冻结配置，生成 decision.json/decision-receipt.json。状态只转录判定，不另造规则；外层域路由沿用 Coordinator。算子局部加速不能替代整网收益。

恢复继续使用现有账本、`kernel_exit.json` 和 `.kernel-checkpoints/latest.json`。Role 进度文件用于观察，不能凭 `current_stage` 跳过验证，也不能凭过期心跳认定进程已死。

编排器重启、收账、重试和人工中断继续使用仓库原有逻辑；本次仅增加状态观察，不调整重试次数或恢复判定。

## 6. 实现参考 Hyperloom，接入遵守 msagent

### 参考的实际实现

| Hyperloom 代码 | 可借鉴做法 | msagent 如何接入 |
|---|---|---|
| `orchestrator/state/shared_state.py` 的 SharedState | 状态对象集中定义，提供 load_or_init/from_dict/to_dict/save | 新建 Workflow 快照模型；Role 模型沿用既有进度方案。名称是本方案建议，不复制整个 Hyperloom 类 |
| `orchestrator/state/state_file.py` 的 write_state | 文件读写与业务状态分离，集中控制写入策略 | Coordinator 与 Role 都调用各自存储入口，底层复用 msagent 原子 JSON 写入，不散落直接写文件 |
| `hyperloom_common/io.py` 的 atomic_write_json | 同目录临时文件 + os.replace，fsync 按选项控制 | 复用 `tuner/state/artifacts.py` 已有 flush/fsync/replace；跨进程 Role 另加现有方案要求的锁与身份校验 |
| Coordinator 单写 SharedState，阶段/结果变更时 save | 更新由控制程序负责，读者只读完整快照 | Workflow 单写，Role 统一存储串行更新；初始化、阶段迁移、结果落账、阻塞和退出时保存 |

对应源码：[SharedState](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/orchestrator/state/shared_state.py)、[state_file](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/orchestrator/state/state_file.py)、[atomic IO](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom_common/io.py)。这里只迁移实现方式，字段以用户方案和 msagent 为准。

### 读写流程

```text
Workflow：现有状态机/任务/结果先落账
       → 从权威账本与已登记证据构造快照
       → 保持 contract 冻结，同步已有模型 best 与交付配置
       → 原子保存 <run_dir>/state.json

Kernel：launcher 校验路径与身份后、调用模型之前初始化
       → 模型语义上报 / 脚本事实 / launcher 生命周期
       → RoleStateStore 加锁、核对 execution_id 和 revision
       → 更新允许字段、revision + 1
       → 原子保存 <kernel_workspace>/state.json
```

初始化只允许首次写 contract；后续保存必须使用原冻结输入，不能用当前 shell 默认值覆盖。专用接口可命名为 create、update_progress、publish_best；名称是实现建议，字段修改权限必须固定。未知结构版本拒绝作为可执行状态加载；兼容旧字段应显式迁移，不能把损坏文件当作全新任务。

Role 心跳由 launcher 约每 10 秒更新；业务变化更新 updated_at，两者分开。模型返回先进入 finalizing，按既有顺序完成 SDK 收尾、清场、冻结输入核对、结果与独立审查，再写实际终态。

共享模型起服 CLI 和显式绑定 `--brief/--run-root` 的 AISBench 脚本自动记录真实操作的开始、结束和失败；仅渲染命令不更新测量进度。命令结束只完成子步骤，不关闭父阶段，也不据退出码晋升 best。

### msagent 必须保持的约束

- **控制单源**：PhaseState、域子状态和 SQLite 仍决定调度；Workflow JSON 是可重建的汇总，Role JSON 是观察协议。数据库先提交，快照失败显式告警并重建，不拿过期快照反写控制状态。
- **黑盒契约**：brief 仍是业务输入，result 仍是业务交付；新 state 是已绑定工作区的观察文件，不成为调度指令或额外提案。通过已登记工作区定位，禁止按 mtime 扫描猜当前执行。
- **冻结与租约**：Role 不修改 brief、量具、框架 baseline/state/数据库；只使用 resource_grant 的资源和授权路径。新增进度工具须显式注册授权，实际部署值不随可复用配置移交。
- **交付验账**：正结果沿用恰一份完整 config_snapshot，负结果按现有 status 交付。state 不扩展 result 的封闭字段，不替代 kernel_exit、checkpoint 或 collect 验账。
- **恢复和失败**：重试清场后归档旧进度，绑定新 execution_id；按检查点恢复已完成轮次。强杀保留最后快照，结合进程/collect 显示中断；展示故障不能阻止必要回退清场，也不能把结果改成成功。
  续跑从已恢复的 selection、模型判定和候选账本补回轮次与 best，当前步骤记 restore；证据不足保持未知，检查点轮次与模型测试轮次不得混用。
- **口径与证据**：op_best、Kernel 内部 model_best 和全局 current_best 分开。正常停止使用现有 Kernel workflow-evaluate 命令并校验收据；算子全集精度、集成验证和真实性能要求继续执行，整网精度未测必须披露，不能靠 state 自证通过。

落地验证重点：冻结字段拒改、并发/旧 execution 更新拒绝、原子读写、状态由账本重建、候选失败恢复、测量与配置一致、超时/强杀与检查点恢复。测试以这些行为为准，不只验证 JSON 能读写。

**实施范围：新增两层快照和写入接口，复用已有控制账本、检查点和结果契约；不另建调度状态机。**
