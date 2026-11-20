# Kernel Agent 改造方案复核与重设计

版本：v0.2，2026-11-12。性质：历史设计复核，保留用于理解设计取舍；当前运行契约以 [域代理 I/O 规约](domain_agent_io_contract.md) 和 [Kernel 输入输出约定](../kernel_agent/contract_reference.md) 为准。

## 1. 结论与适用范围

**可行，但旧方案不能直接作为独立黑盒 Kernel Agent 的实现方案。** 旧稿主要完成了“将既有 operator 会话换到统一 SDK 后端”的设计，没有解除算子优化对 Tuner 内部状态和执行调度的依赖。把 Python handler 注册到 ToolRegistry 只改变工具暴露方式，不会自动消除这些依赖。

本稿依据：

- 设计时的统一 AgentCall/AgentResult 与 YAML 配置接口草案。
- 设计时的 v1.2 brief/result 与资源、验收边界草案。
- 仓库内 `src/tuner` 与 `src/domain_agents/kernel` 的实现。

旧稿（`kernel_agent_refactor_design.md`，v0.1「仅换后端」路线）已随 11-18 文档清理删除——它描述的 operator 角色通道已退役、其 JSON schema 是占位草案（正式 schema 见 `domain_agent_io_contract.md`）。**独立黑盒路线以本稿为准，不采用旧稿自定义的 envelope/converged/SUBMIT_RESULT 对外交付设计。**

### 1.1 必须先区别的两种改造

| 路线 | 改造内容 | 可以保持的现有实现 | 是否真正黑盒解耦 |
|---|---|---|---|
| A：内部 operator 换 SDK 后端 | 用 AgentCall 替换 claude CLI 调起；内部阶段与工具不变 | op_machine、IntentChannel、RunTestTrigger、Dispatcher | 否，只解除模型运行时耦合 |
| B：独立 Kernel Agent | 整段内部改测由 agent 负责，brief 入、result/提案件出，外层框架独立验收 | 底层算法、脚本、调优知识和部分执行原语 | 是，须重构本地执行上下文与结果交付 |

**契约本身保留了一处架构限制：**v1.2 §0.2 明确“KERNEL 保持内部脊柱弧（11-11 裁 B 不变）；外部插件只增新相位”。因此，不能把接入整段黑盒 Kernel 说成当前框架既定行为，也不能仅凭这份契约直接删除外层 op_machine。

建议按用户“agent 与框架解耦”的目标开发 B 的独立能力包，复用 v1.2 作为外部契约；当前内部 KERNEL 路径保留。框架是否把 KERNEL 槽位改为 B 的整段调用，需要框架负责人明确替换边界。若必须完全遵守当前“KERNEL 内弧保留”裁定，则先做 A，但不能把它标为黑盒解耦验收通过。

## 2. 对旧方案的关键修正

### 2.1 run_test 已存在，但不是独立 agent 自带的无状态工具

现有代码链：

```text
SessionProposer 构造（绑定 run/phase/round）
  → RunTestTrigger(store, dispatcher, deps, run_dir, phase, round_no)
  → session_tools 生成具名 Python 闭包
  → SpineMCP 按名字注册
  → agent 调用 run_test(kind)
  → 读取 Tuner 状态/规划 → 派发 op.accuracy 或 op.perf
```

证据：

- `agents/proposer.py:149-170`：实例化 IntentChannel 与 RunTestTrigger。
- `agents/tools.py:456-470`：闭包调用 tester(kind)，再包装成 SessionTool。
- `tasks/run_test.py:90-106`：构造依赖；`:150-162` 读 state/op-rN.json 并限定 CANDIDATE_EDIT；`:347-375` 读 selected 候选、plan.json 与 baseline/resolved.json；`:221-249`、`:428-450` 依赖任务账与 Dispatcher；`:453-515` 依赖服务管理。
- `agents/tools.py:143-164`：工具描述要求 CANDIDATE_EDIT、控制面绑定命令与卡号。

另需纠正调起时机：operator 不只在 CANDIDATE_EDIT 被调起。`coordinator.py:634-667` 的混合通道回退可调起会话；`phases/handlers.py:673-684` 在 OP_BASELINE 缺计划时会等待 agent；`phases/op_machine.py:1732-1817` 的 ACCEPT/REJECT 末段还会等待结论交卷。整段黑盒替换需覆盖规划、修复、终态交卷这些入口，不能只替换改码会话。

因此：

- 做 A：可以复用既有工具实现，补 SDK 注册适配；不能断言完全零改动，仍须处理参数签名、同步阻塞、超时与取消。
- 做 B：不能把旧 RunTestTrigger 原样塞进 ToolRegistry 就宣称脱离 Tuner；要抽取不依赖 StateStore/Dispatcher/op_state 的本地测试能力，或由 agent 在租借资源内运行独立脚本。
- `_RunTestArgs.kind` 当前是 `str`，并不是 JSON Schema enum；accuracy/perf 的封闭词表由后续执行代码检查。旧对话对此的说法需纠正。

### 2.2 自测与权威验收不再是同一层

v1.2 明确允许租借型代理内部起停服务、自测；这些数值均为 claim。外层框架收回资源后自行 apply、起服、pair、golden，决定 KEEP/REJECT。

所以独立 Kernel Agent 可以负责单算子精度/性能验证，不必通过旧控制面的 run_test。**权威性来自框架独立复验，不来自“agent 看不到返回数字”。** 无论读数经工具返回还是从文件读取，都不能单凭传输方式避免自证。

旧稿“不允许 shell，只能经 Tuner run_test 测量”的约束只适合 A。B 必须具备租约内实际构建/执行能力，可以开放受环境隔离约束的 shell，或提供足够完整的本地构建/测试工具；二者都不能依赖外层 op_machine。

### 2.3 外部输出使用 domain_result，不再新增 envelope

旧稿 `converged/declared_negative/critic_verdict/op_speedup_pct` 是内部调优产物协议，不等于新域协议。独立黑盒结果采用 v1.2：

- `schema_version`、`brief_id`；
- `status`、`status_detail`；
- `identity_echo`；
- `proposals[]` 路径；
- `iteration_log` 路径；
- `claimed_summary`；
- `provenance`。

内部若继续产生 tuning_result.json/comparison.md，可以作为 evidence，不要求框架执行旧 SUBMIT_RESULT 登记流程，也不把旧格式反向映射成框架门禁。

### 2.4 JSON Schema 工具不保证 agent 必须提交，也不证明内容属实

结构化工具参数、后端结构化输出都能提高格式可靠性，但模型仍可能不调用、提前退出、超时，或输出语法正确但证据不实的数据。因此必须有确定性 JSON 解析、必要字段校验、文件检查和失败处置。

“工具调用是唯一可靠输出方式”“工具方案无问题”的旧结论过强。按本契约，**结果文件是最直接且不依赖后端的交付面**，无需新增强制对外 submit_envelope 工具。

## 3. 推荐架构：独立能力包 + 薄启动器

```text
外层 Framework
  生成/冻结 handoff_brief.json
  授予资源、准备隔离工作区、解析角色配置
  ↓
薄启动器：brief 校验 + 路径解析 + 组装 AgentCall
  ↓
统一 Agent SDK / Claude Adapter
  ↓
Kernel Agent
  读取 brief 与证据
  自主定位/分析 → 构建 → 单算子精度 → 单算子性能 → 迭代
  有完整口径及租约时可选 E2E 自测
  提案件 + 自测证据 + iteration_log + result.json
  ↑
薄启动器：检查结果文件与调用结果，返回引用，不替换业务契约
  ↑
外层 Framework
  收回资源/逐节点清场 → 逐支提案 apply
  → 独立 pair + golden → KEEP/REJECT → 双锚记账
```

分工：

| 组件 | 职责 | 不承担什么 |
|---|---|---|
| Kernel 角色 prompt/skills | 调优决策、如何读 brief、如何交付 | 外层阶段推进、KEEP 判定 |
| Kernel 本地支持库/脚本 | 构建、测试、代码指纹、日志、打包、契约校验 | Tuner 状态机、全局租约裁决 |
| 薄启动器 | 解析配置与路径、创建调用上下文、绑定可选本地工具、调用 SDK | 把私有 Kernel 结果翻译成 domain_result、介入每轮优化 |
| SDK | 模型会话、工具传输、权限映射、用量与运行时状态 | 理解 shape、计算域收益或裁决提案 |
| Framework | 资源授予与回收、独立测量、应用回退、宏周期账本 | 通过内部测试 claim 直接 KEEP |

当前仓库并未实现文档所画的完整域接入及 domain_result/same-session pair 链路：`domains/handoff.py:1-20` 明示 day-one schema、本轮不接域。此处是目标架构，不是对现成功能的描述。Kernel 自测、SDK 调起、外层域接入/正式 pair 应分别验收。

可复用能力的实际清单：

| 文件 | 可复用部分与限制 |
|---|---|
| skills/operator/ops-performance-tuning/scripts/result_saver.py:25-105 | 独立 CLI 记录数值；不执行测试，不证明 precision 真通过 |
| 同目录 bound_analyzer.py:28-240 | CSV 聚合与 Bound 候选分析，不替代证据诊断 |
| 同目录 delta_report.py:19-120 | 口径比较/报告生成；部分字段只在两侧非空时比，不能当完整验收器 |
| 同目录 stop_condition_eval.py:128-326 | 停止规则/CLI；正常停止也可能 exit 1，runner 不可一律当故障 |
| executors/operator.py:293-354 | 耗时解析逻辑，可抽到无框架依赖模块 |
| phases/op_machine.py:559-605 | 收益/编辑指纹纯逻辑，可抽取；不可连同整台状态机一起暗中移植 |

`executors/operator.py:1578-1759` 的 perf 执行还依赖旧 scope/round、rebuild/effectiveness/alignment 与 accuracy marker，不是即插即用的独立执行器。skill 的旧控制面说明也需审查：`ops-performance-tuning/SKILL.md:17-38` 的部分 OT-4/OT-5 描述与当前 op_machine 退役状态已不同步。

解耦验收标准：用一个外部准备好的 brief、工作区、测试命令/脚本和资源授权，就能通过通用 SDK 启动 Kernel；无需启动 Coordinator，无需 coordinator.db，也不向 agent 传 phase/op_state 控制句柄。

## 4. 输入如何设计与理解

### 4.1 保持 v1.2，不重造字段

对于 Kernel 调用，使用 `domain="kernel"`、`slot="KERNEL"`（作为本方案的注册约定，须框架接入表确认）。其余保持 v1.2 分组：

| 输入组 | Kernel 如何使用 |
|---|---|
| identity | 模型/软件/硬件拓扑；parallelism 为全局计划，不按节点猜一份配置 |
| objective | 目标、禁止变更项、精度约束；不把 maximize 的整网指标当单算子计时指标 |
| workload | 真实负载和数据集引用；isl/osl/conc 不能替代目标算子的真实 shape/dtype |
| baseline_reference | 当前有效配置与完整起服面；不是 PRELUDE 原始基线的同义字段 |
| measurement_protocol | E2E 自测对齐参考与外层验收口径；不擅自修改它让结果变好 |
| resource_grant | 自测授权的节点/卡/端口/租借窗口；null 不代表可用所有资源 |
| shared_evidence | profiling、源码定位、shape、测试计划等文件引用 |
| process | 工作区、交卷位置、临时/证据目录、预算及 prior_state |

多机语义照规范：host 是网络可达标识；模型路径在各节点可解析；nodes 是资源拓扑，不代表每节点各有独立模型配置；共享路径只按 storage.shared_paths 判断；rank_mapping 不自造进 brief。

### 4.2 Kernel 必需的信息在通用 brief 中尚不充分

v1.2 是通用域契约，不包含旧稿 task.op/source_path/shapes_topn 等专用键。不能假装只换字段名就齐了。利用现有 `shared_evidence.prior_artifacts` 引用一份 **kernel_context.json 配套证据**，不私加通用顶层字段。

建议这份文件包含以下信息；它是 Kernel 内部输入规范建议，不冒称 v1.2 已定义：

- 优化范围：已选定一个算子，还是允许代理从 profiling 自行选候选；初版推荐前者，保持任务边界可控。
- 源码仓库与基线：节点、路径、revision、工作树快照/摘要、允许修改范围、已有修改归属；revision 不能独自代表脏工作树。
- 目标算子：名称、来源、DSL、真实 shape/dtype/布局/调用频次及 profiling 证据引用。
- 构建与测量：构建命令、单算子基准、精度参考实现/全集、测量单位/方向/warmup/repeat/统计方法；已有脚本给路径。
- 生效验证：重编产物、装载路径/JIT 缓存、必要的分发步骤，避免源码改了但测到旧二进制。
- 多机部署与回退材料：哪些文件共享、哪些要逐节点分发、如何核验一致、如何撤销。

这些事实由框架/上游归因已有产物提供，或由 Kernel 在授权范围内自行发现并留证；不能让框架在每次调用时重新实现 Kernel 规划逻辑。真正缺少的前提应报告输入不足，不能编造基准、参考实现或性能数字。

### 4.3 prompt、reference 与脚本各自做什么

推荐 prompt 只由四部分组成：

1. 稳定任务说明：你是 Kernel 域黑盒；内部自测都是 claim；不得修改冻结基线。
2. 短契约 reference：字段语义、路径坐标系、收益方向、null/未知值含义；完整参考放可读文件。
3. 原样 brief JSON（先程序校验，再 json.dumps；不要把示例注释一起传入）。
4. 输出文件要求：写到 process.result_path，按固定 result/proposal/iteration 格式交付。

LLM 无需脚本才能理解 JSON。**脚本用于确定性工作**：解析、校验、路径归一、数值计算、提案打包、结果原子落盘，而不是代替模型解释业务含义。

正式 schema 中应包含 description/unit/枚举等，供短 reference 与校验共用。当前文件是带注释的实例和语义规范，并非已经发布的可执行 `.schema.json`；正式 schema 尚挂 v2，不能声称现成可自动生成完整说明。初期可维护一份受版本控制的 reference 与契约测试，待正式 schema 可用再改为单源生成。

### 4.4 路径与工作目录

- 先由启动器把 brief 中的 process 路径解析成 head 节点上的绝对路径，再填 `AgentCall.workspace`。
- 推荐 workspace 指向 process.workspace_dir，而不是旧方案固定使用 run 根。
- run_dir 保留为任务持久化根，不因此授予 agent 整个目录的写权限。
- result/proposals/evidence 的相对路径基准必须统一：v1.2 示例看起来以域 workspace 为提案路径基准，但其完整规则引用 v1.1，当前未取得。最终实现必须采用框架既定解析器，不在此私定第二套规则。
- 对外引用与文件路径先做 canonicalize/边界检查，处理 `..`、绝对路径、符号链接逃逸；多机还需检查节点归属。
- process.read_only_paths 是授权规则，不是靠 system prompt 就能落实的沙箱；shell 开放后尤其需要只读挂载、隔离副本或执行器约束。

## 5. 输入执行模式与 run_test 的新定位

### 5.1 提议型：resource_grant = null

可读证据、生成修改提案；不允许偷偷占用 NPU/服务，不虚报自测完成。实际修改和单算子硬件验证的用户目标通常需要租借型；提议型不能被认定为同等验证完成。

### 5.2 租借型：存在有效资源授权

agent 在授予的节点/卡/端口和时间内构建/改测，可以起停属于本次租借的服务。所有内部性能、精度、E2E 自测均为 internal_validation 或 iteration claim，最终由框架独立验收。

支持库使用 invocation-local 的 KernelContext，例如 brief、绝对工作目录、允许资源、单调时钟截止点、源码基线、测试计划。不读取 StateStore、op-rN.json，不查询全局任务表，不伪造 Tuner 内部状态以骗过旧 RunTestTrigger。

### 5.3 是否还保留名为 run_test 的工具

可以，但只作为 **Kernel 本地支持工具的新实现**，不能与旧工具实现等同。

建议保留 kind=accuracy/perf 的简单体验；本地测试计划绑定于 KernelContext，由确定性 runner 执行构建/生效检查/测试并落日志、读数与代码摘要。kind、参数、返回结构有自己的契约测试。

也可初期不注册自定义工具，直接让模型通过 shell 调已有 skill 脚本；这更快验证独立性。后续再把常用流程包装成 application 工具，别先搭一个复制版 Coordinator。

无论采用哪种方式，都要保留：同一 shape/口径前后对比、原始日志、参考与候选隔离、精度先行、测量时源码/二进制绑定。工具返回数字本身不是问题，伪造数字与无法追溯才是问题。

### 5.4 异步与取消不能照搬旧包装

旧 tools.py 中 async 函数直接执行同步 tester，会阻塞事件循环。移到 SDK 的工具服务后需核对并发与超时模型：

- 可用 asyncio.to_thread 包装同步工作，避免堵住 SDK 事件循环。
- 但取消 coroutine/to_thread 不会自动结束后台线程或测试子进程。
- runner 必须持有自身子进程/本节点进程组句柄，超时/取消显式 TERM、等待、KILL，并记录未清理资源。当前 `tasks/dispatcher.py:327-350` 的超时检查是执行返回后的判定，不是主动取消；`executors/script.py:77-110` 的 subprocess timeout 也不等于已实现完整进程树回收。
- 多节点必须逐节点回收或调用经过验证的分布式管理器。**head 上 killpg 不天然跨机器杀 worker。** v1.2 关于 ray/torchrun 进程组跨机覆盖的描述不能当作操作系统保证。
- 在没有逐节点控制/确认能力时，不能标记多机租约已安全收回，也不应在同一资源上立即继续权威 pair。

## 6. 输出设计：严格复用 v1.2

### 6.1 三类文件，而不是一段超大 JSON

```text
<process.workspace_dir>/
  handoff_brief.json              # 原始输入快照，保存方式由启动器确定
  result.json                    # 实际路径以 process.result_path 为准
  scratch/                       # 内部临时文件
  evidence/
    kernel_context.json
    iteration_log.json
    prop-001/
      proposal.json
      patch.diff / files/...
      build.log
      accuracy.json / accuracy.log
      perf.json / perf.log
      comparison.md
```

布局为示意，字段引用以统一路径基准解析；proposal.json 的 kind/change/artifacts 内部形状服从 v1.1，不在本稿编造完整字段结构。

### 6.2 用户关心的信息在哪里

| 用户需求 | 正式契约落点 |
|---|---|
| 修改了什么 | proposal.title / change / rationale；iteration_log.rounds[].change_summary |
| 具体改动文件/补丁 | proposal 的 files 类 change 与 artifacts；必须可独立 apply |
| 单算子精度通过与否 | proposal.internal_validation 及 accuracy 证据件（声明） |
| 单算子性能提升多少 | proposal.internal_validation 及 perf/comparison 证据（声明） |
| 整网自测提升多少 | iteration_log.claimed_e2e_delta_pct 与 claimed_summary（声明） |
| 关键交付物位置 | result.proposals、proposal.evidence_refs/artifacts、result.iteration_log |
| Framework 最终提升 | 框架 pair 实测账本，不由 Kernel 输出替代 |

不能把单算子 speedup_pct 写进 claimed_e2e_delta_pct。只有单算子测试而没有 E2E 自测时，按正式契约的未知值规则表达未测；**不能填 0 冒充实测，也不能臆造 null 已获 schema 许可。** 目前文件未给该字段可空规则，这是与 I/O 负责人需要补齐的具体问题。

数值公式由确定性支持库按契约统一：latency reduction 与 latency speedup 是不同指标，必须标清。例：耗时 100→80 us，降幅 20%，加速比 1.25；若 speedup 定义为 `(100/80-1)*100` 才是 25%。原方案示例未明确区分两种百分比。

### 6.3 每支提案必须可以从约定锚点独立应用

内部第 3 轮很可能依赖第 1/2 轮的改动，外层却会逐支 apply/复测。初版建议只交一支“内部 best 累计快照/完整补丁”，包含所有源码、必要新文件、构建和回退材料；不要把单轮增量 patch 当作可独立方案交出去。

若交多支，每支都明确相对哪个 baseline/effective_config、包含完整依赖、可恢复到同一锚点后独立验证。不得默认框架将 prop-001 后再叠 prop-002，除非正式协议明确定义组合语义。

baseline_reference 是本次调用的起点；PRELUDE 原始基线的累计账由框架维护。iteration 自报收益不自动可加，规范中的求和对照只能视作粗诊断，不用于累计收益或门禁。

### 6.4 claim、坏件、状态分层

- 外层只读 v1.2 允许的状态与提案件，按其轻结构校验和逐支容错策略处理。
- iteration_log 缺失、坏 JSON、kind 不合法：记录迭代史不可用，**不因此阻断其他有效提案终审**。
- 不把旧 critic_verdict=approve 当成外层合入许可；保留内部 reviewer 可以提高质量，但其输出仍是 evidence。现有独立 critic 内部门禁若走 A 则不改；B 下是否另外设置外层独立审查由框架决定，不能默默删除或用普通子代理替代。
- `AgentResult.status` 是运行时状态；domain_result.status 是业务交付状态；KEEP/REJECT 是验收结果。三者分别记账，不相互冒充。
- 域结果 status 的五态完整词表在 v1.1，当前未取得；已知示例只有 partial，不能自行补一套 success/no_gain/blocked 等枚举。
- provenance 的开始/结束/用量由 launcher/SDK 的真实元数据提供或附核验记录；模型未知时不可编造 turns_used=0 或版本号。

## 7. 如何让模型按格式交卷

推荐“文件契约 + 本地校验 + 有界修复”，不依赖 SDK.data 的业务扩展：

1. 把输出参考（字段语义、最小示例、路径与 claim 纪律）装进 kernel system prompt/可读 reference。
2. agent 在 workspace 内生成 proposal、测试证据和 iteration_log。
3. agent 执行包内 validate_bundle 命令，得到 field/path/error_code/hint 列表，修正结构错误。
4. 支持库用临时文件 + 同文件系统原子替换写 process.result_path；agent 不能覆盖只读基线。
5. SDK 返回后 launcher 必须再次独立验证 result，防止模型漏执行或跳过校验。单支 proposal 坏件单支拒，iteration 坏件仅留痕，符合 v1.2 容错边界。
6. 在剩余预算允许时，可进行一次配置化的格式修复调用；不自动重跑构建/测量等副作用，修复调用仍受总租期约束。预算不足或缺件就返回明确协议失败，不自动补成功字段。

可选的 `validate_bundle` / `finalize_result` application 工具只是本地文件支持接口，不是 Tuner 状态通道。原子落盘应由它们的 handler 负责，不能只靠模型承诺。

SDK.data 的固定 schema 未公开，AgentCall 也没有 output_schema 参数。因此本稿不把任意 domain_result 硬塞 data，不要求修改统一 SDK 公开 API。AgentResult 用于运行时元数据；框架仍按 process.result_path 读业务结果。以后 SDK 固定契约若支持通用 artifact 引用，可同步引用路径，但不产生第二份权威业务结果。

## 8. 角色配置与 AgentCall 装配

### 8.1 配置职责

建议新角色 `kernel` 独立于旧 operator，使用：

- kernel.md：黑盒职责、范围、输入输出、资源与 claim 边界。
- kernel_contract_reference.md：v1.2 字段语义与 Kernel 专用证据说明。
- 调优 skill：复用 ops-performance-tuning、msOpProf、必要的精度/性能套件和源码形态知识；逐份审核旧 emit_intent/get_state/run_test/op_state 绑定语句，不能把旧 system prompt 整段照搬。
- 内置工具：实际需要的 read/edit/write/search/shell 能力；统一 ID 必须以 SDK 最终支持词表为准，当前不伪造一份“已可运行”的完整 YAML。
- application：初版可为空；或注册仅依赖 KernelContext 的本地测试/打包校验工具。
- MCP：只列实在需要且工具名已核对的连接，不继承机器上所有服务。
- subagents：初版空；独立 critic 不伪装成普通 delegate。

工具权限不是操作系统沙箱。开放 shell 时靠容器/workspace/只读挂载/节点凭证范围落实授权，工具名 allowlist 本身无法阻止读写其他可访问文件或占用别的卡。

### 8.2 AgentCall 字段来源

| 字段 | 来源/建议 |
|---|---|
| role_id | kernel；配置加载器解析静态角色 |
| backend/system_prompt/skills/mcp_servers/tool_policy/subagents | resolved role；版本快照入 trace |
| tool_registry | invocation-local 注册表，空或本地能力；不绑定 IntentChannel/StateStore |
| run_id | brief.run_id |
| invocation_id | 每次调用新 UUID，重试/续接也不同；不要只靠 phase/round/attempt 跨重启推唯一 |
| prompt | 稳定任务指令 + 原样 brief JSON + 契约参考位置 |
| workspace | process.workspace_dir 经统一路径解析后的 head 侧绝对路径 |
| run_dir | 任务持久化根，trace 与业务目录不必相同 |
| approval_policy | 框架实际策略；approve 不扩大 resource_grant |
| timeout_sec | 角色上限、框架剩余调用预算、brief process 时间约束、剩余租期取已设置值的最小值 |
| resume | 默认新会话；续接时仍须重新核验工作树与资源，prior_state 不等于后端 session_id |

现有 request.deadline 是 monotonic 绝对截止点，必须先算 `remaining=max(0, deadline-time.monotonic())`，不能与 timeout 秒数直接 min。process.deadline_wall_clock_s 在示例中像时长，但名称存在歧义，正式装配前须固定语义与起算时点。

AgentCall 当前没有 max_turns，对 process.budget.max_turns 不能仅写进 prompt 就声称硬限制已落实。由 SDK 同事提供明确执行映射；不支持时报告能力缺口，不能静默忽略。outer 总超时需预留清场与交卷时间，模型会话不可占满整个租期。

SDK 调用为异步，旧 Coordinator 同步时可通过专用工作线程桥接。不要在已有事件循环线程直接 asyncio.run，也不要跨不兼容 event loop 复用 SDK 实例。工具 handler 按 SDK 的单 dict 参数适配，旧多参数 closure 不能不经适配直接当 handler。

### 8.3 相位登记给框架的最小交付清单

1. role_id 与解析后的角色 YAML/prompt/skill 包路径。
2. 支持的 brief/result 版本及 contract reference。
3. Kernel 专用 kernel_context 证据文件说明与最小输入 fixture。
4. 输出 result/proposal/iteration fixtures 与 bundle 校验入口。
5. 资源能力声明：无租约提议/单机租借/多机租借的真实支持状态。
6. 本地可选工具的 name/description/schema/handler 工厂；只依赖本次 KernelContext。
7. 启动/取消/回收的责任边界和不支持能力的错误语义。

Framework 的 phase→role 登记和 KERNEL 内弧替换由框架侧做；Kernel 不自注册或推进 PhaseMachine，也不需要知道 Coordinator 的具体类名。

## 9. 实现分期与验收

### P0：补齐契约缺口，不落框架行为变更

取得 v1.1 的五态、proposal 四种 kind 完整结构、路径基准、未测值语义；确认 KERNEL 内弧保留与整段黑盒是否需要分别支持。编写有效/失败 fixtures，明确哪个校验影响提案、哪个只留诊断。

### P1：独立能力包（可以在 SDK 实现前完成）

新增 kernel 专用 prompts/reference/支持库，梳理并抽取旧 skill 脚本与纯函数；提供本地 brief 读取、测试、打包、校验入口。用 mock SDK 验证装配，但不标记真实 Claude 后端已可用。

验收：无 Coordinator/StateStore/Dispatcher 也可用 fixture 和假执行器完成一次打包交卷；单机真实测量另行验收，不能用 mock 代替。

### P2：SDK 接入

配置角色，SDK.run(AgentCall)，结果文件返回；验证工具策略、dict handler、取消、超时、resume 与 trace。测试 SDK completed + result 缺失、SDK failed + 部分文件残留等组合，不误判成功。

### P3：单机端到端

真实 NPU：构建→精度→性能→best 完整提案→干净基线独立 apply→框架 pair/golden→KEEP/REJECT。验证源码与加载二进制一致、回退后基线重现；单算子变快但 E2E 退化时必须由框架拒绝。

### P4：多机能力单独验收

逐节点授权/分发/清场/占用确认、确定性放置、worker 异常、部分可达、租期结束；没有实现的能力明确拒绝，不把 schema 支持多机等同执行面支持多机。

### 必测契约用例

- 租约 null 时不发起硬件测试；范围外节点/卡/端口不使用。
- read_only 路径保护、相对路径/链接逃逸、提案件缺文件。
- baseline/candidate 的 shape/dtype/方法不一致，读数不得报告为可比。
- 累计补丁包含新文件且能从约定基线重放，多提案不串态。
- 一支坏 proposal 不吞其他好提案；坏 iteration_log 不拦终审。
- 未测 E2E 不填单算子 speedup；claim 永不更新权威账。
- 运行时状态/域结果/KEEP 分别保存。
- 取消会话后测试子进程及 worker 不遗留；无法确认清场则资源不复用。
- 无 SDK 时完成本地契约测试，有 SDK 后再跑工具传输与真机验证。

## 10. 尚需对齐的最小问题集

1. **架构**：正式框架是否继续保留内部 KERNEL 弧？若保留，本次只能完成 A 的接入与 B 的独立准备，不是替换已完成。
2. **v1.1 缺页**：五态/完整提案件 schema/路径基准/unknown-null 规则；当前 Downloads 和仓库未找到前版。
3. **E2E 未测**：只完成单算子验证时，claimed_summary 和每轮 claimed_e2e_delta_pct 的合法表达。
4. **Kernel 输入**：是否接受通过 prior_artifacts 引用 kernel_context；算子选择是在调用前还是黑盒内部。
5. **files 提案执行**：如何表达构建/部署、二进制生效与多机文件分发，而非仅有源文件 patch；这是可复验的必要前提。
6. **SDK 能力**：builtin 词表、max_turns 的硬限制、取消子进程、固定 data 契约及启动工作目录可达范围。
7. **跨节点清场**：不能依赖 head 本地进程组天然杀光远端；逐节点执行/确认能力是上线门槛。

以上缺口不妨碍完成角色规范、依赖抽取和本地测试设计，但妨碍宣称“只把 AgentCall 填满即可完整上线”。
