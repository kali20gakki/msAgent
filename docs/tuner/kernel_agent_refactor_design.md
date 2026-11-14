# Kernel Agent 改造设计（面向统一 Agent SDK / AgentCall）

状态：设计稿 v0.1（2026-11-12）。上游契约见《统一 Agent SDK 与角色配置格式（v1 草案）》
（`unified-agent-sdk.md`，下称 SDK 文）。SDK 文定义的 `AgentCall` / `AgentResult` /
`agent-sdk.yml` 是**待实现接口**，本文不重复其定义，只回答一个问题：

> 现有 OPERATOR_TUNING 的算子调优 agent（operator 角色）要怎么改造，才能在
> AgentCall 落地后，由框架推进到 kernel agent 相位时**自动装配配置、黑盒执行**，
> 且输入输出按约定的 JSON 契约交接。

输入输出 JSON 的正式 schema 由另一位同事设计（未定稿）；本文给出的是**对齐现有
产物契约的占位草案（v0.1）**，字段名可替换，但结构原则与校验落点按本文执行。

---

## 1. 目标与边界

### 1.1 改造目标

1. **角色化**：把 operator 角色从「registry.py 硬编码 + session_config 三件套 +
   render_role 散文提示词」改造成 `agent-sdk.yml` 里的一个独立角色 `kernel`，
   全部装配信息（系统提示词、skill、工具、权限、超时）进配置。
2. **输入契约化**：框架调起 kernel agent 时，不再渲染整篇状态投影散文，而是
   冻结一份 **JSON 输入简报（brief）**放进 `AgentCall.prompt`——模型信息、环境
   信息、任务信息、基线口径、预算全在其中。
3. **输出契约化**：agent 完成改-测循环后，除必要产物（tuning_result.json 等）
   落盘外，通过 `AgentResult.data` 返回 **JSON 回执（envelope）**：修改内容描述、
   性能提升、关键交付件位置。框架直接消费 envelope，不再从最终文本里刮 JSON 块
   （现 `closing_note` 的做法随之退役）。
4. **解耦**：agent 侧不 import 任何 msagent 内部模块；与框架的一切交互收敛到
   具名的 application 工具（emit_intent / get_state / run_test / …）。等
   `AgentSDK.run()` 可用后，框架侧一个桥接模块把 `AgentRequest` 填成
   `AgentCall` 即可上 cc sdk 后端。

### 1.2 不改造的边界（重要）

SDK 文与现状共享同一条纪律：**`completed` 只表示调用与输出校验完成；提案是否
放行、测量是否有效、阶段能否前进，仍由控制面判断。** 因此以下全部保留：

- **op_machine 子状态机与 OT 门禁**（编辑指纹、连败熔断、OT-6~OT-8）不动——
  它们消费的是产物与工具回传，不关心会话跑在哪个底座上。
- **度量主权**：精度/性能测量仍由框架代码执行。agent 经 `run_test` 应用工具
  **触发**，执行权在代码侧（Dispatcher / executors/operator.py）——自跑的数字
  与基线不同口径，不可比也不可采信。agent「完成单算子精度性能验证」的语义是
  「经 run_test 触发并读到框架产出的读数」，不是自己 shell 跑。
  （若未来拍板放开自跑，只改 `tool_policy.builtin` 放开 shell 类内置工具 +
  改角色禁令文案，接口与契约不变——这正是解耦的好处。）
- **写盘 ≠ 交卷**：`tuning_result.json` 落盘后仍须经 `SUBMIT_RESULT` 登记，
  envelope 不能替代登记。envelope 是摘要，产物是门禁唯一事实源（见 §5.3）。
- **critic 独立审查不并入 subagents**（SDK 文同款纪律：不得用普通嵌套委派替代
  既有独立门禁）。critic 保持无工具、独立证据输入的同步调用。
- **产物路径契约**（`ARTIFACT_TYPES`）、轮号记账、HANDOFF 校验器全部不动。

### 1.3 一句话对照

| 维度 | 现状（claude CLI 底座，SB1） | 目标（cc sdk 后端） |
|---|---|---|
| 角色定义 | `registry.RoleSpec` 硬编码 | `agent-sdk.yml` roles.kernel |
| 系统提示词 | `session_config.system_prompt_text` 拼装 | YAML `system_prompt.files` + `inline`，加载器合并 |
| skill | patterns 物化进 `<run_dir>/.claude/skills/` | YAML `skills[].path` 显式清单，adapter 装载 |
| 工具面 | 脊柱 MCP（每会话 loopback FastMCP） | `tool_registry` application 工具（adapter 译成进程内 MCP） |
| 提示词 | `prompts.render_role` 状态投影散文 | 任务指令 + **JSON brief**（§4） |
| 结果 | 最终文本刮 ```json 块（closing_note） | `AgentResult.data` 结构化 envelope（§5） |
| 会话 | `claude -p` 子进程、每次新会话 | `sdk.run(AgentCall)`，resume 可选 |

---

## 2. 角色装配：agent-sdk.yml 的 kernel 角色

```yaml
version: 1
root: ..
backend: cc

backends:
  cc:
    adapter: claude
    model: "${TUNER_CLAUDE_MODEL}"

mcp_servers:            # kernel 角色按需选择；当前 OT 阶段可空（见 §8 开放问题 8）
  msprof-op:
    transport: stdio
    command: "${TUNER_MSPROF_MCP_CMD}"
    args: ["serve"]

roles:
  kernel:
    system_prompt:
      files:
        - resources/configs/default/prompts/roles/kernel.md   # 现 operator.md 改名改写
      inline: |
        ## 输出契约（控制面机械解析）
        会话结束时必须产生符合 envelope schema 的结构化回执
        （由运行时收集为本次调用的结构化结果）：
        converged 为 false 表示仍在迭代、控制面会再调起你；终稿才写 true。
        申报负结果必须同时 converged=true。……（与 phases/handoff.py 的
        必填清单同源，改一处同步另一处）
    skills:            # 显式清单（收编自 RoleSpec.skills 的显式集，通配撤）
      - {id: ops-performance-tuning,            path: skills/operator/ops-performance-tuning}
      - {id: msot-msopprof-operator-profiler,   path: skills/operator/msot-msopprof-operator-profiler}
      - {id: mssanitizer-basic-usage,           path: skills/operator/mssanitizer-basic-usage}
      - {id: msdebug-basic-usage,               path: skills/operator/msdebug-basic-usage}
      - {id: mstx-report-soft-sync,             path: skills/operator/mstx-report-soft-sync}
      - {id: ascend-op-rebuild,                 path: skills/tuner/ascend-op-rebuild}
      - {id: vllm-operator-e2e-test,            path: skills/tuner/vllm-operator-e2e-test}
      - {id: glue-waste-elimination,            path: skills/tuner/glue-waste-elimination}
      - {id: triton-pattern-cards,              path: skills/tuner/triton-pattern-cards}
      - {id: operator-accuracy-suite-generator, path: skills/tuner/operator-accuracy-suite-generator}
      - {id: operator-performance-suite-generator, path: skills/tuner/operator-performance-suite-generator}
    mcp: []            # v1 不连外部 MCP（见 §8 开放问题 8）
    tools:
      builtin: [read_file, glob, grep, edit_file, write_file]   # 无 shell——度量主权
      application:                                            # 全部框架绑定，见 §6
        - get_state
        - get_artifact
        - why_denied
        - emit_intent
        - run_test
        - bound_analyze
        - bound_verdict
        - caller_scan
      mcp: []
    limits:
      timeout_sec: 1800
    subagents: {}      # critic 是独立门禁，不是子角色
```

要点：

- **role_id 用 `kernel`**，与旧 `operator`（claude CLI 底座继续可用）并存，
  双底座切换期内互不干扰。`kernel.md` 以现 `prompts/roles/operator.md` 为底改写：
  删掉「REQUEST 的 kind 取…」这类与工具契约重复的段落（工具说明里已有，
  session_tools 规格是单源），保留调优纪律八条与禁区，新增输出契约节。
- **skill 清单是显式列表**（现 RoleSpec 已把通配收窄成显式清单，此处照搬）。
  skill 在 claude adapter 上的装载方式（物化 `.claude/skills/`、旗标、还是
  prompt 给路径 Read 兜底）是 adapter 的实现细节，现行
  `session_config.prepare_session` 的做法可整体迁给 adapter（开放问题 3）。
- **builtin 词表用统一 ID**（SDK 文：`read_file`、`shell` 等），adapter 负责译成
  claude 的 `Read`/`Edit`/`Write`…。**不配 shell**——`Bash` 必须默认关，
  这是度量主权在工具面的落点。deny 优先于 allow 的语义需与 SDK 拥有者对齐
  （开放问题 2）。
- **配置文件位置**：SDK 文建议 `<项目>/.msagent/agent-sdk.yml`。tuner 场景建议
  加载序：包内默认（`resources/configs/default/agent-sdk.yml`）→ run 目录覆盖
  （`.msagent/agent-sdk.yml`）→ 环境变量展开由加载器负责（开放问题 7）。

---

## 3. 框架接入点清单（推进到 kernel 相位时自动装配什么）

框架在 `op_machine` 进入 `CANDIDATE_EDIT`（混合通道派不出确定性任务）时调起
kernel agent。自动装配链：

```
Coordinator（tick，同步，不动）
  └─ Proposer.propose()                     # 现构造 IntentChannel/tester/bound/caller 的地方
       ├─ role 映射：OPERATOR_TUNING → "kernel"（ROLE_BY_PHASE 换表或旁路）
       ├─ kernel_brief.build_brief(proj, ...)   # §4：冻结 JSON 简报
       ├─ sdk_bridge.build_agent_call(...)      # §7：AgentRequest → AgentCall
       │     ├─ 加载 agent-sdk.yml → resolve_role("kernel")
       │     ├─ ToolRegistry 绑定 §6 的九件工具
       │     └─ prompt = 任务指令 + json.dumps(brief)
       └─ sdk.run(call)（工作线程内收口异步）    # AgentResult → AgentOutcome（§7.3）
```

框架需要预先提供的登记信息（一次性静态表，放 `agents/kernel_call.py` 或配置）：

| 相位 | role_id | 输入装配 | 输出消费 |
|---|---|---|---|
| OPERATOR_TUNING | kernel | kernel_brief.build_brief | envelope 交叉校验（§5.3）→ op_machine 门禁 |
| REDEPLOY | kernel（复用） | redeploy brief（同构，另行小稿） | redeploy_result.json 门禁（现状不动） |

`Proposer.propose` / `AgentRequest` 契约保持稳定（协调器不感知底座翻版——
这是 SB1 已验证过的 seam 设计），底座差异全部收在桥接层。

---

## 4. 输入改造：JSON brief（草案 v0.1，字段名待 I/O 同事定稿）

### 4.1 设计原则

1. **开卷五字段必须在场**：对齐 `intents/model.OPEN_PROJECTION_FIELDS`——
   `phase / task_summary / attempts / failure_evidence / inbox_unread`。会话
   边界结构化交接的 schema 已在 v7 S1-4 立过，brief 是它的载体。
2. **冻结成扁平数据**：与 `freeze_op_inputs` 同一思路——brief 生成即可离线
   重放；框架侧单测从真实投影 fixture 钉住字段完备性。
3. **大对象走路径引用**：profiling 交付件、精度报告、diff 不进 prompt，给
   相对 run 目录的路径，agent 用 `get_artifact` 工具或 Read 拉取。
4. **位置信息由框架给定并烘进 brief**，agent 不得自报相位（防绕过阶段 scope）。

### 4.2 结构草案

```json
{
  "contract_version": "0.1",
  "run_id": "tune-001",
  "position": {
    "phase": "OPERATOR_TUNING", "round_no": 3,
    "op_state": "CANDIDATE_EDIT", "edit_round": 2, "attempt": 2
  },
  "task_summary": "对选中候选 fused_rms_norm 完成 bound 判定→单变量改-测循环→结论落盘",
  "task": {
    "op": "fused_rms_norm",
    "source": "vllm-ascend", "dsl": "ascendc",
    "source_path": "cann_ops/.../rms_norm.cpp",
    "work_dir": "/abs/engineering/repo",
    "score_pct": 12.3,
    "shapes_topn": [{"shape": [4096, 4096], "dtype": "fp16", "freq": 0.42}],
    "goal": "精度全集通过前提下降低 kernel_avg_us；不宣称整网收益"
  },
  "model": {
    "name": "Qwen2.5-72B", "framework": "vllm",
    "tp": 8, "quantization": null, "seq_len": 4096, "batch": 1
  },
  "environment": {
    "npu": "910B", "npu_count": 8,
    "cann": "8.0.RC2", "driver": "24.1.rc1",
    "torch": "2.5.1", "torch_npu": "2.5.1.post1",
    "vllm": "0.7.3", "vllm_ascend": "0.7.3",
    "os": "Linux 5.10", "claude_cli": "1.0.x"
  },
  "service": {
    "mode": "managed",
    "endpoint": "http://127.0.0.1:8100",
    "restart_allowed": true,
    "pid_registry": "baseline/serve.pid"
  },
  "baseline": {
    "result_path": "round-3/tuning/baseline/baseline_result.json",
    "timing_method": "event", "kernel_avg_us": 123.4,
    "caliber": {"cmd": "...", "shapes": "topn", "dtype": "fp16", "metric": "kernel_avg_us"}
  },
  "evidence": {
    "msopprof_dir": "round-3/tuning/msopprof/",
    "hotspots": "round-3/hotspots.json",
    "bound_hints": "round-3/tuning/bound.json"
  },
  "budget": {"deadline_sec": 1800, "max_edit_rounds": 6, "run_test_remaining": 12},
  "iteration": {
    "attempts": ["r1: two-pass→single-pass, +2.1%"],
    "failure_evidence": [],
    "prior_speedups": [2.1],
    "inbox_unread": []
  },
  "paths": {
    "run_dir": "/abs/run/dir",
    "note": "本会话 cwd＝run_dir；工程仓按 task.work_dir 原地修改（跨仓读写用绝对路径），控制面从那棵树取 diff"
  }
}
```

### 4.3 与现状的映射

brief 各节来源：`task` ← 投影 `selected` 候选 + `op_plan`；`baseline` ←
scope.json 口径四件套 + 基线读数；`evidence/budget/iteration` ← `freeze_op_inputs`
已冻结的同名事实；`model/environment` ← env 快照（executors/env.py 已有
claude 版本快照探针，同层扩展）。**凡 brief 里有的字段，投影里必有出处**——
装配函数只做搬运与冻结，不做新判断。

---

## 5. 输出改造：JSON envelope（草案 v0.1）

### 5.1 双层结论结构

- **产物层（唯一事实源）**：`round-N/tuning/tuning_result.json` 十字段平铺 +
  `comparison.md`，`validate_tuning_result` 校验，SUBMIT_RESULT 登记制——
  OT 门禁（OT-6~OT-8）消费层，**一行不改**。
- **回执层（envelope，进 `AgentResult.data`）**：给框架黑盒消费的摘要——
  用户要求的三件事（修改内容描述、性能提升、关键交付件位置）全在这里，
  外加工作态与升级建议。**不承载门禁结论**：`critic_verdict` 是审查的输出、
  `gain_threshold` 的裁决是控制面的判断，envelope 只带 agent 侧事实。

### 5.2 结构草案

```json
{
  "contract_version": "0.1",
  "run_id": "tune-001",
  "round_no": 3,
  "op": "fused_rms_norm",
  "converged": true,
  "declared_negative": false,
  "build_failed": false,
  "changes": {
    "summary": "TwoPassReduce 改单 pass warp 级规约，消除 UB 双读写",
    "mechanism": "memory_bound→搬运浪费消除",
    "files": [{"path": "cann_ops/.../rms_norm.cpp", "change": "…"}],
    "diff_path": "round-3/tuning/patch.diff"
  },
  "verification": {
    "precision_pass": true,
    "accuracy_evidence": "round-3/tuning/accuracy/round-2.json",
    "perf": {
      "baseline_us": 123.4, "final_us": 115.7,
      "op_speedup_pct": 6.6, "gain_threshold_pct": 3.0,
      "timing_method": "event", "shapes_consistent": true
    }
  },
  "deliverables": [
    {"type": "tuning_result", "path": "round-3/tuning/tuning_result.json"},
    {"type": "comparison",    "path": "round-3/tuning/comparison.md"},
    {"type": "bound_verdict", "path": "round-3/tuning/bound.json"}
  ],
  "handoff_memory": {
    "phase": "OPERATOR_TUNING", "task_summary": "…",
    "attempts": "…", "failure_evidence": "…", "conclusion": "…"
  },
  "escalate": null
}
```

纪律：

- `converged=false` ＝ 仍在迭代的中间态，控制面再调起（可带 resume，§7.4）；
  与 `declared_negative` 分家（11-06 拍板的既有语义照搬，不得合流）。
- `escalate` 非空时取封闭词表（`ESCALATE_HINTS`），envelope 里出现不等于生效
  ——出口谓词照旧裁决。
- `handoff_memory` 五字段沿用 `HANDOFF_NOTE_FIELDS`——closing_note 的字段集
  不另起炉灶。

### 5.3 一致性校验（框架侧，新增 `validate_kernel_return`）

envelope 进门禁前过三道交叉校验（新校验器与 `validate_tuning_result` 同层、
同风格，失败按 `status != completed` 或数据缺失处置，**不默认采信**）：

1. **产物在场**：`deliverables[].path` 逐一存在且非空，`type` ∈ `ARTIFACT_TYPES`；
2. **登记在场**：本次会话的 intent 流水里有对应 `SUBMIT_RESULT`（写盘 ≠ 交卷）；
3. **数字同源**：envelope 的 `op / op_speedup_pct / precision_pass / converged`
   与 tuning_result.json 逐项相等——摘要与事实源分叉即拒收。

### 5.4 closing_note 退役

现 runner 从最终文本刮 ```json 块、`validate_handoff_note` 校验——cc sdk 后端
下由 `AgentResult.data` 承载（SDK 固定契约 + 框架侧 envelope 校验），文本刮取
路径仅在 claude CLI 底座保留。`handoff_memory` 字段集两底座共用。

---

## 6. 工具面改造：从脊柱 MCP 到 ToolRegistry

### 6.1 通道 → 工具映射（全部复用现有实现）

| 现有通道（proposer.py 构造） | application 工具 | 绑定实现（不重写） |
|---|---|---|
| `IntentChannel`（唯一写入路径） | `emit_intent` | `intents/channel.py` |
| `channel.reader`（只读投影） | `get_state` / `get_artifact` / `why_denied` | 同上 reader |
| `RunTestTrigger`（触发，执行在代码） | `run_test` | `tasks/run_test.py` |
| `BoundTools` | `bound_analyze` / `bound_verdict` | `tasks/bound_tools.py` |
| `CallerTools` | `caller_scan` | `tasks/caller_tools.py` |

绑定点：桥接层（§7）按 `session_tools`（`agents/tools.py`）的规格逐件
`ToolRegistry.register_tool(name, description, input_schema, handler)`——
**规格单源不搬家**：工具说明、args schema、契约文仍产自 `tools.py`，ToolRegistry
只是新的渲染面。现行 `test_served_face_equals_the_langchain_face` 的纪律平移成
`test_registry_face_equals_the_session_face`：registry 面与脊柱面逐字一致。

### 6.2 脊柱 MCP 的去留

脊柱（`spine_mcp.py`）解决的是「claude CLI 只认 MCP 工具」的传输问题；SDK 文
明确 adapter 会把 tool_registry 转成「Claude SDK 的进程内 MCP」。cc sdk 后端下
脊柱对 kernel 会话不再必要（发射端改由 SDK adapter）；脊柱保留给：
(a) claude CLI 底座（双底座期）；(b) 脊柱自驱跑到底的监控壳场景。

### 6.3 权限双门仍各管一层

`tool_policy` 管「能用哪些工具」；「写入必须绑定到本 run 与本流程位置」由构造
保证（channel/tester 按次实例化、闭包捕获 phase/round）——注册即绑定，
不存在"工具存在但没绑 run"的态。SDK 文「注册不等于授权」语义与此一致。

---

## 7. 解耦落点：sdk_bridge（框架侧新模块）

### 7.1 新文件 `agents/sdk_bridge.py`，职责三件

```python
def build_sdk_runner() -> reg.AgentRunner:
    """与 build_runner() 并列的 seam 实现：AgentRequest 进，AgentOutcome 出，
    不得抛。内部工作线程 asyncio.run(sdk.run(call))——SDK 文预告的桥接形态。"""

def build_agent_call(request: reg.AgentRequest, *, role: ResolvedRole,
                     run_id: str, brief: dict) -> AgentCall:
    """装配：唯一决定 AgentCall 十九个字段怎么填的地方。"""

def outcome_from_result(result: AgentResult) -> reg.AgentOutcome:
    """归一：status→ok、text→last_message、data→envelope、error→error，
    外加 backend_session_id / usage 落档。"""
```

### 7.2 AgentCall 字段逐项填法

| AgentCall 字段 | 来源 |
|---|---|
| `role_id` | 相位映射表（OPERATOR_TUNING→kernel） |
| `backend` | YAML backends.cc（`${TUNER_CLAUDE_MODEL}` 由加载器展开） |
| `system_prompt` | 加载器合并 `kernel.md` + inline 输出契约节 |
| `skills` | YAML 显式清单 → `SkillSpec(id, path)` 绝对路径 |
| `mcp_servers` | YAML 角色 `mcp` 引用解析（v1 空） |
| `tool_policy` | YAML tools 三节（builtin/application/mcp） |
| `tool_registry` | §6.1 九件，handler 闭包捕获本次 channel/tester/bound/caller |
| `run_id` | StateStore 的 run 级 ID（**AgentRequest 需补 `run_id` 字段**，开放问题 5） |
| `invocation_id` | `f"{run_id}:kernel:{phase}:r{round_no}:{attempt}"`（SDK 文示例同款；UUID 亦可，唯一即可） |
| `prompt` | 任务指令段 + `json.dumps(brief, ensure_ascii=False)`（§4） |
| `workspace` | **run_dir**（与现状同一条纪律：claude cwd＝run 目录、skill 物化在那、工程仓按 brief 绝对路径改——`.claude/` 不污染工程仓） |
| `run_dir` | request.run_dir（产物根） |
| `approval_policy` | request.approval_policy（"approve"） |
| `timeout_sec` | `min(request.deadline, role.limits.timeout_sec)`；均空则 None |
| `resume` | §7.4 |
| `subagents` | `{}`（critic 不进） |

SDK 文没有 `max_turns` 对应字段——单次调起的步数护栏需要 SDK 侧补位或 adapter
约定（开放问题 4）。

### 7.3 AgentResult → AgentOutcome 映射

| AgentResult | AgentOutcome（扩展） |
|---|---|
| `status=completed` 且 envelope 校验过 | `ok=True` |
| `status=failed/timed_out/cancelled` | `ok=False`，`error={code,message}` 归一 |
| `needs_approval` | v1 无人值守不会出现；出现按 `ok=False` 处置并留档 |
| `text` | `last_message` |
| `data` | **新字段 `outcome.return_data`**（envelope 原样入账） |
| `backend_session_id` | **新字段 `outcome.backend_session_id`**，随 agent_finished 事件入 state store（run 级账，不是流程恢复凭据） |
| `usage` | 入 `detail` / 事件（input/output_tokens 记账） |
| `trace_dir` | 日志引用（app.log 边界日志带路径） |

### 7.4 resume 策略（v1 关闭，留观察位）

现状纪律是「每次调起新会话、事实一律从投影拉取」。SDK 的 resume 能省上下文
重建，但 SDK 文同样要求「编排层先核对已有产物和业务状态，再决定是否续接」。
v1：`resume=None` 恒新会话；`backend_session_id` 照记不照续。若真机显示中间态
续调（converged=false 后再调起）重建成本过高，v1.1 再开——开的时候同一会话
顺序续接的互斥、剩余预算重算都按 SDK 文执行。

---

## 8. 落地步骤（四步，每步独立验收）

**S1 契约冻结（产出物给 I/O 同事与 SDK 拥有者）**
- 本文 §4/§5 两份 schema 草案送审；`state/schema.py` 落
  `validate_kernel_return` 骨架（校验器先行，接的是校验不是调起）；
- §8 开放问题清单对齐。

**S2 装配面（纯新增，零行为变化）**
- `agents/kernel_brief.py`：投影 → brief（单测钉住开卷五字段齐全）；
- `agents/sdk_bridge.py`：AgentRequest→AgentCall 装配 + 工具绑定
  （规格取自 session_tools，单测钉住 registry 面与脊柱面逐字一致）；
- `AgentRequest` 补 `run_id`、`AgentOutcome` 补 `return_data` /
  `backend_session_id`（增量字段，旧底座不受影响）；
- `agent-sdk.yml` + `prompts/roles/kernel.md` 定稿。

**S3 双底座开关**
- `TUNER_AGENT_BACKEND=claude-cli | cc-sdk`（缺省 claude-cli，现状不变）；
- 契约等价测试：同一 AgentRequest 两底座应产出可对拍的
  envelope / tuning_result / intent 流水。

**S4 接入验收（等 AgentSDK 落地）**
- 翻开关真机跑 OT 阶段：门禁逐项对拍（编辑指纹、连败熔断、OT-6~OT-8 行为
  与 CLI 底座一致）、记账对拍（usage、invocation 关联）、超时/取消路径演练。

---

## 9. 开放问题（需与 I/O 同事 / SDK 拥有者对齐）

1. **`AgentResult.data` 的 SDK 固定契约**具体形态——业务 schema（envelope）
   放框架侧校验、SDK 只验「可解析对象 + 保留字段」，是否可接受。
2. **builtin 统一 ID 词表与 deny 语义**：deny 优先于 allow、未列即关是否成立
   （`Bash` 必须默认关——度量主权）。
3. **SkillSpec 在 claude adapter 的装载方式**：物化 `.claude/skills/`（现行
   prepare_session 做法）、原生 skill 旗标、还是 prompt 路径 Read 兜底——建议
   adapter 整体收编 session_config 的做法。
4. **max_turns / 步数护栏**在 AgentCall 的位置（现 `--max-turns` 语义要有去处）。
5. **run_id 补位方式**：AgentRequest 加字段（推荐）或从 channel/state store 读。
6. **workspace＝run_dir + 工程仓绝对路径进 brief** 的决策确认（替代方案：
   workspace＝工程仓，代价是 `.claude/` 与产物落进用户仓）。
7. **agent-sdk.yml 位置与加载序**：包内默认 → run 目录覆盖 → 环境变量展开。
8. **外部 MCP 取舍**：现 operator 会话挂 msprof-mcp/cannbot-skills（stdio）；
   kernel 角色在「测量经 run_test、采集由 op.msopprof」的纪律下 v1 不挂外部
   MCP，待机制下放会话后再开（开时走 YAML mcp_servers + tools.mcp 精确清单）。
9. **REDEPLOY 相位**是否复用 kernel 角色（本文按复用画，redeploy brief 另出小稿）。
