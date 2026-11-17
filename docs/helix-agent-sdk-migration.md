# Helix 接入 Agent SDK 的改造说明

本文根据本机 `C:/Users/y30036935/.config/opencode` 中的 Helix 文件，以及本仓 `domain_agents.common.agent_sdk` 当前实现编写，核对日期为 2026-11-13。

本文是接入方案，不代表迁移已经完成。本次只读取配置、提示词、Skill 和 MCP 代码，没有启动 MCP、Helix Job、模型请求或 NPU 任务，也没有修改原 OpenCode 安装。

## 1. 结论与接入范围

Helix 可以作为一个完整的领域 Agent 接入统一 SDK，但不能只把 `agents/helix.md` 填入 `system_prompt.files` 就完成迁移。它依赖四个代理、六个 Skill、异步 MCP 执行层，以及 OpenCode 提供的 Task、Todo、确认交互和子会话能力。

建议采用以下方式：

1. 保留 Helix 的领域职责、Skill 知识库、MCP 工具及产物协议。
2. 将 OpenCode 提示词中的平台调用方式转换为 SDK 调用方式，并将工具权限转成实际授权。
3. 首先使用当前 SDK 接通知识问答和只读查询。
4. 在开放执行型工具前，补齐持久 MCP 服务、宿主交互审批、监控状态持久化和进度事件出口。
5. 如果不希望迁移 OpenCode 的运行行为，则新增 OpenCode 后端，而不是将其配置当作 Claude 配置使用。

中央 YAML 不是必须的角色定义来源。可以让每个角色独立维护 Markdown 和配置，由接入层在启动时装配成 `AgentCall` / `SubagentSpec`。但仅在主代理 Markdown 中写另一个 Markdown 路径，不能替代权限配置、可恢复监控和工具注册。

## 2. 本机实际安装了什么

### 2.1 角色和职责

源目录：`C:/Users/y30036935/.config/opencode/agents/`。

| 文件 | 角色 | 已核实的关键职责与边界 |
| --- | --- | --- |
| `helix.md` | 主代理 | 工作流路由、参数收集、执行确认、启动 Helix Job、产物报告；拥有 Todo；委派三个子代理；主代理禁止直接调用 `helix_job_status`。 |
| `helix-env-probe.md` | 环境观察 | 只通过 `helix_env_probe` 查询 NPU/CANN/主机环境；不启动 Job、不自行执行 SSH 或 shell。 |
| `helix-job-monitor.md` | Job 监控 | 只轮询指定 Job；依赖同一子会话续接；维护日志游标、阶段快照、通知和报告去重状态；不能操作主代理 Todo，不能隐式取消 Job。 |
| `helix-operator-knowledge.md` | 算子知识与诊断 | 按需加载 Triton / TileLang 知识；允许环境观察与非修改性诊断；禁止修改文件、启动 Helix 工作流或再次委派。 |

主代理不是通过任意 Markdown 路径创建子代理：它在 OpenCode 的 `permission.task` 中明确允许上述三个角色，并在正文中要求通过 Task 工具调用它们。角色文件发现、权限解释、Task 调用与续接由 OpenCode 运行时完成。

### 2.2 六个 Skill

源目录：`C:/Users/y30036935/.config/opencode/skills/`。

| Skill | 接入后的使用方 | 迁移要求 |
| --- | --- | --- |
| `helix-orchestrator` | 主代理 | 完整保留 `references/commands.json`、`artifacts.json`、各工作流说明及 `scripts/`。 |
| `helix-artifacts-analysis` | 主代理 | 保留按终态 Job 的产物契约读取证据的约束。 |
| `helix-env-probe` | 环境子代理；主代理用于原有降级路径 | 保留检查项解释与 `references/probe-checks.md`。 |
| `triton-classify-operator` | 主代理 | 单算子 optimize 前按源码分类，不能按文件名判断。 |
| `helix-triton-operator-knowledge` | 知识子代理 | 保留完整引用树，保持 A5 等适用范围，不授权主代理直接加载。 |
| `helix-tilelang-operator-knowledge` | 知识子代理 | 保留 API、编程模型和优化参考，不授权主代理直接加载。 |

不能只复制 `SKILL.md`。例如 orchestrator 的报告流程实际依赖 `render_convert.py`、`render_optimize.py`、`render_optimize_batch_summary.py`、`extract_optimize_metrics.py` 和 `optimize_metrics.py`。

当前 SDK 会将选中的 Skill 整目录复制为本次调用的临时 Claude 插件，并用 `role-skills:<id>` 作为调用标识。迁移后的提示词应使用 SDK 实际暴露的 Skill 名称，不能依赖原 OpenCode Skill 工具的参数形式。授权 Skill 不会自动授权它所需的 Read、命令执行或 MCP 工具。

### 2.3 MCP 执行层与配置现状

本机存在：

```text
C:/Users/y30036935/.config/opencode/helix-runtime/
  .venv/
  bin/helix.exe
  adapter/pyproject.toml
  helix_mcp/
    helix_mcp_server.py
    tools.py
    tool_spec.json
    runner.py
    health_gate.py
    config.py
    ...
```

`helix_mcp_server.py` 使用 FastMCP，当前 `main()` 固定通过 stdio 运行。`tool_spec.json` 声明了 28 个工具，包括：

- 工作流：`helix_convert`、`helix_optimize`、`helix_verify`、`helix_gen_eval` 及相应批处理工具。
- 执行与报告：`helix_run_test`、`helix_run_bench`、`helix_compare_perf`、`helix_log_check`、`helix_report` 等。
- 生命周期：`helix_job_status`、`helix_job_output`、`helix_job_detail`、`helix_job_config`、`helix_job_cancel`、`helix_job_list`。
- 配置与环境：`helix_config_get`、三个 `helix_config_set_*`、`helix_env_probe`、`helix_npu_health_check`、`helix_status`。

工具存在于源码并不代表已在当前 OpenCode 会话加载。本次读取的 `opencode.json` 和 `opencode.jsonc` 均没有顶层 MCP 配置；不能据此确认某个现存会话的 MCP 来源或连接状态。接入时须显式配置服务，并以实际 `list_tools` 结果核对工具。

本机 OpenCode 模型配置使用 `@ai-sdk/openai-compatible`，默认模型为 `IDE/DeepSeek-V4.1-Flash-1017`。本文没有复制其中的 API key 或端点值。

另有五个 `commands/helix-*.md`，用于 OpenCode 命令入口。这些文件不是自动注册到统一 SDK 的工具，迁移时应转换为宿主意图入口或任务模板。

## 3. 两条接入路径

| 路径 | 如何执行 | 能复用什么 | 主要改造 |
| --- | --- | --- | --- |
| A：迁移到当前 Claude 后端，建议先采用 | SDK 调用 Claude，Helix MCP 执行领域任务 | 领域提示词、六个 Skill、MCP 和产物协议 | 权限转换、提示词适配、交互桥、监控状态、MCP 生命周期。 |
| B：保留 OpenCode 后端 | 统一 SDK 调用独立的 OpenCode 会话 | 更多原生 Task、Skill、命令与交互行为 | 新增 OpenCode 后端实现，并适配事件、取消、会话、认证及输出协议。 |

当前 SDK 只实现 `claude`。将 YAML 后端写成 `opencode`、将模型写成 `IDE/...`，或将 OpenAI 兼容服务地址填到 `ANTHROPIC_BASE_URL`，都不能自动获得 OpenCode 执行能力。

路径 B 必须单独核对所选 OpenCode 版本的程序化接口或 CLI 协议，再实现后端；本次没有验证其会话 API，不能将假设的调用代码当作现有能力。

下面详细说明路径 A。

## 4. 推荐部署目录

```text
/work/tuner-workspace/
├── tuner/
│   ├── orchestrator/
│   └── integrations/helix/
│       ├── prompts/
│       │   ├── helix.md
│       │   ├── helix-env-probe.md
│       │   ├── helix-job-monitor.md
│       │   └── helix-operator-knowledge.md
│       ├── host.py                 # 待实现：宿主交互与调用入口
│       ├── monitor_state.py        # 待实现：监控状态与去重
│       └── tools.py                # 待实现：受控诊断、报告等应用工具
├── helix-runtime/                  # Helix MCP、CLI 及其运行依赖
├── .claude/skills/                 # 六个完整 Skill 目录
├── .agents/skills/                 # 其他入口的副本，由安装器同步
├── .tuner/
│   ├── agent-sdk.yaml
│   └── agent-sdk.schema.json
├── .env                           # 宿主 Claude 模型与认证
└── runs/<run-id>/                  # SDK 记录及宿主管理状态
```

YAML 路径相对 `.tuner`：提示词写 `../tuner/integrations/helix/prompts/helix.md`，Skill 写 `../.claude/skills/helix-orchestrator`。SDK 不会自动读取 OpenCode 用户目录，部署后也不应依赖 Windows 用户目录中的绝对路径。

该目录是目标部署方案。当前代码仍位于 `domain_agents.common.agent_sdk`，独立 `tuner` 包及上述接入文件尚未实现。

## 5. 必须进行的兼容改造

### 5.1 将 OpenCode frontmatter 转换为真实配置

当前 `AgentConfig` 直接读取 `system_prompt.files` 的全文并拼接。它不会解析 OpenCode 的 `mode`、`hidden`、`permission`，也不会因为正文出现 `task`、`question` 或 `todowrite` 就提供对应工具。

应在迁移时拆分：

- Markdown 正文：保留领域职责、路由、输入输出约定。
- 工具、Skill、MCP 和子代理授权：转成 SDK 配置或 Python 装配对象。
- OpenCode UI／会话行为：由宿主实现对应能力。

不要把带 `permission: deny` 的原文件直接作为提示词，然后认为 deny 已在运行时生效。

### 5.2 将业务子角色编译为原生 Agent

同一 Claude 运行环境的子角色现在使用 `ClaudeAgentOptions.agents`，由原生 `Agent` 调用。
业务 MD 只写“调用 helix-env-probe 子 Agent”，父角色在 YAML 的 `subagents` 中授权即可。
子角色 Skill 原生预加载，工具权限和调用图由身份 hook 校验。只有后端环境不同或需要独立
角色时限的任务保留独立委派；适配器内部的桥接参数为：

```json
{
  "role_id": "helix-env-probe",
  "prompt": "检查 NPU 空闲卡。工作目录为……；用户未指定 remote；请用中文回答。"
}
```

SDK 现已在运行时系统提示词中统一注入子角色调用协议。业务 MD 可写“调用 helix-env-probe 子 Agent”，无需将工具名改成 `delegate` 或复制上述参数格式。若旧 MD 硬编码 OpenCode 的 Task 工具语法或 task_id 操作，仍需评估兼容性。委派任务必须携带原始问题、工作目录、明确路径、响应语言、已知后端与芯片信息，不能假设子角色自动继承父会话。

原生 Agent 返回最终报告，共享主会话 session ID，另有 native agent ID；独立委派仍新建会话并
返回 `role_id`、`invocation_id`、`status`、`text`、`data`、`error`。二者均未开放子角色 resume，
也不提供 OpenCode `task_id`，不能直接执行“续接同一个 task_id”这一 Helix 监控协议。

### 5.3 按角色分配权限，避免直接照搬通配符

| 角色 | 文件／诊断工具 | Skill | MCP 授权 | 委派 |
| --- | --- | --- | --- | --- |
| 主 Helix | 读取、搜索；报告生成和修改按具体任务另行授权 | orchestrator、artifacts-analysis、env-probe、classify | 逐项列出业务工具，排除 `helix_job_status` | 只允许三个子角色。 |
| env-probe | 不开放通用 shell；读取 Skill 参考所需能力按实际测试开放 | env-probe | 仅 `helix_env_probe` | 不允许。 |
| job-monitor | 不开放读写文件或通用 shell；等待由宿主或专用工具完成 | 无 | 仅 `helix_job_status` | 不允许。 |
| operator-knowledge | 读取、搜索；诊断通过受控工具补齐 | Triton、TileLang | 仅 `helix_env_probe` | 不允许。 |

原来的 `helix*` 通配授权应展开为精确工具名。SDK YAML 的授权名是 `helix/helix_job_status`，其中前半段是服务 ID，后半段是服务真实工具名；CC 侧会映射为 `mcp__helix__helix_job_status`。不要继续使用 OpenCode 的 `helix_helix_job_status`、`helix-mcp_helix_job_status` 别名。

当前 SDK 的 `shell` 对应完整 Bash 能力，无法仅用 YAML 表达“只允许 `sleep 60`”或“只能执行不修改文件的诊断命令”。不能给知识子代理开放完整 shell 后，就声称保留了其只读边界。建议增加固定输入 Schema 的诊断工具，或另行实现命令权限规则与执行隔离。

原知识子代理支持编译、测试、benchmark 等诊断；这些命令也可能写缓存、产物或占用设备，需要明确临时输出目录和资源调度。第一阶段关闭 shell 是有意缩小能力范围，并非与原版本完全等价。

### 5.4 补齐交互确认，不能用工具审批代替业务确认

Helix 现有提示词要求：展示完整命令、参数和来源，再等待用户确认；配置缺失时通过 question 收集输入。

当前 SDK 的执行提示词要求无人值守，不等待确认，并禁用 `AskUserQuestion`。`approval_policy=approve|reject|error` 处理的是工具执行权限，不是 Helix 命令确认协议，也不会保存“某组参数已被用户确认”的事实。

建议由宿主保存以下流程状态：

```text
收集输入 → 生成完整执行提案 → 宿主展示并等待确认
         → 确认与参数绑定 → 放行指定操作 → 记录 job_id → 监控
```

角色缺少信息时通过领域 `data` 返回 `needs_input`；需要执行时返回 `needs_confirmation` 和完整提案。宿主保存提案 ID、参数摘要与确认状态，参数变化后重新确认。SDK 自身仍可能返回 `status=completed`，表示本次生成提案完成；领域状态在 `data` 中单独解释。

若需多轮对话，可由宿主使用顶层 `run_role(..., resume=...)` 续接主会话。当前 API 没有现成的交互回调或确认令牌门禁：在补齐门禁前，提案阶段不应向模型暴露可启动 Job、取消 Job 或修改配置的工具。仅依靠提示词“先确认”不足以实现该协议。

### 5.5 补齐 Todo 与进度出口

OpenCode 的 `todowrite` 不在当前 SDK 内置工具中。可提供应用工具，将主代理提交的完整阶段快照写入宿主状态并展示；job-monitor 只返回 `todo_update`，不直接写 Todo。

当前 `run_role()` 返回最终 `AgentResult`，内部事件写入 trace，没有面向宿主的实时进度回调。因此主代理在内部收到通知后，不等于用户界面已展示它。

建议由宿主维护监控循环：每个监控段结束即消费 `notification`、`todo_update`、`stage_reports`、`operator_events`，展示完再进入下一段。若要让代理在一个长调用内持续推送，则需新增带取消语义和背压处理的事件接口；不能把读 trace 文件当作已实现的正式进度 API。

### 5.6 将子角色输出放入 SDK 的结构化外壳

当前 SDK 要求：

```json
{
  "text": "本次监控段摘要",
  "data_json": "{\"job_id\":\"job-123\",\"status\":\"running\",\"todo_update\":null,\"notification\":null,\"stage_reports\":[],\"operator_events\":[],\"heartbeat\":true}"
}
```

`data_json` 是 JSON 字符串，SDK 解析后成为 `AgentResult.data`。Helix monitor 原来的“只返回一个裸对象”应改成“裸对象放入领域数据”。宿主再校验 Helix 自身的领域 Schema，不能仅因 SDK `completed` 就认为 Helix Job 已成功。

## 6. 两个最关键的运行时缺口

### 6.1 MCP 服务必须活得比单次角色调用更久

这不是目录或提示词问题，而是执行生命周期问题。

现有 Helix `runner.py` 将活跃 Job 保存在进程内 `_JOBS` 中；NPU preflight、Job 监控使用 `daemon=True` 的后台线程，线程推进阶段并更新元数据。虽然元数据可以落盘，新的 MCP 进程不一定能重新接管原进程中的 preflight、子进程对象、退出码和监控线程。

当前 SDK 对每次角色调用：

1. 先连接 MCP 做 `list_tools` 预检，然后关闭。
2. CC 执行时再次连接；stdio 情况下再次启动 MCP 进程。
3. 调用结束后关闭相关连接和进程。
4. 父角色、各子角色通常各有自己的服务进程，不能共享内存 `_JOBS`。

因此主代理启动 Job 后立即返回，或调用结束进入下一段，可能导致 preflight 线程退出、Job 状态不再推进；即使底层 CLI 进程仍运行，也不代表整个监控协议可靠。不能以“已写 metadata”推断该问题不存在。

推荐两种实现：

- 将 Helix MCP 作为独立常驻服务，由部署层启动；新增 Streamable HTTP 入口，让父子角色连接同一实例。当前 SDK 已支持 `transport: http`，但 Helix 现有入口只有 stdio，HTTP 服务本身需要新增。
- 在宿主实现长生命周期 MCP broker，统一管理连接，再通过应用工具代理调用。需要设计连接共享、并发、安全关闭和任务归属；当前 SDK 尚无该 broker。

常驻服务至少应活到其所有活跃 Job 结束。进一步要求服务重启可恢复时，还要将 preflight 与 Job 生命周期从内存线程迁移到可恢复 worker 或进程管理器。常驻服务解决跨角色生命周期，并不自动解决主机崩溃恢复。

不要把同一有状态 Helix 服务拆成多个相互独立的 worker，除非先实现共享状态和任务归属。

### 6.2 监控状态不能只放在模型会话中

Helix monitor 需要保留：

- `job_id`、准确的 `workspace`、`next_log_cursor`。
- 上次 `command_progress` 和 command-start 是否已通知。
- 健康表通知指纹、optimize 阶段报告指纹。
- 批处理 `(workspace_key, fingerprint)` 去重集合及顺序。
- 累积日志事实、上次错误、十次无变化心跳计数。
- 当前响应语言和轮询时间。

当前 `delegate` 每段新开子会话，不会返回可供父角色再次传入的子会话 ID。另有默认 `max_calls=32`，多次委派会消耗同一调用树的次数预算；父调用 timeout 也会限制整个子调用。对可能持续数小时的 Helix Job，只增大 timeout 不能解决这些问题。

推荐宿主持久化 `MonitorState`，把每段需要的状态作为结构化输入传给 monitor，接收新状态后原子保存。等待 60 秒由宿主完成；monitor 只获取快照并做受约束的解释与事件生成。这样无需依赖 OpenCode `task_id`，也不会为等待持续占用模型调用。

若坚持复用子会话，则需扩展委派协议，返回并保存 `backend_session_id`，支持按 Job 续接、互斥及崩溃恢复。原生 CC 子代理会话 ID、SDK invocation ID、OpenCode task ID、Helix Job ID 是四种不同标识，不能混用。

停止 SDK 监控仅停止观察，不能自动调用 `helix_job_cancel`。底层 Job 的取消必须由独立的用户指令和受控工具调用完成。

## 7. 第一阶段配置示例：只读接入

以下 YAML 使用当前 Schema 支持的字段。它要求提示词已经按上文适配、资源已部署、Helix MCP Python 环境能够导入其模块。它只开放知识、环境和已有 Job 查询，不具备完整 Helix 执行能力。

monitor 在此阶段只查询一次，由宿主决定何时再次调用；原文件中的长轮询与 `task_id` 续接要求必须从适配版提示词中移除。主代理也需将 OpenCode Task 和 Skill 调用方式改为实际 SDK 工具名。

```yaml
# yaml-language-server: $schema=./agent-sdk.schema.json
version: 1
backends:
  claude: {}

skill_roots:
  helix: ../.claude/skills

mcp_servers:
  helix:
    transport: stdio
    command: "${HELIX_MCP_PYTHON}"
    args: [-m, helix_mcp.helix_mcp_server]
    cwd: "${HELIX_RUNTIME_ROOT}"

roles:
  helix:
    system_prompt:
      files: [../tuner/integrations/helix/prompts/helix.md]
    skills:
      - helix:helix-orchestrator
      - helix:helix-artifacts-analysis
      - helix:helix-env-probe
      - helix:triton-classify-operator
    mcp: [helix]
    tools:
      builtin: [read_file, search]
      mcp:
        - helix/helix_config_get
        - helix/helix_env_probe
        - helix/helix_job_list
        - helix/helix_job_detail
        - helix/helix_job_output
        - helix/helix_job_config
    subagents:
      helix-env-probe: 查询 NPU、CANN 和主机的只读环境信息。
      helix-job-monitor: 查询指定 Job 的一次状态快照。
      helix-operator-knowledge: 解释和诊断 Triton 或 TileLang 算子，不修改文件。
    limits:
      timeout_sec: 600

  helix-env-probe:
    system_prompt:
      files: [../tuner/integrations/helix/prompts/helix-env-probe.md]
    skills:
      - helix:helix-env-probe
    mcp: [helix]
    tools:
      builtin: [read_file]
      mcp: [helix/helix_env_probe]
    limits:
      timeout_sec: 180

  helix-job-monitor:
    system_prompt:
      files: [../tuner/integrations/helix/prompts/helix-job-monitor.md]
    mcp: [helix]
    tools:
      mcp: [helix/helix_job_status]
    limits:
      timeout_sec: 180

  helix-operator-knowledge:
    system_prompt:
      files: [../tuner/integrations/helix/prompts/helix-operator-knowledge.md]
    skills:
      - helix:helix-triton-operator-knowledge
      - helix:helix-tilelang-operator-knowledge
    mcp: [helix]
    tools:
      builtin: [read_file, search]
      mcp: [helix/helix_env_probe]
    limits:
      timeout_sec: 300
```

环境变量示例，不包含真实凭据：

```dotenv
CLAUDE_MODEL=sonnet
ANTHROPIC_API_KEY=<在本地填写>
# ANTHROPIC_BASE_URL=https://your-claude-compatible-gateway.example
HELIX_MCP_PYTHON=/work/tuner-workspace/helix-runtime/.venv/bin/python
HELIX_RUNTIME_ROOT=/work/tuner-workspace/helix-runtime
```

Windows 验证时使用真实的 `.venv/Scripts/python.exe` 路径。确认该 Python 能导入 FastMCP 和 `helix_mcp`。不要因安装目录存在 `bin/helix.exe`，就假定 `sys.executable -m helix.cli` 一定可用；实际任务启动默认使用后者，也支持服务环境中的 `HELIX_MCP_COMMAND` 覆盖，部署时应核对。

上述 stdio 示例只用于第一阶段只读接入；已有 Job 查询结果是否由活跃服务持续更新仍须核实，不能据此宣布长 Job 生命周期已迁移。

改造常驻服务后，将 MCP 段替换为以下形式，角色工具清单保持显式授权：

```yaml
mcp_servers:
  helix:
    transport: http
    url: "${HELIX_MCP_URL}"
    # 服务启用认证时再添加 headers，并引用对应环境变量。
```

这是目标配置，不能直接连接当前只有 stdio 的入口。`http` 必须是 MCP Streamable HTTP，不能指向任意 REST API。

## 8. 不想把三个子代理都写进中央 YAML 时怎么办

可以用 Python 接入层装配，当前 SDK 已有相应数据类型：

```text
接入层读取四份角色文件
  → 拆分正文与受支持的元数据
  → 解析提示词、Skill、MCP 与工具授权
  → 构造三个 SubagentSpec
  → 构造主 AgentCall，subagents 指向三个对象
  → AgentSDK.run(call)
```

这里用的是现有 `run(AgentCall)` 能力，文件格式转换器需要编写。可以给每个角色目录增加独立的能力清单，并由部署生成中央 YAML；不要将模型自行读取 Markdown 当作确定性的配置解析器。

注意：直接 `run(AgentCall)` 不读取 YAML 或工作目录 `.env`，接入层必须显式解析模型和认证并传入 `BackendSpec.env`。

另一种方案是扩展后端，使用原生 CC `AgentDefinition` 或 `.claude/agents` 加载，并开放 Agent 工具。它可以减少当前 delegate 的平台转换，但仍不能自动解决 Helix 的确认、Todo、持久 MCP 和 Job 状态问题；还要重新适配并发、预算、取消、子代理权限和 trace。它是另一条实现路径，不是给当前配置增加一个字段就能启用。

## 9. 分清三层 Agent 和认证

```text
统一 SDK / 宿主
  └─ Helix 主代理与三个子代理：当前走 Claude SDK
       └─ Helix MCP：领域控制与 Job 管理
            └─ Helix CLI：转换、优化等具体任务
                 └─ CLI 自身选用的代码 Agent
```

`helix_config_set_agent` 修改的是最后一层 CLI 使用的代码 Agent；本机命令模板列出的值包括 `opencode`、`codex`、`pi`、`claude`、`openhands`、`traecli`。它不会切换当前统一 SDK 的后端。

因此顶层走 Claude SDK，底层 Helix CLI 仍使用 OpenCode，是可以设计的组合；两层分别准备对应运行环境和认证，不能将一个模型名用于所有层。

还需注意环境隔离：后端 `env` 传给 Claude，不等于所有值都传给 SDK 自己执行的 MCP 预检。stdio MCP 需要的变量应在 `mcp_servers.helix.env` 中显式配置，或由服务启动环境提供；常驻 HTTP 服务使用它自己的环境。下游 CLI 是否继承、过滤和转发凭据，应按 Helix `transport_env()` 的实际规则验证。不要将整份 OpenCode provider 配置或真实凭据直接嵌入提示词。

## 10. 实施顺序与验收标准

| 阶段 | 具体改造 | 验收重点 |
| --- | --- | --- |
| 1：只读能力 | 适配四份提示词、复制六个完整 Skill、精确授权、显式 MCP 配置 | 知识问题路由正确；主代理不加载领域知识 Skill；env-probe 只用指定工具；monitor 只查指定 Job。 |
| 2：长生命周期 | 常驻 MCP 或 broker、持久监控状态、宿主等待与事件展示 | 父调用结束／子角色切换后 Job 继续；preflight 能推进；游标、报告与健康表不重复；重连不会误判完成。 |
| 3：受控执行 | 提案与确认门禁、配置初始化流程、逐项开放执行型 MCP 工具 | 参数未确认时不能启动；变更后需重新确认；`skip_npu_health_check` 不会自动开启；失败不会自动重试。 |
| 4：完整体验 | Todo、报告应用工具、受控知识诊断、会话恢复 | 批处理不创建 Todo；同响应所有事件完整处理；报告按契约读取；取消监控不取消 Job；多任务状态互不污染。 |

至少覆盖以下行为，不能只以“主代理能回答问题”作为完成标准：

1. NPU 环境问答经 env-probe，不启动工作流。
2. Triton / TileLang 单后端问题只加载相应知识；主代理不越界代答。
3. 请求修改文件时，知识子代理只给诊断和建议，修改由主代理或其他受控路径承担。
4. 单算子 optimize 必须先分类与 preflight，不能从文件名推断后端。
5. 未确认、参数变化、配置未初始化时均不能直接启动 Job。
6. 主代理禁止直接 status 轮询；monitor 不拥有 Todo、不调用取消工具。
7. 多个静默段、会话重建、语言变化、游标重置后，通知和报告去重仍正确。
8. 同一响应中的全部 `stage_reports` / `operator_events` 按约定处理，不漏报。
9. SDK 超时、取消、连接关闭与 MCP 服务重启分别测试，核验底层 Job 真实状态。
10. 正确性、性能、诊断和报告失败分别呈现，不将报告失败改写成 Job 失败。

## 11. 本次核查依据

本机源文件：

- [主代理](C:/Users/y30036935/.config/opencode/agents/helix.md)
- [环境子代理](C:/Users/y30036935/.config/opencode/agents/helix-env-probe.md)
- [监控子代理](C:/Users/y30036935/.config/opencode/agents/helix-job-monitor.md)
- [知识子代理](C:/Users/y30036935/.config/opencode/agents/helix-operator-knowledge.md)
- [MCP 入口](C:/Users/y30036935/.config/opencode/helix-runtime/helix_mcp/helix_mcp_server.py)
- [MCP 工具定义](C:/Users/y30036935/.config/opencode/helix-runtime/helix_mcp/tool_spec.json)
- [Job 执行与状态实现](C:/Users/y30036935/.config/opencode/helix-runtime/helix_mcp/runner.py)

当前仓库实现：

- [统一配置说明](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/docs/agent-sdk.md)
- [角色解析](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/src/domain_agents/common/agent_sdk/config.py)
- [调用与委派](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/src/domain_agents/common/agent_sdk/sdk.py)
- [Claude 工具和输出适配](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/src/domain_agents/common/agent_sdk/claude.py)
- [Skill 物化](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/src/domain_agents/common/agent_sdk/skills.py)
- [MCP 预检和连接](D:/Project/AI-Op/MsAgent/tuner-plugin/msagent/src/domain_agents/common/agent_sdk/mcp.py)

这些结论基于静态源码核对。当前 OpenCode 会话实际加载了哪些 MCP、网关是否支持 Claude 协议、Helix CLI 是否可运行、服务重启后的 Job 恢复行为，仍需在接入实施阶段验证。
