# Agent SDK 角色配置说明

角色 SDK 位于 `domain_agents.common.agent_sdk`，自身不启动 Tuner 协调器。当前 Tuner kernel 域已通过 kernel_agent_entry → kernel_agent.launcher → run_role 接入；通用 domains/sdk_entry.py 也复用同一接口。YAML 注册不自动增加调度阶段。kernel launcher 自建 SDK 时使用 max_depth=0、max_calls=1，默认不开放子角色；需由调用方调整执行策略才能使用 kernel 的 subagents。

## 安装目录与配置约定

源码仓示例集中在 `src/domain_agents/kernel/agent-sdk.yaml`，用 `AgentSDK(config_path=...)` 显式读取；源码仓不创建 `.tuner`。以下 `.tuner` 布局仅适用于用户安装后的工作目录：

```text
work/tuner-workspace/
  .env
  .tuner/
    agent-sdk.yaml
    agent-sdk.schema.json
  tuner/
    orchestrator/
    prompts/operator.md
    tools/operator_tools.py
  .claude/skills/operator-guide/SKILL.md
  .agents/skills/operator-guide/SKILL.md
```

配置字段以统一的 [`agent-sdk.schema.json`](../src/domain_agents/common/agent_sdk/agent-sdk.schema.json) 为准，加载器也使用同一份文件校验每个配置。Schema 与[可复制的配置示例](../src/domain_agents/common/agent_sdk/agent-sdk.example.yaml) 随 Python 包发布。安装器可将两者复制到 `agent-sdk.yaml` 旁边；示例中的 `yaml-language-server` 注释可在兼容的 YAML 编辑器中启用校验和字段补全。Python、MCP 和 Skill 资源仍由安装器部署。

`run_role()` 每次只读取一个配置文件，按以下优先级确定路径：

1. 显式传入 `AgentSDK(config_path=...)` 的文件。
2. 指定 `project_root` 时，读取 `<project_root>/.tuner/agent-sdk.yaml`。
3. 否则读取 `<workspace>/.tuner/agent-sdk.yaml`。

所有相对资源路径都以选中的 YAML 所在目录为基准，与进程当前目录、本次调用的 `workspace` 无关。YAML 不再提供 `root` 字段。显式指定配置时可以使用任意文件名，包括 `.yml`；默认查找只使用 `agent-sdk.yaml`。加载器不会向上搜索目录，也不会自动创建配置文件。

引用 `.tuner` 之外的资源时，使用 `../tuner/prompts/operator.md`、`../tuner/tools/operator_tools.py` 和 `../.claude/skills/operator-guide` 等路径。每个角色只授权同一 Skill 的一份副本；`.agents/skills` 是供另一个入口使用的副本。SDK 不负责安装或同步这些副本。使用 Python module handler 时，对应包必须能够被 Python 导入。

从最初尚未发布的配置迁移时，将 `.msagent/agent-sdk.yml`（或上一版工作目录根部的 `agent-sdk.yaml`）移至 `.tuner/agent-sdk.yaml`，删除 `root`，将后端名称及引用中的 `cc` 改为 `claude`，并删除 `adapter`。移动文件改变其所在目录时，须同步调整资源路径。旧字段会被明确拒绝，不会按新的路径规则静默解释。本次发布前调整仍使用配置版本 `1`。

## 运行时与模型选择

```yaml
# yaml-language-server: $schema=./agent-sdk.schema.json
version: 1
backends:
  claude: {}
roles:
  operator:
    system_prompt:
      files: [../tuner/prompts/operator.md]
    skills:
      - {id: operator-guide, path: ../.claude/skills/operator-guide}
    tools:
      builtin: [read_file, search, write_file, edit_file]
    limits:
      timeout_sec: 600
  reviewer:
    model: opus
    system_prompt:
      inline: 审查任务提供的证据。
```

`claude` 表示 Claude Code 运行时。旧配置中的 `cc` 是任意配置名称，因此原先需要额外的 `adapter` 字段确定实现；新 YAML 直接使用运行时 ID。目前只实现了 `claude` 后端，仅有一个兼容 OpenAI 协议的端点并不代表该后端可用。

模型选择优先级为：角色 `model`、后端 `model`、解析后环境中的 `CLAUDE_MODEL`，最后为 `sonnet`。模型 ID 或别名必须被实际连接的 Claude 端点支持。顶层或角色上的 `backend` 为可选字段，默认值为 `claude`，目前也只接受该值，可以省略。Python 显式装配接口 `BackendSpec(adapter="claude", model="sonnet", env={...})` 仍保留 `adapter`，用于标识已经装配好的调用所使用的运行时。

## 认证与初始化

构造 `AgentSDK` 时只创建本地并发和生命周期状态，不登录、不连接模型，也不要求传入 API key。实际执行时才创建 `ClaudeAgentOptions(model=..., env=...)` 并调用原生 Claude SDK，由其启动 Claude Code 子进程、发起模型请求。API key 不是构造函数的必填参数。

适配器使用 `ClaudeSDKClient` 显式管理连接。收到主角色成功的 `ResultMessage` 且携带有效的 `text/data_json` 最终外壳后，主动断开连接并等待 SDK 回收 CLI/MCP，不再等待消息流自然结束。子角色结果和没有结构化输出的中间轮次不会触发提前结束；失败结果、非法外壳和断开连接异常仍按失败处理。SDK 执行完成不等于领域任务成功，领域 `status` 与产物仍由调用方验收。`events.jsonl` 中的 `completion` 和 `shutdown` 事件分别记录最终外壳接收、开始断开和完成断开，可区分模型执行与运行时收尾。

角色执行约定要求轮询设置有限超时、使用实际输出源作为完成条件，并在最终输出前结束或停止本次启动的后台 shell 任务。不要以后台 Bash 的存在代替任务状态管理：即使模型已经返回成功，遗留的无期限等待仍可能使 CLI 消息流不结束。

按照 Hyperloom 的工作目录配置方式，将[环境变量模板](../src/domain_agents/common/agent_sdk/agent-sdk.env.example) 安装为 `work/tuner-workspace/.env`，并在本地填写：

```dotenv
CLAUDE_MODEL=sonnet
ANTHROPIC_API_KEY='<你的密钥>'
# 可选：使用兼容 Claude 协议的网关时才填写。
ANTHROPIC_BASE_URL='https://your-gateway.example'
```

也可以在 YAML 中显式映射部署环境的变量名称：

```yaml
backends:
  claude:
    model: "${TUNER_MODEL}"
    env:
      ANTHROPIC_API_KEY: "${TUNER_API_KEY}"
      ANTHROPIC_BASE_URL: "${TUNER_BASE_URL}"
```

配置位于 `.tuner` 中时，加载器读取其上一级工作目录的 `.env`；显式指定的配置位于其他目录时，读取 YAML 旁边的 `.env`。加载器不会继续向上搜索，也不会读取候选工作目录中的 `.env`。已导出的进程环境变量优先于 `.env`，显式后端 `env` 再覆盖两者。加载过程使用独立映射，不修改 `os.environ`。`.env` 支持 dotenv 赋值，以及通过 `${NAME}` 引用前面定义的变量或已导出的环境变量，不会作为 shell 脚本执行。YAML 中引用的 `${NAME}` 必须在加载配置时存在。子角色按相同规则解析自身的后端配置与模型。

与 Hyperloom 的 Claude 环境处理逻辑一致，`ANTHROPIC_API_KEY` 和 `ANTHROPIC_AUTH_TOKEN` 缺少其中一个时，会从另一个补齐。`CLAUDE_CODE_OAUTH_TOKEN` 原样传递，绝不会复制为 API key 或 Auth token。所选模型用于补齐缺失的 `ANTHROPIC_MODEL` 和 `ANTHROPIC_SMALL_FAST_MODEL`；为兼容网关，`CLAUDE_CODE_DISABLE_ADVISOR_TOOL` 默认设为 `1`。自定义请求头可通过 `ANTHROPIC_CUSTOM_HEADERS` 配置。加载器只转发模型服务相关变量和显式后端覆盖项，不会将 `.env` 中无关的秘密全部复制给 Claude。原生 SDK 仍会继承启动进程的环境。

当前已对齐工作目录凭据加载与传递流程，尚未实现 Hyperloom 完整的 setup/preflight 子系统，包括安装交互、服务提供方自动选择、网关模型目录校验、请求归因和旧版 DeepSeek 配置迁移。Tuner 保留自己的默认模型 `sonnet`，没有采用 Hyperloom 的 `claude-opus-5` 默认策略。

即使省略 `backends.claude.env`，工作目录中的模型服务变量仍会传给 Claude，原生 SDK 也会继承启动环境，并可能使用执行子进程的用户已有的原生认证。因此，已有 Claude 认证时可能无需单独提供 API key，实际可用性取决于执行用户、环境、服务提供方和运行时。外层交互会话中的认证不会自动转移到另一台机器、容器或用户。

适配器设置了 `setting_sources=[]` 和 `strict_mcp_config=True`，不会从用户或项目 settings 文件中加载额外的角色工具与项目配置。仅在这些 settings 文件中配置的凭据或端点，应改为通过启动环境或显式后端 `env` 传入。这些选项本身不保证原生认证可用，须在协调器实际执行的环境中验证认证。

后端环境变量值不会出现在 Python 后端对象的默认文本表示中，SDK 的输入、会话和结果快照也会对其脱敏，并将其纳入已知秘密的脱敏集合。这不会修改 Claude 自身的会话记录、外部工具文件或其他位置嵌入的任意秘密。配置中应使用环境变量引用，不要提交真实密钥。

## 角色字段

| 字段 | 含义 |
| --- | --- |
| `description` | 角色的统一能力描述；被 `subagents` 名称列表引用时必填，纯入口角色可省略。 |
| `system_prompt.files` / `inline` | 按顺序读取提示词文件，再追加内联文本；合并后的提示词不能为空。 |
| `model` | 可选，覆盖默认模型。 |
| `skills` | 支持 Skill 路径简写、`分组:名称`、`分组:*`，以及原有 `{id, path}`；可混用。 |
| `mcp` | 从顶层 `mcp_servers` 中选择服务 ID。 |
| `tools.builtin` | 省略或 `default` 使用 CC 默认内置工具；`[]` 禁用普通内置工具；显式列表仅开放 `read_file`、`search`、`write_file`、`edit_file`、`shell` 中所选能力。 |
| `tools.application` | 通过 YAML handler 或显式 Python 绑定提供的应用工具。 |
| `tools.mcp` | 对已选 MCP 服务中的工具按 `server/tool` 精确授权，不支持通配符。 |
| `limits.timeout_sec` | 正数执行超时，包含并发排队时间。 |
| `subagents` | 子角色 ID 列表，如 `[analyst, reviewer]`；描述来自子角色自身。兼容旧 ID 到描述的映射，角色自身描述优先。子角色必须存在，引用图不得有环。 |

`tools` 整段省略、`tools: {}` 和只配置 `tools.application` 时，内置工具同样默认为 CC 默认集合。
默认模式使用原生 `tools: {type: preset, preset: claude_code}`，不固定工具名称表；以实际 CC 版本和 init 消息提供的工具清单为准。
这不代表绕过权限审批：`approval_policy` 继续生效，`AskUserQuestion`、`EnterPlanMode`、`ExitPlanMode` 和 `Agent(fork)` 仍禁用。
`Agent`（含旧名 `Task`）只允许已授权子角色并遵守深度/次数预算；`Skill` 只允许角色所选 Skill；应用工具和外部 MCP 仍须分别授权。
同一会话中即使某角色使用默认工具，配置了显式列表或 `[]` 的其他角色也不会因此扩大权限。

迁移注意：旧 YAML 省略 `builtin` 表示无普通内置工具，现在表示默认集合。需要保持原限制的工具型角色请显式添加 `builtin: []`。
Python 直接装配时，为兼容已有调用，`ToolPolicy()` 仍为空；使用 `ToolPolicy(builtin=None)` 选择运行时默认集合。

可用 `scripts/agent_sdk_defaults_live_test.py --output artifacts/sdk-defaults-new --model <可用模型>`
启动真实 CC SDK 验证。这会产生模型请求，检查默认工具读取、子角色 Read/Write/Bash、显式只读角色和 `builtin: []` 的应用工具角色，
并在输出目录生成 `report.json` 和 invocation trace。需要显式导入已有 Claude settings 中的模型连接环境变量时，可加 `--settings-env <settings.json>`；
该选项仅供测试启动器使用，不改变适配器的 settings 隔离。`--model` 指定本次验证使用的模型。

顶层 `application_tools` 的每项声明 `description`、对象类型的 `input_schema` 和 `handler`。Python handler 指定 `file` 或 `module`，以及 `function`；函数接收一个 dict，以异步方式返回可 JSON 序列化的 dict。命令 handler 指定 `type: command`、固定的 `command`，以及可选的 `args`、`cwd`、`env`、`timeout_sec` 和 `output`。参数支持标量 `{property}` 替换，不会隐式启动 shell。准确的字段、类型和默认值见 Schema。

业务 MD 可以直接写“调用 `inspect_model` 工具”，使用 YAML 注册名称。
SDK 在运行时统一注入本角色已授权应用工具的名称映射（如
`inspect_model` → `mcp__application__inspect_model`）和遵循输入 Schema 的约定。
无输入字段时运行时传入 `{}`，无需在业务说明中重复强调。自然语言映射不会扩大工具授权。
MCP 前缀属于当前后端的运行时名称，仍会出现在 trace 中供核查。

顶层 `mcp_servers` 可选择 `transport: stdio`，配置 `command` 以及可选的 `args`、`cwd`、`env`；也可选择 `transport: http|sse`，配置 `url` 和可选的 `headers`。其中 HTTP 指 MCP Streamable HTTP。角色选择服务后会建立连接，工具授权仍须通过 `tools.mcp` 单独声明。运行前检查会验证授权工具是否存在。

角色、后端和 MCP 配置值支持 `${NAME}` 展开。应用工具只在命令 handler 的 `env` 中展开环境变量引用，提示词文件正文不展开。JSON Schema 负责结构校验；加载器还会校验文件路径、引用、引用图环、工具参数 Schema，以及合并后的提示词是否为空。

## Skill 路径简写与公共分组

顶层 `skill_roots` 将分组名称映射到目录，所有角色都可引用。同一目录只需配置一次，不需要在每个角色中重复 `id/path`。例如工作目录包含 `skills/operator/<名称>/SKILL.md`、`skills/tuner/<名称>/SKILL.md` 等目录时，`.tuner/agent-sdk.yaml` 可以写：

```yaml
version: 1
backends:
  claude: {}
skill_roots:
  operator: ../skills/operator
  tuner: ../skills/tuner
  accuracy: ../skills/accuracy
  benchmark: ../skills/benchmark
  basic: ../skills/basic
  default: ../skills/default
roles:
  kernel:
    system_prompt:
      files: [../tuner/prompts/kernel/agent.md]
    skills:
      - operator:ops-performance-tuning
      - operator:msot-msopprof-operator-profiler
      - operator:mssanitizer-basic-usage
      - operator:msdebug-basic-usage
      - operator:mstx-report-soft-sync
      - tuner:*
      - accuracy:compare-result-analyzer
      - benchmark:run-aisbench-evaluation
      - basic:*
      - default:*
    tools:
      builtin: [read_file, search]
  reviewer:
    system_prompt:
      inline: 审查结果和相关证据。
    skills:
      - basic:*
```

示例中的目录和提示词需要先部署。分组名称只是目录别名，不是固定分类，也没有名为 `default` 的特殊默认行为；如果实际没有 `skills/default`，删除对应声明和引用。安装在 `.claude/skills` 中时，将分组路径改为实际位置即可；不要同时发现 `.claude` 和 `.agents` 中的同一组副本。分组路径支持 `${NAME}`，所有相对路径仍以 YAML 所在目录为基准，不随调用的 `workspace` 改变。分组只提供可复用目录，角色必须在自己的 `skills` 中选择才会获得原生 Skill 入口。

四种写法可以混用：

```yaml
skills:
  - operator:ops-performance-tuning   # 指定分组中的一个 Skill
  - tuner:*                         # 发现分组中的全部直接子 Skill
  - ../skills/basic/github-raw-fetch # 路径简写，也可写到 SKILL.md
  - id: custom-guide                # 保留旧格式，可显式指定别名
    path: ../skills/custom/guide/SKILL.md
```

路径简写的 ID 取自 Skill 目录名，不读取 frontmatter 的 `name`；`operator:ops-performance-tuning` 的 ID 为 `ops-performance-tuning`，原生调用名称仍是 `role-skills:ops-performance-tuning`，不带分组前缀。ID 仅允许小写字母、数字和连字符，且必须以字母或数字开头；不合法的目录名可使用显式 `id/path` 起别名。Windows 盘符绝对路径也按文件路径处理，不会被识别为分组选择器。

展开规则：

- 按角色列表顺序处理，`分组:*` 内部按目录名排序。只匹配该目录下一层包含 `SKILL.md` 的子目录，不递归发现；`references/` 等资料目录不会因没有入口文件而被选中。不支持 `**` 或名称中的局部通配符。
- 相同 ID 指向同一实际文件时自动去重，保留第一次出现的位置。相同 ID 指向不同文件时报错，不会静默覆盖；可改为显式 `id/path`，分别指定不同 ID。
- 声明的分组目录必须存在，即使当前没有角色使用它。未知分组、缺失的具体 Skill、通配符零匹配、同名冲突都会在配置加载时明确报错。
- 每次 `run_role()` 重新加载配置和发现目录。新增 Skill 后，后续调用中的 `分组:*` 会包含它；已经启动的调用保持自己的 Skill 副本。

分组引用最终仍展开为原有 `SkillSpec`，运行时会复制完整 Skill 目录，保留脚本和相对引用资料。Skill 的 frontmatter 校验在调用准备阶段执行。选择 Skill 不会自动授权它需要的 Bash、Read 或 MCP 工具，仍需配置相应工具策略；上述示例仅授予读取和搜索能力。

如果只希望代理按路径读取说明，也可以完全省略 YAML 的 `skills`，在 `agent.md` 中明确文件位置，并授予 `read_file`。这属于普通文件读取，不会自动注册原生 Skill；`skills` 和 `skill_roots` 也不是文件读取的隔离边界。

业务 MD 只需写“调用 `ops-performance-tuning` 这个 Skill”，也兼容完整运行时名称，
无需重复指定“使用原生 Skill 工具”或
“不能用 Read 代替”。适配层在运行时系统提示词中统一注入已注册名称、短 ID 映射及
Skill 工具调用约定。角色或 Skill 明确允许或要求直接读取 `SKILL.md` 和资料时，保留该路径，
使用已授权的文件工具；读取文件与原生 Skill 调用应分别记录，不能混称。前提是该 Skill 已在角色 YAML 的 `skills` 中选择；自然语言提及
不会自动授予未配置的 Skill。协议注入是对模型的执行指导，实际调用仍应通过 trace 验证。
分组选择器本身（例如 `operator:ops-performance-tuning`）也会保留为映射名；
`operator:*` 为展开出的每个 Skill 保留 `operator:具体名称`。同一 Skill 经多个分组
选择时合并映射，不重复注册插件。显式 `id/path` 以配置的 ID 为业务名称；
源文件 frontmatter 的旧 name 不会自动成为别名。

## 调用已注册角色

```python
from pathlib import Path
from domain_agents.common.agent_sdk import AgentSDK

async def optimize():
    installed = Path("/work/tuner-workspace")
    async with AgentSDK(project_root=installed) as sdk:
        result = await sdk.run_role(
            "operator",
            prompt="根据提供的证据检查选中的算子。",
            workspace=installed,
            run_dir=installed / "runs" / "run-1",
            run_id="run-1",
        )
    return result
```

`workspace` 是 Claude 子进程的工作目录，`run_dir` 用于保存 SDK 跟踪记录，两者均不改变配置资源的路径基准。`run_role()` 每次调用都会重新加载配置。通过 Python 显式装配时，`run(AgentCall)` 不读取 YAML；如需传入环境变量，直接设置 `BackendSpec.env`。

SDK 返回 `status="completed"` 表示执行和输出外壳处理完成。领域 Schema 校验、测量、验收和阶段变更由协调器负责。配置校验和普通单元测试不会发起模型认证请求或 NPU 任务。


## 子角色调用协议由 SDK 注入

接入方在角色 MD 或 Skill 中只需写业务意图，例如“调用 reviewer 子 Agent 复核方案”。
在 YAML 的 `roles` 中注册该角色，并在父角色的 `subagents` 中授权：

```yaml
roles:
  operator:
    system_prompt:
      inline: 检查算子并调用 reviewer 复核。
    subagents: [reviewer]
  reviewer:
    description: 独立复核优化方案和测量证据。
    system_prompt:
      inline: 审查父角色提供的优化方案。
    tools:
      builtin: [read_file, search]
    subagents: []
```

`description` 描述角色的稳定职责，调用时的具体任务仍放在委派 prompt 中。
同一个 reviewer 被多个父角色引用时只需维护一份描述。旧映射写法仅在子角色没有自身描述时使用边上的说明。

接入方不必在 MD 中写 `mcp__application__delegate`、参数格式或禁用原生工具的说明。
适配层在保留业务系统提示词的基础上，统一追加运行时协议，提供授权子角色 ID、描述、
工具映射、任务上下文传递及返回状态处理约定。角色名称应与配置 ID 一致，业务仍需说明
调用时机和子任务。别名自动解析、原有脚本或其他平台工具 API 的直接执行不在此范围内。

同一 Claude 运行环境中的子角色编译为 `ClaudeAgentOptions.agents` / `AgentDefinition`，
由原生 `Agent` 拉起，支持嵌套调用。不同角色可以选择不同模型，但共享会话的进程环境。
子角色配置了不同的后端环境或独立 `timeout_sec` 时，才使用 SDK 的独立任务委派，
以保留其凭据、端点和独立时限。当前仍只实现 Claude 后端，不表示已支持其他提供方。

原生调用通过 `agent_id` 识别角色，逐次校验工具、Skill、父子授权关系、深度和共享
`max_calls` 预算；内置通用 Agent、fork、后台调用和原生子代理 resume 均未开放。
当前 CLI 的 SubagentStart 不保证提供生成工具 ID；同时发起同名角色时，需等待前一次
启动完成后再发起下一次，以确保父子归属不产生歧义。未知身份会被拒绝使用工具。

原生子角色共享主会话 session ID，另有唯一的 `native_agent_id` 和 invocation trace。
其最终报告解析为 `text` 和业务 `data`；可以返回 `text/data_json` 对象或纯业务 JSON。
这不是由 JSON Schema 强制生成的子角色输出，解析失败会记录 `invalid_output`。
子角色的领域成功与失败仍由父角色或宿主验收。

子角色选择的 Skill 通过 `AgentDefinition.skills` 原生预加载，未必再次产生 Skill 工具调用。
trace 将 `skills_loaded` 与实际 `Skill` 调用分别记录。主角色继续按需调用原生 Skill。

SDK 不改写接入方的 MD 文件，也不替业务决定何时委派。已有 MD 若硬编码其他平台的
工具调用语法，仍需评估兼容性；普通“调用 xxx 子 Agent”的职责描述无需改写。

## 注册名称与后端协议的边界

角色 MD 和 Skill 使用配置中的名字即可，运行时映射由适配层统一注入：

| 能力 | 业务写法 | Claude 后端运行时 |
|---|---|---|
| 子角色 | 调用 `reviewer` 子 Agent | 默认原生 `Agent`；需要独立运行环境或时限的角色使用独立任务桥接 |
| Skill | 调用 `guide` 或 `group:guide` Skill | 原生 Skill 或子角色 Skill 预加载；插件名称仅为内部标识 |
| 应用工具 | 调用 `inspect_model` 工具 | 原生 MCP 桥接；子角色使用各自的服务器命名空间 |
| 内置工具 | 调用 `read_file` | `Read`；`search` 按任务选择 `Glob` 或 `Grep` |
| 外部 MCP | 调用 `knowledge/search` | `mcp__knowledge__search` |
| 业务输出 | 返回所需业务字段及说明 | SDK 指导模型使用 `text/data_json` 信封，业务 MD 无需描述信封 |

外部 MCP 裸工具名仅在已授权工具中唯一且与其他工具无冲突时可用；重名时保留
`server/tool` 消歧，不猜测业务意图。名称映射只是模型执行指导，并非新的同名原生 API；
模型最终仍调用运行时工具，权限 hook 对运行时名称继续精确校验。工具参数和业务返回
Schema 不会因名字相同而自动兼容。映射不创建未注册的能力，也不改变文件系统权限。

每次实际调用新增 `runtime.json`，记录注入后的系统提示词和任务提示词并按 trace 规则脱敏。
`input.json` 保留原业务系统提示词，便于对比；`events.jsonl` 保留真实工具名称及调用记录。

需要在接入部署阶段处理的边界：

- Skill 注册名来自 YAML 的 ID/选择器或路径目录名，不保证与原 frontmatter name 相同。
  优先用显式 `id/path` 保留业务原名，而非改写原 MD。
- Skill 的脚本与相对资料会复制到调用插件目录；硬编码旧机器路径、源目录布局和
  其他 Skill 的安装路径不能仅靠工具名映射解决。应提供可部署路径或业务工具封装。
- 已有 `agent.md` 的正文会作为提示词读取；其平台专属 frontmatter（tools、model、
  permission 等）不会自动成为授权，需在 SDK YAML 中表达。
- 硬编码其他平台 Task 参数、task_id 续接、get_skill/emit_intent 等业务 API，
  或人工确认/交互步骤，需要提供等价能力或明确迁移；不能把重命名当成语义兼容。
- 运行时设置不会自动继承用户/项目的工具、MCP 和权限配置；需通过本次 YAML 明确选择。
  SDK 仍按无人值守执行，不能保证原交互式工作流原样运行。
- 输出信封不替代角色要求的交付文件，领域 Schema 和成功验收仍由宿主负责。

因此，已注册名称的普通自然语言调用无需为后端改写 MD；任意其他平台的一整套
角色包能否直接运行，还取决于依赖、工具契约、路径和交互语义是否已等价接入。

## 单次模型 turns 限制

`AgentCall.max_turns` 和 `run_role(..., max_turns=N)` 可选，必须为正整数，透传 ClaudeAgentOptions.max_turns。max_calls 限制角色调用次数，两者含义不同。ResultMessage.num_turns 记入 AgentResult.usage["num_turns"]；未拿到终局消息时不伪造计数。当前 kernel launcher 与通用域 sdk_entry 已从 brief.process.budget.max_turns 显式传入该参数；YAML limits 仍只支持 timeout_sec。省略 max_turns 时 SDK 不显式设置轮数上限，不能据此保证运行时完全无限制。max_calls 默认仍为 32。

`max_calls` 包括根调用、已授权的原生 Agent 启动请求和独立任务，整棵树共享；原生请求
在调用前计数，即使运行时随后启动失败也不退还。`max_depth=0` 禁止派生子角色。
`max_concurrency` 控制 SDK 独立会话数；原生运行时把等待中的父子代理都计入活跃数，
因此其活跃代理上限设置为 `max(max_concurrency, max_depth)`。这两个计数不能等同。
整棵原生子树受根调用取消和超时约束；需要单独时限的角色走独立任务。

原生角色需要安装支持 `AgentDefinition.skills/maxTurns`、子代理身份 hook 和嵌套 Agent
的 Claude SDK/CLI。本次验证使用 Python SDK 0.2.180 和 CLI 2.1.322。
