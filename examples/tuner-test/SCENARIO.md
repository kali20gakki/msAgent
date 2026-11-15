# 当前原生 Agent 版本

本场景现使用 Claude 原生 Agent，默认产生一个共享主会话和四个独立子代理 ID。
optimizer → reviewer 是真实二级原生调用。子角色 Skill 由 AgentDefinition 原生预加载，
主角色按需调用 Skill；验收同时检查预加载记录、实际工具回执、父子关系和业务结果镜像。
后文保留的旧运行记录描述原 SDK delegate 的五会话实现，不代表当前运行语义。
当前实现和命令以 README.md、run.py 与 docs/agent-sdk.md 为准。


# 四角色 SDK 测试：职责、接入和演示

本场景用合成热点优化任务验证 `msagent.agent_sdk`。外层 Claude Code 只负责
执行入口 Skill 和展示 Python 输出；主角色及子角色由 Python 中的 SDK 启动。
本场景未接入生产 Tuner 的阶段调度，也不执行真实量化或 NPU 性能测试。

## 角色与 Skill 的职责

`agent.md` 定义角色职责和输出约定；`SKILL.md` 定义可按需调用的操作步骤。
Skill 本身不创建独立 Agent 会话；角色执行 Skill 时调用 SDK 的 `delegate`
工具，才会创建子角色会话。YAML 声明角色可见的 Skill、工具和允许委派的子角色。

| 角色 | 说明文件 | Skill | 工作内容 | 可调用子角色 |
|---|---|---|---|---|
| `test-main` | [主角色](roles/main/agent.md) | `test-dispatch`、`test-summary` | 顺序组织分析、优化、最终复核，汇总并完整保留子结果 | analyst、optimizer、reviewer |
| `test-analyst` | [热点分析角色](roles/analyst/agent.md) | `test-hotspot` | 在允许优化的热点中选择耗时最大的一项 | 无 |
| `test-optimizer` | [优化角色](roles/optimizer/agent.md) | `test-candidate` | 排除精度失败候选，选择收益最大方案，提交嵌套复核 | reviewer |
| `test-reviewer` | [复核角色](roles/reviewer/agent.md) | `test-review` | 独立检查精度、候选选择和收益计算；根据 scope 执行两种复核 | 无 |

| Skill | 文件 | 作用及调用关系 |
|---|---|---|
| `tuner-test` | [入口 Skill](entry/tuner-test/SKILL.md) | 外层 CC 执行预检、运行 Python、查看报告；不直接执行优化任务 |
| `test-dispatch` | [委派流程](skills/test-dispatch/SKILL.md) | main 获取自己的测试数据，依次委派 analyst、optimizer、reviewer，最后调用 summary |
| `test-summary` | [结果汇总](skills/test-summary/SKILL.md) | main 检查各子结果一致、两次复核批准，保留子角色原始 data |
| `test-hotspot` | [热点分析](skills/test-hotspot/SKILL.md) | analyst 获取自己的数据和回执，选择可优化热点 |
| `test-candidate` | [候选优化](skills/test-candidate/SKILL.md) | optimizer 选择正确候选、计算收益，委派 reviewer，使用 `scope=optimizer` |
| `test-review` | [独立复核](skills/test-review/SKILL.md) | reviewer 获取自己的数据和回执并检查结果；`scope=main` 时还检查嵌套复核 |

每次角色调用都使用本角色的测试数据工具获取合成数据和独立随机回执。
工具声明在 YAML 顶层 `application_tools` 中，由 SDK 自动注册；
`mcp__application__delegate` 是 SDK
根据 `subagents` 配置提供的委派工具，不需要业务代码自行实现。
调用工具的名称及参数协议由 SDK 自动追加到运行时系统提示词。
测试的角色 MD 和 Skill 只描述“调用 test-reviewer 子 Agent”等业务步骤，
不写死 delegate 工具名或参数协议；接入角色也无需复制这些 SDK 内部约定。
同样，角色只需写“调用 `test-dispatch` 这个 Skill”；Skill 工具的使用、
已注册名称及短 ID 映射由 SDK 统一说明，业务 MD 不必重复强调原生工具或禁止用 Read 代替。

### YAML 工具定义与角色授权

`application_tools` 定义工具名、描述、输入 Schema 和实现入口；角色中的
`tools.application` 只选择可用工具，并不是完整的注册定义。

| 工具 | 授权角色 | Python handler |
|---|---|---|
| `get_main_fixture` | main | `tuner_test_tools.get_main_fixture` |
| `get_analyst_fixture` | analyst | `tuner_test_tools.get_analyst_fixture` |
| `get_optimizer_fixture` | optimizer | `tuner_test_tools.get_optimizer_fixture` |
| `get_reviewer_fixture` | reviewer（两次调用） | `tuner_test_tools.get_reviewer_fixture` |

四个工具使用固定角色身份，模型不需要传入角色名，不能通过输入冒用其他角色。
例如主角色工具：

```yaml
application_tools:
  get_main_fixture:
    description: 获取主角色的合成测试数据和独立随机回执。
    input_schema:
      type: object
      properties: {}
      additionalProperties: false
    handler:
      type: python
      module: tuner_test_tools
      function: get_main_fixture
roles:
  test-main:
    # system_prompt、skills、subagents 等配置见完整 YAML。
    tools:
      application: [get_main_fixture]
```

SDK 在 `run_role()` 中解析声明，加载被授权工具的 handler，创建 ToolRegistry，
再暴露为原生会话的 `mcp__application__get_main_fixture` 工具。
业务 MD 只写“调用 `get_main_fixture` 工具”。SDK 统一注入本角色已授权工具的
名称映射和参数约定；本例没有输入字段，运行时使用空对象 `{}`，业务无需强调。
`run.py` 不再调用 `register_tool()`，也不传入 `role_tools`。

工具实现仍需 Python 函数；YAML 声明不会自动生成业务逻辑。
`tuner_test_tools.py` 的 `fixture_context()` 只注入本次运行的合成数据和回执字典，
没有注册工具。上下文由异步任务继承，退出后恢复，避免将测试状态写入全局环境变量。
这里选 `handler.module` 复用宿主导入的同一个模块；`run.py` 已将示例目录加入模块路径。

当前 SDK 的 Python 工具格式没有通用 `output_schema` 字段；handler 返回
可 JSON 序列化的 dict，SDK 检查返回类型和 JSON 合法性，场景验收器再检查业务字段。
本例返回合成热点、候选及 `role_id`、`run_token`、`receipt`。
命令工具支持的 `handler.output.format` 是 stdout 解析方式，并非输出字段 Schema。

## 调用图和执行顺序

```mermaid
flowchart TD
    CC[Claude Code: /tuner-test] --> ENTRY[入口 SKILL.md]
    ENTRY --> PY[Python run.py]
    PY --> SDK[msagent.agent_sdk: run_role]
    SDK --> MAIN[① test-main 独立会话]
    MAIN --> DISPATCH[Skill: test-dispatch]
    DISPATCH -->|第一次委派| ANALYST[② test-analyst 独立会话]
    ANALYST --> HOTSPOT[Skill: test-hotspot]
    DISPATCH -->|分析返回后委派| OPT[③ test-optimizer 独立会话]
    OPT --> CANDIDATE[Skill: test-candidate]
    CANDIDATE -->|嵌套委派| REVIEW1[④ test-reviewer 独立会话: scope=optimizer]
    REVIEW1 --> SKILL1[Skill: test-review]
    DISPATCH -->|优化返回后委派| REVIEW2[⑤ test-reviewer 独立会话: scope=main]
    REVIEW2 --> SKILL2[Skill: test-review]
    DISPATCH -->|全部子调用返回| SUMMARY[Skill: test-summary]
    SUMMARY --> RESULT[main 结构化结果]
    RESULT --> VERIFY[Python 校验与报告]
```

图中的多个分支按顺序执行，没有同时启动三个直接子角色。共 4 种角色定义、
5 次角色调用；reviewer 定义复用两次，每次都是新会话。运行限制为
`max_depth=2`、`max_calls=5`，默认并发名额为 1。

optimizer 会继续拉起 reviewer；analyst 和 reviewer 是叶子，没有 delegate 工具。
SDK 在父角色等待子角色时归还并发名额，因此单并发下也可以完成二级委派。

子角色不继承父角色的完整消息历史：它使用自己的系统提示词、Skill 和工具，
任务上下文由父角色通过 `delegate.prompt` 显式传递。目录仍可共享，故这不是
文件系统隔离或安全沙箱。这里的独立会话也不等于外层 CC 的原生 Agent/Task 面板。

## 是否使用原有 msagent Agent SDK

是。真实执行链为：

```text
run.py
  → msagent.agent_sdk.AgentSDK.run_role("test-main")
  → 加载 agent-sdk.yaml，解析并绑定角色
  → msagent.agent_sdk.claude.ClaudeInvocation
  → claude_agent_sdk（Anthropic Python SDK）
  → Claude Code 运行时和模型
  → 模型调用 mcp__application__delegate
  → msagent AgentSDK 新建子调用和会话
```

`run.py` 优先导入本仓库 `src` 下的 msagent，不依赖某个旧的全局安装版本。
测试没有实现第二套 Agent 执行器，也没有用 Python 预先计算并代填真实模型答案。

真实验收通过说明本环境、本模型下的配置加载、Skill 装配、应用工具、结构化返回、
多层委派和单并发等待链路可用。它不能证明 SDK 所有功能都没有问题；
例如恢复会话、超时取消、不同 MCP 服务、生产 Tuner 状态迁移仍需各自验证。

首次真实运行 `20261114-151321-068a6c` 的 5 个会话全部完成，调用关系、Skill
调用、计算和子结果保留均通过；回执验收失败的原因是 SDK 日志脱敏把普通开关
值 `1` 当成秘密替换，破坏了回执和测试标识。后续曾调整脱敏策略并完成下述验收。
当前为保持原有脱敏覆盖，已撤回缩小脱敏范围的改动：除原有白名单外，后端环境变量值
仍参与全文替换。因此，新增普通开关仍可能影响日志中的回执展示；下述历史 PASS
不代表恢复原规则后的版本已完成真实模型复测。首次真实运行报告仍保留 FAIL。

### 最近一次真实模型验收

完成 YAML 工具注册、子角色和 Skill 协议统一注入后，实际运行
`20261114-161526-1096a3`，模型为 `claude-opus-5-5`，进程退出码 0，
`verification.json` 中 `passed=true`，39 项检查全部通过。

| 角色调用 | 父角色 | 实际 Skill 调用 | 实际应用工具 | 状态 |
|---|---|---|---|---|
| main | 无 | test-dispatch、test-summary | get_main_fixture | completed |
| analyst | main | test-hotspot | get_analyst_fixture | completed |
| optimizer | main | test-candidate | get_optimizer_fixture | completed |
| reviewer（scope=optimizer） | optimizer | test-review | get_reviewer_fixture | completed |
| reviewer（scope=main） | main | test-review | get_reviewer_fixture | completed |

共 5 个不同的 session，4 次实际委派，6 次 Skill 调用，5 次应用工具执行和独立回执。
本次完整运行无 API 重试或工具异常；单并发下二级委派正常结束。
测试正确选择 `transpose_copy` 的 `cache-layout`，排除精度失败候选，
合成耗时从 2000 微秒降为 1000 微秒，预测总延迟降低 20%，两次复核均批准。
主结果完整保留子结果，回执及运行标识校验通过。

报告位于仓库的 `artifacts/tuner-test/20261114-161526-1096a3/`：
`report.md`、`verification.json` 和 `agent-sdk/invocations/` 可供演示复查。
此前沙箱中的网络受限尝试 `20261114-161347-208569` 在请求重试阶段被停止，
没有完成报告，不作为业务失败或验收通过的记录。
在完成内置工具、外部 MCP、Skill 分组名映射和输出协议审计后，再次真实运行
`20261114-181706-8b67a4`：退出码 0、39 项验收通过、5 个独立会话完成，
6 次 Skill、5 次应用工具和 4 次委派均有记录。此版角色与 Skill 正文不包含
`role-skills:`、`mcp__application__` 或 `data_json` 适配要求。
调用目录新增 `runtime.json`，可对比业务提示词与 SDK 实际注入的运行时协议。
本次真实测试覆盖场景使用的 Skill、应用工具及委派；外部 MCP 和内置名称映射
由离线权限测试覆盖，未通过该场景执行真实外部服务。当前离线 SDK 回归为 100 项通过。

## 为什么 run.py 有较多代码

`run.py` 同时承担测试宿主和验收器的工作，真正启动主角色的核心是一次
`await sdk.run_role(...)`。其余代码主要负责：

| 部分 | 用途 | 普通角色接入是否必须照搬 |
|---|---|---|
| `fixture()` | 生成每次不同的合成热点和候选数据 | 否，替换为真实业务输入 |
| `application_tools` + `tuner_test_tools.py` | YAML 声明工具，SDK 注册；Python handler 生成并记录随机回执 | 工具业务逻辑按需实现，无需自行重复注册 |
| `preflight()` | 检查配置、Skill 物化和原生 SDK 版本能力 | 可复用公共预检，不必每个角色实现 |
| `show_progress()` | 将 trace 转为开始、工具和结束日志 | 演示辅助，可做成公共展示层 |
| `run()` 中的 SDK 调用 | 配置执行限制，提供任务、目录和工具 | 需要一个调用方，可由统一 Tuner 适配器承担 |
| `verify()` | 检查 5 次调用、父子图、回执、Skill、计算和结果保留 | 本测试专用，生产需自己的交付契约校验 |
| 报告与命令行入口 | 输出 PASS/FAIL、安装入口 Skill、处理参数 | 按入口需求选择，无需每个角色复制 |

下面是一个普通角色的最小宿主形态，前提是角色及所需工具已在 YAML 中配置。
路径由实际调用方提供；这只是接口示例，不会直接启动测试。

```python
from pathlib import Path
from msagent.agent_sdk import AgentSDK

async def invoke_role(config: Path, workspace: Path, run_dir: Path,
                      run_id: str, role_id: str, task: str):
    async with AgentSDK(config_path=config) as sdk:
        result = await sdk.run_role(
            role_id,
            prompt=task,
            workspace=workspace,  # 已存在的工作目录
            run_dir=run_dir,
            run_id=run_id,
            timeout_sec=600,
            max_turns=40,
        )
    if result.status != "completed":
        raise RuntimeError(f"{result.status}: {result.error}")
    return result
```

本测试通过 `fixture_context(source, receipts)` 提供宿主维护的未落盘数据和随机回执，
工具注册完全由 YAML 完成。调用当前 `test-main` 前仍需设置该测试上下文，
否则 handler 会明确报错；现有测试请使用 `run.py` 完整入口。

生产角色如果只依赖内置工具、已配置的外部 MCP 或 YAML 中声明的 Python/command
handler，就不必为它再写一套工具注册代码。若工具需要当前运行的内存状态、资源句柄
或回调，则通过 `tool_registry` / `role_tools` 注入。

## 新角色接入 Tuner 是否只需 YAML

分为两层：SDK 注册和 Tuner 编排接入。

1. **SDK 注册**：准备角色 `agent.md`、Skills 和工具，在 `agent-sdk.yaml` 声明角色。
   已有调用方执行 `run_role("角色名", ...)` 即可启动；其内部子角色由 delegate 自动调度。
2. **Tuner 编排接入**：需要决定何时调用、输入什么、如何分配资源和预算、如何验证
   交付、如何把成功或失败映射回 Tuner 状态。这些不能由 SDK 角色注册自动推导。

可以在 Tuner 中实现通用适配器，统一调用上述接口。适配器具备阶段到角色的映射及
输入输出契约后，兼容契约的新角色可主要靠配置接入。当前测试不表示该适配器已经接通。
当前生产 `tuner_orchestrator` 的角色装配也没有因为测试 YAML 新增角色而自动迁移到 SDK。

已有真实业务示例见 `src/msagent/kernel_agent/launcher.py`：其 `invoke_kernel()`
调用同一个 `run_role`，附加代码用于冻结业务输入、预算、资源清理、交付校验和独立复核。
这些是业务约束，不能简单归为 SDK 启动所需样板代码。

## 如何演示和判断 subagent 确实执行

外层 CC 执行的是一个 Bash/Python 命令，所以不会自动出现它原生的 subagent 卡片。
SDK 子角色是在 Python 宿主创建的会话，通过 MCP delegate 返回，外层 UI 看见的是
Python 标准输出。`ctrl+o` 可展开折叠日志，但实时刷新取决于 CC 对长命令的展示方式。

推荐演示顺序：

1. 展示本页调用图和 `agent-sdk.yaml` 的 subagents 授权关系。
2. 在独立 PowerShell 直接运行 Python，观察 `[start]`、`[tool]`、`[fixture]`、
   `[end]`。`[start]` 包含角色、调用 ID 和父调用 ID；`[end]` 包含状态和 session ID。
3. 结束后展示 `verification.json` 的调用表与全部校验结果，再打开 `report.md`。
4. 如需检查某次调用，打开其 `input.json`、`session.json`、`events.jsonl`、`result.json`。

下面的 PowerShell 命令选取最新运行并打印验收表，不调用模型：

```powershell
$demoRun = Get-ChildItem .\artifacts\tuner-test -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
$demoVerification = Get-Content (Join-Path $demoRun.FullName 'verification.json') -Raw |
    ConvertFrom-Json
$demoVerification | Select-Object passed
$demoVerification.invocations |
    Format-Table role_id, invocation_id, parent_invocation_id, status, session_id -AutoSize
$demoVerification.checks | Where-Object { -not $_.passed } | Format-Table -AutoSize
Get-Content (Join-Path $demoRun.FullName 'report.md')
```

需要看到 5 条已完成的调用记录，且父子关系如下（显示顺序可能不同）：

| 调用 | 父调用 | 结果要求 |
|---|---|---|
| main | 空 | completed |
| analyst | main 的 invocation ID | completed |
| optimizer | main 的 invocation ID | completed |
| reviewer（optimizer scope） | optimizer 的 invocation ID | completed |
| reviewer（main scope） | main 的 invocation ID | completed |

不能只看角色名称或模型声称成功。证据按以下方式互相核对：

| 需要验证的事实 | 对应证据 |
|---|---|
| 调用真的由 SDK 创建 | 每次调用的 `input.json`、唯一 invocation ID 和 parent ID |
| 各自有独立会话 | `session.json` / `result.json` 中 5 个不同的 backend session ID |
| 实际使用 Skill | `events.jsonl` 中原生 `Skill` 的 `tool_request`，不能只读 MD 文件 |
| 实际执行自己的工具 | `application_result` 中对应角色测试数据工具的随机回执与宿主记录一致 |
| 子调用实际返回 | 父事件中的 `delegation_result` 与子 `result.json` 对应 |
| 状态与交付正确 | completed、结果计算、scope、批准状态和父结果中的子 data 均通过校验 |

只有进程退出码为 0 且 `verification.json` 的 `passed=true`，才将本次演示标为 PASS。
执行日志可用于现场观察，完整产物用于复查和验收，不需要只凭 CC 的界面判断。

### 查看 Claude 原生会话历史

本机通过的运行 `20261114-161526-1096a3` 有 5 个独立 JSONL 会话文件，已逐一核对
文件名及内部 sessionId 与 SDK session ID 一致。文件位于：

```text
C:\Users\y30036935\.claude\projects\D--Project-AI-Op-MsAgent-tuner-plugin-msagent-artifacts-tuner-test-20261114-161526-1096a3-workspace\<session_id>.jsonl
```

完整的角色、父角色、session ID、原生历史和 SDK 事件文件映射，已生成在该运行目录的
`SESSION-FILES.md` 中。JSONL 包含消息、工具调用和结果记录，可以直接用编辑器打开。
它是会话历史，不保证等于每轮完整请求上下文或内存快照。父子关系应结合 SDK 的
`parent_invocation_id` 与 `delegation_result` 核对，不能仅根据独立文件判断委派关系。

路径来自本次实际检查，不应假设所有环境的项目目录编码规则相同；以后运行从
`verification.json` 获取 session ID，再到执行用户的 Claude projects 目录定位文件。
原生记录中同次工具调用可能出现在多种记录里，实际次数以 SDK 事件和回执校验为准。
这份通过的记录早于业务 MD 全部改为短名称的修改，不代表修改后已经再次完成真实模型测试。

## 直接运行 Python

可以。`/tuner-test` 是便利入口，直接运行 Python 使用同一套角色、SDK 和校验器。
普通 PowerShell 更方便持续显示进度；外层 CC 不是本测试的必需运行组件，
底层仍会使用 Claude Agent SDK 及其 Claude Code 运行时。

注意认证来源：当前 SDK 使用 `setting_sources=[]`，不会主动读取用户或项目的
`settings.json`。从 CC 的 Bash 工具启动时可继承其环境；新 PowerShell 直接运行 Python
时，如果认证仅在用户 `settings.json` 的 `env` 中，先导入该节到当前进程：

```powershell
# 在 msagent 仓库目录执行。只影响当前 PowerShell 及其后续子进程，不修改配置文件。
$demoSettingsPath = Join-Path $env:USERPROFILE '.claude\settings.json'
$demoSettings = Get-Content -LiteralPath $demoSettingsPath -Raw | ConvertFrom-Json
foreach ($demoEnv in $demoSettings.env.PSObject.Properties) {
    [Environment]::SetEnvironmentVariable($demoEnv.Name, [string]$demoEnv.Value, 'Process')
}
Remove-Variable demoSettings, demoEnv

.\.venv-agent-sdk\Scripts\python.exe examples/tuner-test/run.py --check
.\.venv-agent-sdk\Scripts\python.exe examples/tuner-test/run.py
$LASTEXITCODE
```

不要打印认证值。已在当前进程配置认证或已具备可用原生认证时，无需重复导入。
测试模型由 YAML 显式指定为 `claude-opus-5-5`；以上步骤导入用户配置的环境变量，
不会将其他用户设置（如界面主题或权限规则）加载到 SDK 会话中。
