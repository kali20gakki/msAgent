# Tuner SDK 四角色测试

这是可在 Claude Code 中通过 `/tuner-test` 启动的独立场景，不接生产 Tuner。
任务使用随机缩放的合成热点、正确/错误精度候选和随机回执，无需 NPU、模型权重、
AISBench 或外部 MCP。实际执行会调用模型并产生相应费用。

角色与 Skill 职责、完整调用图、最小 SDK 接入示例、Tuner 接入边界和演示步骤，
见 [场景说明与演示指南](SCENARIO.md)。

```text
Claude Code /tuner-test
  → Python run.py
    → AgentSDK.run_role(test-main)
      ├→ test-analyst
      ├→ test-optimizer
      │    └→ test-reviewer  [scope=optimizer]
      └→ test-reviewer       [scope=main]
```

共四种角色、五次独立调用。主角色有 dispatch/summary 两个 skills；其余角色分别有
hotspot/candidate/review skill。调用子角色的步骤位于主角色的 dispatch skill 中；
optimizer 的 candidate skill 进一步调用 reviewer，验证 subagent 继续委派。
analyst/reviewer 的 subagents 为空，是叶子。角色说明见 `roles/*/agent.md`，
注册和授权见 `agent-sdk.yaml`，能力说明见 `skills/*/SKILL.md`。

## 准备与启动

在 **msagent 仓库根目录**执行。**本机开发 SDK 时已在 `.venv-agent-sdk` 中安装
依赖，可直接复用，无需重新安装或升级。** Windows 使用以下 PowerShell 命令；
Linux 将解释器路径换为 `.venv-agent-sdk/bin/python`。

```powershell
.\.venv-agent-sdk\Scripts\python.exe examples/tuner-test/run.py --check
.\.venv-agent-sdk\Scripts\python.exe examples/tuner-test/run.py --install-skill
```

两条命令分别检查配置/skills、安装入口 skill，都不会调用模型。
当前工作目录和 msagent 仓库的入口 skill 已安装且为中文，可直接进入下面的
`/tuner-test` 步骤。裸 `python` 可能指向全局 Python，切换目录不会自动激活虚拟环境；
依赖安装在哪个解释器中，就要使用那个解释器运行。

只有新机器或选定解释器确实缺少依赖时，才执行安装。以下 `python` 表示你选定的
解释器；本机若需补装，请将它替换为上面的虚拟环境解释器路径：

```bash
python -m pip install claude-agent-sdk pyyaml jsonschema mcp python-dotenv
```

| 包 | 用途 |
|---|---|
| `claude-agent-sdk` | 通过 Python 启动 Claude Agent 会话；Windows 发行包包含 CLI 二进制，因此下载较大 |
| `pyyaml` | 解析角色 YAML 配置和 Skill 元数据 |
| `jsonschema` | 校验配置和工具参数 |
| `mcp` | 将应用工具和委派接口暴露给 Agent |
| `python-dotenv` | 加载 `.env` 中的模型和认证配置 |

安装不是每次运行的前置步骤。`Requirement already satisfied` 表示该依赖已存在。
需要 Python >=3.11 以及支持 skills/plugins/output_format 等选项的 Claude Agent SDK。
本机虚拟环境已验证版本为 0.2.180，无需为了本测试下载更新版本；
其他版本以启动器的运行时检查为准。

然后在本仓库根目录启动或重新打开 Claude Code，执行：

```text
/tuner-test
```

入口安装在 `.claude/skills/tuner-test/SKILL.md`，源文件保存在
`entry/tuner-test/SKILL.md`，可随仓库提交。`.claude` 被现有 gitignore 忽略；
换机器后重新执行安装命令。安装器不覆盖内容不同的同名文件。
如果 CC 从上一级 tuner-plugin 目录启动，安装到该目录：

```bash
.venv-agent-sdk/Scripts/python.exe examples/tuner-test/run.py --install-skill --project-root ..
```

也可以直接执行 Python 入口，执行的是同一条 SDK 链：

```bash
.venv-agent-sdk/Scripts/python.exe examples/tuner-test/run.py
.venv-agent-sdk/Scripts/python.exe examples/tuner-test/run.py --timeout 900 --max-turns 60 --concurrency 1
```

`--max-turns` 是每次原生模型调用的上限，子调用继承；`max_calls=5`、
`max_depth=2` 和父调用整体墙钟超时分别限制调用总数、委派深度和时间。
默认单并发也应完成 main→optimizer→reviewer，因为现有 SDK 等待子调用时归还名额。

## 模型和认证

本测试在 `agent-sdk.yaml` 的 `backends.claude.model` 中显式设置
`claude-opus-5-5`，与当前用户 `~/.claude/settings.json` 中的
`env.ANTHROPIC_MODEL` 一致，主角色和全部子角色统一使用该模型。
这是当前配置值的同步；以后更换模型时，需要同步修改此 YAML。
此显式模型配置优先于 `CLAUDE_MODEL` 环境变量和 `.env` 中的模型设置。
需要网关时，在 `examples/tuner-test/.env` 中填写真实配置（此文件被忽略），例如：

```dotenv
ANTHROPIC_API_KEY=your-key
ANTHROPIC_BASE_URL=https://your-compatible-endpoint
```

已有原生认证可以直接尝试，不需要为了测试抄出 token。导出的进程环境优先于 `.env`。
外层 Claude 会话有认证，不代表另一个用户/容器/解释器自动具备认证。
直接从 PowerShell 启动 Python 时，SDK 不会主动读取用户 `settings.json`；
若认证只配在该文件的 `env` 中，先按 [独立运行步骤](SCENARIO.md#直接运行-python)
将其导入当前 PowerShell 进程，再启动测试。
示例仅在角色子进程中清空 CLAUDECODE，以允许本测试从 CC 内启动独立 SDK 会话；
不修改宿主全局环境。内部会话使用独立配置、显式工具和 settings_sources=[]。

## 如何判定成功

默认输出目录：`artifacts/tuner-test/<时间戳-随机ID>/`。

- `report.md`：逐项 PASS/FAIL。
- `verification.json`：机器判定与五次调用的角色、父调用、session 和状态。
- `main-result.json`：主角色输出。
- `fixture.json`、`receipts.json`：本次合成输入和真实工具回执，模型完成前不写盘。
- `agent-sdk/invocations/<hash>/`：每次调用的 input/session/result、events.jsonl 和 skill 插件副本。

验收要求五次调用均完成，父子图准确、一个共享 native session 和四个不同的 native agent ID，
主角色实际调用 Skill、子角色按 AgentDefinition 原生预加载所选 Skill；每个角色确实调用
YAML 注册的本角色测试数据工具、返回自己的随机回执；正确排除
精度失败候选、收益计算正确，并且父输出保留子角色原始 data。
只读 Skill 文件不算原生 Skill 调用；预加载记录与实际 Skill 工具调用分别记录。
只有主角色声称“子任务成功”也不算通过。

Python 会打印开始/工具/结束进度；CC 是否逐条刷新 Bash 输出取决于它的显示方式。
内部使用 CC 原生 Agent；外层终端是否显示其子代理面板取决于宿主 UI。完整消息写在 trace。

## subagent 能否继续调用 subagent

可以：子角色已注册、父角色 subagents 显式授权、引用图无环且深度/次数/时间预算允许时，
Claude 原生 Agent 在自己的上下文中继续调用下一层 Agent。
本场景以 optimizer→reviewer 的真实调用记录验证它。
本例深度为 2。原生并发上限至少为 2，因为等待子任务的 optimizer 也计入活跃代理数。

## 本地验证范围

`tests/ut/agent_sdk/test_tuner_scenario.py` 用替代后端走实际配置、工具绑定和 SDK
委派/回账链，并测试缺嵌套调用或缺 Skill 事件不能误判 PASS。
这些离线测试不会认证、调用模型或证明真实模型一定遵循提示词。
`--check` 同样只做本地预检；真实端到端结果以你执行后的 verification.json 为准。
