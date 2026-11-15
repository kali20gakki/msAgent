# 原生 Agent 重构验证

代码位于独立副本 `msagent-native`，分支 `refactor/native-claude-agents`。
原 `msagent` 的 `tuner-agent-sdk` 分支及未提交修改未改动。新副本先用
`1e8fdbd`、`9c6fa92` 保存原有本地修改，之后的提交包含本次重构。

## 行为变化

- 普通 Claude 子角色编译为 AgentDefinition，由原生 Agent 启动，支持嵌套。
- 不同后端环境或独立角色时限的任务继续使用独立委派。当前只有 Claude 后端。
- 角色 MD/Skill 使用 YAML 注册名；运行时名称、输出协议留在适配器。
- 子角色使用各自的工具权限、Skill 选择和应用 MCP 命名空间。工具执行通过
  hook 生成的一次性标识归属到实际 invocation，命令日志也按 invocation 隔离。
- 原生调用图、深度与共享调用次数由 hook 检查；原生后台、fork 和子角色 resume 未开放。
- 子代理共享主 session ID，使用独立 native_agent_id；Skill 原生预加载与 Skill 工具调用分开记录。
- 原生最终报告由适配器解析，无法解析会记录失败。领域验收仍由父角色或宿主负责。

## 验证结果

环境：Windows、Python 3.13.9、claude-agent-sdk 0.2.180、Claude Code 2.1.322。
复用原仓 `.venv-agent-sdk`；执行时 PYTHONPATH 指向新副本 src。
pytest 禁用自动插件加载，显式启用 pytest_asyncio.plugin。

| 验证 | 结果 |
|---|---|
| SDK 单测 | 113 passed，包含取消/超时后的子代理记录、权限、Skill、调用图、预算和独立任务桥接 |
| kernel role 回归 | 104 passed、1 skipped、601 subtests passed |
| 真实 tuner-test | 39/39 校验通过，5 次角色执行、4 次原生 Agent 调用 |
| 本次修改 Python 文件 ruff | 通过 |
| 全仓测试，排除 tests/whl_validator | 3708 passed、22 failed、8 skipped；执行时为新增取消测试前版本 |

真实模型证据：`artifacts/tuner-test/native-05/report.md` 和 `verification.json`。
验证了 main→analyst、main→optimizer→reviewer、main→reviewer；一个共享 session、
四个唯一子代理 ID、五个独立工具回执、候选正确性和计算、父结果保留子结果镜像。
这是合成场景，不包含 NPU 性能测试。

全仓失败已与 `9c6fa92` 的独立基线副本对照：19 项在基线复现（旧协调器 6 项、
其他 UT 13 项）；另外 3 项 kernel CLI/工作流 CLI 测试在补齐子进程 PYTHONPATH 后通过。
基线日志保留在 `msagent-native-baseline/artifacts/baseline-*.log`。
新副本完整测试日志为 `artifacts/full-regression.log`。

Windows tempfile 会产生长短路径差异，kernel 验证使用仓库内 TEMP/TMP。
超时测试曾出现日志文件短暂占用，单独复测以及随后完整专项回归通过。
全仓测试不是全绿，不能将其表述为全仓验收通过。

## kernel 与使用边界

kernel 的 YAML、18 个 Skill、领域 I/O、launcher、正式 Tuner 编排均未修改。
kernel 没有 subagents，继续走单角色调用；本次没有进行真实 NPU/kernel 优化任务。

tuner-test 更新了会话和 Skill 验收语义。业务职责保持原样，仅移除了原文中绑定
旧 SDK 返回信封、独立会话和非原生实现的描述。

原生运行时会把等待中的父代理计入活跃上限，因此原生活跃代理上限为
max(max_concurrency, max_depth)，与独立 SDK 会话并发不是相同计数。
同名角色并发启动需等待前一次启动事件到达，以避免当前 CLI 缺失 spawn ID 时归属歧义。
