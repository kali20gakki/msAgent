---
name: tuner-test
description: 运行本仓库的四角色合成 Agent SDK 集成测试，检查实际委派和 Skill 调用证据。
---

用户请求 `/tuner-test` 时执行本 skill。它启动 Python 测试宿主，由宿主调用
SDK 主角色和三个子角色，其中包含一次嵌套子调用。
模型调用使用执行用户的 Claude 运行时认证。

在当前工作目录或其 `msagent` 子目录中定位包含 `examples/tuner-test/run.py`
的仓库。选择能够导入 `claude_agent_sdk`、`mcp`、`jsonschema`、`yaml` 和
`dotenv` 的 Python 解释器。如果存在，Windows 优先使用仓库内的
`.venv-agent-sdk/Scripts/python.exe`，Linux 优先使用
`.venv-agent-sdk/bin/python`；否则使用当前激活的 Python 环境。
执行命令时使用带引号的绝对路径。以下 `PYTHON` 表示选定的解释器。

1. 执行 `PYTHON examples/tuner-test/run.py --check`。
   这一步只检查本地配置和 Skill 资源，不代表模型执行通过。
2. 执行 `PYTHON examples/tuner-test/run.py`，允许最多 10 分钟。
   如果用户明确指定了 `--timeout`、`--max-turns`、`--concurrency` 或
   `--output`，则传入对应参数。默认并发数为 1，也用于检查嵌套委派是否发生
   并发名额死锁。不得启动 Claude Code 原生子代理模拟此流程、修改测试角色，
   或自行代填它们的回答。
3. 如果 shell 工具将命令放到后台，持续读取该进程输出直到结束。
   `[start]`、`[tool]`、`[fixture]` 和 `[end]` 是 Python 宿主打印的进度摘要，
   不会创建 Claude Code 原生子代理面板。已有运行尚未结束时，不重复启动。
4. 读取输出路径中的 `report.md` 和 `verification.json`。
   只有 `verification.json` 中 `passed=true` 且进程退出码为 0 时，才能报告
   PASS。展示每次调用的角色、父调用和完成状态，包括优化角色发起的嵌套复核。
   提供报告和 trace 的绝对路径链接。

退出码 1 表示证据验收失败；退出码 2 表示环境准备或运行时失败。
检查对应调用的 input / result / events 文件定位原因，如实说明失败项。
不要自动安装依赖、修改凭证或重新发起模型调用；给出具体缺失依赖或运行错误。
本场景使用合成测试数据，不测量 NPU 或真实整网性能，也不运行生产 Tuner 编排器。
