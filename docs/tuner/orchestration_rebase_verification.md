# tuner-orchestration rebase 验证

本地分支 `refactor/native-claude-agents` 已基于远程
`gitcode/tuner-orchestration` 的 `b4af04d` 重放本地提交。共同祖先为
`169f103`。本次未推送远程。

## 合并范围

- 保留远程 tuner-only 精简、外部 leased kernel / domain 执行、现场失败解除后重试、
  端口检查豁免、后台运行自举与日志修复、任务历史时间线、主会话轮次预算和终端高度适配。
- 保留本地原生 Claude 子角色、角色工具与 skill 隔离、调用链 trace、角色自身 description、
  subagents 名称列表、遗漏 builtin 时使用 CC 默认工具集，以及旧配置兼容。
- 合并看板的角色树、重试调用选择、完整输出与远程轮次计数、活动去重和高度预算。
  实时面板过长时明确提示省略行数，静态渲染保留完整回答。
- 保留 follow 的目录校验、真实退出码、最终刷新和日志隔离；补充 UTF-8 子进程日志编码。
- kernel 结果仍须 collect 成功后才交给阶段判定；世界检查保留注入执行器和 leased 豁免。
- 未恢复远程已删除的旧工作台和内置 kernel。`examples/tuner-test` 及专用演示代码保持移除。
  role state.json 仍仅为设计文档，未实现。

## 验证结果

环境：Windows，Python 3.13，使用已有 `.venv-agent-sdk`。
pytest 禁止自动加载第三方插件，显式加载 pytest-asyncio；子进程 PYTHONPATH 指向
本仓库，MSAGENT_HOME 使用临时目录，pytest 临时目录位于 Git 仓库之外。

| 验证面 | 结果 |
|---|---|
| SDK / kernel / 编排器最终整套回归 | 1311 passed，6 skipped，600 subtests passed |
| 全量 tests（排除 whl_validator） | 1683 passed，9 failed，7 skipped，600 subtests passed |
| 真实 CC SDK 请求 | 18 项检查全部通过，1 个 CC 会话内主角色 + 3 个子角色 |
| wheel 实际构建 | 成功生成 mindstudio_agent-26.1.2-py3-none-any.whl |
| wheel 解包后独立导入与 CLI 启动 | 8 项检查全部通过 |
| 合并模块运行错误静态检查 | Ruff E9/F63/F7/F82 通过 |
| Git 差异空白检查 | git diff --check 通过 |

真实 CC 验证使用现有网关提供的 `deepseek-v4.1-flash-1017-claude`，实际拉起
claude-agent-sdk / CC；不是 Anthropic 原生模型验证。验证默认 Read/Write/Bash、
只读角色、空 builtin 角色、应用工具隔离、角色返回值与共享会话。

wheel 验证包括 native_agents、外部 kernel、monitor 模块存在，演示与旧工作台模块不存在，
并从解包目录运行 tuner help、kernel help、code-id 源码标记断言。
构建环境缺少可选 cannbot-skills 外部知识目录，构建器按原有行为警告并跳过。

## 全量套件剩余失败

以下相关源码和测试均与远程 b4af04d 完全一致，未因本次 rebase 改动：

- storage_layout 的 3 项路径文案断言：Windows 反斜杠与原有 `/skills` 拼接不同。
- storage_layout 的符号链接用例：Windows 当前用户缺少创建链接权限。
- packaging 的 3 项用例：夹具给已安装 Hatchling 的只读 `root` 属性赋值。
- tuner-workflow-controller 的 1 项 CLI 输出比较：Windows 子进程编码与解码不一致。

上述 8 项均在导出的远程原版执行中复现。全量测试另出现 1 项
storage_layout 并发初始化的 Windows PermissionError；该文件和用例与原版一致，
原版对照中未稳定复现，作为现有并发风险保留记录，不能称全量测试全绿。
远程代码快照位于当前仓库内，原版全量对照另有 3 项仓库卫生用例因缺少独立 Git
索引而失败，这些快照环境失败不计为产品回归。

whl_validator 依赖独立的 validator_core / 连接配置，本轮未执行。
未在 Ascend NPU 上执行真实服务部署、性能或精度评测。

## 本地证据与备份

忽略目录 `artifacts/` 保存测试日志和真实请求 trace：

- `rebase-focus-isolated.log`：最终集成回归。
- `rebase-current-isolated.log`：全量测试。
- `rebase-baseline-isolated.log`：远程原版对照。
- `rebase-sdk-live/report.json`：真实 CC SDK 检查结果。
- `rebase-package-report.json`：安装包检查结果。

rebase 前的引用保留在
`codex/backup-before-orchestration-rebase-20261117` 和
`codex/snapshot-before-orchestration-rebase-20261117`，后者包含 rebase 前未提交改动的
快照提交 `bfe0f0a`，便于完整恢复与比对。
