# Kernel 最终结果返回后不退出排查记录

排查环境：控制端 `179.165.1.2`，容器 `yk-tuner`，代码 `/workspace/msagent-optix/src`，实验 `/workspace/msagent-optix-exp/runs/pd-mn-1`。Claude Agent SDK `0.2.184`，bundled CLI `2.1.327`。时间均为 UTC。

## 证据

上次 Kernel 会话 `3f70f14e-7bff-47f8-906b-47a71e6c1995`，SDK trace `agent-sdk/invocations/8d051020f407846dc8f6db20/events.jsonl`：

- `2026-11-20 05:02:50.321808`：主角色返回 `ResultMessage(subtype=success, is_error=false)`，携带 `text/data_json` 外壳。领域结果为 `exhausted`，SDK success 不表示调优取得收益。
- 后台 Bash `b2oehzzd3` 从 `04:49:28` 起轮询另一个任务 `brp66yxsi.output` 中的 `final=|EXIT=`，没有超时。
- 原始服务启动任务 `brp66yxsi` 在 `04:51:23` 已成功结束。其输出为 `state ready`、prefill/decode/router running 以及 `[exited with code 0]`。`EXIT=` 被启动命令重定向到了 `evidence/workflow/restore-original-start.log`，不在轮询文件中，导致轮询无法满足条件。
- `05:16:23.907592`：人工终止后才收到该后台等待任务 stopped/killed。CLI 随后退出 143，适配器记录 backend_error；Kernel 将已有结果文件改名为 `.rejected-*`。这一改名不能作为业务 schema 校验失败的证据。

成功结果到人工终止相隔约 13 分 34 秒。原适配器只遍历 `cc.query()` 至 EOF，没有在有效的主角色最终结果处主动结束并断开连接。后台轮询、CLI/SDK 消息流未结束和框架等待 EOF 共同构成了本次故障链。现有证据不能单独证明 SDK/CLI 内部的具体缺陷或关联到已知上游 issue。

## 修复与验证

改用公开的 `ClaudeSDKClient` 显式管理连接，在同一异步任务内连接、发送、消费消息和断开。主角色成功结果包含有效最终外壳时结束消费，由 SDK 执行关闭和子进程回收。子角色消息及无结构化结果的中间 success 不触发结束；非法结果、后端错误和断开异常仍失败。领域产物仍走原有验收。执行约定增加有限轮询超时及最终输出前后台 shell 收尾要求。trace 增加 completion/shutdown 阶段。

验证结果：SDK 测试 126 passed；Kernel 与 Tuner SDK 入口测试 162 passed、14 skipped、601 subtests passed。新增回归覆盖成功后消息流不关闭、中间轮次、子角色结果、非法最终输出、后端失败、断开失败；原有取消和超时测试通过。本地没有安装 ruff，未执行 lint。

在远程实际 SDK 0.2.184 上，通过临时模拟 CLI（返回成功后持续存活，收到 stdin EOF 也不退出）进行隔离对比，不调用模型或硬件服务。旧适配器达到测试超时才收尾；修复版约 5.06 秒成功返回。两次测试均核验模拟 CLI 已回收。该测试验证适配器收尾能力，不等价于真实 CLI 故障的完整复现。

## 部署范围

`2026-11-20 06:19:18` 仅更新控制端容器的 `src/domain_agents/common/agent_sdk/claude.py`；原文件备份为 `/workspace/msagent-optix/.hotfix-backups/kernel-sdk-shutdown-20261120T061918Z/claude.py`。更新前校验原文件哈希，编译新源码后原子替换，随后新 Python 进程导入验证成功。新文件 SHA256 为 `7492349f5e842a201629cead667e96aa97e5055024e2f8eec88a91760dc9c070`。

没有重启或终止续跑进程，没有修改实验状态、结果或 checkpoint。当前已加载旧模块的进程继续使用旧代码；后续新启动的角色进程使用修复。核验时控制端 PID 110307、Kernel PID 110370 保持不变，当前 trace `29ed40186d7f152ed4f09c94` 在 `06:20:00` 仍有任务启动事件，未出现最终 ResultMessage。没有部署到 1.3，也没有完成真实模型会话在补丁后的端到端验收。
