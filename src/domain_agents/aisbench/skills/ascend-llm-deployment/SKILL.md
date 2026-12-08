---
name: ascend-llm-deployment
description: Deploy and Eval v2 的部署阶段交接与事件处理，检查冻结输入、健康和冒烟证据；支持仅部署保留服务及经授权的开发验收。
---

# Deploy

依赖 deploy-eval-v2 CLI 0.1 与协议 1.0，先执行 `deploy-eval-v2 --version` 核对。共享 CLI 契约随 ascend_llm_cli 包提供；未安装时按 [安装与前置](../ascend-llm-router/references/installation.md) 安装并复验，安装失败才停止报告，不用其他实现替代。执行器已接入，先通过 check-ready 和现场预检；max_retries 是已确认失败且清理核验后允许的最大重试次数；未知结果不重试，不能静默改动参数。按已有授权执行，不绕过 server 门控。

部署前核对 plan_ref 的冻结输入、审阅摘要、绑定和 runtime 版本；首次 expected_version=0。不能覆盖已有任务产物。用唯一 request_id 保存请求文件，恢复时保留原业务内容和幂等键。

目标执行顺序：核验输入 → 主机级资源声明 → 分发与共享存储核验 → 占用检查 → 容器就绪（owned：创建全部容器；existing：只 `docker inspect`，不创建、不启动、不停止、不删除）→ 全部依赖检查 → 模型/代理启动 → 健康 → 冒烟 → 保存部署证据。existing 双机 PD 默认先执行 `model-sync`（`mode=sync`），再进入 `deploy`；`deployment.model_sync.mode=off` 时跳过。`deploy` 在启动服务前只校验 marker 与目标 stat，未就绪即失败。代理门控、完整 KV 参数、挂载与容器基线不能因拆分而丢失。

提交 deploy 使用 `deploy --wait-terminal`；工具返回 RUNNING 时不得写 `PHASE deploy`，只有等到 `deployment.ready` 或失败终态后才记录阶段完成。收到 deployment.ready 后核对 service_id、endpoint、model、ownership、部署摘要、健康/冒烟时间及保留策略。注意 `ownership=owned` 表示服务由本任务管理（可在 release 时处置），existing 容器同样为 owned，**不代表容器由本任务创建**；容器归属以 runtime.mode 与 container.self 为准，报告中两者都应写明。仅事件名不足以证明真实可用；模拟结果必须标为模拟。

失败检查 cleanup_status 和逐资源证据；部分创建的自有资源由 runtime 收尾，Agent 不按容器名称或 PID 猜测归属。existing_container 的失败清场边界写在 draft-review 产物 `review-draft/review-summary.json`（重试副本为 `review-draft-NNN`）的 `authority` 里：`cleanup_scope=task_processes`，`failure_cleanup` 取自 `policy.on_failure`（如 `release_owned`），表示失败清场只覆盖本任务进程和自有资源，不触碰借用容器；报告引用该摘要，不自行推断。结果未知时不重新创建容器。仅部署任务按已授权策略保留并交付释放方式；端到端任务把 service handle 交回路由选择 eval。

仅部署任务在判定/验收结束后的清场，不走 cancel：对 `state=READY` 的保留服务提交 `release`（只停止本任务自有服务，existing 容器本身不改动），核对 `release.completed` 与 `cleanup_status=VERIFIED` 后，用原 task_ref、nonce 执行 `stop-runtime`。`cancel` 保留给 external_eval 会话收尾；清场动作只发生在判定之后，不计入 case 判据，报告里要标明。

## 本阶段参考与交付

发布前读取 [现场验收](references/host-acceptance.md)，启动及身份恢复见 [Python runtime](references/launcher.md)。输入 Schema 使用 `export-contracts` 从当前 CLI 导出；共享请求格式见 ascend-llm-router 的 references/cli-contract.md。本阶段请求体见 [阶段请求](references/requests.md)。

接收冻结输入、runtime 包、control 配置（由 plan 生成并写入交付根 `task_root = deliverables.local_dir/task.id`，其中 `root` 指向节点运行根 `allowed_root/task.id`、`task_root` 指向交付根；不作为独立入口预置）及授权证据；使用前核对 `tasks` 键与 task_ref 一致。依次执行 check-ready、publish-task、start-task、get-status、deploy；保存原 nonce 与摘要。runtime 使用独立 Python 进程，日志在节点运行根 `node_root`，不依赖 systemd。返回 deployment.ready 后交付 service_id、健康/冒烟证据、当前版本及游标。未知启动结果查回执和状态，不重复启动。
