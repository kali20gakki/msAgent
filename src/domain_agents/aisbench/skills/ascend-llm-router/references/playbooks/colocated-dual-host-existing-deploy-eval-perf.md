# 双机混部 + 借用容器 + 性能评测

适用：`action=deploy_and_eval`、`topology=colocated`、`runtime=existing_container`、`eval_mode=perf`。**一个 `mixed` 实例跨两台节点做跨机 TP**，控制节点（`self`）是 TP leader（`node-rank 0`），对端节点是 headless worker（`node-rank 1`）；测试端在控制节点容器内本地执行。
示例：[colocated-dual-host-existing-deploy-eval-perf.json](../examples/colocated-dual-host-existing-deploy-eval-perf.json)

## 读什么

1. 本文件与示例。
2. [contract.md](../top-input/contract.md) 的 `task`、`nodes`、`deployment`、`evaluation`、`action 与拓扑约束`、`容器模式`。
3. [derivation.md](../top-input/derivation.md) 全部（尤其 tester 同机缺省、端口分配）。
4. [validation.md](../top-input/validation.md) 全部通用项。
5. 阶段技能：`ascend-llm-plan/SKILL.md` → `ascend-llm-deployment/SKILL.md` →（`deployment.ready` 后）`ascend-llm-eval/SKILL.md` →（`on_idle=release_owned`）`ascend-llm-release/SKILL.md`。

## 本场景必填

| 位置 | 值 |
| --- | --- |
| `task.action` / `task.eval_mode` | `deploy_and_eval` / `perf` |
| `task.on_idle` / `task.control_node` | `release_owned` 或 `keep_service`；控制节点即 TP leader |
| `nodes.<id>.container` / `container_work_root` | 两侧借用容器的 ID、镜像摘要与容器内可写根 |
| `nodes.<control>.container.self` | `true`（恰好一个 state；对端不写 `self`） |
| `nodes.<id>.network` / `model_paths` / `authorization` | **两侧都必填** |
| `envs.cli_runtime.python` / `envs.aisbench_env.python` | 控制节点 worker 用 `cli_runtime`；部署、serving、tester、preflight 用 `aisbench_env` |
| `deployment.instances` | **1 个 `mixed`**，写 `nodes: [{node, devices}, ...]`（数组顺序即 `node-rank`，0 为 leader），`ports` 含 `http` + `master`（TP rendezvous） |
| `deployment.instances[].args` | 不得写 `tensor-parallel-size`/`host`/`port`/`served-model-name`/`nnodes`/`node-rank`/`master-*`（均由结构派生） |
| `deployment.model_sync` | 默认 `auto`：`start-task` 后从控制节点把 `model_paths` 同步到对端；`{mode:"off"}` 关闭 |
| `evaluation.tester` | 在控制节点容器内（与 `self` 节点同容器）；`host`、`work_root`、`model_path`、`machine_id`、`container`、`container_work_root`、`datasets.synthetic` 必填 |

网络取证：两侧容器内都可能没有 `ip`/`ss`。用 `hostname -I` 与 `ls /sys/class/net` 列出地址和接口，`network.ip` 取与派单 `host` 同一张网卡的地址；两侧 IP 必须不同且互通（`master-addr` 使用控制节点 IP）。
TP 约束：两台节点设备数必须相同，且 `tensor-parallel-size` 等于两侧设备总数；仅支持 `data-parallel-size=1`。

## 步骤

1. 校验：本表 + [validation.md](../top-input/validation.md)。
2. 组装 plan/bindings：实例 `placement.nodes` 按 control→peer 顺序（rank 0/1）；编译期每个节点生成一个 `group` 和一条 `vllm serve`（`--nnodes/--node-rank/--master-addr/--master-port/--distributed-executor-backend mp`）；仅 leader 暴露 HTTP 健康/端点。
3. 准备链：`package-runtime` → `draft-review` → `freeze-inputs` → `check-ready` → `publish-task` → `start-task`。
4. `model-sync`（默认 `mode=sync`）；`deploy`；收到 `deployment.ready` 并核对 leader 健康/冒烟后再读 eval 技能。
5. `eval`；等待 `evaluation.completed`，按 `on_idle` 决定 release 或保留。

## 证据

- 部署：两侧 `deployment.ready`（leader 端健康 URL）、两节点 env/device 选择、跨机 TP 启动日志、冒烟响应。
- 评测：`evaluation.completed`、吞吐与延迟原始结果、窗口有效性说明。
- 同步：`task_root/evidence/model-sync/`（源=control，目标=对端）。

## 常见错误

- 把对端节点也写成 `self`，或 leader 不是控制节点。
- `endpoint.instance` 未指向 mixed 实例，或 `endpoint.port` 写成 `master` 端口。
- 两侧设备数不同却直接写全局 TP。
- 把 plan 的端口跨度宽度当成真实端口。
- 在 `deploy` 后未核验 `deployment.ready` 就直接 `eval`。
