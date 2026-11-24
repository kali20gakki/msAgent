# deploy-eval-v2 问题单（接入方真机实测反馈）

- 版本：`deploy-eval-v2 0.1.0a16+local.devicemap1; protocol 1.0`（随 msagent `src/domain_agents/aisbench/` 原样引入，引入提交 098b7cf）
- 发现时间：2026-11-22
- 环境：两台 910B4 机器，借用容器 `pd-existing-a` / `pd-existing-b`（镜像 `sha256:bd312fe62114…`），
  existing 模式、控制端在容器内（`container.self=true`），单机混部 `deploy_only`，Qwen3-0.6B，卡 3
- 下文证据路径都在容器 `pd-existing-a` 内；代码行号对应上述版本

| # | 标题 | 严重度 | 影响 |
| --- | --- | --- | --- |
| 1 | self 容器要求容器内 `/etc/machine-id` 有效，但常见镜像里它是空文件，文档未说明如何准备 | 中 | existing+self 模式在默认容器上无法通过 check-ready / 执行器身份校验 |
| 2 | ~~self 容器部署前硬依赖容器内 `npu-smi`~~ **已改判：非工具缺陷**（实验容器漏挂 `npu-smi`）；保留两条低优先级改进建议 | 低（建议） | 正常挂载 `npu-smi` 的容器不受影响；缺失时报错 `SSH_UNAVAILABLE` 会误导排查 |
| 3 | `cancel_idle` 在「未建服务即失败」的任务上发出不合 schema 的事件，cancel 线程崩溃，任务永久卡死、claim 无法释放 | 高 | 任何建服务前失败的部署都无法按协议收尾；资源 claim 残留，阻塞后续任务，只能人工删锁 |
| 4 | existing 模式无法表达「物理卡号 → 容器逻辑号」：同一个 `devices` 既喂 `npu-smi`（物理号）又喂 `ASCEND_RT_VISIBLE_DEVICES`（逻辑号） | 高 | 只挂部分卡的非特权借用容器上，卡号非 0 时无论 `devices` 填什么都无法部署 |
| 5 | 服务进程启动即退出时，runtime 不感知，直到 `startup_timeout_seconds` 才判失败 | 低 | 失败要等满启动超时（本次 1800s）才可见，浪费卡时、延误排障 |
| 6 | 控制端在容器内时，`eval_only` 的 tester 按契约写 `container` 就被强制走 `docker exec`，容器内无 docker 必然失败 | 高 | 「在借用容器里派单评测已有服务」这一形态无法按契约执行 |
| 7 | runtime 控制 socket 固定在 `<任务根>/.runtime/control.sock`，任务根稍深就超过 Linux `sun_path` 107 字节上限；又不允许用软链接缩短 | 中 | 任务根只能放在很浅的真实目录下，深层工作区（如编排器 run 目录）直接 `start-task` 崩溃 |
| 8 | `steady_state=true` 时 CLI 自行重算的稳态窗口与 AISBench 3.1.x summary 的 stable 时长不一致，读数恒判 `SUMMARY_TIMING_MISMATCH` | 中 | 稳态口径的 perf 读数全部 UNVERIFIED，只能退回 total 口径 |

---

## 问题 1：容器内 `/etc/machine-id` 为空时 self 模式无路可走

### 现象
两个借用容器的 `/etc/machine-id` 都是 0 字节（`-rw-r--r-- 1 root root 0 Nov 20 09:34 /etc/machine-id`）。
这是 Docker 容器的常见状态：镜像构建时按惯例留空文件，由 systemd 首次启动时填充，而容器不跑 systemd，所以一直为空。

### 代码行为
machine-id 被当作「当前在哪台机器上执行」的身份，多处硬性比对，读不到合法 32 位十六进制即失败，没有替代来源：

- `executor_factory.py:18-25` `local_machine_id()`：只读 `/etc/machine-id`，不合法即 `INVALID_INPUT: machine identity unavailable`
- `executor_factory.py:59`：以 binding 的 `machine_id` 与本机值相等来判定哪个节点在本地执行
- `readiness.py:72-73`：`NODE_MACHINE_ID_REQUIRED`、`NODE_MACHINE_IDS_MUST_BE_DISTINCT`
- `readiness.py:92`：self 节点 `SELF_MACHINE_ID_MISMATCH`
- `tester_worker.py:43`、`node_worker.py:57`：执行端再次比对

### 文档现状
- `skills/ascend-llm-router/references/top-input/validation.md` 第 24 条：「容器内读不到合法 32 位值时停止回报，不用宿主值代替」
- `skills/ascend-llm-deployment/references/host-acceptance.md:28`：验收项列了 `/etc/machine-id`
- `skills/ascend-llm-router/references/installation.md`：**未提及**

文档只规定了「停止回报」，没有说明操作者应如何为容器准备 machine-id。按文档执行，默认容器上的 existing+self 流程在派单前就会被拦下，且没有给出补救路径。

### 复现
1. 用 `/etc/machine-id` 为空的镜像起容器，控制端在容器内。
2. 按 `colocated-existing-deploy-only` 场景组装 top_input；`bindings.nodes.<n>.machine_id` 无值可填（容器内读出为空）。
3. `check-ready` 报 `NODE_MACHINE_ID_REQUIRED`；若填宿主值则 `SELF_MACHINE_ID_MISMATCH`。

### 规避（本次采用，经操作者同意）
在每个容器内写入随机 32 位十六进制值：
`python3 -c "import uuid;print(uuid.uuid4().hex)" > /etc/machine-id`（等价于 `systemd-machine-id-setup`）。
两个容器得到不同的值，满足互异性要求；容器重建后需重写，并同步更新派单事实。

### 建议
二选一或都做：
- 在 `installation.md` / `host-acceptance.md` 增加「为借用容器准备 machine-id」的明确步骤，并说明 PD 双容器必须互异、容器重建后需重写。
- 或在 `/etc/machine-id` 为空时，由 CLI 在 `guard_root` 下生成并持久化一个节点身份文件，作为 self 容器的身份来源（仍保持互异、稳定）。

---

## 问题 2（已改判）：实验容器漏挂 `npu-smi`；保留报错文案与前置条件文档两条改进建议

> **2026-11-23 改判**：aisbench 团队反馈本条不是工具缺陷，正常配置的容器都挂载 `npu-smi`。接入方核实后同意：
> - 同两台机器上的其他容器（A 机 `zrt`，B 机 `pjx-tuner`、`cqs`）均挂载 `/usr/local/sbin/npu-smi`，这是 Ascend 容器的常规配置；本次实验用的 `pd-existing-a/b` 创建时只挂了 `/usr/local/Ascend/driver` 与 `/usr/local/dcmi`，属于非标准环境。
> - 工具中只有 self 容器模式（`self_container_node.py`）在容器内执行 `npu-smi`，其余模式在宿主侧操作；容器配置正常时不会触发。
> - 本条由「缺陷」降为「低优先级改进建议」：下文「问题点」第 1、2 条（前置条件文档、报错文案）作为可选改进保留；第 3 条（claim 早于探测）的后果实际由问题 3 造成，已在问题 3 中跟踪。下文原始记录保留供参考。


### 现象
`deploy` 在 `create` 阶段失败，`operation.failed`（`error_code=DEPLOYMENT_FAILED, phase=create, cleanup_status=UNVERIFIED`），
诊断尾部：

```text
FileNotFoundError: [Errno 2] No such file or directory: 'npu-smi'
...
deploy_eval_v2.protocol.ProtocolError: SSH_UNAVAILABLE: system manager executable unavailable
```

容器创建时只挂载了 `/usr/local/Ascend/driver` 与 `/usr/local/dcmi`，没有挂载宿主的 `/usr/local/sbin/npu-smi`。

### 代码行为
- `self_container_node.py:47-60` `create()`：先 `guard.claim(resources)`（`:52`），再对每张卡调用 `_npu_probe`
- `self_container_node.py:92-110` `_npu_probe()`：只用 `npu-smi info -t proc-mem -i <dev>` 判卡占用，没有其他回退
- `process_io.py:22-25`：任何可执行文件启动失败（`OSError`）一律转成 `SSH_UNAVAILABLE: system manager executable unavailable`

### 问题点
1. 前置条件缺失：self 容器必须能执行 `npu-smi`，但 `installation.md` / `host-acceptance.md` 没有列出；只有 playbook 的「证据」一节提到收集 `npu-smi info`。
2. 报错误导：在 self（本地、无 SSH）路径上报 `SSH_UNAVAILABLE`，排查方向被引向 SSH。
3. 与问题 3 叠加：claim 发生在探测之前，探测失败后 claim 仍被持有，而收尾又被问题 3 卡住。

### 复现
容器内无 `npu-smi`，其余输入合法，按 `colocated-existing-deploy-only` 执行准备链（全部通过）后提交 `deploy`。

### 证据
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/deploy-original-r0/task.jsonl`（`stage-result.error.log` 诊断记录）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/deploy-original-r0/results/2c065e12167e4d1eb5cf79bb0c808328/stage-result.json`
- `/workspace/kernel-tier2/evidence/workflow/aisbench/deliverables/deploy-original-r0/evidence/cli/009-deploy-deploy-001.stdout`

### 规避（本次采用，经操作者同意）
`docker cp /usr/local/sbin/npu-smi pd-existing-a:/usr/local/sbin/npu-smi`；容器内 `npu-smi info -t proc-mem -i 3` 正常返回。

### 建议
- 在 `installation.md` / `host-acceptance.md` 的 self 容器前置条件中加入「容器内可执行 `npu-smi`（通常挂载宿主 `/usr/local/sbin/npu-smi`）」，并在 `check-ready` 中提前校验。
- `process_io.bounded_command` 按实际可执行文件给出错误码，例如 `EXECUTABLE_UNAVAILABLE: npu-smi`，不要统一报 `SSH_UNAVAILABLE`。
- 考虑把探测放在 claim 之前，或探测失败时显式释放刚取得的 claim。

---

## 问题 3：`cancel_idle` 生成的事件不合 schema，任务卡死、claim 无法释放（高）

### 现象
对问题 2 中失败的任务（`RECOVERY_REQUIRED`，`service_id=null`）按 eval/release 技能的收尾规则提交
`cancel(scope=task)`：

- 命令被接纳（`command.accepted`，`idle_cancel=true`），但此后不再产生任何事件；`wait-event` 连续 20 次 `WAIT_TIMEOUT`（600s）。
- `get-status` 持续显示 `task_state=RECOVERY_REQUIRED`，`operation_id` 一直为该 cancel 操作。
- `stop-runtime`（原 nonce）被拒：`RESOURCE_BUSY: release or cancel and verify resources before stopping runtime`。
- runtime 进程无法退出；guard 里 `npu:3`、`tcp:18200`、`tcp:64023` 三条 claim 与一条 `create` 命令记录（`status=ACCEPTED`）残留，后续任务无法再申请这张卡。

runtime 诊断：

```text
Exception in thread Thread-12 (_cancel_idle):
  File ".../deploy_eval_v2/task_runtime.py", line 225, in _cancel_idle
    self._emit(kind,operation,status,data)
  File ".../deploy_eval_v2/event_journal.py", line 96, in append
    validate_event(event)
  File ".../deploy_eval_v2/wire_contracts.py", line 20, in validate_event
    raise ProtocolError('INVALID_INPUT: event schema')
```

### 根因
`owned_executor.py:198-224` `cancel_idle()` 在「没有 `service.json`（从未建出服务）」分支逐节点调用 `release_unstarted` 核验资源，
任一节点未核验即返回 `operation.failed`，data 为 `{cleanup_status, claims_released, resources}`：

- `schemas/event.schema.json` 中 `operation.failed` 必填 `phase`、`error_code`、`evidence_ref`、`cleanup_status`。
- `task_runtime.py:138-148` `_emit()` 会为 `operation.failed`/`operation.cancelled` 自动补 `evidence_ref`（写出 `results/terminal/<op>.json`），并为 `operation.failed` 补 `phase`；**唯独不补 `error_code`**。`cancel_idle` 的失败分支只把 `error_code` 放在 `resources.<node>` 里，顶层没有，因此过不了 schema。
- 本次现场：容器内当时没有 `npu-smi`（问题 2），资源无占用的核验只能是 UNVERIFIED，于是落入该失败分支。核验通过的分支返回 `operation.cancelled`，补齐后能通过 schema，不受影响。
- `task_runtime.py:214-225` `_cancel_idle()` 只对 `handler(operation)` 做了异常兜底，`self._emit(...)` 在兜底之外；事件校验失败直接抛出，后台线程退出，操作永远不会结束，也没有任何可见事件。

（本节初版写的是「两个分支都缺 `evidence_ref`」，有误：`_emit` 会自动补 `evidence_ref`。已按代码与后续实测更正。）

### 复现
1. 让 `deploy` 在写出 `service.json` 之前失败，且资源无占用的核验无法完成（例如问题 2：容器内无 `npu-smi`）。
2. 对该任务提交 `cancel`，`scope=task`。
3. 观察：无 `operation.cancelled` / `operation.failed` 事件；`stop-runtime` 返回 `RESOURCE_BUSY`；claim 残留。

该路径是确定性的：任何「建服务前失败」的部署都会落入。

### 证据
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/deploy-original-r0/task.jsonl`（`source=runtime` 的诊断记录，含上面的回溯）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/deploy-original-r0/state.json`（`task_cancelled=true`、`operation_id` 悬挂）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/deliverables/deploy-original-r0/evidence/cli/`（`cancel`、`wait-event`、`stop-runtime` 的原始请求/输出/退出码）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/deliverables/deploy-original-r0/agent-output/manual-cleanup.json`（人工清理前的 claim/命令记录原文、卡与端口空闲证据）

### 本次处置（经操作者同意，非协议内路径）
确认 3 号卡 `No process in device.`、18200/64023 无监听后，结束该任务的 runtime 进程，删除 `task_id=deploy-original-r0` 的 3 条 claim 与 1 条命令记录，并以新任务 `deploy-original-r0b` 重派。原始内容已存档于上面的 `manual-cleanup.json`。

### 建议
- `cancel_idle` 的失败分支在顶层补 `error_code`（如 `CLEANUP_UNVERIFIED`）；或由 `_emit` 像补 `phase` 一样为 `operation.failed` 兜底一个 `error_code`。
- `_cancel_idle` 把 `_emit` 也纳入兜底：事件构造失败时至少发出一条合规的 `operation.failed`（`RECOVERY_REQUIRED`），让调用方能看到结果，而不是静默悬挂。
- 补回归用例：deploy 在建服务前失败 → `cancel(scope=task)` → 断言产生合规的 `operation.cancelled` 或 `operation.failed`，且 claim 按核验结果释放或保留。

---

## 问题 4：existing 模式无法表达物理卡号到容器逻辑号的映射（高）

### 现象
借用容器 `pd-existing-a` 为非特权容器，只挂载了 `/dev/davinci3`（宿主 3 号卡）。`placement.devices=[3]` 时：
准备链与 `create` 阶段的占用探测全部通过（`npu-smi info -t proc-mem -i 3` → `No process in device.`），
但 vLLM 启动即失败：

```text
RuntimeError: ... NPU function error: aclInit, error code is 107001
[Error]: Invalid device ID.
```

编译出的启动脚本中写入了 `export ASCEND_RT_VISIBLE_DEVICES=3`。

### 容器内实测（同一张卡，两套编号）

| 操作 | 结果 |
| --- | --- |
| 不设 `ASCEND_RT_VISIBLE_DEVICES`，`torch.npu.device_count()` | 1，正常 |
| `ASCEND_RT_VISIBLE_DEVICES=0` | 1，正常 |
| `ASCEND_RT_VISIBLE_DEVICES=3` | `aclInit 107001 Invalid device ID` |
| `npu-smi info -t proc-mem -i 3` | 正常（NPU ID 3） |
| `npu-smi info -t proc-mem -i 0` | `Invalid card id` |
| `npu-smi info -m` | NPU ID 3、Chip Logic ID 0 |

即 `npu-smi` 只认物理号，ACL/torch 只认容器内逻辑号。

### 代码行为
- `self_container_node.py:99`：占用探测用 `npu-smi ... -i <placement.devices 中的值>`（需物理号）
- `topology.py:78-79` `logical_devices()`：`ASCEND_RT_VISIBLE_DEVICES` 取 `device_id_map` 映射后的值；无映射时直接用 `placement.devices`
- `topology.py:41-50` `container_device_id_map()`：映射只能来自 `deployment.runtime.container.device_id_map`
- `deploy-plan.schema.json`：`runtime.mode=existing_container` 时禁止出现 `runtime.container`

因此 existing 模式下没有任何地方能声明映射，`devices` 只能一值两用：

- 填 3（物理号）：探测通过，vLLM 因 `ASCEND_RT_VISIBLE_DEVICES=3` 启动失败
- 填 0（逻辑号）：`npu-smi -i 0` 报 `Invalid card id`，探测结果不确定 → `RECOVERY_REQUIRED`

文档 `top-input/validation.md` 第 21 条要求 existing 模式「`devices` 是容器可见的卡号，不可把宿主卡号当成容器内逻辑编号」，但「容器可见的卡号」对 `npu-smi` 与 ACL 并不是同一个数。

### 影响范围
只挂部分卡的非特权借用容器上，只要卡的物理号不是 0，existing 模式就无法部署。物理号恰为 0，或容器可见全部卡（物理号 = 逻辑号）时不受影响。

### 证据
- `/workspace/kernel-tier2/evidence/workflow/aisbench/container-work/deploy-original-r0b/scripts/srv.service.sh`（编译出的启动脚本）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/container-work/deploy-original-r0b/logs/srv.service.log`（vLLM 启动失败全文）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/guard/probes/`（`npu-smi -i 3` 探测通过的记录）

### 建议
- existing 模式允许声明映射（例如 `bindings.nodes.<n>.device_id_map`，或由 self 节点在容器内用 `npu-smi info -m` 的 Chip Logic ID 自证并落证据），`npu-smi` 探测用物理号、`ASCEND_RT_VISIBLE_DEVICES` 用逻辑号。
- 至少在 `check-ready` 阶段核对「`ASCEND_RT_VISIBLE_DEVICES` 取值在容器内可被 ACL 接受」，把失败前移到发布前。

---

## 问题 5：服务进程启动即退出时，runtime 等满启动超时才判失败（低）

### 现象
问题 4 中 vLLM 于 10:17:44 退出（`Engine core initialization failed`），之后任务只有 `command.accepted` 一个事件，
`task_state` 保持运行，直到 `execution.startup_timeout_seconds`（本次 1800s）才可能判失败；期间无进度或错误事件。
guard 中 `service` 命令记录已标 `COMPLETED`，与服务实际已退出不符。

### 建议
健康等待期间同时监视服务主进程（PID/进程组）存活，进程退出即发 `operation.failed`，并在 `data` 中引用 `logs/` 下的服务日志尾部。

---

## 问题 6：控制端在容器内时，`eval_only` 按契约写 tester.container 即无法执行（高）

### 现象
在 `pd-existing-a` 内对已有服务派 `eval_only`（perf）。按 `top-input/contract.md`「测试在容器内时 `container` 与
`container_work_root` 也必须显式写出（同机也一样）」填写 tester，准备链全部通过，提交 `eval` 后立即失败：

```text
File ".../deploy_eval_v2/evaluate.py", line 66, in select_runner
    return ContainerTester(tester, folder, deadline).run
File ".../deploy_eval_v2/container_tester.py", line 22, in __init__
    raise ProtocolError('INVALID_INPUT: tester container image required')
```

### 代码行为
- `evaluate.py:61-68` `select_runner()`：tester 带 `container` 且 id 不等于 `verified_local_container` 时走 `ContainerTester`（`docker inspect/exec/cp`）。
- external_eval 路径从不传 `verified_local_container`（`evaluate.py:73` 缺省 `None`；只有 `owned_executor.py:109` 的 deploy_and_eval 路径会传）。
- 因此只要 tester 写了 `container`，`eval_only` 一律走 docker 路径。容器内没有 docker；补上 `image` 也只是推迟到 `docker` 调用时失败。

`skills/ascend-llm-eval/references/remote-tester.md` 写的是「tester.machine_id 等于本机 /etc/machine-id 且服务节点为 container.self=true 时，tester 在本地执行」。可 `eval_only` 没有部署节点，也就没有 `container.self`，这条本地路径对 `eval_only` 不可达。

### 影响
「控制端在借用容器内、对已有服务做评测」这一形态无法按契约执行。这正是接入方的主要用法：kernel 角色在容器内依次派 `deploy_only` / `eval_only` / `release_only`。失败后的任务状态为 `RECOVERY_REQUIRED`，`stop-runtime` 返回 `RESOURCE_BUSY`。这种情况下可以按协议用 `cancel(scope=task)` 收尾：`ExternalExecutor` 没有 `cancel_idle`，会走 `_cancel_idle` 的默认分支，得到 `operation.cancelled`，补齐后能通过 schema。

（本节初版写「cancel 同样会触发问题 3、按协议无法收尾」，有误，已按代码与后续实测更正：同一形态的任务评测完成后 `cancel(scope=task)` 正常产生了 `operation.cancelled`。本次失败任务的 runtime 是按初版的错误判断人工结束的，该任务不持有 guard claim。）

### 证据
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/eval-perf-original-r0/task.jsonl`（回溯）
- `/workspace/kernel-tier2/evidence/workflow/aisbench/work/eval-perf-original-r0/results/99db0dbcb7b948bf920c9f312f0eba2e/stage-result.json`
- `/workspace/kernel-tier2/evidence/workflow/aisbench/deliverables/eval-perf-original-r0/agent-output/manual-cleanup.json`（人工结束 runtime 的记录；该任务不持有 guard claim）

### 规避（本次采用）
派单 top_input 仍按契约写 `container`。接单方物化 eval plan 时去掉 tester 的 `container` / `container_work_root`，`select_runner` 便直接在本地（即本容器内）执行 AISBench；偏离记录在审阅证据中。

### 建议
- external_eval 路径也传入 `verified_local_container`：控制端经 `/.dockerenv` 自证在容器内，且 tester.machine_id 等于本机值时，按本地执行。
- 或在契约中明确：控制端与 tester 同在一个容器时，`eval_only` 的 tester 不写 `container`。并相应修改 `contract.md` 那条「同机也一样」的规定。

---

## 问题 7：runtime 控制 socket 路径受任务根深度限制，又不允许软链接缩短（中）

（来源：2026-11-24 另一环境实测，115 机 `yk-vllm` 容器，kernel 派单 `eval_only`。）

### 现象
- 任务根 `/data1/yk-tuner/tuner-workflow/runs/kernel-r5-20261121/kernel/c0-r1/evidence/workflow/aisbench/work/eval-perf-original-r0` 下的 socket 路径为 143 字节，`start-task` 失败：`OSError: AF_UNIX path too long`。runtime 没有启动，`task.jsonl` 只有 `task.initialized`。
- 改用软链接缩短到 102 字节后，`publish-task` 拒收：`publication_receiver.py:25` 的 `any(p.is_symlink() for p in (root,*root.parents))` → `ValueError('install root')`，`UNKNOWN_OUTCOME`。
- 改用真实短目录（同为 102 字节）后成功。

### 代码行为
- 控制 socket 固定在任务根下的 `.runtime/control.sock`；Linux `sun_path` 上限 108 字节（含结尾 NUL，可用 107）。
- 任务根由 `allowed_root/task.id` 派生，接入方的工作区一般位于编排器 run 目录深处，很容易超长。
- 发布阶段禁止任务根的任何上级目录是软链接，常见的「用短软链接缩短路径」做法因此不可用。

### 影响
只要接入方的工作区路径较深，`start-task` 就会崩溃，而前面的准备链（含 `check-ready`）全部显示通过，问题直到启动时才暴露。

### 建议
- 把控制 socket 放到不随任务根深度变化的位置：`$XDG_RUNTIME_DIR/deploy-eval-v2/<task 摘要>.sock`、`/tmp` 下按任务摘要命名的短路径，或 Linux 抽象命名空间 socket。
- 至少在 `check-ready` 中计算 socket 路径长度，超长时提前拒绝并给出明确错误码，而不是在 `start-task` 时抛 `OSError`。

### 接入方处理
kernel 把 `allowed_root` 固定为工作区下的真实短目录 `<workspace>/a`，task.id 用短格式（如 `p-o0`），派单前和接单前都检查 socket 路径长度。

---

## 问题 8：`steady_state=true` 的稳态窗口与 AISBench 3.1.x 不一致（中）

（来源同问题 7。）

### 现象
perf 三个 case 全部请求成功（48/48），归一化统计段为 `stable`，但都判 `performance_validity=UNVERIFIED`，原因 `SUMMARY_TIMING_MISMATCH`：AISBench summary 的 stable 时长为 9.061/8.908/8.848 s，CLI 按请求时间戳重算的稳态窗口为 8.273/8.127/8.074 s，偏差约 9%，超过 1% 容差。

### 代码行为
`performance_evidence.py:85-91`：`steady_state=true` 时，`timing_window()`（同文件 14-28 行）把「在飞请求数第二次达到并发上限」到「最后一次处于并发上限」定义为稳态窗口，再要求它与 summary 的 stable `Benchmark Duration` 相差不超过 1%，且请求数相等。文件头注明字段口径对照的是 AISBench 提交 `aff1554`；现场 AISBench 版本为 3.1.20260630，两边对稳态窗口的定义显然不同。

`steady_state=false`（total 口径）不受影响：接入方在另一台机器上用 total 口径实测为 VERIFIED。

### 建议
- 以所装 AISBench 版本的 stable_stage 定义为准，对齐 `timing_window()`；或者直接采用 AISBench summary 的 stable 时长与请求数，CLI 只做一致性的弱校验。
- 在 `check-ready` 或 preflight 中记录并核对 AISBench 版本，口径未适配的版本给出明确提示。

### 接入方处理
kernel 规定 deploy-eval-v2 的 perf 用 `steady_state=false`，`formal_requests` 不少于并发的 10 倍；锚与候选同工具同口径，不影响相对判定。另外，`shared_prefix_ratio` 只要出现在 case 中（即使为 0）就会要求前缀路由的 metrics 证据，而 `eval_only` 的外部服务无法绑定 metrics。这一点属于接入方的用法问题，kernel 已规定 `eval_only` 不写该键。
