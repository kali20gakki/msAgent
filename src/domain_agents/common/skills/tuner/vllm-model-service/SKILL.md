---
name: vllm-model-service
description: 解析 vLLM-Ascend 模型运行配置，启动、检查和停止本次隔离模型服务。用于模型基线、profiling 或候选回灌前的服务准备与切换。
---

# 模型环境与服务管理

输入：完整 launch argv/env、模型身份与版本、授权卡/端口、工作区、启动超时、源码/安装路径和恢复实现。输出：实际命令、环境差异、版本、源码/载体指纹、PID/PGID、端口、日志与就绪证据。基线测量、profiling 和优化循环由调用角色组织。

## 配置与预检

冻结 brief 的 launch/recipe_ref 优先。只读其配置和量具，不能自动换卡/端口或修改 workload。独立任务仅有 YAML 时使用本技能模板与解析器：

```bash
python <skill_dir>/scripts/resolve_e2e_config.py --config <config.yaml> --output <workspace>/resolved.json
```

模板：[e2e_config.example.yaml](assets/e2e_config.example.yaml)。解析会探测设备且支持 auto；租借任务不重新运行 auto，用已授予设备和完整 launch。解析成功不代表依赖、源码和模型就绪。

核对模型/tokenizer 路径、vLLM/vllm-ascend/torch_npu/CANN 版本、实际 import/install 路径、可见卡、空闲显存、端口归属、可读写路径和隔离加载方式。AISBench 依赖另读已装载的 aisbench-model-benchmark，不在本技能安装/替换测量工具。

profiling 需要在起服时启用本版本支持的配置；先 `vllm serve --help` 核对，常见 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"<workspace>/profile"}'`。使用 torch_npu 的独立环境完成后续离线解析。启动配置改变时，记录双侧等价性与指纹，不能在候选侧独加影响性能的选项后直接比较。

## 拉起与就绪

1. 使用共享 `python -m domain_agents.common.model_service` CLI 启动完整服务图。不能手工 setsid/nohup 另建一套生命周期。逐节点 stdout/stderr 写目标工作区，记录真正 PGID/PID、namespace、session_id 和所有权。不可只拼模型名而丢掉并行、端口、served-model-name 等旗标。
2. 在输入规定超时内轮询 `/v1/models`，检查返回模型名与端口；检查启动日志和一次真实请求。模型冷加载可能数分钟，不能用固定短等待冒充就绪。
3. 核对 Python import、隔离包/动态库/候选载体与 cache 路径，确认测的是指定实现；服务活着不等于修改已生效。
4. 保存 `service.json`（本地操作记录，非框架 service_lease）和日志，记录模型、argv/env、PID/PGID、端口、设备、版本、实现 hash、启动/就绪时间、停止方法。

## 切换与清场

切换 original/model_best/candidate 时：停止并等待本次进程组 → 确认端口和设备释放 → 切换明确载体/加载路径/cache → 按原口径启动 → 重新核对加载和请求。不复用上一实现的活服务测下一实现。

先核 PID/PGID、启动时间和命令归属，再向本次进程组 TERM，限时后精确 KILL 并等待。禁止 pkill -f/进程名扫杀；禁止占用他人的卡或服务。只在自身工作区记服务账，不写框架 baseline/serve.pid、service_lease.json。

环境/显存/端口冲突要保留日志及归属信息；租借任务不能自动选择另一组未授权资源。不在运行中升级栈或全局安装，确需额外能力交给调用角色判断授权/缺料。

## 统一 CLI 与多机部署

多机模板：[e2e_config.multi-node.example.yaml](assets/e2e_config.multi-node.example.yaml)。多机显式声明节点、物理卡与容器 runtime ID 映射、端口、解释器、目标绝对路径、完整 argv/env、依赖和健康检查，不在控制机 auto 选卡。SSH 凭证由控制机 `~/.ssh/config` 提供，Docker 进入现有运行容器并冻结完整容器 ID。使用 host 网络或将声明的 TCP 端口原号发布；跨机通信地址及回连由配方确保可达。声明全部通信/rendezvous 端口，不只声明 HTTP 入口。

PD 的 KV connector、角色参数、路由程序随框架版本不同，由已验证配方明确提供，不按模型名猜测。worker/集群管理程序必须前台运行，不能 daemonize 后脱离 supervisor。`process` readiness 只证明进程存活，集群 worker 应用能验证注册/通信的 `command` readiness。AISBench 的 `aisbench.model_path` 是控制机 tokenizer 目录，可以不同于容器模型目录。

全部部署信息可放在 e2e_config.yaml：services[].argv 直接写各角色完整命令数组，不强制创建节点启动脚本；模板中的 .sh 仅为可选封装。argv 不经 shell，不展开环境变量、管道或重定向；使用实际路径与 node/service.env，若需 shell 初始化则显式使用 bash -lc 并以 exec 启动前台服务。mechanism 只校验服务角色，不自动生成版本相关的 PD 参数。

### Kernel 的两条部署路径

- **单机 colocated（resolved.deployment 缺席）——经 aisbench-agent 派单。** 按 `agent.md` C 段组装 `deploy_and_eval/perf`（起服 + 首测一次派单）与 `release_only`（释放）的 top_input，由 aisbench-agent 经 deploy-eval-v2 执行。配置单源仍是冻结 recipe：`serve_command` 的旗标拆进 `instances[].args`（`--host`/`--port`/`--served-model-name`/`--tensor-parallel-size` 由 network/ports/served_name/len(devices) 派生，不写），`env` 进 `launch.env`，`devices`/`ports` 取 brief 的 `resource_grant`。部署登记在 `<allowed_root>/<task.id>/service.json`，复制到 `<workspace>/evidence/model-service/service.json` 作固定锚点（崩溃兜底按 `BENCH_TASK_ID` 进程标记收队，见下）。
- **多目标 deployment（resolved.deployment 在场）——仍用共享 CLI。** Kernel 的状态目录固定 `<workspace>/evidence/model-service`，便于退出和崩溃兜底：

```bash
python -m domain_agents.common.model_service validate --resolved <recipe_ref> --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
python -m domain_agents.common.model_service probe --resolved <recipe_ref> --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
python -m domain_agents.common.model_service start --resolved <recipe_ref> --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
python -m domain_agents.common.model_service smoke --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
python -m domain_agents.common.model_service status --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
python -m domain_agents.common.model_service stop --brief <brief> --run-root <run_root> --state-dir <workspace>/evidence/model-service
```

独立调用去掉 `--brief/--run-root`，选择自己的 state-dir。编排器 BASELINE 与 Kernel 单机路径都走 AISBench，不写编排器 service_lease 或 serve.pid；多目标路径由编排器登记在 baseline/deployment。

按依赖层并发启动，逐目标健康检查，最后复查全图；smoke 从控制机请求公开入口。service.json 保存回执和日志尾，完整日志位于目标 `<node.workspace>/<session_id>/<service_id>/`。启动部分失败补偿所有已尝试服务，停止按反依赖顺序执行。无法确认停止时保留 unknown，阻止新部署，恢复连接后重试 stop。目标 supervisor 自带租期回收，Kernel cleanup 和 collect 额外兜底；到期仍允许 status/stop。

候选切换——AISBench 路径：先 `release_only`，再以新派单 `deploy_and_eval`；候选隔离路径只写在 `launch.env` 的 PYTHONPATH/LD_LIBRARY_PATH/ASCEND_CUSTOM_OPP_PATH/TRITON_CACHE_DIR 与 `launch.bootstrap` 的 `cd` 里，须落在 scratch 目录内；资源、argv、角色和通信环境保持冻结。多目标路径：先 stop，再从冻结 recipe 复制候选 resolved 到 workspace，start 增加 `--candidate-resolved <candidate.json>`，只允许逐服务 cwd 及上述四个变量改到对应 node.workspace 内的隔离路径。源码/编译产物先经算子多目标流程落到目标，再验证真实 worker 加载指纹，无 fallback 才进入测量。

跨主机 profiling 的采集/归档属于既有 profiling 模块；服务图能力不等于跨机 profiling 已验收。
