# 多机适配修改说明与双服务器验证手册

本文汇总本次会话对应的本地修改，说明背景、依赖、实现边界，以及在 `179.165.1.2`、`179.165.1.3` 的 `yk-tuner` 容器中验证 Qwen3.5-0.8B PD 分离部署的方法。服务器信息仅用于本文验收示例，产品实现不绑定这些地址、容器或模型。

当前实现位于本地工作区，基准 HEAD 为 `650af40`，分支为 `feat/add-subagent`，相关修改尚未提交。**仅部署这个 HEAD 不会包含未提交修改**；实机测试前须把本次完整工作区同步到控制端，包括新增文件。本文未连接两台服务器，也未确认它们的实际环境。

## 1. 背景与需求

原有能力存在三个不同层次的问题：

1. handoff 契约已有 `identity.hardware.topology/nodes`、逐主机 grant/端口和 `launch.multi_node`，但原有配置解析与 brief 装配主要产生单机信息；仅让 schema 接受多机，不等于可以启动多机模型。
2. Kernel 可以消费画像、开展热点归因，但源码发现、修改、编译、运行载体验证与算子测试围绕当前解释器和单个源码树展开，多节点 grant 缺少对应执行能力。
3. Kernel 模型部署曾绑定 deploy-eval-v2，不能满足本次现有 Docker 容器中的多机部署需求；编排层自身也需要共享多机起停与模型测试链。

后续明确的职责调整：编排层只做预检、模型基线、角色调起与既有验收，不承担 profiling 采集和解析。这些工作由各角色自行组织。

本次目标是通用的本地/SSH/Docker、多节点服务图和多目标算子执行，而不是为两台固定服务器写专用启动脚本。AISBench 和 profiler-agent 由其他模块提供，本次没有修改其模块目录。

## 2. 是否只安装 Docker 就够了

**不够。新增服务管理层本身不要求安装新的远程管理框架，但真实推理、PD 通信和算子编译仍需要相应环境。**

实际执行链为：

```text
控制端 Python
  └─ 系统 ssh（非交互 BatchMode）
       └─ 远端 Docker CLI：inspect / exec -i
            └─ 容器内 Python：接收标准输入中的 worker
                 └─ supervisor → 前台模型进程及其进程组
```

| 位置 | 必要条件 | 本次是否新增安装要求 |
|---|---|---|
| 控制端 | Python >=3.11、本次完整项目代码、原有项目依赖；YAML 解析需 PyYAML；系统 OpenSSH 客户端 | 没有新增 Paramiko、Docker Python SDK、Ansible、Ray 等管理依赖 |
| 控制端压测环境 | 可运行 AISBench 的 Python/CLI、其依赖、控制端可读 tokenizer 和 golden 数据集 | 使用既有 AISBench；不要求部署到每台计算服务器 |
| SSH 宿主机 | Linux、sshd、POSIX shell、Docker CLI/daemon，SSH 用户可直接 inspect/exec 目标容器 | 不需要安装本项目或常驻 agent；本实现不自动 sudo |
| 目标容器 | 已运行的 Linux 容器、可执行 Python，建议统一 >=3.11；`/proc` 可读；独占可写工作目录 | worker/supervisor 使用 Python 标准库，经 stdin 传入，不需安装本项目/SDK |
| NPU 推理环境 | 宿主机驱动、容器设备和驱动库挂载、CANN、torch/torch_npu、vLLM/vllm-ascend、模型文件 | 必须事先准备并确认版本兼容，管理层不安装 |
| PD 部署 | 匹配版本的 KV connector、prefill/decode 参数、路由程序和全部通信端口 | 必须提供已验证的前台配方，管理层不会按模型名猜测 |
| 算子修改/编译 | 实际源码、对应编译器/CANN toolkit、项目构建工具、依赖头文件及测试 harness | 只在需要该构建类型的目标环境安装，不是 Docker 自带能力 |
| 完整 Kernel 角色 | 原有 SDK/模型认证、MCP 服务和知识载荷、profiling 运行与解析环境 | 属于原有角色依赖；不能用服务管理层探测通过代替 |

补充说明：

- 控制端若自身运行在容器中，`ssh`、密钥、known_hosts 和 tokenizer 都必须在该控制端容器内可用，宿主机可用不等于容器可用。
- Docker 方式不需要容器内再安装 Docker 或 SSH server，也不要求两台计算容器互相 SSH；控制端分别连接两台宿主机。具体框架配方如果自行调用 SSH，则另算配方依赖。
- SSH 用户必须能无交互运行 Docker。本实现的命令是 `docker ...`，没有 `sudo docker ...`；不要把需要输入 sudo 密码的环境当作可用环境。
- 不需要向外暴露 Docker daemon TCP API。控制端通过 SSH 调用宿主机 Docker CLI。
- 部署可全部配置在 e2e_config.yaml：`services[].argv` 直接写完整命令数组、`env` 写环境、`depends_on` 写依赖，不强制额外编写各节点启动脚本。启动脚本只是可选封装；需要安装的 router 程序/KV connector 本身仍是推理依赖。
- 不创建、拉取、重建或自动重启容器；容器必须事先运行。名字会冻结成完整 Docker ID，重建容器后要重新预检和建立基线。
- `docker exec` 不会自动加载交互终端的 conda/CANN 环境。`node.python`、PATH、LD_LIBRARY_PATH、ASCEND_HOME_PATH 等应显式配置；启动脚本需要的初始化也须明确完成。
- 默认计算节点预检查 `vllm`、`npu-smi` 和 torch_npu；特定环境使用 `python -m ...` 时可显式声明 `tools`，但不得用空列表掩盖推理栈不可用。
- Linux worker 依赖 `/proc`、进程组和信号，不支持把 Windows 容器当作模型执行目标。Windows 可以作为远程控制端，首次完整验收建议使用 Linux 控制端。

## 3. 本地修改点

下表路径相对仓库根目录。

| 范围 | 主要文件 | 行为变化 |
|---|---|---|
| 通用部署契约 | `src/domain_agents/common/model_service/plan.py` | 显式节点、传输、容器、物理卡/runtime ID、端口、服务依赖、readiness、endpoint；支持 single/replicated/distributed/pd_disaggregated |
| 通用生命周期 | 同目录 `manager.py`、`worker.py`、`__main__.py` | SSH/Docker 传输、容器 ID 冻结、依赖层并发启动、全图健康检查、smoke、持久会话、精确停止和租期回收 |
| 异常与恢复 | 同上 | 启动前登记意图；部分失败补偿全部已尝试服务；无法确认停止保留 unknown，禁止覆盖注册；控制进程互斥 |
| 配置入口 | `.../vllm-model-service/scripts/resolve_e2e_config.py`、多机 YAML 模板 | deployment 写入 resolved；远端模型与控制端 tokenizer 分开；不在控制端自动选远端卡；编排模式不校验角色自有画像参数 |
| 多机 brief/grant | `src/tuner/domains/brief.py`、`kernel_slot.py`、`phases/handlers.py` | 从 resolved 生成多节点身份、逐主机卡/端口、multi_node 服务定义与 recipe 引用 |
| Kernel 源码/目标绑定 | `src/domain_agents/kernel/targets.py`、`target_worker.py` | inspect-targets 查询真实解释器、模块、包版本与源码 hash；fetch-source 按显式 source_map 只读导出 |
| Kernel 算子执行 | `distributed.py`、`testing.py`、`validation.py`、`execution.py` | 多目标分发/build/effective/align/accuracy/perf，支持 independent 与 collective；身份、源码和载体逐目标验账 |
| Kernel 恢复与交付 | `iterations.py`、`artifacts.py`、`cli.py` | 逐目标 best 快照、源码/二进制恢复及复验，失败阻断交付；包附目标清单；沿用公共 result/proposal 协议 |
| Kernel 模型流程 | `agent.md`、`agent-sdk.yaml`、`kernel_agent_entry.py` | 部署/释放使用共享服务管理与 vllm-model-service，性能用 aisbench-model-benchmark；退出/collect 清理兜底 |
| 技能操作说明 | hotspot-op-attribution、ascend-op-rebuild、vllm-operator-e2e-test 等 | 增加逐目标定位、构建、加载、恢复要求；运行说明不依赖其他分支或本次会话背景 |
| 编排服务与探测 | `src/tuner/executors/service.py`、`resources/service.py`、`state/checks.py`、`executors/base.py` | 使用共享部署注册；远端 PID 不冒充本地 serve.pid；按目标探测卡、端口和环境 |
| 编排 profiling 退役 | 删除 `src/tuner/executors/profiling.py`；修改 phases、coordinator、注册与监控 | BASELINE 直接进 Kernel，删除采集/解析规划和门禁；旧 PROFILE 只保留恢复入口，取消排队的旧 profile.* 任务 |
| 多机模型测试 | `src/tuner/executors/benchmark.py` | endpoint 为权威；测前/测后全服务健康及进程身份核验；异常测量无效；每轮独立保留图快照；多轮检测部署重启 |
| 环境可比性 | `src/tuner/executors/env.py`、`state/envsnap.py` | 版本与环境按节点记录；物理卡/runtime ID 正确映射；控制端负载不当作远端服务负载，缺失指标明确 unknown |
| 文档/离线验收 | `docs/kernel_agent/`、`docs/tuner/`、对应 tests | 更新当前流程、协议与多机边界；覆盖故障、恢复、陈旧载体、角色注册和旧检查点兼容 |

源码与算子多目标执行直接消费 handoff 的 topology/nodes/grant，不需要编排层提前采集 profiling。但是，节点身份不能推导登录方式、源码树、解释器和构建命令，这些仍须由授权 context 显式绑定。

## 4. 已支持与尚未验证的边界

- 支持单机容器、多机副本、显式分布式服务图、prefill/decode/router 三角色的 PD 服务图。**管理层支持表达和执行配方，不代表任意模型/框架版本都支持 PD。** Qwen3.5-0.8B 的框架兼容性、connector 和路由需实机确认。
- 服务按依赖层启动。如果分布式 worker 必须同时启动，不要把它们错误写成互相等待就绪的依赖；router 才依赖 prefill/decode 是常见 PD 结构。
- HTTP/TCP/command/process 四类 readiness 强度不同；仅 process 存活无法证明 rank 注册、KV 传输或通信组可用。
- Docker 必须为 host 网络，或所有声明的 TCP 端口按原号发布。PD/HCCL/RDMA 还可能需要额外网络、设备和协议配置；TCP 端口检查不证明 RDMA 可用。
- 端口须列全，包括 HTTP、router、KV、rendezvous 和实际通信端口。当前资源检查不替代跨用户、跨系统的全局资源调度器。
- 计算节点的卡映射显式声明；不能假设容器设备 0 就是宿主机物理卡 0。grant 中各主机必须有非空 NPU 卡，CPU router 应与某个授权计算节点共主机。
- collective 算子执行提供并发发车与证据核验；HCCL 初始化、barrier、设备同步和实际 rank 覆盖由真实 harness 实现。
- 模型候选 overlay 仅允许服务 cwd 和 PYTHONPATH/LD_LIBRARY_PATH/ASCEND_CUSTOM_OPP_PATH/TRITON_CACHE_DIR 指向对应 node.workspace 内隔离路径；不能改变冻结 argv、拓扑、通信与授权资源。固定脚本/argv 必须真正消费这些隔离加载路径，否则不能声称候选已生效。
- 当前公共 proposal 没有逐角色 flags/env 协议，部署配置下该类提案会被拒绝；不能声称所有 serving 超参数多机变更也已适配。
- 算子支持库的载体证明不替代模型 worker/rank 的真实加载证明。源码更新、成功编译、全图 ready 三者均不足以单独证明模型已使用新算子。
- Kernel 槽位回账后仍没有独立整网 pair 复测，角色自测属于 claim；其他域既有编排测试链已具备多机入口与全图检查。
- profiling 仍由各角色调用既有模块。未修改 profiler-agent，也未完成真实跨主机画像采集/归档验收。

## 5. 双服务器的验证拓扑与待填参数

建议先采用一个独立控制端，使用以下计算拓扑。控制端可以在其中一台宿主机，也可以是第三台机器；若控制端在 1.2 的容器内，仍须单独验证它到两台宿主机的 SSH 能力。

```text
控制端：本次代码 + SSH + AISBench + tokenizer + 数据集
    ├─ SSH 179.165.1.2 → docker exec yk-tuner → prefill + CPU router
    └─ SSH 179.165.1.3 → docker exec yk-tuner → decode

AISBench → 179.165.1.2:ROUTER_PORT → prefill/decode 的实际通信地址
```

测试前记录以下实际值。下文 `<...>` 均为待替换项，不能原样执行；示例端口与卡号也不表示资源已经空闲或获得授权。

| 参数 | 需要确认 |
|---|---|
| 两台容器 ID | 每台 `yk-tuner` 的完整 64 位 ID；不要互换 |
| Python | 各容器中实际推理 Python 的绝对路径，可能位于 conda/venv |
| 模型 | 两台容器中的 Qwen3.5-0.8B 模型绝对路径，可不同 |
| 控制端 tokenizer | 完整 tokenizer 文件目录，至少含 tokenizer_config.json 及其引用文件 |
| 卡 | 每台授予的物理卡与对应容器 runtime ID；显存、忙闲和 SoC |
| 端口 | 两台各自全部实际通信端口，以及控制端可达的公开 router 端口 |
| 工作目录 | 两台容器各自本次独占的绝对路径，无符号链接；建议持久卷 |
| PD 配方 | 匹配安装版本的前台 prefill、decode、router 完整命令及 KV/通信参数；可直接写 YAML，脚本可选 |
| 角色环境 | PATH、LD_LIBRARY_PATH、ASCEND_HOME_PATH 等真实值；不依赖 .bashrc |
| 源码/编译 | 模块路径、源码树、构建命令、产物加载路径、独立参考及测试 cases |

## 6. 阶段一：SSH、容器和运行时取证

控制端的 `~/.ssh/config` 使用你提供的配置。Windows OpenSSH 通常对应 `%USERPROFILE%\.ssh\config`；Linux 对应 `~/.ssh/config`。

```sshconfig
Host 179.165.1.2
    HostName 179.165.1.2
    User fanglanyue
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ConnectTimeout 15

Host 179.165.1.3
    HostName 179.165.1.3
    User fanglanyue
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
    ConnectTimeout 15
```

先正常 SSH 并核实服务器 host key，再做非交互检查；不要通过关闭主机身份校验绕过问题。若私钥带口令，先在控制端 ssh-agent 加载它。

以下命令在控制端执行，两台均须成功：

```bash
ssh -T -o BatchMode=yes 179.165.1.2 'id'
ssh -T -o BatchMode=yes 179.165.1.3 'id'
ssh -T -o BatchMode=yes 179.165.1.2 'docker version'
ssh -T -o BatchMode=yes 179.165.1.3 'docker version'
ssh -T -o BatchMode=yes 179.165.1.2 'docker inspect --type container yk-tuner'
ssh -T -o BatchMode=yes 179.165.1.3 'docker inspect --type container yk-tuner'
ssh -T -o BatchMode=yes 179.165.1.2 'docker exec yk-tuner python3 --version'
ssh -T -o BatchMode=yes 179.165.1.3 'docker exec yk-tuner python3 --version'
ssh -T -o BatchMode=yes 179.165.1.2 'docker exec yk-tuner npu-smi info'
ssh -T -o BatchMode=yes 179.165.1.3 'docker exec yk-tuner npu-smi info'
```

若 `python3` 不在 PATH，改成已安装解释器的实际绝对路径。进一步用该解释器检查 `sys.executable`、`torch_npu`、`vllm`、`vllm_ascend` 导入与包版本，并记录容器设备映射、网络模式、模型目录、权限和空闲端口。完整 `docker inspect` 可能包含环境敏感值，取证文件按本地规则保存，分享前脱敏。

在每个容器内实际执行一次已知可用的 NPU tensor 运算，证明设备权限和库加载可用；`npu-smi` 成功或 find_spec 找到包都不等于真实推理可运行。

验收通过条件：非交互 SSH 成功、无需 sudo 的 Docker 操作成功、容器运行、Python/NPU 栈可用、模型可读、工作目录可写、全部待用资源已明确分配。

## 7. 阶段二：配置解析与只读预检

在控制端准备本次完整源码和原有依赖。可使用项目已有环境；新建环境按项目 `pyproject.toml` 安装，不需在两台计算容器各装一份项目。

以下后续命令采用 Linux/Bash 控制端语法，在仓库根目录执行。设置绝对路径，防止子进程切换工作目录后丢失 PYTHONPATH。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1
mkdir -p acceptance/pd-two-hosts
```

将下面配置保存为 `acceptance/pd-two-hosts/e2e_config.yaml`，替换所有占位值。`8100/8101/8200/8300/8301` 只是示例；真实配方使用多少端口就声明多少。`cards: [0]` 与 runtime ID 同样必须按实际映射修改。示例用脚本名称压缩长命令以展示服务图；如果不使用脚本，按后面的说明直接改写 argv 即可。

```yaml
model_path: /REPLACE/prefill/Qwen3.5-0.8B
served_model_name: qwen35-08b-pd
aisbench:
  model_path: /REPLACE/controller/tokenizer/Qwen3.5-0.8B
  python: /REPLACE/controller/aisbench-env/bin/python
  # 使实际 ais_bench 命令与上述解释器属于同一环境；改成真实绝对路径。
  env_cmd: "export PATH=/REPLACE/controller/aisbench-env/bin:$PATH"
  perf:
    num_prompts: 200
    batch_size: 4
    input_len: 128
    output_len: 32
    request_rate: 0
    seed: 0
    temperature: 0
deployment:
  schema_version: model-service-v1
  mechanism: pd_disaggregated
  lease_seconds: 3600
  health_timeout_seconds: 900
  nodes:
    - id: prefill-node
      host: 179.165.1.2
      transport: ssh
      ssh: {destination: 179.165.1.2, port: 22}
      container: {name: yk-tuner}
      python: /REPLACE/prefill/env/bin/python
      workspace: /REPLACE/tuner/pd-acceptance/prefill
      model_path: /REPLACE/prefill/Qwen3.5-0.8B
      cards: [0]
      runtime_device_ids: [0]
      ports: [8100, 8200, 8300]
      # env: {PATH: '真实完整PATH', ASCEND_HOME_PATH: '真实路径'}
    - id: decode-node
      host: 179.165.1.3
      transport: ssh
      ssh: {destination: 179.165.1.3, port: 22}
      container: {name: yk-tuner}
      python: /REPLACE/decode/env/bin/python
      workspace: /REPLACE/tuner/pd-acceptance/decode
      model_path: /REPLACE/decode/Qwen3.5-0.8B
      cards: [0]
      runtime_device_ids: [0]
      ports: [8101, 8301]
  services:
    - id: prefill
      node: prefill-node
      role: prefill
      argv: [/bin/bash, /REPLACE/recipes/start-prefill.sh]
      ports: [8100, 8300]
      readiness: {kind: http, url: 'http://127.0.0.1:8100/v1/models', model: qwen35-08b-pd}
    - id: decode
      node: decode-node
      role: decode
      argv: [/bin/bash, /REPLACE/recipes/start-decode.sh]
      ports: [8101, 8301]
      readiness: {kind: http, url: 'http://127.0.0.1:8101/v1/models', model: qwen35-08b-pd}
    - id: router
      node: prefill-node
      role: router
      cards: []
      argv: [/bin/bash, /REPLACE/recipes/start-router.sh]
      ports: [8200]
      depends_on: [prefill, decode]
      readiness: {kind: http, url: 'http://127.0.0.1:8200/health'}
  endpoint: {service: router, host: 179.165.1.2, port: 8200, model: qwen35-08b-pd}
```

**不写启动脚本的方式**：把每个服务的 `argv: [/bin/bash, /REPLACE/recipes/start-....sh]` 换成该角色的完整命令数组。例如以下仅展示命令数组的写法，还须补齐现场确认的角色和 KV 参数；它不是可直接使用的 PD 配方：

```yaml
argv:
  - /REPLACE/runtime/bin/vllm
  - serve
  - /REPLACE/models/Qwen3.5-0.8B
  - --served-model-name
  - qwen35-08b-pd
  - --host
  - 0.0.0.0
  - --port
  - '8100'
  # 在这里逐项填写当前版本要求的 prefill/KV/对端等参数。
```

decode 和 router 同理，直接配置它们实际安装程序的完整 argv。参数必须是字符串；JSON 型参数作为单个字符串传入。argv 不经 shell，不自动展开 `$VAR`、`~`、重定向或管道；使用真实绝对路径和 `node.env`/`service.env`。如果确需 source 环境脚本，可用 `/bin/bash -lc` 加一条以 exec 启动服务的完整命令，但仍无需创建额外 .sh 文件。

当前 resolver 不会只凭 `mechanism: pd_disaggregated`、模型、主机和卡号自动生成各版本的 PD 命令。YAML 全配置与自动生成配方是两种不同能力：前者已支持，后者尚未实现。这里保留显式命令以避免虚构当前框架的 KV connector 参数。

无论直接命令还是可选脚本，服务都必须前台运行，不能 nohup/后台化/自行 setsid 逃离管理进程组；脚本封装最后使用 `exec <实际命令>`。服务绑定与实际通信地址须允许所需跨机访问。

解析、结构校验、目标预检分别执行：

```bash
python src/domain_agents/common/skills/tuner/vllm-model-service/scripts/resolve_e2e_config.py \
  --config acceptance/pd-two-hosts/e2e_config.yaml \
  --output acceptance/pd-two-hosts/resolved.json --orchestration-mode

python -m domain_agents.common.model_service validate \
  --resolved acceptance/pd-two-hosts/resolved.json \
  --state-dir acceptance/pd-two-hosts/service-state

python -m domain_agents.common.model_service probe \
  --resolved acceptance/pd-two-hosts/resolved.json \
  --state-dir acceptance/pd-two-hosts/service-state
```

`validate` 只做结构/资源校验；`probe` 才实际 SSH、inspect、exec，写本地 preflight.json，但不启动模型。检查每节点 tools_missing 为空、model_path_exists/torch_npu_available 为 true、所用 ports 为 true，且 Python/版本/容器 ID 正确。probe 的命令退出码 0 只说明探测成功，不保证这些报告值都满足起服条件。

## 8. 阶段三：先验证双节点服务生命周期

建议在模型起服前做一个不占 NPU 的 SSH/Docker 传输与回收小测试。下面从已校验配方生成临时 HTTP 服务图，沿用所选端口；须确认端口空闲且属于本次测试。它不验证 PD 或模型能力，也不会启动完整调优角色。

在控制端保存以下内容为 `acceptance/pd-two-hosts/make_transport_smoke.py`：

```python
import copy
import json
from pathlib import Path

root = Path(__file__).resolve().parent
resolved = json.loads((root / "resolved.json").read_text(encoding="utf-8"))
plan = copy.deepcopy(resolved["deployment"])
plan.update(mechanism="replicated", lease_seconds=120, health_timeout_seconds=20)
services = []
for index, node in enumerate(plan["nodes"]):
    node.update(cards=[], runtime_device_ids=[], tools=[])
    node["workspace"] += "/transport-smoke"
    node["ports"] = node["ports"][:1]
    port = node["ports"][0]
    health_server = f'''from http.server import BaseHTTPRequestHandler, HTTPServer
class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")
HTTPServer(("127.0.0.1", {port}), Health).serve_forever()
'''
    services.append({
        "id": f"http-{index}", "node": node["id"], "role": "fixture",
        "cards": [], "ports": [port],
        "argv": [node["python"], "-c", health_server],
        "readiness": {"kind": "http", "url": f"http://127.0.0.1:{port}/"},
    })
plan["services"] = services
plan["endpoint"] = {"service": services[0]["id"], "host": plan["nodes"][0]["host"],
                    "port": services[0]["ports"][0], "model": "transport-fixture"}
(root / "transport-smoke.json").write_text(json.dumps({"deployment": plan}, indent=2), encoding="utf-8")
```

此测试直接在 argv 内配置固定返回 ok 的 Python 健康服务，不需要在目标写启动脚本，也不提供文件目录访问。它仅绑定目标命名空间回环地址，用于传输、启动和回收验证；跨主机公开入口由下一阶段真实模型测试覆盖。

```bash
python acceptance/pd-two-hosts/make_transport_smoke.py
python -m domain_agents.common.model_service start \
  --resolved acceptance/pd-two-hosts/transport-smoke.json \
  --state-dir acceptance/pd-two-hosts/transport-state
python -m domain_agents.common.model_service status --state-dir acceptance/pd-two-hosts/transport-state
python -m domain_agents.common.model_service stop --state-dir acceptance/pd-two-hosts/transport-state
```

验收：两个服务均 ready，回执包含各自真实 namespace/PID/启动身份；stop 后全部 stopped、端口释放。另一次启动后不发 stop，超过 120 秒再检查，确认租期自动清场。不要对这个普通 HTTP fixture 调用模型 `smoke`，它没有 OpenAI API。

## 9. 阶段四：真实 PD 部署与 AISBench 性能

先确认传输小测试已停止、端口和卡空闲，再运行模型服务：

```bash
python -m domain_agents.common.model_service start \
  --resolved acceptance/pd-two-hosts/resolved.json \
  --state-dir acceptance/pd-two-hosts/service-state
python -m domain_agents.common.model_service status --state-dir acceptance/pd-two-hosts/service-state
python -m domain_agents.common.model_service smoke --state-dir acceptance/pd-two-hosts/service-state
```

验收分三层：

1. prefill/decode/router 全部 ready，容器、卡、日志和服务名正确。
2. 从控制端发出真实请求，经公开入口成功返回 completion；不是在容器里仅 curl localhost。
3. 从两台服务日志、请求/transfer 计数或 connector 证据确认同一批请求确实走了 prefill → KV 传输 → decode。仅 API 有输出不能证明 PD，没有 decode 实际参与证据应判未验收。

AISBench 在控制端运行，tokenizer 也是控制端目录；不用每台计算服务器各启动一个压测客户端。先在 AISBench 对应环境执行 check，再显式锁定口径：

```bash
python src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts/check_aisbench_env.py \
  --python /REPLACE/controller/aisbench-env/bin/python \
  --env-cmd 'export PATH=/REPLACE/controller/aisbench-env/bin:$PATH'

python src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts/gen_aisbench_cmd.py \
  --mode perf --host 179.165.1.2 --port 8200 --model-name qwen35-08b-pd \
  --model-path /REPLACE/controller/tokenizer/Qwen3.5-0.8B \
  --input-len 128 --output-len 32 --batch-size 4 --num-prompts 200 \
  --request-rate 0 --seed 0 --temperature 0 \
  --env-cmd 'export PATH=/REPLACE/controller/aisbench-env/bin:$PATH' \
  --work-dir acceptance/pd-two-hosts/perf-r1 --exec

python src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts/parse_aisbench_result.py \
  --run-dir <本轮实际生成的时间戳结果目录> \
  --output acceptance/pd-two-hosts/perf-r1.json
```

使用独立 perf-r2/perf-r3 目录重复至少三轮。上述 IO/并发/请求数只是验收起点，应确认模型上下文与稳态条件后冻结真实口径；改口径须重建两侧基线。输出吞吐通常是 output tokens/s，不能当 requests/s。

直接调用技能脚本验证的是量具本身，**不会自动执行编排 benchmark 的部署身份核验**。下一阶段专门验证编排适配。

测试完成执行：

```bash
python -m domain_agents.common.model_service stop --state-dir acceptance/pd-two-hosts/service-state
```

## 10. 阶段五：独立验证编排模型测试适配

无需先消耗 Kernel 模型调用预算，可通过现有执行器构造一个独立诊断入口，检验真实预检、共享起服、golden/perf 和多机证据。它是验收脚本，不是新增产品 CLI，也不代替 Coordinator 的正式任务账。

先准备控制端真实 golden 数据集，格式为每行 `{"question":"...","answer":"..."}`；建议至少 64 条代表性请求，冻结内容和 hash。该精度比较主要用于前后输出一致性，不代表任务正确率评测。

停止上一阶段服务后，在控制端把以下内容保存为 `acceptance/pd-two-hosts/check_orchestrator_benchmark.py`，替换 DATASET。脚本会建立独立部署、真实发请求，并在 finally 停止它。

```python
import json
from pathlib import Path
from tuner.executors import benchmark, env, service
from tuner.executors.base import ExecutorDeps
from tuner.state.checks import run_world_checks
from tuner.tasks.model import RunnerContext, Task

root = Path(__file__).resolve().parent
DATASET = Path("/REPLACE/controller/golden.jsonl")
run = root / "orchestrator-check"  # 每次完整验收使用新的目录
(run / "baseline").mkdir(parents=True, exist_ok=False)
recipe = json.loads((root / "resolved.json").read_text(encoding="utf-8"))
(run / "baseline/resolved.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
deps = ExecutorDeps(run_dir=run)

def invoke(function, kind, **params):
    ctx = RunnerContext(task=Task(task_id=kind, kind=kind, params=params), run_dir=run)
    result = function(ctx, deps)
    print(json.dumps({"kind": kind, **result.as_dict()}, ensure_ascii=False))
    if not result.ok:
        raise RuntimeError(result.error)
    return result

try:
    checked = invoke(env.preflight_check, "env.preflight_check", dataset=str(DATASET))
    for key in ("model_path_exists", "tools_available", "port_available", "dataset_present"):
        if not checked.metrics.get(key):
            raise RuntimeError(f"preflight fact failed: {key}")
    invoke(env.versions, "env.versions")
    invoke(env.check_aisbench, "env.check_aisbench")
    report = json.loads((run / "baseline/preflight_report.json").read_text(encoding="utf-8"))
    if not report.get("aisbench_env_ok"):
        raise RuntimeError("AISBench environment unavailable")
    invoke(service.start, "service.start")
    run_world_checks(run)
    invoke(env.env_snapshot, "env.snapshot", scope="baseline")
    for repeat in (1, 2, 3):
        invoke(benchmark.golden, "bench.golden", repeat=repeat, custom_dataset_path=str(DATASET))
        invoke(benchmark.perf, "bench.perf", repeat=repeat)
    invoke(benchmark.aggregate, "bench.aggregate")
finally:
    stopped = service.stop(RunnerContext(task=Task(task_id="stop", kind="service.stop"), run_dir=run), deps)
    print(json.dumps(stopped.as_dict(), ensure_ascii=False))
    if not stopped.ok:
        raise RuntimeError("cleanup incomplete: " + str(stopped.error))
```

```bash
python acceptance/pd-two-hosts/check_orchestrator_benchmark.py
```

检查 `orchestrator-check/`：

- baseline/resolved.json 已冻结两台容器完整 ID，公开 endpoint 是 router，不是 localhost。
- baseline/deployment/service.json 保存完整服务图与逐角色回执；baseline/service_lease.json 是部署会话登记，没有把远端 PID 写入本地 serve.pid。
- baseline/e2e/perf/r1.json 等包含 model_deployment 和 deployment_session_id；原始时间戳目录内分别有 deployment-before.json、deployment-after.json。
- baseline/e2e/perf_summary.json 的 restart_detected 为 false，吞吐/延迟及噪声可读；缺失指标没有伪造为 0。
- baseline/env_snapshot.json 按节点记录读数；控制端负载不冒充服务节点负载。
- finally 后全部服务确认停止。若出现 unknown，先恢复连通性，使用该诊断 run 的 `baseline/deployment` 状态目录重试 stop，不能换空状态目录掩盖残留。

## 11. 阶段六：Kernel 多机算子链验证

此阶段需要真实算子源码、独立参考与 harness；PD 配置本身不能自动生成这些内容。先测各节点独立算子，再测真正跨节点通信算子。

1. 使用正式多机 brief：hardware.topology=multi_node，nodes/grant 覆盖两台地址和实际卡；对应控制端只读 recipe/context 均在授权白名单中。
2. context 使用 kernel-local-v0.2、execution_mode=multi_node_npu；targets 至少两个，显式填写 host、SSH、完整 container_id、目标 Python、独占 root、物理卡/runtime ID、runtime_files、源码映射和发现模块。
3. 初次 inspect 获取真实身份后，把 observed_hostname/python 等写入 expected_identity，再 prepare/test。容器内 hostname 可能是容器 ID，不能直接用宿主机 IP 替代观测值。
4. 通过 fetch-source 分别导出两台目标源码；先核版本/hash 差异，再选择 canonical 源码，不直接覆盖共享安装目录。
5. independent 模式完成 baseline → candidate：逐目标构建、加载、精度、性能；compiled 必须证明新源码对应新二进制，不能只验证本地文件 hash。
6. collective 模式由 harness 实现真实 rendezvous、barrier 和设备同步，报告实际 rank/world_size/run_id；通信端口来自 grant。每目标默认是一个 harness rank，多卡 local ranks 由 harness 负责。
7. 故意引入受控错误候选，确认恢复全部节点 best 源码和载体并复验；部分目标不可达时，其他目标仍尝试恢复，交付被阻断，不能声称回滚完成。
8. 将 best 回灌到各模型实例的隔离 overlay，按原服务图重新部署；从真实 prefill/decode worker/rank 收集加载路径、源码/动态库/JIT 指纹，再做集成验证和模型复测。

现有命令形状如下。HANDOFF、RUN_ROOT、CONTEXT 必须换成实际路径；context 需提前列入 brief.prior_artifacts/read_only_paths，不能临时塞进未知输入。

```bash
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT validate-input
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT inspect-targets --context CONTEXT --allow-execution
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT fetch-source --context CONTEXT --target prefill-target --allow-execution
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT fetch-source --context CONTEXT --target decode-target --allow-execution
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT prepare --context CONTEXT
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT test --context CONTEXT --label baseline --allow-execution
# 修改已声明的隔离候选源码后：
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT test --context CONTEXT --label candidate-001 --allow-execution
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT restore --context CONTEXT
```

完整 context 字段、载体报告和恢复限制见 [multi_node.md](multi_node.md)。不要用伪造 precision=pass、固定样本或普通 CPU fixture 代替 NPU 实测。

## 12. 阶段七：完整编排与故障验收

前述服务全部停止后，使用独立新目录启动正式编排。首次建议前台运行，便于观察接力；完整流程会调用模型和已配置的角色/MCP 服务，须先完成相应认证和依赖准备。

```bash
python -m tuner run \
  --model Qwen3.5-0.8B \
  --config acceptance/pd-two-hosts/e2e_config.yaml \
  --dataset /REPLACE/controller/golden.jsonl \
  --run-dir /REPLACE/controller/runs/qwen35-pd-acceptance \
  --budget-minutes 120

python -m tuner status /REPLACE/controller/runs/qwen35-pd-acceptance --json
python -m tuner events /REPLACE/controller/runs/qwen35-pd-acceptance
```

预算 120 分钟仅是人工验收示例，按实际目标调整；不能据此推断编排器或角色存在默认轮数上限。多机不要再传标量 `--npu-devices` 或 `--port`，应修改逐节点配置并重新建立基线。

核验事件与 brief：PRELUDE 只包含环境和模型基线，BASELINE 后直接进入 Kernel；没有编排 profile.collect/profile.parse。Kernel 自己调用 profile-agent 是预期行为。brief 的 nodes、grant、service_ports、launch.multi_node 和 recipe_ref 应相互一致，handoff 前编排原服务已停止并完成资源让渡。

先在临时 HTTP fixture 上做生命周期故障注入，再在获得对应测试窗口后做模型级故障；只操作本次 session 注册的进程，不能用进程名扫杀。

| 用例 | 预期 |
|---|---|
| 某个启动脚本立即失败 | 不产生全图 ready；已尝试启动的其他角色均补偿停止 |
| 启动成功但 readiness 失败 | 受控超时并清场，保留目标日志与回执 |
| 断开控制进程，再用同一 state-dir status/stop | 可读取持久注册并确认/停止原会话；不额外启动重复实例 |
| 控制端失联超过租期 | 目标 supervisor 按租期停止其进程组；需实际观察验证 |
| 某节点 SSH 不可达导致 stop 不完整 | unknown 保留、新部署受阻；恢复连通后对原 state-dir 重试 stop |
| 编排测试前某个 worker 已失败或 recipe 不一致 | 在发送 AISBench 请求前失败，不接受该轮读数 |
| 编排测试期间 decode 退出或会话/进程身份改变 | 测后校验失败，该轮读数无效 |
| 三轮之间重启整个部署 | perf_summary 标记 restart_detected；不能作为同会话稳定基线 |
| 任务参数尝试改成其他 endpoint | 拒绝，不能测错模型却进入收益账 |
| 容器重建/目标身份变化 | 重新冻结身份和基线，不沿用旧算子或部署回执 |
| 错误算子候选/部分节点恢复失败 | 逐目标补偿；未完成复验前禁止下一候选及打包交付 |

`stop` 与租期回收针对本次进程组，不意味着任何自建 daemon、逃逸进程或共享集群均能被管理。若 PD 配方后台化，必须先整改配方再验收。

## 13. 证据归档、通过标准与当前离线结果

每次验收保存：工作区 git diff（含新增文件）、控制端/两台目标版本、容器 ID、脱敏配置、卡映射与资源授权、全部服务状态、目标日志、PD 参与证据、AISBench 原始输出/归一化结果、逐目标源码/构建/加载/精度/性能、恢复回执和最终清场证据。

目标日志一般位于容器内 `<node.workspace>/<session_id>/<service_id>/`，其中有 service.log、supervisor.log、spec/state/owner 等文件；控制端状态位于所选 state-dir/service.json。Kernel 使用其 workspace/evidence/model-service；编排器使用 run/baseline/deployment。**这三类状态目录不能混用，也不能让两个控制进程同时拥有同一批模型服务。**

分级通过标准：

| 等级 | 必须证据 |
|---|---|
| 传输与生命周期 | 双节点实际启动、健康、停止、租期、部分失败与失联恢复 |
| PD 模型部署 | 公开 API 请求成功，并证明两端实际角色/KV 参与 |
| 编排模型测试 | 全图测前测后核验、三轮有效结果、会话与环境证据 |
| 算子多机闭环 | 逐目标源码/编译/实际加载、完整精度与性能、失败恢复 |
| 模型回灌闭环 | 真实模型 worker 使用候选、集成验证、同口径模型复测、最佳态恢复 |
| 完整调优 | 角色边界/交付/审查/清场有效；明确区分角色 claim 与框架正式验收 |

本地已完成的相关离线回归：591 passed、3 skipped，另有 601 subtests passed；扩大回归曾有 1,340 项通过、8 skipped、4 deselected，仍有 1 项未改动的 Windows 存储并发初始化失败。跳过项涉及平台进程机制等；另有既有 Windows 路径和符号链接权限用例未纳入扩大复跑。没有将这些情况计为实机通过。

这些结果覆盖结构、模拟 SSH/Docker、CPU 多目标执行、异常与证据逻辑，**不证明两台服务器、NPU、PD connector、HCCL、真实模型性能或跨机画像已经验收**。按本文分阶段完成后，再据实际证据升级结论。

相关实现说明：[模型部署](model_deployment.md)、[算子多机执行](multi_node.md)、[角色完整流程](workflow.md)、[输入输出约定](contract_reference.md)。
