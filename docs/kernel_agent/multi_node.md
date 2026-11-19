# Kernel 内部多目标算子支持

Kernel 直接消费现有 handoff 的 `identity.hardware.topology/nodes` 和 `resource_grant`，不依赖修改外层 brief/资源管理、profiler agent 或 AISBench。身份与资源信息不能推导 SSH、容器、解释器、源码路径；这些由授权的 Kernel context 文件显式绑定。该文件仍须列入 `shared_evidence.prior_artifacts`，profile 保持 `kernel-local-v0.2`，公共 handoff/result/proposal 不增加字段。

## 执行模式

| 模式 | 资源与用途 |
|---|---|
| `cpu_fixture` | 原有本地 CPU 测试，grant 必须为空 |
| `single_node_npu` | 在 grant 中选择 `--host`；多机 grant 时须在 prepare 前冻结 `execution_host`，恢复使用同一节点和卡映射 |
| `multi_node_npu` | 显式 targets，完整覆盖 grant 中全部 host/card，各 target 的卡不能重叠 |
| `multi_node_cpu_fixture` | 本地多进程目标测试，不授予卡，grant 必须为空，不构成 NPU 或模型验收 |

`test_scope=independent` 用于各目标独立运行算子；`collective` 用于跨目标通信算子。每个 target 是一个 harness 入口，`RANK/WORLD_SIZE` 对应 target 序号/数量；如一个入口使用多张卡，由 harness 派生本节点 local ranks，并验证所有实际参与设备。支持库不自动生成 HCCL 初始化、通信组或模型并行配置。

## 域链与检查点

编排流程为 INIT → PREFLIGHT → BASELINE → DOMAIN_KERNEL → 后续已注册域 → CLOSE。编排层不采集或解析 profiling，由各角色自行完成。Kernel 已纳入统一域链，不能用新版本续跑停在已退役 `E_PRIME_REPROFILE` 相位的旧 run；请保留旧现场并新建 run。

每个完成的多目标自测轮次都会发布控制端检查点。未确认各目标回滚成功的轮次不会发布完成状态。续跑先恢复控制端源码和证据，再按已测量的选中版本向全部目标重新分发源码、恢复二进制，并执行 effective／align／accuracy 校验。目标失联或运行态未确认时拒绝进入后续优化。目标路径始终在对应 SSH／Docker 命名空间解释，不能按控制端本地路径恢复。

内置 `hyperparam` 槽位接入了 OptiX，当前它只支持单机 resource_grant；这与 Kernel 的多机支持范围不同。多机 Kernel 端到端验证请在新建 run 时加 `--skip-domains hyperparam`。需要单机超参寻优时，按 OptiX 文档准备独立依赖与参数，并保留该槽位。共享模型服务支持多机不代表所有域角色都已实现多机调优。

## 目标计划

以下为现有 context 的扩展片段。仍需原有 source_dir/files、cases、reference_file/reference_sha256、measurement_protocol、Bound 证据和命令等字段。多目标时 runtime_files 移到各 target 内。

```json
{
  "execution_mode": "multi_node_npu",
  "test_scope": "collective",
  "targets": [
    {
      "id": "head",
      "host": "10.0.0.1",
      "transport": "ssh",
      "ssh": {"destination": "user@10.0.0.1", "port": 22},
      "container_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "python": "/usr/bin/python3",
      "root": "/work/kernel/run-123/head",
      "cards": [4, 5],
      "runtime_device_ids": [0, 1],
      "rank": 0,
      "runtime_files": ["runtime/liboperator.so"],
      "discovery_modules": ["torch_npu", "vllm_ascend"],
      "discovery_packages": ["torch-npu", "vllm-ascend"],
      "source_files": ["/opt/src/operator/op_kernel.cpp"],
      "source_map": {"op_kernel.cpp": "/opt/src/operator/op_kernel.cpp"},
      "expected_identity": {"observed_hostname": "container-hostname", "python": "/usr/bin/python3"},
      "env": {"MASTER_ADDR": "10.0.0.1", "MASTER_PORT": "29500"}
    }
  ],
  "build": {"argv": ["{python}", "build.py", "{runtime_dir}", "{result_path}"]},
  "effective": {"argv": ["{python}", "harness.py", "effective", "{result_path}"]},
  "align": {"argv": ["{python}", "harness.py", "align", "{result_path}"]},
  "accuracy": {"argv": ["{python}", "harness.py", "accuracy", "{result_path}"]},
  "perf": {"argv": ["{python}", "harness.py", "perf", "{result_path}"]}
}
```

片段只展示一个目标，实际多机计划至少两个 target，并覆盖全部授予卡；为其他节点填入真实的地址、不可变容器 ID 和路径。无需容器时省略 container_id。容器通过 `docker exec -i` 进入；SSH 使用本机已有配置/密钥与 BatchMode，连接目标必须与绑定的 host 一致，不猜测用户或密码。远端需 POSIX shell 和 Python >=3.11，无需安装本项目/SDK。直接 local 目标的 root 必须是当前 workspace 的 `scratch/targets/` 独立子目录；SSH/容器 root 必须是本次独占的空目录，已有非本计划文件拒绝覆盖。目标路径不支持符号链接。

`cards` 是授予的物理卡，`runtime_device_ids` 是目标命名空间内一一对应的设备号。每目标显式设置 NPU_VISIBLE_DEVICES、ASCEND_RT_VISIBLE_DEVICES；Triton cache 隔离在目标 root/cache/triton。使用 MASTER_ADDR/MASTER_PORT 时必须来自 grant.service_ports。其他 rendezvous/通信配置由 harness 按授权范围提供。

## 定位与源码导出

```bash
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT inspect-targets --context inputs/kernel_context.json --allow-execution
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT fetch-source --context inputs/kernel_context.json --target head --allow-execution
```

inspect-targets 在各目标解释器/容器查询真实 hostname、sys.executable、平台、模块解析路径/hash、所选包版本、CANN/OPP 环境及显式源码 hash，保存 discovery manifest。模块解析不代表模型进程已加载。首次发现可省略 expected_identity；执行 NPU prepare/test 前至少冻结 observed_hostname/python，建议同时冻结模块、包、平台、环境和源码 hash。身份变更需重新建工作区和基线。find_spec 对嵌套模块可能导入父包，仅对可信模块使用。

fetch-source 只读 source_map 中明确列出的目标文件，按 canonical 相对文件名导出到本地 scratch/target-source，并校验 hash、记录来源；不覆盖当前候选源码。选定导出件后，将必要源码和 harness 复制到 context.source_dir，声明全部 files，再 prepare。多个节点源码或版本不同时先分析差异，不能直接套用一棵树。

## 分发、构建、加载与测量

```bash
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT prepare --context inputs/kernel_context.json
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT test --context inputs/kernel_context.json --label baseline --allow-execution
# 修改控制端 source_dir 中的候选源码
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT test --context inputs/kernel_context.json --label candidate-001 --allow-execution
```

控制端声明的源码是唯一候选源，二进制安全分发到各 target/root/source；不存在的声明文件表示删除。独立 reference 校验后分发到 root/reference，原始基线指纹写到 root/baseline/source.json。每目标逐文件校验后，依次执行 build → effective → align（compiled）→ accuracy → perf。每个阶段并发启动目标，等待全体完成才进入下一阶段。默认各目标单独编译，不假定跨主机 ABI 或共享文件系统。

成功基线在每个目标的 baseline/files 保存原始源码，在 baseline/artifacts 保存按原路径组织的原始 runtime_files，baseline/frozen.json 记录指纹。候选 harness 可据此以独立模块/进程加载基线并进行同窗口配对测量；不得覆盖这些材料，也不能用历史基线数字代填 paired 样本。公共支持库无法替 harness 实现不同框架的双版本加载，加载入口与两侧设备同步由 harness 提供。

命令以 argv 执行，不自动解析 shell。可用 `{python}`、`{source_dir}`、`{runtime_dir}`、`{workspace}`、`{result_path}`、`{baseline_dir}`、`{reference_file}`、`{target_id}`、`{rank}`、`{world_size}`。环境还提供 KERNEL_TARGET_ID、KERNEL_RUN_ID、KERNEL_BASELINE_DIR、KERNEL_REFERENCE_FILE、KERNEL_RUNTIME_DIR。build 只向 runtime/ 或其他专属子目录输出；不得向源码 allowlist 外生成文件。

证据沿用原有 harness 格式，每个目标独立检查：

- compiled build 的 `source_files` 等于本轮 canonical hash，`artifacts` 等于目标 runtime_files 的绝对路径/hash；改源码不能复用完全相同的基线二进制。
- effective/align/accuracy/perf 的 implementation.source_files 必须相同；loaded_files 必须精确匹配该目标载体，fallback=false；Triton 还需实际 jit_key。命令成功不能替代加载证明。
- accuracy/align 使用冻结参考 hash、完整 cases 和误差门限；perf 使用充分 warmup/repeat，候选提供同窗口 paired_baseline_samples_us 与原始 baseline_source_files。测量期间源/载体改变则作废。
- collective perf 还需 `distributed={"rank":0,"world_size":2,"run_id":"KERNEL_RUN_ID 的实际值","synchronized":true}`；各目标分别填真实 rank。harness 负责 rendezvous、集合通信前后 barrier、设备同步和实际 rank 覆盖。支持库并发发车不提供硬件级同步。

每个 case 取各目标 median 的最大值，多个 case 再均值为 kernel_avg_us；选优还逐目标、逐 case 拒绝退化。该指标仅是算子测试汇总，不能作为整网 E2E 时延。每目标 JSON、日志、发现清单、载体快照和 transport receipt 保存在 evidence/tests/LABEL。

## 恢复与交付

候选失败/无收益自动恢复选中 best 的 canonical 源码及全部目标源/载体，并逐目标重跑 effective/align/accuracy。显式恢复沿用：

```bash
python -m domain_agents.kernel --brief HANDOFF --run-root RUN_ROOT restore --context inputs/kernel_context.json
```

恢复先验证全部快照，再执行补偿；某目标不可达时仍尝试恢复其他目标，保留 runtime_revalidation_required=true，禁止下一候选及 pack/deliver。超出租期只做有界文件恢复，不开始新硬件验证，状态保持待复验。worker 使用独占锁防止与未结束的旧请求交叠，命令超时清理其进程树；SSH/容器连接断开不能证明远端已经结束。若仍有旧 worker/锁，先核实并清理本次进程，再重试 restore；不删除未知进程或锁。初始 baseline 未成功时没有可恢复的已验证 best，应保留失败证据并使用新的独立目标目录重建基线。

pack 会重新检查全部目标源码/载体是否仍与选中 best 一致，附带 target_manifest.json；deliver 通过既有 evidence_refs 和 package artifact 引用目标信息，公共 files 仍是一份累计源码，不增加 host 字段，不伪造框架已采用。未知部署状态、未完成恢复、陈旧载体均不能交付。

算子测试目标是隔离工程；**模型服务采用**仍由 Kernel 依据目标映射，把 best 回灌到各服务实例的隔离安装/overlay，并调用已有模型部署/释放接口。必须从真实 worker/rank 收集加载证明和集成精度，全部通过后再调用既有性能接口。支持库测试探针的 loaded_files 不能替代模型进程证据。恢复也分别记录算子目标和模型服务的状态。全局 site-packages/OPP 修改、任意外部安装体和逃逸后台服务不在支持库快照恢复范围内。

当前自动化验收覆盖真实 CPU 多目标进程执行、逐阶段门禁、compiled 二进制快照恢复、部分失败/未知结果阻断、陈旧产物与 SSH 命令绑定。真实多机 NPU、Docker/SSH 连通性、HCCL 集合通信和模型回灌须在目标环境验收。
