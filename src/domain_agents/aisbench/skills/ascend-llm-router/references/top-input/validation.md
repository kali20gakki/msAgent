# 提交前校验与规则

先跑场景 `playbook` 里列出的 `required_facts`，再逐条核对下列通用项。任一不满足即停止并向派单方回报，不自行修正。

1. `task.id` 匹配 `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`；`schema_version` 固定 `top-input/3`，旧 `top-input/2` 报 `SCHEMA_VERSION`；各节点运行根 `root`（即 `node_root`）固定为 `allowed_root/task.id`；交付根 `task_root` 固定为 `deliverables.local_dir/task.id`，末段与 tasks 键一致，且不等于、也不位于该任务的 `node_root` 内。
2. `colocated` ⇒ 恰好 1 个 `mixed`、无其它角色、无 `kv_transfer`、endpoint 指向它。
3. `pd` ⇒ 至少 1 个 `prefill`、1 个 `decode`、**恰好 1 个 `proxy`**、无 `mixed`、endpoint 指向 proxy。
4. 所有 `prefill`/`decode` 的设备数必须相同；否则 KV 并行签名不一致，CLI 会拒绝。
5. 同一节点上各实例的 `devices` 互不相交；合计等于该节点容器拿到的 NPU 数。
6. 同一节点上各实例的端口值互不重叠。
7. top_input 的实例 `ports` 名称集按角色固定：`mixed` 为 `{http}`，`prefill`/`decode` 为 `{http, kv}`，`proxy` 为 `{http}`；`hccl` 不属于 top_input，只在 plan/bindings 中出现。
8. `devices` 元素为非负整数且互不重复；`proxy` 没有 `devices`。
9. `args` 不得包含 `host`、`port`、`served-model-name`、`kv-transfer-config`、`tensor-parallel-size`。
10. 每个实例的 `node` 必须在 `nodes` 中；除 `task.control_node` 外，`nodes` 的每个键都必须被某个实例使用。
11. 每个承载模型实例的节点都必须有 `model_paths[deployment.model.id]`。
12. `host` 去掉 user 后互不相同；不同节点不得指向同一台机器。
13. `guard_root` 不在节点运行根内；文档级要求同时不在 `allowed_root` 内（CLI 只校验前者）。
14. PD 跨节点时两侧 `network.ip` 必须互相可达；connector 必须由派单方随镜像 tag 给出，缺失即停止。connector 在镜像中的存在性由执行方只读确认，确认不了记 `UNVERIFIED` 并在审阅摘要声明，不得自行替换。
15. `on_idle` 与 action 对齐：`deploy_only` 必须 `keep_service`；`deploy_and_eval` 二选一；`eval_only`、`release_only` 不得出现该字段。
16. `eval_only` 的 `evaluation.tester.host` 必须等于 `nodes[control_node].host`，且 `evaluation.service` 必填 `endpoint` 与 `model`。
17. `release_only` 是同一部署任务的续接入口，不是新任务：必须复用原 `task.id`、交付根、原 runtime 与 nonce，`nodes` 与部署时的冻结绑定一致（existing 模式含 `container`、`container_work_root`）；服务须为 READY/EVALUATED 且 `service.ownership=owned`（owned 与 existing 容器都满足），不得借释放改写目标。原任务 runtime 已不存在时停止回报，不新建任务释放。
18. 容器模式全节点一致且**全有或全无**：existing 时每个节点都必须有 `container` 与 `container_work_root`，且控制面都在各自容器内（self 本地执行，其余经宿主 SSH + `docker exec` 进入容器），不得使用宿主路径或宿主 Python；owned 时所有节点都不得出现这两个字段；任一节点有、任一节点无即拒绝（`MODE_MIXED`）。
19. `container.id` 匹配 `^[a-f0-9]{64}$`；`container.image` 若给出则匹配 `^sha256:[a-f0-9]{64}$`。existing 的 `self` 节点在容器内用 `/.dockerenv` 确认容器语义，没有 docker，`image` 可省略，给出也无法核验时证据记 `UNVERIFIED`，不得声称已核验；`id` 可省略（本地执行不经 docker，无需也不要求自证），给出时仅做格式校验。其余 existing 节点在冻结与部署前经宿主 SSH + `docker inspect` 核对 ID、镜像与 `Running=true`，`image` 必填，任一不符即停止；随后经 `docker exec` 进入容器执行，不以宿主目录或宿主 Python 代替容器内路径/解释器；owned 模式没有 `container` 字段，不做此项，镜像由 `deployment.image` 交给 CLI。
20. `container_work_root` 为容器内绝对路径，不含 `:` 与 `..`，且在容器内可写、不与已有服务或他人目录重叠；`allowed_root`（existing 模式为容器内路径）只承载该节点的运行根 `node_root`，其下只放 runtime/inputs/状态/日志/原始 results；existing 的 `node_root` 与 `container_root` 都是容器内路径；交付类产物写控制机的 `task_root`。
21. `placement.devices` 始终是宿主物理卡号，资源声明、占用检查、`npu_ids` 与 `npu-smi` 探测都不随容器编号变化；existing 模式下 `self` 节点直接在容器内核对 `/dev/davinciN` 或 `npu-smi info`，其余节点经 SSH + `docker inspect` 核验 NPU 直通；不可把宿主卡号当成容器内逻辑编号，也不得因此假定容器可被重建。若借用容器把所选物理卡以不同逻辑编号暴露，必须在该节点 bindings 的 `container.device_id_map` 显式声明 `{宿主物理NPU号: 容器逻辑号}`：键按该节点本次 placement 恰好覆盖、逻辑号从 0 连续且唯一，仅 `existing_container` 允许，owned 出现即拒绝，且不得写 `src:dst`；只有 `ASCEND_RT_VISIBLE_DEVICES`/`device-ids` 使用逻辑号，`ASCEND_VISIBLE_DEVICES` 仍按物理号。
22. `envs` 必须恰好 `cli_runtime` 与 `aisbench_env` 两个键，且 `python` 为绝对路径。`envs.cli_runtime.python` 必须现场验证 Python>=3.11 且 `<python> -c "import jsonschema, deploy_eval_v2"` 成功，不得装 vllm/torch_npu/ais_bench；`envs.aisbench_env.python` 必须是镜像 venv 解释器，`/opt/aisbench-env/bin/python -c "import vllm, torch_npu, ais_bench, mmengine, transformers, jsonschema"` 成功且**不得**装 `deploy-eval-v2`。节点与 tester 内出现 `python`/`serving_python`/`tester.python`/`tester.aisbench`/`tester.environment` 即报 `NODE_ENV_MOVED` / `TESTER_ENV_MOVED`。缺省或候选不满足时按 contract 的探测顺序换用并写回 top_input、在审阅摘要记录来源；全部候选都不满足才向派单方回报，不自行安装依赖。
23. tester 与部署节点同规则：existing 时 tester 必须在容器内闭环，`container` 与 `container_work_root` 必填，`work_root/datasets/model_path/machine_id` 均按容器内取值（解释器与 aisbench 由 `envs.aisbench_env` 派生）；tester 的 `host` 与某节点 `host` 相同时必须使用该节点的容器（一宿主一容器）。owned 时 tester 在宿主，禁止 `container` 与 `container_work_root`。未声明 tester 时默认控制节点。同机 tester 的缺省值按派生表补齐后必须与节点事实一致；tester 的 `machine_id` 必须写成现场用 `deploy-eval-v2 identity` 在实际执行位置取证到的 32 位小写十六进制值（`validate-top-input` 与 check-ready 都会拒绝缺失或非法值）。部署任务里容器内 tester 的 `container` 必须与所属节点同一容器：节点给出 `id` 时 tester 的 `id` 必须一致，`self` 节点省略 `id` 时 tester 也可省略；`image` 若双方都给出则必须一致。`eval_only` 禁止 tester 写 `container` 与 `container_work_root`，直接在控制端本机执行，不按 `/.dockerenv` 判定容器语义。
24. `container.self` 只能出现在 `existing_container`，全任务恰好一个；单机时就是唯一节点，双机 PD 时就是当前所在的容器。该节点必须是 `task.control_node`，其 `host`/`root`（=`node_root`）与该 tasks 条目一致，`task_root` 也按容器内路径填写。`self` 只标记控制进程所在容器与传输方式，不是“容器内 vs 宿主”的开关：其余 existing 节点同样容器内执行，仅传输经 SSH + `docker exec`。控制端必须处于该容器内（`/.dockerenv`），`machine_id` 按统一身份链在该容器内取证（优先 `/etc/machine-id`，为空时用 hostname 派生），与 tester 同宿主的节点 `machine_id` 必须一致；容器重建后重新执行 `deploy-eval-v2 identity` 并更新 bindings。所有 existing 节点的 `allowed_root`、`guard_root`、`container_work_root`、节点运行根 `node_root` 都按容器内路径填写；`tester` 同规则。非 POSIX 控制端直接拒绝。
25. existing 的远端节点不得使用宿主目录或宿主 Python：发布、worker、日志读取与释放都经 `ssh <host> docker exec -i <container> <python>` 在容器内完成；宿主只需 sshd 与 docker CLI。宿主上不存在 `allowed_root`/`guard_root`/`node_root`，也不使用 `/usr/bin/python3` 作为 worker 解释器。
26. `envs.aisbench_env.python` 必须是容器内 POSIX 绝对路径，且用它执行 `import vllm`、`import torch_npu`、`ais_bench` 成功（existing 在容器内、owned 在镜像容器内验证）；它同时服务 serving、PD proxy、tester 与 preflight，proxy 的 `launch.imports` 声明模块也必须能导入。**红线反转**：`aisbench_env` 必须同时具备 vllm/torch_npu/ais_bench，但**不得**装 `deploy-eval-v2`；`cli_runtime` 恰好相反。缺失在入口即报缺口（`SERVING_PYTHON`）；老 plan 重放时编译期同样拒绝（`SERVING_PYTHON_REQUIRED`），回填后才能重放，不得回退 PATH `python3`。
27. `evaluation.tester.python`、`evaluation.tester.aisbench`、`evaluation.tester.environment` 已收编进 `envs.aisbench_env`，tester 内出现即 `TESTER_ENV_MOVED`；派生值 `python=envs.aisbench_env.python`、`aisbench=dirname(envs.aisbench_env.python)/ais_bench`、`environment=envs.aisbench_env.environment`。`envs.aisbench_env.environment` 必须是 `{合法环境变量名: 字符串}`，非法映射报 `ENVS_ENVIRONMENT`；`envs` 缺键、非恰好两个键或 `python` 为相对路径分别报 `ENVS` / `ENVS_PYTHON`，不要留到 freeze 的 schema 才报。
28. `nodes.<id>.paths` 必须是 `{名称: POSIX 绝对路径}`（proxy 的 `proxy_program` 也在此列）；`owned` 模式下 `nodes.<id>.network` 同样必填（`{ip, interface}`），与 existing 一致，不得因为不建容器就省略。
29. `deployment.model_sync` 只允许 `{mode}`，`mode` 只能是 `auto` 或 `off`（缺省 `auto`；YAML 中必须写成带引号的 `"off"`，否则会被解析为布尔值）。仅 existing 双机 PD 或双机混部（一个 mixed 实例跨两节点 `placement.nodes`）生效：恰好两台节点且都是 `existing_container`、恰好一个 `container.self=true` 且为 `control_node`、恰好一个非 self 模型节点，并且源与目标都声明了 `model_paths[deployment.model.id]`。`mode: off` 只关闭同步，不校验上述模型节点/路径。单机、owned、其余非适用形态直接忽略该字段，不报错；不由执行方推导路径或拓扑。

## 规则

1. 缺失必填项时一次性列出全部缺失字段向用户澄清，不边做边问。
2. `nodes` 段同时投影到两处：`control.json` 的 tasks 条目（含其 `nodes` 与 `tester` 目标）与 bindings 的节点表。不重新推导 `host` / `allowed_root`；节点 `root` 采用约定值 `allowed_root/task.id`（node_root），并在 tasks 条目另写 `task_root=deliverables.local_dir/task.id`；三者逐项显式写入，不设覆盖位。
3. 事实类字段非空即视为派单方已确认：只核验存在性与冲突，不重新选值；核验失败时停止回报，不自行替换。为空时才现场发现并留证；existing 模式下 `network` 不得为空。
4. `nodes.<n>.guard_root` 直接投影为 bindings 的 `guard_root`，不再自行发现；仍须核验不在节点运行根或 `allowed_root` 内、未被其他任务占用（`claims/`、`probes/`）。目录不存在不是阻塞项，发布阶段会创建并做写探测。阻断证据只写 `<guard_root>/work/<task.id>-preflight/`。
5. `eval_mode=acc` 且 `evaluation.dataset` 缺失时，按模板默认补 `{id:gpqa, split:diamond, scope:full}`，不得因数据集 id 提问；派单给出 `gpqa` 或 `gsm8k` 之外的数据集时停止并说明不支持，不得替换为 `gpqa` 继续；`gsm8k` 派生为 `{id:gsm8k, split:test, scope:full}`，`datasets.gsm8k.task` 为 `gsm8k_gen_0_shot_cot_str`；仅当 tester 侧数据集路径不存在或为空时停止，按“缺数据文件”回报，不得改选其它数据集。
6. 不写 case 参数（`concurrency`、`formal_requests`、`timeout_seconds` 等）；用户明确指定时写入 `evaluation.params`，键名必须与模板 case 一致，并在交付中标为“用户显式值”。
7. 不读取历史任务目录、归档或回收站，不从历史产物复制配置。
8. 不得因观测不足放大负载：不能为了提高可见性提高并发、加长输出、增加请求数或延长稳态窗口；负载只来自模板默认值与 `evaluation.params`。
9. 授权字段只能收紧不能扩大：`nodes`、`devices`、`allowed_root`、`preempt_other_processes`、`create_work_root` 只界定下限，不得解释为“可以顺带处理授权外资源”；需要扩大时回报主 Agent。
10. 交付根只增不改：不覆盖、不改写既有原始输出；`eval_only` 与 `release_only` 是只读入口，不得移动或重写已有数据。原始证据只在节点运行根，交付根的 `results/` 只放摘要与引用。
11. `validate-top-input` 不读缺省值：派单方未给的保守缺省与派生项（`guard_root`、`on_idle`、`authorization`、`envs` 解释器、`deliverables.local_dir`、`container_work_root`、端口、tester 缺省）都必须先写成具体值写回 top_input 再校验；校验通过的是“已定值的派单”，不是“待补全的派单”。
12. `deliverables.local_dir` 不得等于或位于任一节点的 `allowed_root` 内（规范化后比较，含 `/a/../b` 这类写法）；`allowed_root` 只承载节点运行根，交付根混入即可写边界与交付边界重叠，`validate-top-input` 报 `LOCAL_DIR_IN_ALLOWED_ROOT`。

## 交付

在 `task_root` 下保存请求、冻结输入、证据引用与问题清单；原始日志与结果留在 `node_root`/`container_root`，用 `read-result` 读取。最终分别报告执行、证据完整性、有效性和清理四项状态。报告须显式给出 `limitations`（缺失证据、覆盖不足、不可比窗口）与 `confidence`（观测事实/可能原因/待验证假设）；部分证据不得表述为完整成功。
