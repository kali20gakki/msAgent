# 配置字段与处理规则

以下路径相对于意图文件的 `config`，也就是最终 YAML 的顶层。探测事实、场景名、推荐依据和提示词预算留在[意图文件](input.md)。用户指定值优先，冲突时保留原要求并解释缺口。向导会记录每个值的来源，不能把推导值写成用户输入。

## 模型和执行环境

| 字段 | 如何填写和检查 |
|---|---|
| `model_path` | 用户指定的容器内绝对权重目录。PD 控制端用顶层路径，对端可以不同，须核验权重身份或满足自动同步条件。 |
| `served_model_name` | 默认取权重目录末级名称，统一 API、健康检查、路由和评测使用的名称。 |
| `tokenizer`、`aisbench.model_path` | 单机评测优先使用 tokenizer，缺省沿用模型目录。PD 可用后者指定控制端评测素材。提示词计数必须使用相同素材。顶层 tokenizer 不会设置服务的 `--tokenizer`。 |
| `envs.cli_runtime.python` | 实际控制环境的 Python 绝对路径。 |
| `envs.aisbench_env.python` | 部署和评测环境的 Python 绝对路径。检查同目录的 `ais_bench`、包元数据和解释器归属，各目标均需可用，与控制环境分开。 |
| `envs.aisbench_env.environment` | 可选字符串映射。单机部署和评测共享，PD 的服务变量放在节点或服务的 `env`。 |
| `soc`、`vllm_ascend_root`、`vllm_root`、`torch_npu_python` | 从[环境观测](environment.md)确认芯片代际、可编辑源码根和可选画像解释器。未核实的路径留空，Kernel 必需的源码缺失时报告。 |

## 单机混部

| 字段 | 生成规则 |
|---|---|
| `npu_devices`、`tensor_parallel_size`、`port` | 选已授权且核实可用的卡，写成逗号分隔的字符串。TP 等于卡数。HTTP 端口须空闲，不能与 HCCL 基端口 64023 冲突。 |
| `serve_args.dtype`、`gpu_memory_utilization` | 下列六个参数都放在 `serve_args`。核对真实权重精度和显存余量后决定，显存比例大于 0 且不超过 1。 |
| `max_model_len` | 按[评测规则](benchmark-policy.md)核算最低需求，再依据模型上限、显存和业务负载选值。容量不足时重新分析，不自动扩大。 |
| `max_num_batched_tokens`、`max_num_seqs`、`block_size` | 按[部署指引](deployment-policy.md)核验批 token、序列槽和 KV 块大小，区分调度容量与客户端并发。 |
| `extra_serve_args` | 字符串列表，复杂 JSON 作为单个参数。不能重复结构化字段、模型、主机、端口、服务名、TP、KV 传输配置或内部 profiler 参数。 |

## AISBench

| 字段 | 生成规则 |
|---|---|
| `aisbench.gpqa_dataset_dir` | 用户提供，核验控制端可读的 `gpqa_diamond.csv` 共 198 行数据。 |
| `aisbench.accuracy_max_out_len` | 默认和下限 8192，上限 32768。先定输出预算，再核实服务容量。 |
| `aisbench.accuracy_api_mode` | 可选：`auto`（默认）、`chat`、`completion`。`auto` 根据 tokenizer 是否有 `chat_template` 选择；`chat` 走 `/v1/chat/completions`；`completion` 走 `/v1/completions`、使用字符串 prompt。**`completion` 只适合没有 `chat_template`、非对话微调的模型，不是通用默认；一般 chat/instruct 模型保持 `chat` 或 `auto`。** `auto` 只判断接口能力，不判断模型是否经过指令微调。 |
| `aisbench.accuracy_task` | 可选：`auto`（默认）或具体 task 名。`auto` 在 completion 模式选 `gpqa_gen_0_shot_str`，chat 模式选 `gpqa_gen_0_shot_cot_chat_prompt`；显式 task 与模式不兼容时运行时自动归一化并记录 warning。 |
| `aisbench.trust_remote_code` | 可选：`auto`（默认）、`true`、`false`。AISBench 评测侧加载自定义 tokenizer 的开关；`auto` 依次根据起服 `--trust-remote-code` 参数、tokenizer/config 的 `auto_map` 软判断，最后回退 false。服务侧仍需在 `extra_serve_args` 提供 `--trust-remote-code`；非法值只回退自动探测并记 warning。 |
| `aisbench.accuracy_generation_kwargs` | GPQA 采样参数。向导显式写入 `temperature: 0`，其余参数按键合并；运行端默认含 `temperature: 0` 与 `repetition_penalty: 1.1`，显式配置可覆盖同名键。 |
| `aisbench.performance_metric_stage` | 向导只生成 `stable`。 |
| `aisbench.post_run_accuracy_timeout_seconds`、`aisbench.post_run_performance_timeout_seconds` | 角色后置测试超时，分别默认 7200、1800 秒，可填 1 到 86400 的整数。设置超时不会启用测试。 |
| `aisbench.pd_guard_root`、`aisbench.model_sync.mode` | PD 守卫目录须独立可写。双机同步模式为 `auto` 或 `off`，条件见[意图示例](input.md)。 |
| `aisbench.perf.input_len`、`output_len` | 以下字段都放在 `aisbench.perf`。优先使用用户业务长度，其次采用选定的[性能场景](bench/guide.md)或适用的模型配方。 |
| `batch_size`、`num_prompts`、`num_warmups` | 客户端并发 C、正式请求数和预热数。正式请求至少 15C，无专项配方时预热 C。 |
| `request_rate`、`seed`、`temperature`、`shared_prefix_ratio`、`timeout_sec` | 到达率非负，0 表示不限速。种子默认 0。温度和共享前缀比例仅支持 0。当前流程不设置显式性能超时。 |

## PD 服务图

优先用已核实的 `targets`、`placement`、`facts` 和 `pd_recipe` 生成。用户已提供完整 `deployment` 时直接核验图，在各服务的 `argv` 中调整参数，避免同时指定顶层服务参数。

- `deployment.schema_version` 固定为 `model-service-v1`，`mechanism` 为 `pd_disaggregated`。可按需给出正数 `health_timeout_seconds` 及已核实的 `interconnect.type` 和 `interconnect.hccl`。
- `deployment.nodes[]` 逐端核对 `id/host/transport/ssh/container/workspace/model_path`。工作目录为独立的 POSIX 绝对路径。控制端用 local，对端用 ssh。容器名或完整 ID 需绑定用户目标。物理 `cards` 与 `runtime_device_ids` 一一对应，`ports` 覆盖实际服务端口。可选 `env/tools/role/npu/memory_gb_per_card` 仅填有证据的值。
- `deployment.services[]` 包含 prefill、decode、router 各一个。逐项检查 `id/node/role/argv/cards/ports/readiness`，可选 `env/cwd/depends_on`。P/D 卡数相同，同节点卡不重叠。两端 `vllm serve` 的 TP 与卡数一致，`--kv-transfer-config` 中连接器匹配，角色分别为 `kv_producer` 和 `kv_consumer`，端口已核实，`engine_id` 各自唯一。
- Router 无卡，依赖两端服务，Python 代理脚本须已核验，地址和端口指向真实 P/D 实例。健康检查使用 HTTP，URL 对应本服务端口。`deployment.endpoint.service/host/port/model` 对应公共路由和服务名，若设置 `health_path` 应与路由健康检查一致。

## 调优控制

- 无用户要求时省略全局预算。`round_budget` 支持 `total_rounds/weights/exact_rounds`，与 `kernel.max_rounds` 冲突。`time_budget` 支持 `total_minutes/weights/exact_minutes`，有总时长时须留出 90 分钟测量和 10 分钟收尾。同一角色不同时指定权重和固定额度。
- `token_budget.total_tokens` 支持正整数或 k/m 后缀。`metric` 默认 `total`，`io` 不计缓存读取。
- 向导写入 `kernel.max_rounds: null`、`no_gain_rounds: 3`、`no_gain_pct: 0.0`、`cann_auto_clone: true`、`health_timeout_sec: 3600`。调优时可自动获取 CANN 源码。AISBench 部署就绪等待默认一小时，显式 `deployment.health_timeout_seconds` 优先。`kernel.goal_throughput_pct` 已随 judge→goal 管道移除，不再接受。
- 向导显式写入 `optix.search_trials=15` 和 `optix.allow_concurrency_search=true`。用户可以覆盖。`forbidden_changes` 使用非空名称组成的列表。正式比较使用冻结并发。
- `optix.ttft_limit_ms` 限制首个 token 的延迟，`optix.tpot_limit_ms` 限制后续每个 token 的平均耗时。仅用于 Hyperparam（OptiX）。两项可独立设置，单位为毫秒，须为有限正数。省略或填 `null` 表示该项不限。
- `knowledge.enabled` 默认开启，`knowledge.root` 只在明确覆盖方法库位置时填写。

## 旧配置迁移

用 `migrate` 检查下列历史项，逐项看 `migration.json`。迁移只移除退役字段，其他未知字段仍需处理。

- `bench`、`profiling`、`with_profiler_config`、`profiler_output_dir` 不再填写。重新确认业务负载并填写 `aisbench.perf`。
- `runtime`、`serving`、`aisbench.python/env_cmd/tester` 和节点 `python/serving_python` 统一改用两套 `envs`。
- 移除 `aisbench.work_dir/golden_dataset`，单独核验 GPQA 目录。移除 `deployment.lease_seconds`，按实际需求配置预算。
- `tuning` 只迁移仍支持的策略到 `kernel`。移除 `kernel.op_gain_threshold_pct/accuracy_suite_error_codes/baseline_max_age_hours/env_tolerances`。
- `knowledge.required` 的意图需核对后改用 `enabled`，省略内部的 `selfcheck` 和 `audit`。
