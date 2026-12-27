# `e2e_config.yaml` 配置参考

`e2e_config.yaml` 是 msAgent Tuner 编排器的唯一用户配置入口，在 `PREFLIGHT` 阶段的 `env.resolve`（由 [`resolve_e2e_config.py`](../../src/domain_agents/common/skills/tuner/vllm-model-service/scripts/resolve_e2e_config.py) 执行）解析并冻结为 `baseline/resolved.json`。

- 全字段样例：[e2e_config.full.example.yaml](../../conf/e2e_config.full.example.yaml)
- 单机混部模板：[`e2e_config.example.yaml`](../../src/domain_agents/common/skills/tuner/vllm-model-service/assets/e2e_config.example.yaml)
- PD 分离 / 多机模板：[`e2e_config.multi-node.example.yaml`](../../src/domain_agents/common/skills/tuner/vllm-model-service/assets/e2e_config.multi-node.example.yaml)

> 环境入口只有 `envs.cli_runtime` 与 `envs.aisbench_env` 两个。旧 `runtime` / `serving` / `aisbench.tester` 槽位、`aisbench.python`、`aisbench.env_cmd`、`nodes[].python` 均不再支持；出现即报错。

---

## 1. 顶层基础字段

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `model_path` | `str` | **必填** | 模型权重目录路径（单机模式下预检 `PF-2` 校验本地存在） |
| `port` | `int` | `8000` | 对外服务监听端口（`PF-5` 校验可用；配了 `deployment` 时不可用 CLI `--port` 覆盖） |
| `npu_devices` | `str` | `"auto"` | 可见 NPU 卡号（如 `"0,1"`），`"auto"` 时按 HBM 占用 `< 8192 MB` 自动选卡 |
| `tensor_parallel_size` | `int` | `2` | TP 并行度（同时决定 `npu_devices: auto` 时的选卡数量） |
| `served_model_name` | `str \| null` | `model_path` 末段 | `--served-model-name` 值 |
| `tokenizer` | `str \| null` | `model_path` | Tokenizer 路径 |
| `soc` | `str` | `""` | 芯片代际（`a2` / `a3` / `a5`），算子性能记账用 |
| `vllm_ascend_root` | `str \| null` | `null` | `vllm-ascend` 源码根目录（Kernel 域改码与回灌用） |
| `vllm_root` | `str \| null` | `null` | 上游 `vllm` 源码根目录（可选，修改上游算子时用于路径核对） |
| `torch_npu_python` | `str` | `""` | 内部 profiling 解释器覆盖（**不是环境入口**）；留空优先用 `envs.aisbench_env.python`，供版本快照使用 |
| `extra_serve_args` | `list[str] \| null` | `null` | 原样追加到 `vllm serve` 命令尾部的额外参数列表 |

### 1.1 `envs`（两个环境入口，AISBench 相关流程必填）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `envs.cli_runtime.python` | `str` | 当前控制进程 | 控制面 + 控制节点 worker；需 Python≥3.11、`jsonschema`、`deploy-eval-v2`；显式给出时必须与当前控制进程一致 |
| `envs.aisbench_env.python` | `str` | 无（**AISBench 流程必填**） | 部署与评测共用；需能 import `vllm`/`torch_npu`/`ais_bench`/`mmengine`/`transformers`/`jsonschema`；必须是容器内绝对路径 |
| `envs.aisbench_env.environment` | `dict` | `{}` | 可选；作用于 preflight / eval / postflight |

派生规则：

- 控制节点 worker = `cli_runtime`；对端 worker、serving、proxy、tester、preflight = `aisbench_env`；
- `ais_bench` = `dirname(envs.aisbench_env.python)/ais_bench`；
- 节点与 tester 内不再声明解释器；bindings 中派生出的 `python` / `serving_python` 不是用户入口。

---

## 2. `serve_args`（单机 `vllm serve` 默认参数覆盖）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `gpu_memory_utilization` | `float` | `0.85` | `--gpu-memory-utilization` |
| `max_model_len` | `int` | `12288` | `--max-model-len` |
| `max_num_batched_tokens` | `int` | `8192` | `--max-num-batched-tokens` |
| `max_num_seqs` | `int` | `8` | `--max-num-seqs` |
| `block_size` | `int` | `16` | `--block-size` |
| `dtype` | `str` | `"auto"` | `--dtype` |

---

## 3. `aisbench`（基线与复测工具配置）

> 解释器与环境统一取 `envs.aisbench_env`；`aisbench` 段不再支持 `python` / `env_cmd`。

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `aisbench.gpqa_dataset_dir` | `str` | 无（**正式 run 必填**） | 包含 `gpqa_diamond.csv` 的目录，预检 `PF-8` 强制校验 |
| `aisbench.model_path` | `str` | 继承顶层 `model_path` | 控制端压测使用的模型/Tokenizer 路径 |
| `aisbench.accuracy_max_out_len` | `int` | `512` | GPQA 评测最大输出长度。手写配置省略时使用 512，向导显式写入至少 8192。需满足 `max_model_len >= accuracy_max_out_len + prompt + 1024`。 |
| `aisbench.accuracy_api_mode` | `str` | `"auto"` | 精度接口模式：`auto` 按 tokenizer 是否有 `chat_template` 软选择；`chat` 走 `/v1/chat/completions`；`completion` 走 `/v1/completions`、使用字符串 prompt。`completion` 仅适合没有 `chat_template`、非对话微调的模型，不是通用默认；一般 chat/instruct 模型保持 `chat`/`auto`。探测失败或未知时回退旧 chat 行为并记 warning，不新增中断。 |
| `aisbench.accuracy_task` | `str` | `"auto"` | 精度任务名：`auto` 按有效模式选择（chat→`gpqa_gen_0_shot_cot_chat_prompt`，completion→`gpqa_gen_0_shot_str`）；显式 task 与模式不兼容时自动归一化并记 warning。 |
| `aisbench.trust_remote_code` | `bool \| "auto"` | `"auto"` | AISBench 客户端加载 tokenizer 时是否允许自定义代码。`auto` 先看起服参数 `--trust-remote-code`，再看 tokenizer/config 的 `auto_map`，最后回退 false；原始 ChatGLM 等自定义 tokenizer 需要 true。只影响 AISBench 评测侧；vLLM 服务侧仍由 `--trust-remote-code` 控制。非法值回退自动探测并记 warning，不新增中断。 |
| `aisbench.accuracy_generation_kwargs` | `object` | `{"temperature": 0, "repetition_penalty": 1.1}` | GPQA 采样参数按键合并。手写配置可覆盖默认值（含温度与重复惩罚），向导固定温度为 0。其余未指定的键沿用运行端默认值。 |
| `aisbench.performance_metric_stage` | `str` | `"stable"` | 性能提取阶段：`stable`（稳态）或 `total` |
| `aisbench.post_run_accuracy_timeout_seconds` | `int` | `7200` | 收尾精度评测超时（秒） |
| `aisbench.post_run_performance_timeout_seconds` | `int` | `1800` | 收尾性能评测超时（秒） |
| `aisbench.pd_guard_root` | `str` | `"/var/lib/deploy-eval-v2/guard"` | PD 模式下 AISBench 守卫目录（须为绝对路径） |
| `aisbench.model_sync` | `object` | 无 | 可选，tuner 原样传入冻结 plan；AISBench 对 existing 双机 PD 缺省 `auto`、`mode:"off"` 跳过，单机 / owned / 非双机 PD 忽略 |
| `aisbench.perf.num_prompts` | `int` | `240` | 每轮压测请求总数（建议 `>= 15 × batch_size`） |
| `aisbench.perf.input_len` | `int` | `128` | 合成请求输入长度 |
| `aisbench.perf.output_len` | `int` | `32` | 合成请求输出长度 |
| `aisbench.perf.batch_size` | `int` | `16` | 并发批大小 |
| `aisbench.perf.num_warmups` | `int` | `3` | 跳过前 N 个请求再计稳态 |
| `aisbench.perf.request_rate` | `int \| float` | `0` | 发压速率，`0` 表示满并发一次性全发 |
| `aisbench.perf.seed` | `int` | `0` | 随机种子 |
| `aisbench.perf.temperature` | `int \| float` | `0` | 采样温度 |
| `aisbench.perf_rounds` | `int` | `3` | 计量轮数，≥3；当前无独立轮级预热（轮内 `num_warmups` 仍生效）；性能统计取中位数 + 实测噪声带 |
| `aisbench.noise_band_limit_pct` | `float` | `5.0` | 吞吐噪声带上限。基线超过上限时保留读数并停止调优，等于上限时通过。终测超限仅告警 |
| `aisbench.accuracy_drift_threshold_pp` | `float` | `2.0` | 终测首轮精度与基线的绝对差不超过 2 个百分点时完成测量，超过时补满 3 轮 |

> 这三项**只在用户显式配置时写进 `resolved.aisbench_args`**；默认值单源在
> `tuner.measurement`（`round_plan` 读取时补），解析器不再自建一份缺省——避免两处默认漂移。
> 它们**不支持 CLI 覆盖**，只从 YAML 配置。
>
> 轮级预热固定为 0（不单烧预热轮，轮内 `aisbench.perf.num_warmups` 保留）；精度轮数、两个精度剔除参数是**规则本身**，固化为常量：配置里写这些键会被拒绝
> （显式写 `null` 同样报错）。

---

## 4. `deployment`（PD 分离 / 多机显式服务图，可选）

配置 `deployment` 后，不再使用顶层 `serve_command` 起单机混部服务，而是由 [`plan.py`](../../src/domain_agents/common/model_service/plan.py) 与 [`aisbench_pd.py`](../../src/tuner/executors/aisbench_pd.py) 校验并经 `aisbench-agent` 部署。

### 4.1 顶层与 `nodes[]`

| 字段 | 说明 |
|---|---|
| `schema_version` | 固定 `"model-service-v1"` |
| `mechanism` | AISBench PD 部署固定为 `"pd_disaggregated"` |
| `health_timeout_seconds` | 部署就绪超时（秒）；用户租约字段已删除 |
| `interconnect` | 互联声明，如 `{type: ethernet, hccl: null}` |
| `nodes[].id` / `host` | 节点标识与 IP/主机名 |
| `nodes[].transport` | `"local"`（当前容器内）或 `"ssh"`（跨机 Docker） |
| `nodes[].ssh` | `transport: ssh` 时必填 `{destination, port}` |
| `nodes[].container` | `transport: ssh` 时写 `{name: ...}` 或 `{id: <64位hex>}`；**单机 `transport: local` 请勿填写此字段** |
| `nodes[].workspace` | 该节点专用工作目录（须为绝对路径且至少 4 段） |
| `nodes[].cards` / `runtime_device_ids` | 物理卡号与容器内逻辑卡号 |
| `nodes[].ports` | 该节点允许使用的全部端口列表（`PF-5` 校验可用性） |

> 节点内不再声明 `python` / `serving_python`：解析时按 `envs` 派生并写回 bindings，用户配置里出现即报错。

### 4.2 `services[]` 与 `endpoint`（PD 校验硬约束）

- **服务数量与角色**：须恰包含 1 个 `prefill`、1 个 `decode`、1 个 `router`（共 3 个服务）。
- **`prefill` / `decode`**：
  - `argv` 必须以 `["vllm", "serve", <model_path>, ...]` 开头，**禁止 `/bin/bash` 等包装脚本**；
  - `--kv-transfer-config` JSON 必须包含 `kv_connector`、`kv_role`（`kv_producer` / `kv_consumer`）、`kv_port` 以及非空字符串 **`engine_id`**；
  - `ports` 列表必须与 `{--port, kv_port}`（若环境变量含 `HCCL_IF_BASE_PORT` 则再加该端口）**严格一致**。
- **`router`**：
  - `cards` 必须为空 `[]`，且 `depends_on` 覆盖 `prefill` 和 `decode`；
  - `argv[0]` 须为 Python 解释器（如 `python3` 或 `/usr/local/.../python3`）；
  - `argv[1]` 为 `.py` 脚本路径（可写绝对路径，或写相对路径并配合 `cwd` 自动拼接）；
  - 须包含 `--host`、`--port`、`--prefiller-hosts/ports`、`--decoder-hosts/ports`，且与 `endpoint` 及对端绑定一致。

---

## 5. 预算与域策略配置

### 5.1 `round_budget` / `time_budget`（可选，默认不设上限）

| 字段 | 类型 | 说明 |
|---|---|---|
| `round_budget.total_rounds` | `int` | 全局业务轮次上限（与 `kernel.max_rounds` 及 `--max-rounds` 互斥） |
| `round_budget.weights` | `dict[str, float]` | 按域分配轮次权重，如 `{kernel: 0.25, quant: 0.50, hyperparam: 0.25}` |
| `round_budget.exact_rounds` | `dict[str, int]` | 指定某域固定轮次 |
| `time_budget.total_minutes` | `float` | 全局时间预算（分钟） |
| `time_budget.weights` / `exact_minutes` | `dict` | 按域分配时间权重或固定分钟数 |

| `token_budget.total_tokens` / `metric` | `dict` | 总 token 预算（支持 k/m 后缀）和计量口径 `total`（默认）或 `io` |

### 5.2 `kernel`（Kernel 域内部控制）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `max_rounds` | `int \| null` | `null` | 算子优化任务数上限（`< 3` 会触发冒烟口径告警） |
| `no_gain_rounds` | `int \| null` | `3` | 连续 N 个完成算子无整网收益则停止；`null` 禁用（`< 2` 告警） |
| `no_gain_pct` | `float` | `0.0` | 判定有收益的最小净增量阈值（%） |
| `health_timeout_sec` | `int \| null` | `null` | AISBench 服务就绪等待秒数，向导写入 3600。显式部署图超时优先，仍受全局预算限制。 |
| `cann_auto_clone` | `bool` | `true` | 命中 CANN 算子时是否允许自动克隆配套源码 |
| `candidate_readmission_ban` | `bool` | `true` | 是否禁止上一轮非构建原因被拒的算子在下一轮重入 |

### 5.3 `optix`（`hyperparam` 域）

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `optix.search_trials` | `int \| null` | `15` | OptiX 搜索候选尝试上限（不含基线与独立复测）；显式设为 `null` 时沿用 OptiX 原生流程 |
| `optix.allow_concurrency_search` | `bool` | `false` | 是否允许探索压测并发 |
| `optix.metrics_enabled` | `bool` | `false` | 是否启用 OptiX Metrics 连续采样 |
| `optix.metrics_interval_seconds` | `number` | `1.0` | Metrics 采样间隔（秒，有限正数） |
| `optix.forbidden_changes` | `list[str]` | `[]` | 禁止调整的启动参数名列表 |
| `optix.ttft_limit_ms` | `float \| null` | `null` | TTFT 绝对上限（毫秒）。**只作用于 hyperparam/OptiX**；kernel/quant 的 brief 不携带该约束 |
| `optix.tpot_limit_ms` | `float \| null` | `null` | TPOT 绝对上限（毫秒）。作用域同 `ttft_limit_ms` |

---

## 6. 预检门禁对照表（`PREFLIGHT`）

配置解析后，编排器在 `PREFLIGHT` 阶段按以下门禁拦截异常环境：

| 门禁 | 对应配置 / 依赖 | 说明 |
|---|---|---|
| `PF-1` | `model_path` / `serve_command` | `e2e_config.yaml` 解析成功且含启动命令 |
| `PF-2` | `model_path` | 模型权重目录存在 |
| `PF-3` | `vllm`、`npu-smi`（多机含 `torch_npu`） | 基础命令行工具与环境就绪 |
| `PF-4` | `npu_devices` | 卡号配置非空 |
| `PF-5` | `port` / `deployment.nodes[].ports` | 所需端口未被占用 |
| `PF-7` | `envs.aisbench_env` / `ais_bench` CLI | AISBench 运行时与 `ais_bench` CLI 可用 |
| `PF-8` | `aisbench.gpqa_dataset_dir` | 目录内存在 `gpqa_diamond.csv` |
| `PF-10` | `env.versions` | 版本快照 `baseline/env_versions.json` 生成完成 |
| `PF-11` | `msprof-mcp`、`msprof-analyze` | 控制面画像分析工具可用 |
| `PF-12` | `MSMODELING_ROOT`、`OPTIX_PYTHON` | `hyperparam` 域依赖就绪（`--skip-domains hyperparam` 时跳过） |

使用 `/msagent-setup` 可交互生成 YAML，见[设计及字段处理规则](msagent_setup_design.md)。已退役用户入口包括 bench/profiling、profiler开关/目录、旧环境入口、旧tuning段、无效knowledge覆盖、节点解释器覆盖及无消费者的Kernel字段；正式解析器报错并提示迁移，不静默忽略。历史实验不能直接作为新配置执行。
