# 流程设计

这套量化调优流程由哪些状态组成、每个状态靠什么判定能不能往下走、判完往哪里去。
表里英文是注册物里的 id（可直接搜代码），中文是这个 id 代表的意思。
改流程前先读本文；改造步骤与改完验证见 `extend.md`。

## 状态

| 状态 | 谁执行 | 这一步要得到什么 |
|---|---|---|
| `GOAL` | 人 | 目标事实：模型路径、模型身份、量化权重写到哪、用什么设备、每个数据集允许掉多少 |
| `ENV_QUANT` | agent | 环境可用：`workdir/msmodelslim` 源码在、CLI 能跑、要用的卡可见、磁盘放得下基础权重 |
| `FP_EVAL` | agent | 未量化模型在目标数据集上的基线分数（run 级，只测一次） |
| `STRATEGY` | agent | 本轮量化配置与决策记录（用哪套配置、为什么、和上一轮差在哪） |
| `ADAPT` | agent | 模型能被这套配置量化：适配器已注册、接口已实现 |
| `QUANTIZE` | 脚本 | 量化权重落盘，附持久化日志与产物清单 |
| `EVALUATE` | agent | 量化后各数据集的分数与证据，并写进 `history/accuracy` |
| `SUMMARY` | agent | 给人看的报告与可回溯索引，结论与流程判定一致 |
| `ESCALATE` | 人 | 对失败做出决定：从哪一步继续，或者中止 |
| `COMPLETED` / `FAILED` | — | 终态：`outcome=pass` / `outcome=fail` |
| `UNEXPECTED` | — | 兜底终态：某个状态所有出边门禁都不通过时落到这里 |

## 状态流转

| 当前状态 | 边 | 什么条件下走这条 | 去哪 | 判据 |
|---|---|---|---|---|
| `GOAL` | `goal_ok` | 目标字段齐全且合法 | `ENV_QUANT` | `goal_ok`：必填项、设备枚举、模型路径存在、`save_path` 在 workdir 内、每个数据集 `max_loss>0` |
| `GOAL` | `goal_retry` | 字段不合法，重来一次 | `GOAL` | `goal_retry`：上面任一条不满足 |
| `GOAL` | `goal_abort` | 人决定放弃 | `FAILED` | `flow_gate` decision：observation 的 `decision=abort` |
| `ENV_QUANT` | `env_ok_fp_eval` | 环境通过，goal 没给基线 | `FP_EVAL` | `env_quant_ok` + 路由按「goal 无 `fp_baseline`」选这条 |
| `ENV_QUANT` | `env_ok_strategy` | 环境通过，goal 已有基线 | `STRATEGY` | 同一个门禁，路由按「goal 有 `fp_baseline`」换边 |
| `ENV_QUANT` | `env_retry` | 可恢复的环境问题 | `ENV_QUANT` | `flow_gate` retry：`env_retryable`/`device_unavailable` 且 `env_retries` 有余额 |
| `ENV_QUANT` | `env_disk_low` | 磁盘放不下基础权重 | `ESCALATE` | `flow_gate` failure：`resource_exhausted`/`disk_low` |
| `ENV_QUANT` | `env_fatal` | 驱动或机器不可恢复 | `FAILED` | `flow_gate` failure：`fatal` |
| `ENV_QUANT` | `env_fail` | 原因说不清 | `ESCALATE` | `flow_gate` failure：`unknown` |
| `FP_EVAL` | `fp_eval_ok` | 基线覆盖全部数据集且证据齐全 | `STRATEGY` | `fp_eval_ok`：`model_kind=fp`、覆盖 `per_dataset`、每项分数/摘要/证据齐全且 sha 对得上 |
| `FP_EVAL` | `fp_eval_retry` | 基线不完整或起服务失败 | `FP_EVAL` | `fp_eval_ok` invalid 模式，或 `fp_eval_env_failed` |
| `FP_EVAL` | `fp_eval_fail` | 重试用尽或原因未知 | `ESCALATE` | `flow_gate` failure：`unknown`/`fp_eval_unknown` |
| `STRATEGY` | `strategy_summary` | 最近一轮全部达标，策略侧表示收口 | `SUMMARY` | `summary_ready`：按 goal 重算 `baseline - score ≤ max_loss` |
| `STRATEGY` | `strategy_next` | 还要继续优化，预算没耗尽 | `ADAPT` | `strategy_ok`：配置合法；`continue_tuning=true` 或尚未达标 |
| `STRATEGY` | `strategy_retry` | 配置本身不合法 | `STRATEGY` | `strategy_ok` invalid 模式 |
| `STRATEGY` | `strategy_none` | 查完没有可行方案 | `ESCALATE` | `flow_gate` failure：`strategy_no_solution` |
| `ADAPT` | `adapt_ok` | 适配就绪 | `QUANTIZE` | `adapt_ok`：适配器已注册、代码在、`model_type` 可解析、协议真实现 |
| `ADAPT` | `adapt_fail` | 适配解决不了 | `ESCALATE` | `flow_gate` failure：任何失败 |
| `QUANTIZE` | `quant_ok` | 退出码 0 且产物合格 | `EVALUATE` | `quant_ok`：日志含 `[quantize] exit_code=0`、有 `.safetensors`、≥64 MB、带 `config.json` |
| `QUANTIZE` | `quant_retry` | 临时失败 | `QUANTIZE` | `flow_gate` retry：`transient` 且 `quant_retries` 有余额 |
| `QUANTIZE` | `quant_env_fail` | 环境问题 | `ENV_QUANT` | `flow_gate` failure：`env_retryable` |
| `QUANTIZE` | `quant_scheme_fail` | 这份配置跑不了 | `STRATEGY` | `flow_gate` failure：`quant_config_invalid`/`adapter_or_model` |
| `QUANTIZE` | `quant_model_fail` | 模型与配置不适配 | `ESCALATE` | `flow_gate` failure：`adapter_or_model` |
| `QUANTIZE` | `quant_fatal` | 不可恢复 | `FAILED` | `flow_gate` failure：`fatal` |
| `QUANTIZE` | `quant_fail` | 资源、中断或未知 | `ESCALATE` | `flow_gate` failure：`resource_exhausted`/`interrupted`/`unknown`/`transient` |
| `EVALUATE` | `eval_fail` | 权重或服务加载失败 | `ESCALATE` | `flow_gate` failure：`runtime_load_failed` |
| `EVALUATE` | `eval_retry` | 评测无效，重测 | `EVALUATE` | `eval_valid` invalid 模式 |
| `EVALUATE` | `eval_done` | — | `STRATEGY` | `eval_valid` |
| `ESCALATE` | `escalate_retry` | 决定不合法，重填 | `ESCALATE` | `escalate_gate` retry：`decision` 非法或目标不在允许范围 |
| `ESCALATE` | `escalate_abort` | 人决定中止 | `FAILED` | `escalate_gate` abort：`decision=abort` 且 `reason` 非空 |
| `ESCALATE` | `resume_goal` | 人决定回到 GOAL | `GOAL` | `escalate_gate` resume：`resume_to=GOAL` |
| `ESCALATE` | `resume_env` | 人决定回到 ENV_QUANT | `ENV_QUANT` | `escalate_gate` resume：`resume_to=ENV_QUANT` |
| `ESCALATE` | `resume_fp_eval` | 人决定回到 FP_EVAL | `FP_EVAL` | `escalate_gate` resume：`resume_to=FP_EVAL` |
| `ESCALATE` | `resume_strategy` | 人决定回到 STRATEGY | `STRATEGY` | `escalate_gate` resume：`resume_to=STRATEGY` |
| `ESCALATE` | `resume_adapt` | 人决定回到 ADAPT | `ADAPT` | `escalate_gate` resume：`resume_to=ADAPT` |
| `ESCALATE` | `resume_quantize` | 人决定回到 QUANTIZE | `QUANTIZE` | `escalate_gate` resume：`resume_to=QUANTIZE` |
| `ESCALATE` | `resume_evaluate` | 人决定回到 EVALUATE | `EVALUATE` | `escalate_gate` resume：`resume_to=EVALUATE` |
| `ESCALATE` | `resume_summary` | 人决定回到 SUMMARY | `SUMMARY` | `escalate_gate` resume：`resume_to=SUMMARY` |
| `SUMMARY` | `summary_pass` | 报告合格且结论 pass | `COMPLETED` | `summary_gate` pass：索引完整、结论与 `run_outcome` 一致 |
| `SUMMARY` | `summary_retry` | 报告或索引不合格 | `SUMMARY` | `summary_gate` retry：门禁判无效且 `summary_retries` 有余额 |
| `SUMMARY` | `summary_fail` | 结论 fail，或报告重试用尽 | `FAILED` | `summary_gate` fail |

边上的 `max_takes` 是整条 run 的硬上限，不是重试预算；预算在 `budgets` 里，靠边的 `on_take` 扣减。

## 路由

一个状态有多条出边同时通过时，`routing/route.py` 按下面的顺序取第一条：

| 状态 | 顺序（英文 id（中文）） |
|---|---|
| `GOAL` | `goal_abort`（人放弃） > `goal_ok`（目标通过） > `goal_retry`（目标重来） |
| `ENV_QUANT` | `env_fatal`（致命） > `env_disk_low`（磁盘不足） > `env_retry`（可重试） > `env_fail`（未知） > `env_ok_fp_eval`（去 FP_EVAL） > `env_ok_strategy`（去 STRATEGY） |
| `FP_EVAL` | `fp_eval_fail`（失败） > `fp_eval_retry`（重试） > `fp_eval_ok`（通过） |
| `STRATEGY` | 策略侧 `continue_tuning=true` → `strategy_next`（继续）；`false` → `strategy_summary`（收口，需达标）> `strategy_next` > `strategy_retry` > `strategy_none` |
| `ADAPT` | `adapt_fail`（失败） > `adapt_ok`（通过） |
| `QUANTIZE` | `quant_fatal`（致命） > `quant_env_fail`（环境） > `quant_scheme_fail`（配置） > `quant_model_fail`（模型） > `quant_retry`（重试） > `quant_fail`（其它失败） > `quant_ok`（通过） |
| `EVALUATE` | 只有一条出边 `eval_done`，不走路由 |
| `SUMMARY` | `summary_pass`（通过） > `summary_retry`（重试） > `summary_fail`（失败） |
| `ESCALATE` | `escalate_retry`（重填） > `escalate_abort`（中止） |

## 门禁判据

| 门禁 | 脚本 | 具体判什么 |
|---|---|---|
| `goal_ok` | `goal_ok.py` | observation 六个必填字段；`device_type` ∈ {npu, cpu}；`model_path` 存在；`save_path` 落在 `workdir` 内；`npu` 必须有 `device_indices`；`per_dataset` 每项 `max_loss > 0`；不得出现 `mode` / `target` / `eval_datasets` |
| `goal_retry` | `goal_ok.py` | 同上，任一不满足就通过（表示「重来」） |
| `goal_abort` | `flow_gate.py` | observation 的 `decision=abort` |
| `env_ok_fp_eval` / `env_ok_strategy` | `env_quant_ok.py` | `workdir/msmodelslim` 有源码（含 `setup.py`/`install.sh`/`pyproject.toml`）；`msmodelslim --help` 退出 0；`npu` 时 `npu-smi` 能看到全部 `device_indices`；基础权重体积 > 0 且磁盘剩余放得下 |
| `env_retry` | `flow_gate.py` | `status=failed` 且 `state_failure` ∈ {`env_retryable`, `device_unavailable`}，`env_retries` 还有余额 |
| `env_disk_low` | `flow_gate.py` | `state_failure` ∈ {`resource_exhausted`, `disk_low`} |
| `env_fatal` | `flow_gate.py` | `state_failure=fatal` |
| `env_fail` | `flow_gate.py` | `state_failure=unknown` |
| `fp_eval_ok` | `fp_eval_ok.py` | `fp_baseline.json` 存在且 `model_kind=fp`；模型路径存在；覆盖 `per_dataset` 全部数据集；每项有 `score`、`config_digest`、非空 `evidence`，`sha256` 对得上 |
| `fp_eval_retry` | `fp_eval_ok.py` | 门禁判基线无效，或 `state_failure=fp_eval_env_failed` |
| `fp_eval_fail` | `flow_gate.py` | `state_failure` ∈ {`unknown`, `fp_eval_unknown`} |
| `summary_ready` | `summary_ready.py` | 最新一轮 `eval_result` 按 goal 重算：每个数据集 `baseline - score ≤ max_loss` |
| `strategy_ok` | `strategy_ok.py` | `quant_config.yaml` 能过 `PracticeConfig`；`strategy.json` 有非空 `decision`、`round ≥ 1`、`quant_config.sha256` 与配置实际哈希一致、`history_refs` 指向的文件都存在 |
| `strategy_retry` | `strategy_ok.py` | 同上，任一不满足就通过 |
| `strategy_none` | `flow_gate.py` | `state_failure=strategy_no_solution` |
| `adapt_ok` | `adapt_ok.py` | `adapt_result.json` 里 `adapter.key/source/code_path/registered`；`code_path` 存在；`model_type` 能在 `PluginModelFactory` 解析；`protocols` 每个都能在 `interface_hub` 找到且适配器真继承 |
| `adapt_fail` | `flow_gate.py` | 任何 `status=failed` |
| `quant_ok` | `quant_ok.py` | 日志在 `workdir` 内、非空、最后一条 `[quantize] exit_code=0`；产物目录存在、有 `.safetensors`、总大小 ≥ 64 MB、带 `config.json` |
| `quant_retry` | `flow_gate.py` | `state_failure=transient` 且有 `quant_retries` |
| `quant_env_fail` | `flow_gate.py` | `state_failure=env_retryable` |
| `quant_scheme_fail` | `flow_gate.py` | `state_failure` ∈ {`quant_config_invalid`, `adapter_or_model`} |
| `quant_model_fail` | `flow_gate.py` | `state_failure=adapter_or_model` |
| `quant_fatal` | `flow_gate.py` | `state_failure=fatal` |
| `quant_fail` | `flow_gate.py` | `state_failure` ∈ {`resource_exhausted`, `interrupted`, `unknown`, `transient`} |
| `eval_valid` | `eval_valid.py` | `eval_result.json` 有 `runtime_load.ok=true`；`datasets` 覆盖 goal 的数据集；每项有 `score` 与 `config_digest` 及非空证据；`history/history.yaml` 与 `history/accuracy.yaml` 已写 |
| `eval_retry` | `eval_valid.py` | 同上，任一不满足就通过 |
| `eval_fail` | `flow_gate.py` | `state_failure=runtime_load_failed` |
| `summary_pass` / `summary_retry` / `summary_fail` | `summary_gate.py` | 报告存在且引用索引；索引按轮次覆盖六类且无 `MISSING`；每行 `path` 存在、`sha256` 与实际一致；结论行与 `run_outcome` 一致。`pass` 要求合格且结论 pass，`retry` 要求不合格且有预算，`fail` 收尾 |
| `escalate_retry` | `escalate_gate.py` | `decision` 不是 `resume`/`abort`，或 `resume_to` 不在该失败码允许的目标里 |
| `escalate_abort` | `escalate_gate.py` | `decision=abort` 且 `reason` 非空 |
| `resume_*` | `escalate_gate.py` | `decision=resume`、`resume_to` 等于该边目标、且该失败码允许回到那里、`reason` 非空 |

失败边和重试边都通过 `flow_gate.py` 的模式实现：`failure` 看 `state_failure` 白名单，`retry` 额外看预算，`decision`/`resume` 看 observation 的字段。

## 上下文

每个状态的 observation 会被投影进 `context.states.<STATE>`，后续状态与门禁直接读它，不用翻文件；`work/` 下的文件是给人看的交付物。

| 事实 | 从哪来 | 谁在用 |
|---|---|---|
| 目标（模型、设备、保存路径、门槛） | GOAL 的 observation 顶层字段 | 后续所有门禁与 QUANTIZE 脚本 |
| FP 基线分数 | FP_EVAL 的 observation `baseline` | `summary_ready`、`summary_gate` 判达标 |
| 本轮配置摘要 | STRATEGY 的 `quant_config_sha256` | `biz.config_digest` 对账 |
| 最新一次评测 | EVALUATE 的 `eval.datasets` | `summary_ready`、`summary_gate` |

四个状态另外挂 context 门禁，在**记录观测时**校验字段结构，并与自己的产物对账：

| 状态 | context 门禁 | 校验什么 |
|---|---|---|
| `GOAL` | `ctx_goal` | 目标字段必填与类型；没有文件可对账 |
| `FP_EVAL` | `ctx_fp_eval` | `baseline` 每个数据集是数字；与 `fp_baseline.json` 一致 |
| `STRATEGY` | `ctx_strategy` | `quant_config_sha256` 是 64 位十六进制、`round ≥ 1`；与 `quant_config.yaml` 实际哈希一致 |
| `EVALUATE` | `ctx_evaluate` | `eval.datasets` 每项 `score` 是数字、`evidence.path` 非空；分数与证据路径和 `round_<N>/eval_result.json` 一致 |

observation 会整份投影，所以字段表外的键会被拒收，不是静默丢弃。

## 失败码

只写执行者控制不了的外部条件；自己能修的问题（字段不合规、配置过不了校验、适配没注册上、报告不合要求、决定不合法）由门禁判定后打回，不写码。

| 状态 | 码 | 含义 |
|---|---|---|
| `ENV_QUANT` | `env_retryable` | 依赖缺失、权限、临时错误，可重试 |
| `ENV_QUANT` | `device_unavailable` | 要用的卡被别的进程占着 |
| `ENV_QUANT` | `resource_exhausted` | 资源不够（这里主要是磁盘） |
| `ENV_QUANT` | `disk_low` | 磁盘剩余放不下基础权重 |
| `ENV_QUANT` | `fatal` | 驱动或机器层面不可恢复 |
| `ENV_QUANT` | `unknown` | 排查不出原因 |
| `FP_EVAL` | `fp_eval_env_failed` | 起服务或跑推理失败，基线测不出来 |
| `FP_EVAL` | `fp_eval_unknown` | 排查不出原因 |
| `STRATEGY` | `strategy_no_solution` | 按策略查完仍没有可行方案 |
| `ADAPT` | `adapter_or_model` | 模型结构或权重本身不可用，适配解决不了 |
| `EVALUATE` | `runtime_load_failed` | 推理服务或量化权重加载失败 |
| `QUANTIZE` | `transient` | 进程被杀、短暂资源抖动 |
| `QUANTIZE` | `interrupted` | 被外部中断 |
| `QUANTIZE` | `quant_config_invalid` | 脚本判定这份配置不可用 |
| `QUANTIZE` | `fatal` | 不可恢复 |

`source` 里写原始 code/type/message，供审计与人工解释，不参与路由。

## 预算

| 键 | 值 | 含义与扣在哪 |
|---|---:|---|
| `rounds` | 20 | 量化调优轮次上限，`strategy_next` 与 `quant_scheme_fail` 扣减 |
| `env_retries` | 3 | 环境重试次数（`env_retry`） |
| `fp_eval_retries` | 3 | 基线测量重试次数（`fp_eval_retry`） |
| `strategy_retries` | 3 | 配置重来次数（`strategy_retry`） |
| `quant_retries` | 3 | 量化重试次数（`quant_retry`） |
| `eval_retries` | 3 | 评测重测次数（`eval_retry`） |
| `summary_retries` | 2 | 报告重写次数（`summary_retry`） |
| `escalate_retries` | 3 | 人工决定重填次数（`escalate_retry`） |

`max_takes` 是边在整条 run 上的硬上限，用尽后只能新 run；resume 不重置。
