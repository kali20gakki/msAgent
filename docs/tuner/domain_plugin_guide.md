# 外部 agent 接入指南

> 新轮次模式仅分配给显式支持 `round_budget/v1` 的角色；当前 Kernel 与 Quant 已接入（11-25 量化前置，链序 quant → kernel → serving → hyperparam）。后续角色须提供业务单位、内部执行控制和持久化验证器，具体见 [总业务轮数控制](round_budget.md)。

> 新角色开发请先阅读 [Role 接入开发指南](role_integration_guide.md)，其中按当前实现说明统一域链、kernel/OptiX 接入、配置定位、资源清理和新增槽位的完整步骤。本文保留早期接入说明；涉及 kernel 独立于域链或交付后由编排器逐提案复测的描述已不适用于当前域轮。

本指南说明如何把 agent 接入现役调优编排器。字段、类型和结果样例见 [域代理 I/O 规约](domain_agent_io_contract.md)；运行时以 `src/tuner/domains/` 的实现为准。

## 1. 登记一个 agent

接入归代码，不再在 run 目录手写 `domain_plugins.json`。在 `src/tuner/domains/registry.py` 的 `BUILTIN_AGENTS` 加条目，例如：

```python
"quant": {
    "entry": "quant-agent",
    "invocation": (
        PYTHON_PLACEHOLDER, "-m", "my_package.quant_agent",
        "--brief", BRIEF_PLACEHOLDER,
    ),
    "lease_window_s_default": 14400,
    "min_run_window_s": 3600,
},
```

- `entry` 是审计用标识；`invocation` 是子进程参数模板。必须带 `{brief}`，可选 `{run_root}` 和 `{python}`；不要把某台机器的解释器或配置文件绝对路径写进登记表。
- 已开放的可选槽位按 `serving → quant → hyperparam` 执行。`kernel` 是必备的外部 agent 槽位，不在这条可选链内。当前登记表已有 `kernel` 和确定性 serving 参考桩；若新增域，请为该域提供可安装的 Python 模块、角色配置和测试。`framework` 尚未开放，不能仅靠增加条目启用。
- 启动时默认调用全部已登记域；用 `python src/run.py tuner ... --skip-domains ...` 跳过可选域，不能跳过 kernel。跳过名单随 run 保存，恢复时沿用。旧 `domain_plugins.json` 不参与运行时装载；保留盘上老文件，不必删除。
- 所有 agent 都是**租借型**，不再登记 `form` 或 `impl`。brief 带卡、端口和租期；agent 在租期内自行实验，并在交卷前释放占用。正结果只交**恰一支完整配置快照**，负结果可不交提案。

现役 kernel 条目通过 `kernel_agent_entry.py` 启动，**不需要任何环境变量**：角色配置与提示词随 kernel 包分发（`src/domain_agents/kernel/agent-sdk.yaml`），缺省直接用包内那份；editable 安装时解析到检出树那份，所以机器上对该文件做的部署面改动（如换 model）自动生效。要换 profile 才用覆盖口：`--config` 显式值 > `TUNER_KERNEL_AGENT_CONFIG` 环境变量 > 随包那份。`sdk_entry.py` 型域 agent 同一套解析序（覆盖口是 `TUNER_DOMAIN_AGENT_CONFIG`），登记表 `invocation` 写 `{python} -m tuner.domains.sdk_entry --role <角色> {brief}` 即可，表内不得出现机器绝对路径。

覆盖口的两条运维纪律（真机实锤）：**设了就严格尊重**——哪怕指向不存在的文件也 fail-loud 点名该路径报错、绝不静默回退缺省；**撤口须显式 unset**——改过部署 env 脚本后，长命 shell 里已 `export` 的旧值不会被重新 `source` 撤掉，`--detach` 的子进程会原样继承它。换脚本后要么 `unset` 旧变量、要么开新窗发车。

## 2. 接收任务书

编排器将 `handoff_brief.json` 写进 `<run_dir>/domains/<slot>/c<cycle>-r<调用次数>/`，kernel 写进 `<run_dir>/kernel/c<cycle>-r<调用次数>/kernel_brief.json`。调用次数由**各槽位分别计数**，不是内层候选轮号。子进程工作目录就是该工作区，`{brief}` 被替换为任务书的绝对路径。

只从任务书读取模型、负载、基线、量具口径、租借凭证、允许读取的路径、工作区和交卷路径。量具 spec 是只读的，不要改写；缺失必要输入时明确报错，不要猜值。

kernel 的 `kernel_context/`（run 根下）是**可选的策展设施**，不是每轮必备：目录在场时，其中每个文件进任务书的 `shared_evidence.prior_artifacts` 与 `process.read_only_paths`，agent 可据此使用本地支持库的隔离自测链（`prepare`/`test`/`pack`/`deliver`，其测试计划书的必填面见 `kernel_agent/validation.py`）。目录缺席**不等于**要停车——agent 自证正确性的方式由它自己选（真机已有交卷实例：不带 `kernel_context/`，靠 msprof 微基准＋精度逐位相等交付）。脊柱只认交卷件本身：schema 过、正结果恰一支 `config_snapshot`。只有当 agent 判断自己确实缺料无法开工时才交 `needs_input` 停车，补料后按现役恢复流程处理，不要手动清理老 run。

子进程继承环境，另获租借卡可见性、`TUNER_DOMAIN_E2E_TIMEOUT_S`（自停时间）、`TUNER_DOMAIN_REAP_MARK`（残留进程收割标识）和 `TUNER_COMPONENT`（归因标识）。应在自停时间之前写完结果，不能把收账宽限当成额外运行时间。凭证只经运行环境提供，不写 `.env`，不打印密钥。

## 3. 交付结果

先将唯一的 `config_snapshot` 提案写到工作区 `proposals/`，再将 `result.json` 写到 brief 中的 `process.result_path`；用临时文件和 `os.replace` 原子交卷。kernel 的目标文件名是 `kernel_result.json`，**不要**自己拼接固定输出文件名。正结果 `completed` 或 `partial` 必须有恰一支可装载快照；`exhausted`、`failed`、`needs_input` 的提案数组必须为空。每个字段的合法形状与嵌套 `provenance.agent`／`provenance.timing` 见 I/O 规约。

自测结果、预期增益都是声明，不是编排器的最终测量；主流程会自行核对结果并测量。agent 不能通过结果文件自批、自晋升或改写量具口径。`private_state` 可放同一槽位下轮要读的私有文件**相对路径**；跨域证据只能使用任务书列出的路径。

## 3.1 被中断之后：报死因与续跑（目前只有 kernel 走这条）

kernel 进程在工作区另写两份状态件：`kernel_exit.json`（每次尝试落一次运行态、终态原子改写，含 `reason`／`message`／`last_completed_round`）和 `.kernel-checkpoints/latest.json`（agent 自己调 `checkpoint` 命令发布的已完成轮次与该轮工作区快照）。它们不是契约输入输出，是「这次调起活着没有、走到哪了」的记账面。

编排器据此决定重发、续跑还是停下来叫人：收账要等终态（result 写完也不算交卷，agent 可能死在 SDK 收尾上）；重试前核对冻结任务书与上次进程记账一字不差，有检查点就带 `--resume` 发车、agent 的工作区从检查点整体恢复并从下一轮接着跑；死因结构性不可自愈或与上次逐键一致时第一次失败就停泊，其余死因按既有上限自动重试。字段表、`reason` 词表与两条边界（没有已发布轮次＝续跑等于从零重做；要改任务书就不能续跑）见 [I/O 规约 §0.2](domain_agent_io_contract.md)。

**其他域 agent 不写这两份件时行为零变化**，仍走无卷退出／租约到期两条既有路径——想要「中断后续跑」，前置条件与要实现的完整清单（含两份输出件的逐键格式）见 [I/O 规约 §0.3](domain_agent_io_contract.md)。

## 4. 参考实现和验证

- `domains/serving_config_stub.py`：不调用模型的确定性参考实现，展示读 brief、写完整快照、原子交卷与负结果。它不是已经完成实际 NPU 实验的优化 agent。
- `src/domain_agents/kernel/kernel_agent_entry.py`：kernel 外部 agent 的启动桥、独立验账和租借收尾；中断记账与续跑在同包的 `lifecycle.py`／`checkpoints.py`。
- `domains/sdk_entry.py`：通用 SDK 角色启动器；配置缺省用随包那份，`--config` 与 `TUNER_DOMAIN_AGENT_CONFIG` 是覆盖口。
- `tests/tuner/test_domain_reference_plugin.py`：参考桩的真实子进程接入测试；`test_domain_handoff.py` 和 `test_domain_wiring.py` 检查字段验收及调起、回账接线。

接入新 agent 时至少检查：登记表装配、参数占位符替换、任务书路径与租借凭证、正负结果验收、进程超时及收割、同槽位重调的调用次数。通过本地测试并不等于 115 环境的真机验证；装机、核对版本、发车要分开，运行中的 run 不装机。

## 后置验证开关

编排器只读取登记了 `agent-sdk.yaml` 和角色 ID 的域代理（当前为 Kernel、OptiX）。在相应角色下设置 `post_run_accuracy_test` 或 `post_run_performance_test`，两项都是布尔值，缺省关闭。Serving stub 不读取 SDK 配置。开关在每次发车时冻结；恢复不重读开关。开启后，子进程退出并清场才执行后验评测，每项使用独立 SDK 会话，两项全开时先精度、后性能。新启动的调用使用真实 AISBench 工单。在原有路由或重试前，编排器用通过收账的候选派一次 AISBench `deploy_only`，精度和性能通过 `eval_only` 复用登记的同一服务，最后交给 AISBench 释放。PD 复验使用归档里的启动参数和代理程序；不能按 AISBench 契约表达的候选会报告失败，不回退到旧起服。保存模型指纹、AISBench 原生 `task-summary` 和评测证据、指标及耗时；按 AISBench 的原生清理结果决定是否继续原流程；不改变调优交付或配额。没有候选时逐项记 `skipped_no_candidate`。历史占位工单仍可处理。中断的评测仅收集已有有效报告或确认清场，不恢复 SDK 会话，也不重复提交同一项评测。

精度使用全量 GPQA-Diamond（198 题），验收要求原生结果为 `VERIFIED`，并核对评测 case 与 `max_out_len`。性能按冻结负载及选定的统计口径验收，要求原生结果为 `VERIFIED`；`SUMMARY_TIMING_MISMATCH` 不自动降级。两项全开时共用验证会话和候选服务，先精度后性能。单项失败后正常清场仍会尝试下一项；如果进程清场无法确认，编排停在当前调用，待确认后 `resume --unblock`。已收账的评测不会重跑。

只切换已登记角色的开关，无需新增路由。交付须可复测：配置快照需保留可装载的完整配置；Kernel 有文件改动时须有匹配的运行时安装回执；OptiX PD 须有与已验证 winner 匹配的进程启动归档。缺失或变更的交付会产生具名失败。评测时限配置在 `e2e_config.yaml` 的 `aisbench` 段：`post_run_accuracy_timeout_seconds` 默认 `7200`，`post_run_performance_timeout_seconds` 默认 `1800`，均受 run 剩余预算约束。

原始服务基线使用 AISBench，先测一次性能，再测一次全量 GPQA-Diamond。设置 `aisbench.gpqa_dataset_dir` 为 tester 可读且包含 `gpqa_diamond.csv` 的目录；编排器、AISBench 和被测模型服务须在同一 Docker 容器内，tester 固定走本地。`eval_only` 工单使用当前环境的 `machine_id`，无需配置 SSH 入口或容器 ID。性能结果未通过证据校验时停在基线。

`aisbench.performance_metric_stage` 默认 `stable`。如果目标环境有 `SUMMARY_TIMING_MISMATCH`，联调时可将它设为 `total` 后新建 run。编排层会用 `steady_state=false` 重新派发原始基线和候选后置性能，仍校验原生报告、请求覆盖与统计口径。已有 run 不切换口径，`stable` 和 `total` 不混算收益。该选项不改域 agent 内部自测的 `bench_spec.json`。

新 run 的 GPQA 输出上限默认是 16384 token，可在 `e2e_config.yaml` 中通过 `aisbench.accuracy_max_out_len` 覆盖。取值为整数，至少 16，且不超过 `min(服务上下文长度 - 1024, 262144)`。默认值要求服务上下文至少约 17K；上下文更小时请显式调小该值，或提高 `max_model_len`。候选复测沿用已建立的精度基线值；要用不同的输出上限，请新建 run。
