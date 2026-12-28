# 三组实验与当前代码的对照

取证采用指定 run 下的 events/events.jsonl、state/phase.json、state/domain-r3.json、kernel/c0-r1/ 下的结果、退出和安装记录，以及与报错相关的 SDK 工具输出。为核实 GLM4 的基线报错，另查同级同名实验的 r1～r4 停止记录及 r4 原生输入输出。时间统一为 UTC。文件最后修改时间只能说明现存版本的写入时间。历史 code_id 是安装体摘要，不能当成 Git 提交号。

|运行|code_id|交付与终态|
|---|---|---|
|chatglm3-6b-full-1219|99be48e241fc37f1|Kernel 收账完成，期间发生停止和最终评测阻塞，#871 closed|
|glm4-9b-chat-1219-r5|74742dd216e94fb8 → 0d34a487fabdf346（#599）|量化阶段停滞、后续停止，Kernel 收账完成，#864 closed|
|tuner-qwen3-next-80b-a3b-instruct-20261217151701|d5bec469dfd02418|Kernel 收账两次失败，进入下一域，#946 closed|

## ChatGLM3-6B

- #464 的 domain.collect 交付 1 支 Kernel 提案，#466 在 12-19 11:09:49 切到超参。kernel_exit.json 记录 succeeded、exit_code=0，同时 observed_returncode=1。原始结果为 schema 1.3，未带 round_usage。
- 工具输出曾出现 `model service node local missing serving_python`。现存 evidence/workflow/runtime-install.json 标记 installed，覆盖 linear_op.py、rotary_embedding.py、w8a8_dynamic.py，最后修改时间 12:20:04，晚约 70 分钟。没有足够证据将这次安装失败唯一归因于该报错，也不能从晚写的回执倒推 11:09 时的服务已加载补丁。
- #600 为信号 15 停止。#624 的超参进程无结果，尾日志有网关 429 额度问题。#626 转 FINAL_BENCH，#630 报 `AISBench did not register the deployed service`，#631 直接 blocked，#632 有 run_unblocked，#854 超参交付完成。恢复轨迹包含重新进入超参的记录，不能据此推断普通 --unblock 会自动回退上一个域。

## GLM4-9B-Chat

- r1 #17 为部署登记缺失。**冻结负载报错出现在 r4 #21**，code_id 为 99be48e241fc37f1。r5 #23 已经由基线进入量化。r4 的 baseline/aisbench/acc/top_input.json 与 a/ba/results 下 stage-result.json 的实际差异如下。

|GPQA 字段|派单 evaluation.params|原生 actual_load|
|---|---|---|
|max_out_len|12288|12288|
|timeout_seconds|5062|5062|
|concurrency|16|16|
|generation_kwargs.temperature|0|0|
|generation_kwargs.top_p|未显式传入|0.95|

任务 gpqa_gen_0_shot_cot_chat_prompt 注册的 top_p 默认值为 0.95。当前分支包含 [3eb2543e](https://gitcode.com/ykstart/msagent/commit/3eb2543e)，R:233–244,297–301 允许此默认值。tests/tuner/test_aisbench_baseline_native.py 的 default_generation_kwargs 与 changed_generation_kwargs 对照均通过，额外 top_p=0.5 仍被拒。该结论只针对这个默认值分支。

- r5 #215 有量化子进程无卷和网关 429，#217 为 DOMAIN_QUANT 连续 3 个 tick 无可派任务导致 stalled。#280 量化交回业务 failed，#282 仍进入 Kernel。不能把 stalled 归到 r4 的 GPQA 校验上。
- #545 Kernel 收账完成，#547 在 12-19 15:20:06 切到超参。kernel_exit.json 同样有 succeeded 与 observed_returncode=1。SDK 工具结果保存了安装错误 `runtime promotion failed … RuntimeError: default vllm_ascend import is unavailable`。现存安装回执于 15:44:16 写入，晚约 24 分钟，列出 utils.py、ops/linear.py、ops/triton/rope.py。#597 另有信号 15 停止。
- r5 的结果含 round_usage，任务书 process 没有 round_budget，历史 #545 却通过。应按不同安装体解释，不能用当前代码倒推历史必然行为。

## Qwen3-Next-80B

- Kernel 提案有 5 项文件变更，kernel_result.json 自报 completed、schema 1.4。现场有 runtime-baseline.json，未找到对应的 runtime-install.json。Kernel 退出记录同样包含 observed_returncode=1 和 succeeded。SDK 工具输出还出现过控制套接字路径过深及 missing serving_python。单凭这些无法还原最初 domain_contract 拒绝的精确字段。
- **#528 和 #534** 的错误原文为 `round budget verification failed: round usage without a frozen plan`，错误类 contract_violation。state/domain-r3.json 的 spawn_attempts=2、round_outcome=failed。#536 仍转超参，#932 超参完成，#945 最终评测转 CLOSE。没有证据表明这 5 项变更已在最终服务生效。
- 原始用量字段如下。任务书没有 process.round_budget，未见冻结预算计划。

```json
{"allocation_id":"kernel-c0-r1","assigned_rounds":null,"completed_rounds":5,"quota_status":"finished","shortfall_reason":"candidates_exhausted","state_ref":"states/"}
```

在当前分支空临时目录中，把该对象交给 domain_agents.common.round_budget.validate_usage 可通过；用相同的无计划 brief 调用 tuner.round_budget.verify_usage，不带该字段返回 None，带该字段在第 98 行复现 ValueError。该对照隔离了预算逻辑，未执行完整历史卷的运行时安装。当前正常 collect 会先检查安装回执，故同一份历史目录可能在更早一层被拒。

## 当前仍应核查的契约差异

1. Kernel 的 agent.md:72 写了 round_usage.state_ref 固定为 states/，同包 delivery.py:39–45 只在有 round_budget 时生成该字段。domain_contract.py:327–340 检查版本和形状，state_machine/validators.py:571–584 复核轮数，Tuner 最后才校验是否有计划。可在提示词和生成端明确无授权时省略，并在安装前做一次相同的预检。
2. Kernel 的 aisbench.py:57–112,198–268,310–343 还检查 serving_python、不同节点的源码、控制套接字长度、任务根、来源绑定、原生测量摘要和冻结派单。它与 runtime_install.py:68–115 的安装解释器选择是不同调用点。当前分支含 [3da666db](https://gitcode.com/ykstart/msagent/commit/3da666db) 和 [56bdcca7](https://gitcode.com/ykstart/msagent/commit/56bdcca7)，单机安装从 aisbench_env、cli_runtime、当前解释器依次取值，收账侧还会检查已安装文件。历史故障是否已在原机器消失需要现场加载证据。
3. 三个目录均有旧 invocation_receipt.json，未见现行的 workflow/launcher-delivery.json。当前收尾还使用 workflow/launcher-finalization.json。旧退出协议、当前验证顺序和最终服务真实加载是三件需要分别举证的事。

## 本地验证及限制

在 Windows Python 3.13.9 使用 UTF-8、独立临时目录、禁用全局插件自动加载并显式启用 pytest_asyncio，选跑 13 个文件，347 通过，10 失败，7 跳过。覆盖 AISBench 原生验收、轮次、域状态机、预检、交接、最终合成、Kernel 契约/安装/生命周期/状态机、任务门禁、调起收账和协调器。560 个通过的 subtest 不重复计入总数。

- 1 个 test_predicates 与 8 个 test_coordinator 用例在环境检查或后续预期上失败。本机缺 claude_agent_sdk，网关配置也未满足。部分协调器用例未到预期的基线故障注入点，未能独立判定全部 8 项的根因。
- 1 个 test_domain_spawn_collect.py::test_spawn_multinode_busy_probe_carries_metrics 在 src/tuner/executors/domain.py:1074 抛 KeyError('npu-a')。测试构造的 service_ports 映射缺对应 host，代码在检查卡忙前已索引失败。仍需区分上游实际部署输入和测试夹具是否同步。
- 未运行 NPU 或真实模型评测。测试结果不能证明三个历史环境已经修复。源码索引经过压缩回读和搜索验证，完整性范围见[主清单](README.md)。
