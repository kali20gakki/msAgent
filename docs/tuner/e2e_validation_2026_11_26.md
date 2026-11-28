# 真机端到端验证记录（2026-11-26，115 / 6-7 卡）

## 1. 目的与口径

验证 `feat/workflow-quant-adapt` 的编排层改动在真机上的行为：链序（quant→kernel→serving→hyperparam）、`--goal` 删除、量化底座交付与下游 brief 替换、以及配额/收口路径。

环境：参考镜像 `e2e-env:qwen122-pd4-devicefix-20261123`（CANN 9.2.1 / vllm 0.30.0 / vllm-ascend 0.30.0 / python 3.12.16），独立容器 `wq-verify`（`privileged + host network`，挂 `/data1`），全程 `ASCEND_RT_VISIBLE_DEVICES=6,7`。模型 Qwen3-30B-A3B（TP=2，端口 8007），golden 8 条、perf 640 请求 / 并发 32。

## 2. 结论

| 面 | 结果 |
|---|---|
| 链序 quant 先于 kernel | ✅ 相位序列实测：`BASELINE → DOMAIN_QUANT`（quant 未跳过时） |
| `--goal` 删除 | ✅ intent 只有 `latency_slo`；brief `objective.user_goal={"declared": false}`；baseline 无 `user_goal` |
| 量化域调起/收账 | ✅ `domain.spawn`→`domain.collect`→`control`；缺料时 `needs_input` |
| R2：量化底座 → 下游 brief | ✅ 真实 W8A8 模型装配验证：`identity.model.path` 替换、argv 模型 token 替换、`--quantization ascend` 注入、读侧白名单含底座、契约校验 0 错 |
| 交付落地 | ✅ hardlink+copy 混合、逐文件 sha、`state/delivered-model.json`、重交付刷新、`load_base` 可读 |
| 单 run 全链收口 | ✅ `INIT→PREFLIGHT→BASELINE→KERNEL→SERVING→HYPERPARAM→CLOSE(stop_chain_completed)` + `run_retired` |
| 配额模式收口 | ✅ `stop_round_budget_fulfilled` |
| 量化真跑出权重 | ⛔ 环境缺口：`agfsm`（流程引擎）与 `msmodelslim` 在本机均不存在，PyPI 亦 404 |

单 run 全链实测 run：`/data1/yk-tuner/wq-runs/tuner-Qwen3-30B-A3B-20261125222707`（kernel exhausted 无保留改进、serving 1 提案、hyperparam 1 提案，`stop_chain_completed` + retire）。

## 3. 真机暴露并已修的三处编排层问题

1. **量化缺料应回落而非停泊**（`domain_machine._needs_input_park`）：quant 在链首报 `needs_input` 时，若有下一域则按 D2-A 回落原始 FP 继续，终报点名未启用量化底座；无下一域仍停车。
2. **kernel 配额履行后的 needs_input 应推进链**：kernel 自己已判 `stop/quota_fulfilled`，再报 `needs_input` 是在要更多轮；配额模式不能再加轮，按链序推进/配额收口，不扣死。
3. **缺省 round_budget 不再启用配额模式**（`coordinator._round_plan`）：resolver 给缺省注入 `total_rounds=10`（`value_source=default`），此前被当成显式意图，导致配额模式恒开、链被裁到只有 `round_budget/v1` 能力的域（quant/kernel），serving/hyperparam 结构性永不执行。改为只认 yaml 段（`file`）或 `--total-rounds`。

附带：`bench.min_stable_samples` 由配置面接管（任务参数 > `resolved.bench` > 内置 10；0 关闭），供小模型/短请求的稳态窗过窄时显式放宽。

## 4. 环境侧发现（不属于本次码面）

- `yk-vllm` 容器内所有 vllm env 因 `starlette 0.50` 与 `APIRouter(on_startup=...)` 冲突起不了服务，且 CANN 为 9.1.0 —— 故改用参考镜像独立容器。
- AISBench 3.1.2026 的 `stable_stage` 在小负载下稳态窗仅 4–9 个样本（`total_requests` 也只记窗内样本），本机压测吞吐因此抖动大（32% 噪声带），只适合作流程验证，不作性能结论。
- 量化域缺 `agfsm` 运行时会退化成 agent 自行搭 FP 评测（gsm8k 全量，耗时以小时计），建议在环境侧装齐后再跑量化。

## 5. 未覆盖

- 量化真交付 → 下游 brief 的**在线**闭环（缺 agfsm/msmodelslim）；已用真实量化模型做装配面验证替代。
- serving/hyperparam 与 kernel 在**同一车**内的性能增益判定（本次三者均无保留改进，符合 30B 在 2 卡上的物理预期）。
