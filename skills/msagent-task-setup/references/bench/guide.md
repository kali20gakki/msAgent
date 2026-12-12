---
name: bench-param-guide
description: 为 AISBench 单次评测选择参数：精度按 references/acc 归档模型复用或按模型特征推导；性能按 references/perf 场景与 defaults 推导。
---

# 评测参数设置

给定被测模型和评测意图，产出可直接提交的参数 JSON，并标注每个值的来源。

## 目标与边界

- 只负责评测参数；不判断通过/失败，不做 baseline 对照，不管理服务。
- 并发、超时、`work_dir`、host/port 是环境参数，可按现场调整。
- 参数来源必须可追溯：reference 命中、推导规则或现场约束。

## 输入

- 评测类型：`acc` 或 `perf`。
- 模型：名称、参数量、dense/MoE、是否 reasoning、是否支持 `reasoning_effort` / `top_k`。
- 服务：`max_model_len`、`max_num_seqs`、`max_num_batched_tokens`；acc 另需 prompt 长度，perf 可选实测吞吐。
- acc：目标数据集（当前 GPQA-Diamond）；perf：目标负载场景。

## 路由

| 类型 | 参考位置 | 已收录 |
|---|---|---|
| acc | `references/acc/<模型>/<数据集>.json` | GPQA-Diamond，9 个模型 |
| perf | `references/perf/scenarios/<场景>.json` + `references/perf/defaults.json` | 3 个场景 + 并发/请求数推导规则 |

## acc 流程

1. 查 `references/acc/<模型>/gpqa_diamond.json`。
   - 命中：采用 JSON 中的 `model_type`、`task`、`generation_kwargs`；JSON 没有的字段进入推导。
   - 未命中：全部按第 2 步推导。
2. 推导字段：
   - `model_type` 固定 `vllm_api_general_chat`，`task` 固定 `gpqa_gen_0_shot_cot_chat_prompt`。
   - `temperature=1.0`；`top_p=0.95`，只有模型卡或官方 setting 明确写 1.0 时才改。
   - `reasoning_effort`：模型支持时按模型卡取值；模型卡未写但确属 reasoning 模型取 `max`；不支持就不写。
   - `top_k=0` 只在官方 setting 明确“禁用 top_k”时写。
   - 先确认服务接受上述字段；服务拒绝时省略该字段并记录偏差，不能为了对齐 reference 强行发送。
   - `max_out_len`：
     - JSON 已锁定：取 `min(锁定值, max_model_len - prompt - 1024)`，不能直接发送超出上下文的值。
     - 未锁定：按风格推导，非 thinking 模型 4096–8192，thinking 模型 16384–32768。
     - 无论哪种来源，最终都不得超过 `max_model_len - prompt - 1024`。
3. `timeout_seconds`：有同服务 perf 吞吐时用 `max(3600, ceil(198 × max_out_len / throughput × 1.5))`；没有实测时，按最终 `max_out_len` 给初值：16k 用 14400、32k 用 28800、锁定大输出（如 262144）用 43200，并受 86400 上限约束。
4. `concurrency` 取 8–16，对齐 `max_num_seqs`；accuracy 不随并发变化。
5. 正式全量 198 条不设 `num_prompts`；子集只用于 smoke。

### acc 输出

```json
{
  "model_type": "vllm_api_general_chat",
  "task": "gpqa_gen_0_shot_cot_chat_prompt",
  "generation_kwargs": {
    "temperature": 1.0,
    "top_p": 0.95,
    "reasoning_effort": "max"
  },
  "max_out_len": 32768
}
```

上例是**假设模型未被收录**时的推导示例（假设它是支持 `reasoning_effort` 的 thinking 模型），数值来自第 2 步规则，不对应任何官方条目。若被测模型已收录在 `references/acc/`，不要套用此示例，直接使用该模型 JSON 的锁定值，并按第 2 步的上下文上限约束。

落到 AISBench case：

- `task` 对应 `tester.datasets.<id>.task`（`gpqa_gen_0_shot_cot_chat_prompt`）。
- `model_type` 属于模型服务绑定（`vllm_api_general_chat`），不是 case 字段。
- `generation_kwargs`、`max_out_len` 直接写入 `cases[]`。
- `dataset_id` 取 `tester.datasets` 的键，不是 reference 的 `benchmark` 文件名（`gpqa_diamond` 是原生数据集名）。
- 补齐 `case_id`、`mode=acc`、`concurrency`、`timeout_seconds`。

## perf 流程

1. 选场景：
   - 用户给出线上 p50 输入/输出时，直接采用该形状。
   - 否则按意图选：通用 decode → `general_decode`；长上下文/prefill → `prefill_long_context`；reasoning/long-CoT → `long_cot`。
2. 读 `references/perf/scenarios/<场景>.json`，取 `input_tokens`、`output_tokens`、`request_rate=0`、`steady_state=true`、`reset_cache=false` 和 timeout。
3. 读 `references/perf/defaults.json` 定并发：
   - 通用场景：`concurrency = clamp(2 × max_num_seqs, 4, 16)`。
   - `long_cot`：`concurrency = clamp(max_num_seqs, 2, 8)`。
   - `max_num_seqs` 未取证时用 `unknown_default`（通用 8，long_cot 4），并记录限制。
   - 2× 是为了让服务批保持满载；`concurrency` 是客户端并发，可以大于 `max_num_seqs`，仍可能 `VERIFIED`。只想测纯并行能力时取 `concurrency = max_num_seqs`。
   - `concurrency × input_tokens > max_num_batched_tokens` 时请求会排队，指标反映排队后的表现；需要测真实 prefill 并发时下调。
4. 请求数与预热：
   - `formal_requests = 15 × concurrency`；硬下限必须 `> 4 × concurrency`。
   - `num_warmups = 1 × concurrency`。
5. 固定项：`request_rate=0`；`steady_state=true`；`reset_cache=false`，除非有显式清缓存授权。
6. 校验稳态：
   - `peak_concurrency == concurrency`；
   - `total == stable_requests`、`duration == stable_seconds`、`success == total`、`failed == 0`；
   - `max E2EL × 3 < 窗口时长`，否则记 `STEADY_WINDOW_TOO_SHORT`（只作 limitation）。
7. 失败时先改一个变量：
   - 没有稳态窗口：加 `formal_requests`；
   - `peak_concurrency` 达不到或出现 `SUMMARY_TIMING_MISMATCH`：确认 `request_rate=0`、`steady_state=true`，再检查请求是否超时；
   - `failed > 0`：先加 `timeout_seconds`，再降 `concurrency`。

### perf 输出

```json
{
  "case_id": "perf",
  "mode": "perf",
  "dataset_id": "synthetic",
  "concurrency": 16,
  "input_tokens": 128,
  "output_tokens": 128,
  "formal_requests": 240,
  "num_warmups": 16,
  "request_rate": 0,
  "steady_state": true,
  "reset_cache": false,
  "timeout_seconds": 5400
}
```

说明：

- 上例按 `max_num_seqs=8` 推导：`2 × 8 = 16`；其他服务按 `defaults.json` 的规则重算。
- `formal_requests` 在 schema 中不是必填，但执行层直接取这个字段，实际必须填。
- `temperature`、`seed` 和定长输出由配置生成决定，不是 case 可调项。

## 提交前自检

| 检查 | 不满足的后果 |
|---|---|
| acc 全量 198 条、不设 `num_prompts` | `ACC_PREDICTIONS_COUNT_MISMATCH` |
| `max_out_len + prompt + 1024 <= max_model_len` | 请求失败、predictions 缺失 |
| acc 的 `generation_kwargs` 服务实际支持 | 请求被拒、accuracy 证据不完整 |
| acc timeout 覆盖 198 条 × 输出长度 | 超时、日志/summary 缺失、`UNVERIFIED` |
| perf `formal_requests = 15C` 且 `steady_state=true`、`request_rate=0` | 没有稳态窗口或 `SUMMARY_TIMING_MISMATCH` |
| perf `failed == 0`（超时/OOM 可控） | `performance_validity=UNVERIFIED` |
| perf `C` 与服务容量的关系符合测试意图 | 不影响 validity，但指标可能反映排队而非真实并发 |

## 扩展方式

- acc 新模型：新增 `references/acc/<官方模型名>/`，再放该模型的数据集 JSON。
- acc 新数据集：在已有模型目录下新增 `<数据集>.json`。
- perf 新场景：新增 `references/perf/scenarios/<场景>.json`，并在路由表中登记。
- perf 并发规则调整：更新 `references/perf/defaults.json` 的 multiplier / min / max。
- 模型名严格沿用上游官方名称，便于上游数据刷新后对照。

## 参考索引

- acc：DeepSeek-V4.1-Flash-1017、GLM-5.3-Flash、GLM-5.3、Kimi-K3.1-Pro、Kimi-K3、Minimax-m3.1-flash、Mistral-Large-4-1T-A52B、Qwen3.8-Flash-Next、Step-5-Preview。
- perf：`general_decode`、`prefill_long_context`、`long_cot`；并发/请求数规则见 `defaults.json`。

## 数据来源

- `references/acc` 的数值来自 [SJTUyh/AutoEval-Standard](https://github.com/SJTUyh/AutoEval-Standard) 各模型 `GPQA_Diamond/standard_config.json`，只保留评测参数，不保留成绩、tolerance 或 range。
- `references/perf` 的并发、请求数和预热规则为经验推导，不是官方标准；实际参数按现场容量和测试意图调整。
- perf 场景的输入/输出形状是工程默认，不是官方标准；实际并发和请求数按现场容量与测试意图推导。
