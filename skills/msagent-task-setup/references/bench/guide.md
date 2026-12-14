# 评测场景与模型参考

仅为 MSAgent YAML 选择参数。以下路径相对于本文件所在的 `bench/` 目录。将适用值写入意图，保留来源；不生成独立的 AISBench 任务。

MSAgent 的 AISBench 精度和性能评测均固定使用 `temperature: 0`。下方 GPQA 参考配置已按此规则调整。性能配置写入 `aisbench.perf.temperature: 0`，精度温度由运行端固定，无需添加额外的 YAML 字段。

## 性能场景

用户点明场景时设置意图顶层的 `benchmark_scenario`。场景只提供性能负载，GPQA 输出单独确定。

| 场景 | 输入 / 输出 token | 选择依据 |
|---|---|---|
| [general_decode](references/perf/scenarios/general_decode.json) | 128 / 128 | 通用短输入、短输出 |
| [long_cot](references/perf/scenarios/long_cot.json) | 128 / 512 | 长推理输出 |
| [prefill_long_context](references/perf/scenarios/prefill_long_context.json) | 2048 / 128 | 长输入预填充 |

显式场景覆盖推荐配方的输入输出长度，用户在 `config.aisbench.perf` 中明确的值优先。没有选择场景时，沿用适用的模型配方或有来源的推荐值。两者都未指定长度时，向用户说明默认合成负载为 128 / 32。

[并发参数](references/perf/defaults.json)用于未指定并发且无适用配方的情况。原生 JSON 中的 `timeout_seconds`、`reset_cache` 等字段不要直接复制到 YAML。请求数、预热和上下文约束见[评测规则](../benchmark-policy.md)。

## GPQA-Diamond

按准确模型名查 `references/acc/<模型名>/gpqa_diamond.json`。以下索引中的模型存在各自的生成设置，不能只凭名称相近套用。

- [DeepSeek-V4.1-Flash-1017](references/acc/DeepSeek-V4.1-Flash-1017/gpqa_diamond.json)
- [GLM-5.3](references/acc/GLM-5.3/gpqa_diamond.json) 和 [GLM-5.3-Flash](references/acc/GLM-5.3-Flash/gpqa_diamond.json)
- [Kimi-K3](references/acc/Kimi-K3/gpqa_diamond.json) 和 [Kimi-K3.1-Pro](references/acc/Kimi-K3.1-Pro/gpqa_diamond.json)
- [Minimax-m3.1-flash](references/acc/Minimax-m3.1-flash/gpqa_diamond.json)
- [Mistral-Large-4-1T-A52B](references/acc/Mistral-Large-4-1T-A52B/gpqa_diamond.json)
- [Qwen3.8-Flash-Next](references/acc/Qwen3.8-Flash-Next/gpqa_diamond.json)
- [Step-5-Preview](references/acc/Step-5-Preview/gpqa_diamond.json)

参考数据来自 [AutoEval-Standard](https://github.com/SJTUyh/AutoEval-Standard)。只有明确适用且在支持范围内的输出上限，才映射为 `aisbench.accuracy_max_out_len`。标准要求超出 32768 时说明差异，无法满足时暂停确认。不要降低输出上限以适配现有上下文，也不要把精度任务的 `generation_kwargs`、`top_p`、`reasoning_effort` 等写入性能负载。
