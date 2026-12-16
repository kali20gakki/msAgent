# Qwen3-Next-80B-A3B-Instruct 单机基线

2026-12-15，BF16、A2 8 卡、vLLM-Ascend 0.30.0。依据为本次确认的 YAML、冻结配置和单次稳态性能摘要。仅作候选方案，尚未验证 GPQA 准确率、截断率或整网优化收益。

- [旧版模型教程](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-Next.html) 的 TP4、显存比例 0.8 只作比较。本次按授权卡数和权重分片预算选 TP8、0.9。混合注意力要分开估计 KV、线性注意力状态和图缓存，检查 KV 头复制，不能把所有层按普通 GQA 计算。
- 上下文 32768、批 token 4096、序列槽 32、块大小 128、bfloat16，使用 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`。已成功完成性能基线，不能从 GPT-OSS 的图模式失败推断此模型也失败。
- 输入 2048、输出 512、并发 32、正式 512、预热 32。序列槽数等于并发仍有调度等待的可能。GPQA 提示词记录最大 2819，输出预算 16384，二者加余量 1024 共 20227。换模型版本、模板或分词器后重新测量。
- 早先一次启动未通过 PF-7。即使 YAML 中两个 Python 路径不同，也要在实际启动 shell 中核对解释器环境和 `deploy-eval-v2`。不要沿用历史路径。
