# e2e_config.yaml配置经验库：DeepSeek-V4-Flash 的 e2e_config.yaml 配置演进与踩坑记录

> 环境：Ascend 910B3 单机 8 卡、单卡 64 GB HBM；模型 DeepSeek-V4-Flash-0731-w8a8。

## 1. 最开始依据什么配 YAML

初始 YAML 基本照抄 vLLM-Ascend 官方 DeepSeek-V4-Flash 教程的 **A2 单机 8 卡** 配方：

- TP8 / DP1
- `--enable-expert-parallel`
- `--quantization ascend`
- `--tokenizer-mode deepseek_v4`
- `--no-disable-hybrid-kv-cache-manager`
- dspark 7
- `FULL_DECODE_ONLY`
- `max_model_len: 800000`
- `max_num_batched_tokens: 8192`
- `max_num_seqs: 32`
- `block_size: 128`
- `gpu_memory_utilization: 0.90`
- `accuracy_max_out_len: 8192`
- AISBench perf：`num_prompts: 320`、`batch_size: 32`、`input_len: 2048`、`output_len: 512`
- `performance_metric_stage: stable`

当时的判断是：官方 A2 能跑，参数照抄即可。实际证明，**官方参数是“能起服务”的起点，不是“能通过 AISBench 证据门禁”的终点**。

## 2. 踩坑时间线

### 2.1 第一坑：800000 上下文起不来，KV cache 差 0.28 GiB

第一次 BASELINE 起服务，模型权重已经加载完成：

```text
Loading model weights took 39.1289 GB（每 rank）
```

随后 EngineCore 在 KV cache 初始化时失败：

```text
ValueError: To serve at least one request with the model's max seq len (800000),
14.05 GiB KV cache is needed, which is larger than the available KV cache memory (13.77 GiB).
Based on the available memory, the estimated maximum model length is 755712.
```

关键数字：

- 每卡权重：39.13 GiB
- 每卡可用 KV：13.77 GiB
- 800000 上下文需要：14.05 GiB
- 官方估算的最大可服务长度：755712
- 只差约 0.28 GiB，但 vLLM 直接拒绝启动

这不是 AISBench 的问题，也不是模型权重损坏，是 **`max_model_len` 超过了本机 64 GB × 8、`gpu_memory_utilization=0.90` 下的实际 KV 预算**。

#### 修改

把：

```yaml
max_model_len: 800000
```

改为：

```yaml
max_model_len: 720000
```

其他参数不动。720000 按同一口径约 12.65 GiB KV，留出约 1.1 GiB 余量。

修改后实测：

```text
Available KV cache memory: 13.77 GiB
NPU KV cache size: 673,716 tokens
Maximum concurrency for 720,000 tokens per request: 0.94x
```

即 720000 基本是“刚好能服务一条满长请求”的容量。对实际负载（2048 输入 / 512 输出）完全够，但如果以后要跑接近 720k 的满长并发，需要重新调 `gpu_memory_utilization` 或降低 context。

#### 经验

- 不要只抄文档的 `max_model_len`；先算每卡 KV 预算。
- 权重加载成功不代表服务能起；KV cache 初始化是独立的失败点。
- `max_model_len` 是“最长单请求容量”，不是“吞吐参数”；它过大会吃掉 KV 池，过小会限制长请求。
- 需要精确控制时，优先看 vLLM 给出的 `--kv-cache-memory` 建议，或先降到估算最大值以下再留余量。

### 2.2 第二坑：320 prompts 的 stable 窗口被 AISBench 判 `STEADY_WINDOW_TOO_SHORT`

720000 起服成功后，BASELINE 的 perf 实际跑完了：

```text
stable 窗口请求数：288 / 320
stable 窗口时长：192.1595 s
吞吐：1.4988 req/s
失败请求：0
```

但 AISBench 的 evidence 校验层把它判成：

```text
execution_status: SUCCEEDED
evidence_status: PARTIAL
performance_validity: UNVERIFIED
reason: STEADY_WINDOW_TOO_SHORT
```

`validated.json` 里的关键值：

```text
max_request_seconds = 74.0756 s
stable_seconds      = 192.1595 s
```

AISBench 的判据是：

```python
if max_request_seconds * 3 >= duration:
    raise ValueError("STEADY_WINDOW_TOO_SHORT")
```

代入：

```text
74.0756 × 3 = 222.23 s
222.23 > 192.16
```

于是 stable 窗口被判定“太短/代表性不足”，`performance_validity` 变成 `UNVERIFIED`；msagent BASELINE 要求 `VERIFIED`，所以 run 被 blocked。

#### 这不是“测不出来”，而是“测出来了但证据层不认证”

- AISBench 已经用 stable 窗口测出了 288 个成功请求的吞吐；
- 但它的 evidence 质量门禁认为：最慢请求占了窗口 1/3 以上，这个窗口不足以认证；
- 编排层拒绝 `UNVERIFIED` 是契约行为，不是编排层自己算错。

#### 中间尝试过的错误方向

一开始为了先让流程走通，试过：

```yaml
aisbench:
  performance_metric_stage: total
```

`total` 会改用完整请求窗口，确实能绕开 stable 窗口门禁；但团队要求**必须使用稳态窗口**，所以这个方向被否决，改回 `stable`。

#### 最终修改

保持：

```yaml
performance_metric_stage: stable
```

把：

```yaml
perf:
  num_prompts: 320
```

改为：

```yaml
perf:
  num_prompts: 512
  batch_size: 32
```

也就是不改变 32 并发语义，只把测量窗口拉长，让：

```text
stable_seconds > 3 × max_request_seconds
```

320 → 512 后，BASELINE perf 成功，`metric_stage=stable`，初始基线读数：

```text
throughput_median = 722.0771 output tok/s
TTFT median       = 1291.6 ms
TPOT median       = 35.9 ms
ITL median        = 85.7 ms
```

#### 经验

- `STEADY_WINDOW_TOO_SHORT` 不是“服务不稳”，而是“stable 窗口相对最慢请求太短”。
- 判据公式：`stable_seconds > 3 × max_request_seconds`。
- 调整优先级：
  1. 增加 `num_prompts`，保持并发不变（本次采用）；
  2. 降低 `batch_size`，减少排队长尾（会改变并发口径）；
  3. 固定 `request_rate`（会改变负载模型，不推荐做吞吐基线）。
- `performance_metric_stage: total` 是应急旁路，不是默认解法；如果团队要求 stable，就不要把它当长期配置。

### 2.3 第三坑：GPQA 的“上下文限制”与“输出截断”是两件事

在 Qwen3-8B 的历史实验里，GPQA 曾出现：

```text
max prompt 2793 + accuracy_max_out_len 4096 > max_model_len 5500
→ 400 → 197/198 predictions
→ ACC_PREDICTIONS_COUNT_MISMATCH
```

所以这次一开始也担心 DeepSeek 会撞同样的上下文限制。实测用 DeepSeek tokenizer 对 GPQA-Diamond 198 条数据测量：

```text
raw-field prompt tokens:
min 982 / p50 1828 / p90 2686 / max 7023
```

最坏：

```text
7023 + accuracy_max_out_len 8192 = 15215
15215 << max_model_len 720000
```

所以 **DeepSeek 没有 Qwen3-8B 那种上下文限制问题**，`accuracy_max_out_len=8192` 在上下文层面是安全的，`max_num_batched_tokens=8192` 也覆盖最大 prompt，超过会由 vLLM chunked prefill 处理。

但 GPQA 仍然出现了另一个问题：

```text
accuracy = 78.7879%
samples  = 198
truncated = 47 / 198 = 23.7%
max_out_len = 8192
```

AISBench 警告：

```text
精度评测有 23.7%（47/198）的 case 输出被截断，
5% 以上的 case 是无效的，应该提高 YAML 中 aisbench.accuracy_max_out_len 的值
```

也就是说：

- 上下文限制：prompt + max_out_len 是否会超过 `max_model_len`；
- 输出截断：模型实际生成超过 `max_out_len`，答案被截断；
- 前者会导致请求 400、预测数不足；后者只会在精度结果里留下 `truncation_ratio`，**不一定会让 baseline 失败**，但会低估精度。

本次 `accuracy_max_out_len=8192` 偏小，47/198 截断；最终精度复测仍然是 48/198（24.2%）截断，GPQA 78.28%。baseline 虽然通过，但精度证据的完整性是有折扣的。

#### 经验

- `max_model_len` 管的是“总上下文容量”；`accuracy_max_out_len` 管的是“单次生成上限”。
- 先用 tokenizer 量 prompt 最大值，再算：
  `prompt_max + accuracy_max_out_len <= max_model_len`
- 再单独看 `truncation_ratio`：超过 5% 就应该提高 `accuracy_max_out_len`，不要只看 baseline 是否 passed。
- DeepSeek 这类 reasoning 模型，GPQA 输出可能很长；`8192` 不够时，优先试 `16384`，必要时 `32768`。
- `max_model_len=720000` 时，`accuracy_max_out_len` 的可用上限是 `min(context-1024, 32768)=32768`，所以 16384/32768 都安全。
- **本次最终 YAML 仍然保留 `accuracy_max_out_len: 8192`，这是遗留的精度折扣点；下一次实验建议改为 16384。**

### 2.4 修改顺序小结

| 顺序 | 问题 | 修改 | 结果 |
|---|---|---|---|
| 1 | 800000 起服 KV 不足 | `max_model_len: 800000 → 720000` | 服务能起，KV 673,716 tokens |
| 2 | 320 prompts stable 窗口太短 | `num_prompts: 320 → 512`，保持 `stable` | BASELINE perf 通过，722.0771 tok/s |
| 3 | GPQA 输出截断 47/198 | 本次保留 `accuracy_max_out_len: 8192` | baseline 通过，但精度有折扣；下次建议 16384 |

## 3. 最终完整 YAML

> 路径使用占位符表示，按实验环境替换；其余参数为本次实验最终值。

```yaml
envs:
  cli_runtime:
    python: <MSAGENT_VENV>/bin/python
  aisbench_env:
    python: <AISBENCH_ENV>/bin/python

model_path: <MODEL_DIR>
served_model_name: dsv4
port: 18080
npu_devices: "0,1,2,3,4,5,6,7"
tensor_parallel_size: 8
vllm_ascend_root: <VLLM_ASCEND_ROOT>
vllm_root: <VLLM_ROOT>
soc: a2
torch_npu_python: <AISBENCH_ENV>/bin/python

with_profiler_config: false
profiler_output_dir: <PROFILER_OUTPUT_DIR>

serve_args:
  dtype: bfloat16
  gpu_memory_utilization: 0.90
  max_model_len: 720000
  max_num_batched_tokens: 8192
  max_num_seqs: 32
  block_size: 128

extra_serve_args:
  - --trust-remote-code
  - --data-parallel-size
  - "1"
  - --enable-expert-parallel
  - --tokenizer-mode
  - deepseek_v4
  - --tool-call-parser
  - deepseek_v4
  - --enable-auto-tool-choice
  - --reasoning-parser
  - deepseek_v4
  - --no-disable-hybrid-kv-cache-manager
  - --model-loader-extra-config
  - '{"enable_multithread_load": true, "num_threads": 128}'
  - --quantization
  - ascend
  - --attention_config.indexer_kv_dtype
  - int8
  - --speculative-config
  - '{"method": "dspark", "num_speculative_tokens": 7, "enforce_eager": true}'
  - --compilation-config
  - '{"cudagraph_mode": "FULL_DECODE_ONLY"}'

aisbench:
  gpqa_dataset_dir: <GPQA_DATASET_DIR>
  work_dir: <AISBENCH_WORK_DIR>
  accuracy_max_out_len: 8192
  performance_metric_stage: stable
  perf:
    num_prompts: 512
    batch_size: 32
    input_len: 2048
    output_len: 512
    request_rate: 0
    seed: 0
    temperature: 0
    num_warmups: 2

kernel:
  max_rounds: null
  no_gain_rounds: 3
  no_gain_pct: 0.1
  goal_throughput_pct: null
  cann_auto_clone: true
  health_timeout_sec: 3600

round_budget: null

optix:
  search_trials: 12
  allow_concurrency_search: true
```

## 4. 为什么是这些值

| 参数 | 结论 | 依据 |
|---|---|---|
| `max_model_len: 720000` | 64GB×8、gpu 0.90 下能起服务 | 800000 需要 14.05GiB KV，仅 13.77GiB 可用；720000 约 12.65GiB |
| `gpu_memory_utilization: 0.90` | 保持官方值 | 权重 39.13GiB/rank；提高会挤压 KV/激活，未验证 |
| `max_num_batched_tokens: 8192` | 覆盖 2048 输入，长 prompt 由 chunked prefill 处理 | 实测 GPQA 最大 prompt 7023 |
| `max_num_seqs: 32` | 与 AISBench batch_size 对齐 | 保持 32 并发口径 |
| `performance_metric_stage: stable` | 团队要求稳态口径 | total 被明确否决 |
| `num_prompts: 512` | 让 stable 窗口超过 3× 最慢请求 | 320 时 192s/74s 失败；512 通过 |
| `accuracy_max_out_len: 8192` | 本次 baseline 通过，但有 24% 截断 | 下次应升 16384 |

## 5. 可复用检查清单

### 部署 YAML

- [ ] 先用 tokenizer 量 workload 的最大 prompt。
- [ ] 算 `max_model_len` 是否覆盖 `prompt_max + accuracy_max_out_len`。
- [ ] 再算 KV 预算：权重 + KV + 激活是否 <= `gpu_memory_utilization × HBM`。
- [ ] 起服务后检查 `Available KV cache memory` 和 `Maximum concurrency for <ctx>`。
- [ ] 如果 `max_model_len` 刚好卡在估算最大值附近，预留至少 5–10% 余量。

### AISBench perf

- [ ] 默认用 `stable`，不要用 `total` 掩盖窗口问题。
- [ ] 跑完看 `max_request_seconds` 和 `stable_seconds`。
- [ ] 判据：`stable_seconds > 3 × max_request_seconds`。
- [ ] 不满足时优先加 `num_prompts`，保持 `batch_size` 不变。
- [ ] 如果仍不满足，再考虑降并发或固定 `request_rate`，并记录口径变化。

### AISBench accuracy

- [ ] 看 `num_samples` 是否等于 198（GPQA-Diamond）。
- [ ] 看 `truncation_ratio`，超过 5% 就要提高 `accuracy_max_out_len`。
- [ ] 不要只看 `status=succeeded`；`truncation_warning` 是精度折扣信号。
- [ ] 上下文限制（400/预测数不足）和输出截断（truncation）分开排查。

## 6. 一句话经验

**官方文档给的是“能起服务”的参数；msagent 要的是“能通过证据门禁”的参数。`max_model_len` 按 KV 预算收，AISBench stable 按 `3 × max_request` 收，精度按 `truncation_ratio` 收；三者都过，才叫合适的 YAML。**
