# e2e_config.yaml配置经验库：Qwen3-8B 的 e2e_config.yaml 配置演进与踩坑记录

> 环境：单机混部 colocated、`Qwen3-8B` BF16、卡 4/5/6/7（TP4）、服务端口 18080。

---

## 1. 初版：照官网文档配出来的 YAML

依据：`vllm-ascend v0.30.0`《Qwen3-Dense》§9.1 **High Throughput Configuration**（原文验证环境是单机 TP4、W8A8 权重）。

### 1.1 初版全文

```yaml
envs:
  cli_runtime:
    python: /data1/envs/msagent-glm47-1201/bin/python
  aisbench_env:
    python: /usr/local/python3.12.16/bin/python3

model_path: /data1/models/Qwen3-8B
served_model_name: qwen3
port: 18080
npu_devices: "4,5,6,7"
tensor_parallel_size: 4
vllm_ascend_root: /vllm-workspace/vllm-ascend
vllm_root: /vllm-workspace/vllm
soc: a2
torch_npu_python: /usr/local/python3.12.16/bin/python3

with_profiler_config: true
profiler_output_dir: /data1/GLM47-1201/profiling-qwen3-8b

serve_args:
  dtype: bfloat16             # ← BF16 权重（文档用 W8A8）
  gpu_memory_utilization: 0.90 # ← 文档
  max_model_len: 5500          # ← 文档
  max_num_batched_tokens: 40960# ← 文档
  max_num_seqs: 256            # ← 文档未给；msagent 缺省 8，显式抬到 256
  block_size: 128              # ← 文档

extra_serve_args:              # ← 文档的其余旗标，逐项透传
  - --trust-remote-code
  - --distributed-executor-backend
  - mp
  - --no-enable-prefix-caching
  - --compilation-config
  - '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,64,72,76,80,96,100,120,140,144,160,192,216,240,252,288,320,336,360,384,400,408,416,420,432,480,540,576,600]}'
  - --additional-config
  - '{"pa_shape_list":[32,...,256]}'

aisbench:
  gpqa_dataset_dir: /data1/GLM47-1201/datasets/gpqa
  golden_dataset: /data1/conf/gsm8k.jsonl
  accuracy_max_out_len: 4096   # ← 自己定的（文档没给这个键）
  perf:                        # ← 自己定的量具口径
    num_prompts: 640
    batch_size: 64
    input_len: 3000
    output_len: 1000
    request_rate: 0
    seed: 0
    temperature: 0
    num_warmups: 8

bench:                         # ← 从旧 GLM 配置沿用的段（后来证明是死配置）
  num_prompts: 640
  input_len: 3000
  output_len: 1000
  seed: 0
  max_concurrency: 64
  perf_rounds: 3
  num_warmups: 8

kernel:
  max_rounds: 5
  no_gain_rounds: 3
  no_gain_pct: 0.1
  goal_throughput_pct: 8
  cann_auto_clone: true
  health_timeout_sec: 1200

profiling:                     # ← 同样是沿用段（后来证明无人消费）
  window_seconds: 60
  warmup_rounds: 3
  loads:
    - name: decode_1000
      input_len: 3000
      output_len: 1000
    - name: prefill_3000
      input_len: 3000
      output_len: 1000

round_budget: null

optix:
  search_trials: 6
  allow_concurrency_search: true
```

### 1.2 这份初版的四个来源（要分清，否则会误以为自己"照抄了文档"）

| 来源 | 键 |
|---|---|
| 官网文档 §9.1 直接给 | `max_model_len 5500`、`max_num_batched_tokens 40960`、`block_size 128`、`gpu_memory_utilization 0.9`、`--no-enable-prefix-caching`、`--distributed-executor-backend mp`、`--trust-remote-code`、`--compilation-config`（cudagraph 表）、`--additional-config`、`--quantization ascend`（**我们主动去掉**）、两条环境变量 |
| 文档没给、必须自己补 | `max_num_seqs 256`（msagent 缺省 8）、`dtype bfloat16`、`served_model_name qwen3` |
| 从旧 GLM 配置沿用 | `bench` 整段、`profiling` 整段、`aisbench.perf` 的 640/64/3000/1000/warmups 8、`kernel.*`、`optix.*` |
| 本 run 特有 | `envs` 两入口、卡号 4-7、`round_budget: null`、`soc: a2` |

> 这一步就埋了三个隐患：①文档里的 `--quantization ascend` 与 BF16 权重冲突；②`additional-config` 里有个本镜像不存在的键；③沿用的 `bench`/`profiling` 段在现役编排里没有消费者。

---

## 2. 修改链：每次到底改了哪几行

### M0：删掉文档里的 `weight_prefetch_config`（起服即崩，最小修复）

- **触发**：照抄文档起服，40 秒崩：

  ```
  pydantic_core.ValidationError: 1 validation error for VllmConfig
  weight_prefetch_config
    Unexpected keyword argument [type=unexpected_keyword_argument, input_value={'enabled': True}]
  ```
- **核实**：`grep -rn "weight_prefetch_config" /vllm-workspace/vllm/vllm /vllm-workspace/vllm-ascend/vllm_ascend` → 无命中；
  `grep -n "pa_shape_list" .../vllm_ascend/ascend_config.py` → 有命中。
- **改动**：只动 `extra_serve_args` 里的那一串 JSON

  ```diff
  - '{"weight_prefetch_config":{"enabled":true},"pa_shape_list":[32,...,256]}'
  + '{"pa_shape_list":[32,...,256]}'
  ```

### M1：`accuracy_max_out_len` 4096 → 2048（救上下文超限）

- **触发**：`baseline.aisbench_gpqa` 跑 763s 后判负，报错文案很误导：

  ```
  AISBench 基线 acc 未通过：AISBench baseline requires one evaluation case
  ```
- **定位**：真实原因是 `ProtocolError: ACC_PREDICTIONS_COUNT_MISMATCH`；predictions 目录里
  `gpqa_diamond_0_shot_str.jsonl` **197 行** + `..._failed.jsonl` **1 行**（`error_info: "Bad Request"`）。
  用 Qwen3 tokenizer 量 198 条 prompt：**min 67 / p50 202 / p90 364 / max 2793**，失败那条正是 max。
  `2793 + 4096 = 6889 > max_model_len 5500` → vLLM 回 400；而判据要求 predictions **严格 198 条**，少一条整轮判负。
- **改动**（`.bak-gpqa-20261209-065532` → `.bak-8192-20261209-072542`）：

  ```diff
  -  accuracy_max_out_len: 4096
  +  accuracy_max_out_len: 2048
  ```
- **结果**：过门，但截断 **92.4%（183/198）**，精度只有 37.37% —— 数不可信。

### M2：`max_model_len` 5500 → 8192，`accuracy_max_out_len` 2048 → 4096（成对抬）

- **触发**：M1 的读数说明"能过门≠数可信"；要同时满足"装得下"和"少截断"，
  按公式 `out ≤ model_len − max(prompt) = 8192 − 2793 = 5399`，取 `out=4096` 留 1.3k 余量。
- **改动**（`.bak-8192-20261209-072542` → `.bak-16384-20261209-080447`）：

  ```diff
    serve_args:
  -   max_model_len: 5500
  +   max_model_len: 8192
    aisbench:
  -   accuracy_max_out_len: 2048
  +   accuracy_max_out_len: 4096
  ```
- **结果**：过门，截断降到 **80.3%（159/198）**，精度 41.92%；吞吐不变（2713.40 vs 上轮 2722.15）。

### M3：`max_model_len` 8192 → 16384，`accuracy_max_out_len` 4096 → 8192（定稿）

- **触发**：80.3% 仍远超"5% 才可信"的线；Qwen3-8B 是 thinking 模型，CoT 常超 4096。
- **改动**（`.bak-16384-20261209-080447` → 当前）：

  ```diff
  -   max_model_len: 8192
  +   max_model_len: 16384
  -   accuracy_max_out_len: 4096
  +   accuracy_max_out_len: 8192
  ```
  校验：`2793 + 8192 = 10985 < 16384`（余量 5.4k）；静态门 `capacity = 16384 − 1024 = 15360 ≥ 8192` ✓
- **结果**：过门，截断 **47.5%（94/198）**，精度 **52.53%**，吞吐 2714.41。
  按趋势压到 5% 需约 32768 输出 + 65536 上下文（GPQA 单轮 60-70 分钟），**决定到此为止**；
  截断告警原样留在 `baseline.json` 的 `gpqa.truncation_warning`，不粉饰。

### 2.1 五步总览

| 步 | 改的键 | 改前 → 改后 | 触发问题 | 改后读数 |
|---|---|---|---|---|
| M0 | `extra_serve_args` 的 additional-config JSON | 含 `weight_prefetch_config` → 删除 | 起服崩（键不存在） | 冒烟 200s 就绪 |
| M1 | `aisbench.accuracy_max_out_len` | 4096 → 2048 | 上下文超限（400 → 197≠198） | 精度 37.37%、截断 92.4% |
| M2 | `serve_args.max_model_len` + `accuracy_max_out_len` | 5500/2048 → 8192/4096 | 截断 92.4% 不可信 | 精度 41.92%、截断 80.3% |
| M3 | 同上两键 | 8192/4096 → 16384/8192 | 截断 80.3% 仍不可信 | 精度 52.53%、截断 47.5%（定稿） |

---

## 3. 与 YAML 直接相关的六个坑

### K1 文档里的键，镜像是旧版 → 起服直接崩

`additional-config` 的键会被合进 `VllmConfig` 的字段；镜像里的 vllm 没有 `weight_prefetch_config`。
**判据**：写进 YAML 前，先在镜像源码里 `grep` 到该键。

### K2 `--quantization ascend` 只能配量化权重

文档高吞吐场景用 W8A8 权重；BF16 权重带这个旗标起不来。**它是权重属性，不是性能开关。**

### K3 `serve_args` 的六个键会被无条件写进 argv，缺省值替你决定

`build_serve_command()` 无论 YAML 给不给，都会输出 `--dtype/--gpu-memory-utilization/--max-model-len/
--max-num-batched-tokens/--max-num-seqs/--block-size`。
`max_num_seqs` 的缺省是 **8**：不显式抬到 256，文档那张排到 600 的 `cudagraph_capture_sizes`
永远用不上（实测服务端在 5500 上下文下能到 **260.67x** 并发，`preempt=0`）。
**做法：六项全部显式写出。**

### K4 "稳态窗口"不靠 `max_num_seqs` 调

AISBench 的稳态段判据（`StablePerfMetricCalculator`）是：**第 2 次达到 `max_concurrency` → 最后一次仍处于该并发**，
区间内请求全收，**不看波动**。所以：

```
窗口 ≈ 总时长 − 2 × 单请求时长
```

实测 640 请求 / 64 并发 / 1000 输出 → 总时长 281s、单请求 27.9s → **窗口 ≈ 225s**（健康）。
要更长窗口就加 `aisbench.perf.num_prompts`（960 → ~366s），**不要动 `max_num_seqs`**。

### K5 精度输出的上下文预算，必须按"最长 prompt"算

```
accuracy_max_out_len ≤ max_model_len − max(prompt_tokens)
```

本机 GPQA 实测 `max=2793`（而 p50 只有 202）。按平均值估会得出"5500 够用"的错误结论，
实际 2793+4096 直接超限；而"全量数据集验证"的判据（必须 198 条）会让**一条 400 打掉整轮**。

### K6 "过门"≠"数可信"：截断率才是精度可信度的先决条件

| `accuracy_max_out_len` | 截断 | 精度 |
|---|---|---|
| 2048 | 92.4% | 37.37% |
| 4096 | 80.3% | 41.92% |
| 8192 | 47.5% | 52.53% |

**判据：`truncation_ratio < 5%` 才谈得上精度可信**；思考型模型的输出预算要比非思考型高一个量级。
AISBench 会在 `gpqa.truncation_warning` 里直接点名"应提高 `accuracy_max_out_len`"。

---

## 4. 定稿 YAML

```yaml
# Qwen3-8B 调优配置 —— tuner-orchestration 2fe0f047
# vllm-ascend v0.30.0

envs:
  cli_runtime:
    python: /data1/envs/msagent-glm47-1201/bin/python
  aisbench_env:
    python: /usr/local/python3.12.16/bin/python3

model_path: /data1/models/Qwen3-8B
served_model_name: qwen3
port: 18080
npu_devices: "4,5,6,7"
tensor_parallel_size: 4
vllm_ascend_root: /vllm-workspace/vllm-ascend
vllm_root: /vllm-workspace/vllm
soc: a2
torch_npu_python: /usr/local/python3.12.16/bin/python3

with_profiler_config: true
profiler_output_dir: /data1/GLM47-1201/profiling-qwen3-8b

serve_args:
  dtype: bfloat16               # BF16 权重（文档为 W8A8，故不带 --quantization）
  gpu_memory_utilization: 0.90  # 文档口径
  max_model_len: 16384          # 5500(文档) → 8192 → 16384：装下 2793+8192，且吞吐不变
  max_num_batched_tokens: 40960 # 文档口径（64×3000=192k 的 prefill 按 40k 切 chunk）
  max_num_seqs: 256             # 显式；msagent 缺省 8 会废掉 capture 档位
  block_size: 128               # 文档口径

extra_serve_args:
  - --trust-remote-code
  - --distributed-executor-backend
  - mp
  - --no-enable-prefix-caching
  - --compilation-config
  - '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,64,72,76,80,96,100,120,140,144,160,192,216,240,252,288,320,336,360,384,400,408,416,420,432,480,540,576,600]}'
  - --additional-config
  - '{"pa_shape_list":[32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256]}'

aisbench:
  gpqa_dataset_dir: /data1/GLM47-1201/datasets/gpqa   # 精度门：GPQA-Diamond 全量 198 题所在的目录
  golden_dataset: /data1/conf/gsm8k.jsonl             # 只冻结进 bench_spec 的 golden 段，本流程不跑（见 4.1）
  accuracy_max_out_len: 8192     # 4096 → 2048 → 4096 → 8192：截断 92.4%→80.3%→47.5%
  perf:                          # 唯一的压测口径来源
    num_prompts: 640             # 决定稳态窗口（≈225s）
    batch_size: 64               # 客户端并发
    input_len: 3000
    output_len: 1000
    request_rate: 0
    seed: 0
    temperature: 0
    num_warmups: 8

kernel:
  max_rounds: 5
  no_gain_rounds: 3
  no_gain_pct: 0.1
  goal_throughput_pct: 8
  cann_auto_clone: true
  health_timeout_sec: 1200

round_budget: null

optix:
  search_trials: 12
  allow_concurrency_search: true
```

### 4.1 `gpqa_dataset_dir` 与 `golden_dataset` 的分工（实测确认）

| 键 | 谁读 | 在本 run 里实际生效吗 | 作用 |
|---|---|---|---|
| `aisbench.gpqa_dataset_dir` | `resolve_e2e_config` → `aisbench_args`；PF-8 预检必查；`baseline.aisbench_gpqa` 用它起 GPQA | **是**。`baseline.aisbench_gpqa` 跑了 2 次（BASELINE + FINAL_BENCH），198 题全量 | **精度门**：判 `gpqa_diamond` 全量、198 样本、truncation 字段 |
| `aisbench.golden_dataset` | `bench_spec.build_golden_section()` → 冻结成 `bench_spec.json` 的 `golden.dataset{path, sha256}` | **否**。本 run 派发的任务里**没有** `bench.golden` / `report.golden_compare` | 旧形态的"逐请求文本比对"精度底座；现役 AISBench 流程用 GPQA 取代它 |

两点事实：

1. **它不是完全无声的**：`build_golden_section()` 会校验路径存在（`spec 的引用面须可对账，不能冻结一个读不到的数据集`），
   路径配错会让 `bench_spec` 冻结阶段直接 `ValueError`。同时它进 spec 的 `sha256`，spec 的 hash 又被各域 brief 引用
   （`bench_protocol.spec_file.sha256`），所以它**会影响 brief 的指纹**，只是不影响任何测量数值。
2. **删掉也安全**：删掉后 spec 的 `golden.dataset` 变 `null`（`golden` 段仍在，`mode: golden` 保留），
   GPQA 与 perf 两条真链路完全不受影响。代价是"以后要跑 golden 比对"得重新配、且 brief 指纹会变。

**建议**：留着（零成本、还能防"路径写错"这种低级错误）；如果追求 YAML 最小化，删掉它并在注释里写明"精度走 GPQA"。

### 4.2 本 run 实际派发过的任务种类（证明上面两条链路）

```
baseline.aisbench_perf      2   （BASELINE + FINAL_BENCH）
baseline.aisbench_gpqa      2   （同上，GPQA 精度门）
report.baseline_summary     2
env.resolve / preflight_check / check_aisbench / versions / snapshot
domain.spawn 4 / domain.collect 320 / service.stop 2
```

出现 `baseline.aisbench_gpqa`、但**没有** `bench.golden` / `report.golden_compare` —— 这就是"GPQA 是精度门、golden 未参与"的直接证据。

## 5. 可复用判据

**5.1 两个硬公式**

```
精度输出预算： accuracy_max_out_len ≤ max_model_len − max(prompt_tokens)   （再留 5%~10% 余量）
精度可信度：   truncation_ratio < 5%
```

本机：`max(prompt_tokens)=2793` → `out=4096` 需 `model_len≥6889`；`out=8192` 需 `model_len≥10985`。

**5.2 上下文大小对吞吐无影响，只影响耗时**

| max_model_len | 吞吐中位 |
|---|---|
| 5500 | 2722.15 |
| 8192 | 2713.40 |
| 16384 | 2714.41 |

差异 <0.4%。代价在时间：perf 829→1040→1170s、GPQA 638→851→1332s。
**所以"为精度预算抬上下文"在吞吐面子零代价。**

**5.3 稳态窗口**

```
总时长 ≈ num_prompts ÷ (并发 ÷ 单请求时长)
窗口  ≈ 总时长 − 2 × 单请求时长
```

---

## 6. 发车前自检（YAML 面，7 条）

1. **权重版本**决定 `dtype` 与要不要 `--quantization`（量化权重才带 `ascend`）；
2. **每个 `additional-config` / `compilation-config` 键**先在镜像源码里 `grep` 到；
3. **`serve_args` 六项全部显式**，尤其 `max_num_seqs`，不让缺省值插手；
4. **算精度预算**：`max(prompt_tokens) + accuracy_max_out_len ≤ max_model_len`（留余量）；
5. **量具口径只写在 `aisbench.perf`**，`bench`/`profiling` 段可以整段删掉；
6. **一次只改一个变量组**；本轮"上下文+输出预算"是联动项，必须成对改并记录读数；
7. **改完重新解析核对**：`resolve_e2e_config.py --config ... ` 看 `serve_command` 与 `bench_spec` 是否符合预期。

---

## 7. 反模式（YAML 面）

| 反模式 | 后果 |
|---|---|
| 照抄官网参数不看镜像版本 | K1：起服即崩（`Unexpected keyword argument`） |
| 用"平均 prompt 长度"估精度预算 | K5：最长那条 400 → 整轮 acc 判负 |
| 把"过了精度门"当成"精度可信" | K6：截断 92% 的数照样过门 |
| 靠 `max_num_seqs` 调稳态窗口 | K4：它不参与判段；真正影响窗口的是 `num_prompts` 与输出长度 |
| 只显式给"想调的那几个" serve_args | K3：其余项被缺省值填掉（`max_num_seqs=8` 最致命） |

---

## 8. 附录：各轮读数

**GPQA prompt token 分布**（198 条，Qwen3 tokenizer）：min 67 / p50 202 / p90 364 / **max 2793**。

**手动起服基准**（`vllm bench serve`，640 请求 / 并发 64 / 3000in / 1000out）：
总时长 281.3s、输出吞吐 **2275 tok/s**、TPOT 中位 24.0ms、TTFT 中位 3945ms，`completed=640 / failed=0`。

| 轮 | model_len / out | 吞吐 | TTFT | TPOT | 精度 | 截断 | perf / GPQA |
|---|---|---|---|---|---|---|---|
| ② | 5500 / 4096 | 2723.39 | 3997 | 22.3 | —（超限失败） | — | 858s / 失败(763s) |
| ③ | 5500 / 2048 | 2722.15 | 3997 | 22.3 | 37.37% | 92.4% | 829s / 638s |
| ④ | 8192 / 4096 | 2713.40 | 3816 | 22.4 | 41.92% | 80.3% | 1040s / 851s |
| ⑤ | 16384 / 8192 | 2714.41 | 3699 | 22.6 | 52.53% | 47.5% | 1170s / 1332s |

**终评**：`FINAL_BENCH` 2726.74（TTFT 4009ms / TPOT 22.1ms）vs 基线 2714.41 → **+0.45%**，噪声带内 → 无收益。
（两域负结果的机制结论见各自的 `kernel_result.json` / `result.json`，不在本文范围。）
