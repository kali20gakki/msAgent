# e2e_config.yaml 配置经验库：gpt-oss-120b（BF16）A2 单机 8 卡

> 环境：Ascend 910B3 单机 8 卡、单卡 64 GB HBM（Atlas 800 A2 64GB×8）；
> vLLM-Ascend v0.30.0（镜像 `e2e-env:v0.30.0-a2`）；模型 `unsloth/gpt-oss-120b-BF16`（217.64 GiB，73 shards）。
> 本文只记录 **e2e_config.yaml 是怎么一步步推理出来的**，以及发车前为选参数做的验证。

## 配置参考文档

| 文中简称 | 全称与出处 |
|---|---|
| **该教程 / 官方教程** | vLLM-Ascend 官方文档的 gpt-oss-120b 模型教程，**v0.23.0 版**（本配置的配方来源）：<br>英文：https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/gpt-oss-120b.html <br>同配方在 v0.26.0rc 文档仍保留：https://docs.vllm.ai/projects/ascend/en/v0.26.0rc/tutorials/models/gpt-oss-120b.html |
| **v0.30.0 文档** | 当前镜像对应的正式版本文档；该页只剩“自 v0.30.0 起停止维护”的通告：<br>https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/gpt-oss-120b.html （中文版 `zh-cn/latest` 同内容） |
| **模型** | ModelScope `unsloth/gpt-oss-120b-BF16`：https://modelscope.cn/models/unsloth/gpt-oss-120b-BF16 ；本地 `/models/gpt-oss-120b-BF16`（宿主 `/data1/models/gpt-oss-120b-BF16`） |
| **模型事实** | 本地 `/models/gpt-oss-120b-BF16/config.json`（vLLM 加载实际读取的那份） |
| **qwen 经验** | `qwen3-8b-lessons.md` |
| **dsv4 经验** | `deepseek-v4-lessons.md` |

> 教程检索日期：2026-12-10。注意版本事实：**gpt-oss-120b 自 vLLM-Ascend v0.30.0 起被官方停止维护**，v0.30.0 页面不再提供配方，只剩 EOL 通告；因此本配置以 v0.23.0 教程为配方基线，属于 best-effort 路径。

---

## 0. 一句话经验

**v0.23.0 官方教程给的是“A3 混用 + TP4 + 4K 上下文”的能跑示例；msagent 要的是“A2 8 卡 + 精度/量具双门 + 长跑 EOL 栈”的配置。**
这次的推理链是：先按模型 `config.json` 算权重与 KV → 用 tokenizer 实测 prompt 分布定上下文与精度预算 → 按 stable 判据定量具 → 把该教程里“缺省就危险”的键全部显式化 → 最后用三种 graph 模式的起服烟雾把唯一不确定项定掉。

所以这份 yaml 与 qwen3-8B / dsv4 最大的不同是：**参数坑在配置阶段就按经验规避掉了，没有在运行中回头改**。

---

## 1. 起点：手上有哪些依据

### 1.1 官方教程（vLLM-Ascend docs · gpt-oss-120b · v0.23.0）

- 链接（英文）：https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/gpt-oss-120b.html
- 同配方仍在的版本（英文）：https://docs.vllm.ai/projects/ascend/en/v0.26.0rc/tutorials/models/gpt-oss-120b.html
- 当前镜像版本（v0.30.0，仅 EOL 通告）：https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/gpt-oss-120b.html

该教程给出的启动脚本（原文摘录）：

```
vllm serve unsloth/gpt-oss-120b-BF16 \
  --served-model-name gpt-oss-120b-bf16 --port 8000 --trust-remote-code \
  --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 4 --max-model-len 4096 --max-num-batched-tokens 4096 \
  --enable-expert-parallel \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes":[1,2,3,4]}'
```

该教程正文写明硬件是 **1 × A3(64GB×16) 或 1 × A2(64GB×8)**，但示例给的是 TP4 + 4K 上下文——这两个值都不能直接搬到 A2 8 卡 + AISBench 量具上（下面逐条算）。

### 1.2 之前两份实验的通用纪律（qwen3-8B / dsv4）

来源：`qwen3-8b-lessons.md`、`deepseek-v4-lessons.md`（路径见 §0.0）。

- `serve_args` 六键必须全显式：`dtype / gpu_memory_utilization / max_model_len / max_num_batched_tokens / max_num_seqs / block_size`——**缺省 `max_num_seqs=8` 会把并发口径废掉**；
- `max_model_len` 要按 KV 预算收，不能照抄文档（dsv4 的 800000 → 720000 教训）；
- `accuracy_max_out_len` 要按截断率收（qwen3-8B 的 4096/8192 截断 80%/47% 教训）；
- 量具用 `stable` 并要求 `stable_seconds > 3 × max_request_seconds`，不够就加 `num_prompts`（dsv4 320→512 教训）；
- `bench` / `profiling` 段在现役编排里没有消费者，不写。

### 1.3 模型事实（本地 `/models/gpt-oss-120b-BF16/config.json`）

| 字段 | 值 | 对配置的影响 |
|---|---|---|
| `architectures` | `GptOssForCausalLM` | vLLM registry 有该类（v0.30.0） |
| `num_hidden_layers` | 36（`sliding_attention` / `full_attention` 交替） | hybrid KV；block_size 要与 sliding window 对齐 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 64 / 8 / 64 | 每 token 每层 KV = 2×8×64×2B = 2 KB |
| `sliding_window` | **128** | `block_size=128` 正好一个窗口 |
| `num_local_experts` / `experts_per_token` | 128 / 4 | `--enable-expert-parallel`（EP8 → 16 experts/rank） |
| `max_position_embeddings` | 131072 | 上下文上限远大于量具需要 |
| `torch_dtype` | bfloat16 | `dtype: bfloat16`，不用 `--quantization` |
| 权重总量 | 217.64 GiB / 73 shards | TP8 → 27.26 GiB/卡（实测一致） |

### 1.4 发车前实测数据

- **GPQA prompt token（该模型自带 tokenizer，198 条）**：p50 198 / p90 353 / p99 870 / **max 2810**；
- **KV 预算**：TP8、0.90 利用率下实测 **12.8 GiB/卡 → 1,978,389 tokens**，32k 上下文可并发 **60.38×**；
- 单流/并发吞吐（PIECEWISE）：单流 28–32 tok/s；32 并发 ×128 tok 墙钟 18.4 s；32 并发、~2.4k 输入、512 输出 **≈637 tok/s**。

---

## 2. 逐字段推理

| 字段 | 取值 | 推理依据 | 照抄该教程会怎样 |
|---|---|---|---|
| `tensor_parallel_size` | **8** | 217.64 GiB ÷ 8 = 27.26 GiB/卡；0.90×64=57.6 GiB 下 KV/激活余量充足 | 该教程 TP4 → 每卡 54.4 GiB，几乎没有 KV 余量（A3 单卡 128GB 才合理） |
| `max_model_len` | **32768** | 精度静态门 `capacity = min(max_model_len-1024, 32768)`；实测 prompt 上限 2810，`2810+16384=19194` 留 13k 余量；再大也只到 32768 门上限 | 该教程 4096 → AISBench `accuracy_max_out_len` 连 8192 都放不下 |
| `accuracy_max_out_len` | **16384** | reasoning 模型 + qwen3-8B（8192 截断 47%）/dsv4（8192 截断 24%）教训；实测 198 题仅 1 题 `length`（≈0.5% 截断） | 8192/4096 会显著截断，精度读数失真 |
| `max_num_batched_tokens` | **8192** | 2048×32 的 prefill 由 chunked prefill 切；与 dsv4 同口径先求稳 | 该教程 4096 会让 32 并发 prefill 切得更碎、TTFT 更高 |
| `max_num_seqs` | **32** | 必须 ≥ AISBench `batch_size=32`；缺省 8 会直接废掉并发 | 该教程 4 → 并发口径完全不对 |
| `block_size` | **128** | `sliding_window=128`，128 正好一个窗口；实测 `kv lcm block sizes 128` 起服正常 | vLLM 缺省 16（该教程未显式给）也能跑，但滑窗层跨 8 个 block，无谓开销 |
| `gpu_memory_utilization` | **0.90** | 权重 27.26 + 激活 1.5 + 非 torch 0.5 + graph 0.35 GiB，KV 余 12.8 GiB | 该教程同为 0.90，可直接沿用 |
| `dtype` | **bfloat16** | 权重本身就是 BF16；不加 `--quantization` | 该教程同样 bf16，无冲突 |
| `port` / `npu_devices` | **18080 / 0-7** | 单机独占 8 卡；端口与 dsv4 保持同一约定 | — |
| `served_model_name` | **gpt-oss-120b-bf16** | 该教程同名；AISBench 按此名请求 | 写成路径 basename 也能用，但对照该教程更省事 |
| `extra_serve_args` | `--trust-remote-code`；`--enable-expert-parallel`；`--reasoning-parser openai_gptoss`；`--model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}'`；`--compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,24,32]}'` | EP 对应 128 experts；`openai_gptoss` 在 v0.30.0 registry 中存在（content/reasoning 分离实测正常）；217.6 GiB 冷加载用多线程压时间；graph 模式见 §4 | 该教程 FULL_DECODE_ONLY 在本栈首个请求就崩（507011）；`--max-num-seqs 4` + capture [1..4] 与我们的 32 并发不匹配 |
| `kernel.health_timeout_sec` | **3600** | 217.6 GiB 冷加载 + PIECEWISE capture，实测起服 6.7 min（收窄 capture 后）；给足窗口 | 缺省 900 可能误杀冷加载 |
| `kernel.max_rounds` / `goal_throughput_pct` | **null** | 沿用团队“缺省不设上限”口径（CLI 显式值 > yaml > 缺省） | 写死小值会让 run 提前收口 |
| `kernel.no_gain_rounds / no_gain_pct` | **3 / 0.1** | 模型级无增益判据沿用 dsv4 | — |
| `optix` | `search_trials 12`、`allow_concurrency_search true` | 与 dsv4 同口径 | — |
| `bench` / `profiling` 段 | **不写** | 现役编排无消费者（qwen3-8B 记录里的死配置） | 写了不生效，还容易误以为生效 |

### 2.1 `envs` 两块

- `cli_runtime.python = /workspace/msagent/.venv/bin/python`：控制面 + 控制节点 worker；
- `aisbench_env.python = /usr/local/python3.12.16/bin/python3`：部署与评测共用（需能 import vllm/torch_npu/ais_bench）；
- `aisbench_env.environment`：按该教程服务侧环境口径写入——
  `HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_BUFFSIZE=512`、`OMP_PROC_BIND=false`、`OMP_NUM_THREADS=1`、`TASK_QUEUE_ENABLE=1`，另加 `TIKTOKEN_ENCODINGS_BASE=/models/tiktoken_encodings`（harmony 词表，离线可用）。

> 这一块是按该教程服务侧环境口径写的最小集合。

### 2.2 为什么选 32768 而不是 131072

模型本身支持 131072，但：

1. 精度静态门本来就封顶 32768（`min(len-1024, 32768)`），再大对精度读数没有增量；
2. 实测 prompt 上限只有 2810，32k 已经 6 倍余量；
3. 更大的 `max_model_len` 不增加 KV 池（池按可用显存分配），只会让“最大并发”账更好看，没有实际收益。

### 2.3 为什么没有 `--quantization`

权重是 BF16（`torch_dtype: bfloat16`），该教程也没有量化参数；qwen3-8B 那次踩过“文档的 `--quantization ascend` 与 BF16 权重冲突”，这里直接不写。

---

## 3. 发车前做的三步验证

### 3.1 tokenizer 预算（决定 ctx 与精度输出）

用模型自带 tokenizer 对 `gpqa_diamond.csv` 重建 AISBench 的 0-shot prompt 模板，统计：

```
raw_prompt_tokens: n=198 min=68 p50=198 p90=353 p99=870 max=2810 mean=232
```

→ `accuracy_max_out_len` 取 16384 时，最坏情况 `2810 + 16384 = 19194 < 32768`，且落在静态门 `31744` 内。

### 3.2 graph 模式烟雾（决定 `compilation-config`）

发车前在同一台机器、同一份权重上，把该教程给出的候选模式（FULL_DECODE_ONLY）与两个保守模式各起一次服务：

| 模式 | 起服 | 首个请求 | 单流（133 tok） | 8 并发 |
|---|---|---|---|---|
| `FULL_DECODE_ONLY`（该教程配方） | 8.5 min | **507011 崩（8 rank）** | — | — |
| `--enforce-eager` | 6.5 min | 正常 | ~20 s（≈6.5 tok/s） | 18.4 s（≈27 tok/s） |
| `PIECEWISE` | 14 min（自动扩 1024 档） | 正常 | 4.1–4.7 s（≈28–32 tok/s） | 9.24 s（≈111 tok/s） |

结论：该教程的 FULL_DECODE_ONLY 在本栈不可用（decode 图回放失败，权重/KV 都正常），PIECEWISE 可用且比 eager 快 4 倍。

### 3.3 resolver 校验（决定“写进去的是不是真的生效”）

用 `resolve_e2e_config.py --orchestration-mode` 解析落盘，核对：

- `serve_command` 里六个 serve 键全在、`extra_serve_args` 原样追加；
- `warnings` 为空；
- `yaml.safe_load` 回读逐键核对（避免写入过程吞键）。

---

## 4. 唯一一次参数修订：FULL_DECODE_ONLY → PIECEWISE

第一版 yaml 照该教程写了 `FULL_DECODE_ONLY`，烟雾测试发现首个请求就 507011（`rtDeviceSynchronizeWithTimeout ... model stream execute failed`，8 个 rank 同时挂），于是改为：

```yaml
- --compilation-config
- '{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]}'
```

两个细节：

1. **为什么是 PIECEWISE**：eager 能跑但慢 4 倍；PIECEWISE 实测正常且接近全图性能；
2. **为什么要显式收窄 `capture_sizes`**：不写时 vLLM 会把 max capture size 自动扩到 1024，起服从 6.7 min 涨到 14 min；显式给到 `max_num_seqs=32` 即可覆盖量具并发。

这是本份 yaml **唯一一次参数修订**，发生在发车前。

---

## 5. 最终 yaml（与线上 `e2e_config.yaml` 一致）

```yaml
envs:
  cli_runtime:
    python: /workspace/msagent/.venv/bin/python
  aisbench_env:
    python: /usr/local/python3.12.16/bin/python3
    environment:
      HCCL_OP_EXPANSION_MODE: AIV
      HCCL_BUFFSIZE: "512"
      OMP_PROC_BIND: "false"
      OMP_NUM_THREADS: "1"
      TASK_QUEUE_ENABLE: "1"
      TIKTOKEN_ENCODINGS_BASE: /models/tiktoken_encodings

model_path: /models/gpt-oss-120b-BF16
served_model_name: gpt-oss-120b-bf16
port: 18080
npu_devices: "0,1,2,3,4,5,6,7"
tensor_parallel_size: 8
vllm_ascend_root: /vllm-workspace/vllm-ascend
vllm_root: /vllm-workspace/vllm
soc: a2
torch_npu_python: /usr/local/python3.12.16/bin/python3

with_profiler_config: false
profiler_output_dir: /workspace/profiling

serve_args:
  dtype: bfloat16
  gpu_memory_utilization: 0.90
  max_model_len: 32768
  max_num_batched_tokens: 8192
  max_num_seqs: 32
  block_size: 128

extra_serve_args:
  - --trust-remote-code
  - --enable-expert-parallel
  - --reasoning-parser
  - openai_gptoss
  - --model-loader-extra-config
  - '{"enable_multithread_load": true, "num_threads": 128}'
  - --compilation-config
  - '{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]}'

aisbench:
  gpqa_dataset_dir: /workspace/datasets/gpqa
  work_dir: /workspace/aisbench_out
  accuracy_max_out_len: 16384
  performance_metric_stage: stable
  perf:
    num_prompts: 512
    batch_size: 32
    input_len: 2048
    output_len: 512
    request_rate: 0
    seed: 0
    temperature: 0
    num_warmups: 8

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

---

## 6. 下次给新模型配 yaml 的顺序（照抄这个流程即可）

1. **读 `config.json`**：层数、KV heads、head_dim、experts、sliding_window、dtype、max_position；
2. **算权重与 KV**：`总权重 / TP` 得到每卡权重；再用 `0.90×HBM − 权重 − 激活 − graph` 估 KV 余量，反推 `max_model_len`；
3. **实测 prompt**：用模型 tokenizer 跑目标数据集（GPQA）的 prompt 长度分布，取 max + 余量；
4. **定精度预算**：`accuracy_max_out_len` 先给 2 倍经验值（reasoning 模型 16384），跑完看 `truncation_ratio` 再调；
5. **定量具**：512/32/2048/512 + warmups 8，并确认 `stable_seconds > 3×max_request_seconds`；
6. **显式化缺省键**：六个 serve 键一个不落，`max_num_seqs` 必须 ≥ 量具并发；
7. **起服烟雾**：同一台机上把候选 graph 模式各起一次，确认能出字、记下起服时长（写进 `health_timeout_sec`）；
8. **resolver 校验 + 回读**：确认 `serve_command`、`warnings`、落盘内容与预期一致。

---

## 7. 与既有经验的对照：哪些坑这次提前踩掉了

| 既有坑（qwen3-8B / dsv4） | 这次的处理 |
|---|---|
| 照抄文档 `max_model_len` 导致 KV 起不来 | 先算 KV 预算再取 32768（实测 12.8 GiB 余量） |
| `max_num_seqs` 缺省 8 废掉并发口径 | 显式写 32，与 `batch_size` 对齐 |
| 精度输出预算太小导致高截断 | 直接给 16384，实测截断 0.5% |
| `num_prompts` 太小触发 `STEADY_WINDOW_TOO_SHORT` | 沿用 dsv4 的 512（一次通过） |
| 该教程的 `block_size`/图模式与模型特性不匹配 | block 128 对齐 sliding_window；FULL 图烟雾后改 PIECEWISE |
| 文档参数与权重精度冲突（`--quantization ascend` + BF16） | BF16 权重不写量化参数 |
| `bench`/`profiling` 死配置 | 不写 |
| 冒烟值 `max_rounds: 1` 被带进正式配置 | 显式 `max_rounds: null` |

---

## 8. 结果印证（配置层面的读数）

| 指标 | 值 | 说明 |
|---|---|---|
| 起服 | 6.7 min（PIECEWISE + capture [1..32]） | `health_timeout_sec=3600` 有充足余量 |
| 权重/卡 | 27.26 GiB | 与 TP8 估算一致 |
| KV/卡 | 12.8 GiB（1,978,389 tokens） | 32k × 60 并发余量充足 |
| 基线吞吐 | 530.06 tok/s（stable） | TTFT 1307 ms / TPOT 60.9 ms |
| GPQA | 66.16%（198/198） | `max_out_len=16384` 下仅 1 题截断（≈0.5%） |
| 量具 | 512×32×2048×512 | stable 窗口一次通过 |

> 一句话：**这份 yaml 的每个“与教程默认值不同”的取值，都能对应到一条实测或一条既有教训**——这是它没有在运行中返工的原因。
