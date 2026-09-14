# E2E 性能验证：vLLM 压测 + HTTP API profiler 采集

## 1. 压测启动（vllm bench serve）

vLLM 自带 `vllm bench serve` 子命令（非 `benchmark_*.py` 脚本），是端到端吞吐压测入口。命令模板参考 `msmodeling-optix-param-recommend/references/historical-configs.md`。

服务未起时：若工作目录有 `e2e_config.yaml`，先用
`<skill_dir>/scripts/resolve_e2e_config.py --config e2e_config.yaml` 解析出
serve_command 与 ASCEND_RT_VISIBLE_DEVICES（含自动选卡），`setsid nohup` 后台拉起后
轮询 `/v1/models` 至 200（启动需 4-10 分钟）；字段与优先级见 SKILL.md「E2E 配置文件」。

用 `gen_vllm_bench_cmd.py` 生成命令：

```bash
python3 <skill_dir>/scripts/gen_vllm_bench_cmd.py \
    --mode perf --host 127.0.0.1 --port <port> \
    --model <model_path> --served-model-name "<name>" \
    --dataset-name random --num-prompts 200 \
    --max-concurrency 16 \
    --request-rate inf \
    --random-input-len 128 --random-output-len 32 \
    --temperature 0 \
    --result-dir e2e_perf/baseline --save-result
```

关键参数固定口径（前后两轮必须一致）：
- `--temperature 0`：确定性生成，排除采样随机性，让性能数字只反映算子优化。
- `--dataset-name random` + `--random-input-len/--output-len`：固定输入输出长度，排除长短不一带来的调度差异。
- `--num-prompts` / `--max-concurrency`：固定压力，前后一致。

## 2. HTTP API profiler 采集

vLLM-Ascend 的 profiler 走 HTTP API 远程启停范式（来自 `ascend-profiler-collect-adaption/inference_best_practices.md`）。

**核心优势**：服务持续对外提供推理流量，稳态后用 curl 触发采集，无需重启服务，采集窗口与压测窗口精确对齐。

采集时序：

```
vllm bench serve 启动压测
    │
    ├─ warmup 阶段（前 N 个请求，不采集）
    │
    ├─ curl POST /start_profile  ← 启动采集窗口
    │
    ├─ 稳态压测 N 秒（采集进行中）
    │
    ├─ curl POST /stop_profile   ← 停止采集，落盘 ascend_pt
    │
    └─ 压测结束，读 --save-result JSON
```

命令：

```bash
# warmup 后启动采集
curl -X POST http://localhost:<port>/start_profile

# 稳态压测若干秒后停止
curl -X POST http://localhost:<port>/stop_profile
```

落盘位置：`ASCEND_PROFILER_OUTPUT/`（见 `ascend-profiler-collect-adaption/SKILL.md` 交付件校验）。

**离线解析（必做）**：stop_profile 落盘的 ascend_pt 是 CANN 原始数据（`PROF_*` 目录），
服务进程内不能解析（torch_npu 提示 "cannot be parsed during the daemon process"），
必须另起进程离线解析后才生成 `ASCEND_PROFILER_OUTPUT/`（op_statistic.csv、
kernel_details.csv、trace_view.json、analysis.db 等交付件）：

```bash
# <ascend_pt 目录> = {torch_profiler_dir}/..._rank{N}_..._ascend_pt；每个 rank 各自解析
python3 -c "from torch_npu.profiler.profiler import analyse; analyse('<ascend_pt 目录>')"
# 注意：需用带 torch_npu 的 python 环境；数据量大时解析耗时 15–40 分钟（1–3 GB/卡），
# 超过单次工具调用时限时应 nohup 后台执行 + 轮询 analyse.done / ASCEND_PROFILER_OUTPUT 出现
```

## 3. 采集窗口对齐要点

- **warmup 后再 start**：首请求触发 JIT 编译、KV cache 预热，耗时异常，必须 warmup 排除。
- **稳态窗口内 start/stop**：采集窗口必须落在稳态压测段，不能覆盖启停。
- **窗口足够长**：采集窗口 ≥ 30 秒（太短会被调度噪声主导）。
- **vLLM Worker 内部 `profiler.step()` 在每个 `execute_model` 调用**（见 `inference_best_practices.md`），所以采集窗口内的每个推理 step 都被记录。

## 3.1 采集窗口时长与负载预算（定量规则）

**窗口时长：推荐 30–120 秒，不要超过 5 分钟。** 依据（910B3 双卡 35B 级模型实测）：

| 采集窗口 | 原始数据量/卡 | 离线解析耗时 | 适用 |
|---|---|---|---|
| 30–60 s | ~1–3 GB | ~15–40 分钟 | 单一负载形状的常规分析（推荐起点） |
| 60–120 s | ~3–6 GB | ~40–80 分钟 | 需要更多 step 样本（低吞吐/长 prefill 场景） |
| > 300 s | > 15 GB | 数小时，得不偿失 | 禁止：数据量与解析时间线性膨胀，不提升结论质量 |

**采集期请求数预算**：bench 的总时长必须覆盖采集窗口（start/stop 都落在 bench 进行中）：

```
num_prompts ≥ ⌈ 采集窗口秒数 × 预期吞吐(req/s) ⌉ + warmup 请求数
```

实例（实测口径）：
- 单并发短上下文（128/128，~0.3–0.5 req/s）：60 s 窗口 → `--num-prompts 30`（20 也可，窗口略短）
- 并发 8–16（~2–6 req/s）：60 s 窗口 → `--num-prompts 200` 左右
- **warmup**：`vllm bench serve --num-warmups 3`（或先跑一轮 5–10 prompts 的小 bench 不采集），排除 JIT/KV 预热后再 start_profile

**负载形状**：至少覆盖两类场景、分别采集两轮（各自独立的 start/stop 窗口）：
- 短上下文 decode 型：`--random-input-len 128 --random-output-len 128`（看 decode/采样路径）
- 长 prefill 型：`--random-input-len 2048 --random-output-len 512`（看 prefill/attention/KV 路径）

**完整实操序列**（窗口 60 s，单并发示例）：

```bash
# 1) warmup（不采集）：小 bench 或 --num-warmups
vllm bench serve ... --num-warmups 3 --num-prompts 30 ... --result-dir warmup/ --save-result

# 2) 起采集窗口
curl -X POST http://localhost:<port>/start_profile

# 3) 正式压测（时长 ≈ 90 s > 窗口 60 s，请求量按上面预算）
vllm bench serve ... --num-prompts 30 ... --result-dir e2e_perf/baseline --save-result &

# 4) 稳态 60 s 后停采集（在 bench 结束前执行）
sleep 60 && curl -X POST http://localhost:<port>/stop_profile

# 5) 等 bench 自然结束，读 --save-result JSON；ascend_pt 落盘后再等 10–20 s 才可开始离线解析
```

同一闭环的 baseline 与 optimized 两轮，窗口时长、请求数、负载形状、warmup 方式必须完全一致。

## 4. 落盘校验

```bash
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/trace_view.json
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/op_statistic.csv
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db
```

完整校验流程见 `ascend-profiler-data-validation` skill。

## 5. 解析指标

### 算子级（从 ascend_pt）

- 目标算子耗时占比：从 `op_statistic.csv` 按 op_type 聚合。
- 目标算子 MFU：从 `ascend_pytorch_profiler_*.db` 的 `MSTX_EVENTS` 表解析（复用 `op-mfu-profiler` 逻辑）。
- kernel 详情：从 `kernel_details.csv` 找目标 kernel 的 avg duration / 调用次数。

### 服务级（从 vllm bench --save-result JSON）

实际字段名（vllm ≥0.11，`vllm/benchmarks/serve.py` 落盘格式）：

- `request_throughput`：req/s 请求吞吐。
- `output_throughput`：tok/s 输出 token 吞吐（服务级吞吐主指标）。
- `total_token_throughput`：tok/s 输入+输出总吞吐。
- `mean_ttft_ms`：mean time to first token（ms）。
- `mean_itl_ms`：mean inter-token latency（ms）。
- `mean_tpot_ms`：mean time per output token（ms）。

注意：不带 `--save-detailed` 时 `generated_texts`/`ttfts`/`itls` 等逐请求明细会被
从结果 JSON 中删除；golden 精度对比必须加 `--save-detailed`（gen_vllm_bench_cmd.py
golden 模式已自动附加）。

## 6. 噪声控制

参考 `ops-performance-tuning/SKILL.md` 的噪声判定：
- 进程级复跑 ≥3 次取中位。
- run 间噪声 >5% 时，小于噪声幅度的收益不得归因。
- ±5% 内不算收益也不算劣化，需加采样轮次。
