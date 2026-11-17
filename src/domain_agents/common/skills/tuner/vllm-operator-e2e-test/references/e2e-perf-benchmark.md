# E2E 性能验证：AISBench 压测 + HTTP API profiler 采集

服务级基准统一使用 **AISBench**（替代 vllm bench serve）：perf 基线/复验走
`--mode perf` + stable_stage 稳态口径，E 阶段 profiler 采集窗口负载走
`--mode pressure`。AISBench 的性能打点口径与 vLLM 官方 benchmark 对齐，
且 TPOT 为一等指标（逐请求分布含 Average/Median/P90/P99）。

## 0. 环境前置（每次闭环开始时执行一次）

AISBench 仅支持 Python 3.10–3.12，通常装在独立 conda/venv 环境。**任何
AISBench 调用前先过环境检查链**：

```bash
# 当前环境
python3 <skill_dir>/scripts/check_aisbench_env.py

# 独立环境（激活命令来自 e2e_config.yaml 的 aisbench.env_cmd）
python3 <skill_dir>/scripts/check_aisbench_env.py --env-cmd "conda activate ais_bench"
```

检查链：python 版本 → `python -m pip list` 有 `ais-bench-benchmark` →
`command -v ais_bench` 且与 python 同环境 → `ais_bench -h` 探活。

纪律（与 `skills/benchmark/run-aisbench-evaluation/SKILL.md` 一致）：
- **不自动激活、切换或修改任何 Python 环境**；缺激活命令时向用户索取；
- 未安装时输出安装指引（`pip install ais_bench_benchmark` 或源码安装
  `pip install -e . --use-pep517`，服务化压测另装 `requirements/api.txt` +
  `requirements/extra.txt`），**经用户明确授权后才执行安装**，装完复检。

环境/命令疑难排障查阅 `run-aisbench-evaluation` 的 CLI 映射表与 URL 规则：旧 msagent 使用
`get_skill(name="run-aisbench-evaluation", category="benchmark")`；独立 CC 使用原生
`Skill(skill="role-skills:run-aisbench-evaluation")` 或 `Read` 已装载插件内的 SKILL.md。
CC 未注册 `get_skill`，不能直接调用；**验收基准的执行一律走本 skill 脚本流程**，
不套用其面向用户的分轮确认交互。

## 1. 压测启动（gen_aisbench_cmd.py 三模式）

服务未起时：若工作目录有 `e2e_config.yaml`，先用
`<skill_dir>/scripts/resolve_e2e_config.py --config e2e_config.yaml` 解析出
serve_command、ASCEND_RT_VISIBLE_DEVICES（自动选卡）与 aisbench_args（口径
默认值），`setsid nohup` 后台拉起后轮询 `/v1/models` 至 200（启动需数分钟）。

### perf 模式（D 基线 / Q 复验，stable_stage 稳态口径）

```bash
python3 <skill_dir>/scripts/gen_aisbench_cmd.py --mode perf \
    --port <port> --model-name "<served_model_name>" \
    --num-prompts 200 --input-len 128 --output-len 32 \
    --batch-size 16 --work-dir e2e_perf/baseline
# dry-run 打印命令与渲染配置；确认后追加 --exec 执行
```

机制：synthetic 数据集的请求量/输入输出长度只能写在数据集配置里（CLI 传不
进去），脚本会渲染一份自定义配置文件（`<work_dir>/aisbench_perf_config.py`，
内含 `synthetic_gen_string` 定长 IO + `vllm_api_stream_chat` 流式模型任务 +
`stable_stage` summarizer）再调用 `ais_bench <config> --mode perf`，不改动
AISBench 安装目录。perf 模式**强制流式**模型任务（AISBench 约束）。

关键口径固定（D 与 Q 前后两轮逐项一致）：
- `temperature 0` + 固定 `seed`：确定性采样，性能数字只反映算子优化。
- `input_len` / `output_len`：uniform Min=Max 定长，排除长短不一的调度差异。
- `ignore_eos=True`：输出必达 max_out_len，排除提前收尾的差异。
- `num_prompts` / `batch_size` / `request_rate`：固定压力，前后一致；
  **num_prompts >= 3-5 x batch_size**，否则达不到稳态（stable_stage 只统计
  并发达峰后的请求）。
- `summarizer=stable_stage`：只统计"计算稳态阶段"（并发达峰后）的请求，
  排除流量爬坡/退出噪声；置信度要求 **最大单请求 E2EL < Benchmark Duration
  的 1/3**，不满足时加大 num_prompts 复跑。

### pressure 模式（E 阶段 profiler 采集窗口负载）

```bash
python3 <skill_dir>/scripts/gen_aisbench_cmd.py --mode pressure \
    --port <port> --model-name "<served_model_name>" \
    --pressure-time 90 --work-dir e2e_perf/profile_round
```

`--pressure` 让工具按固定时长**持续轮询数据集**构造请求（不断爬升客户端数
至最大并发），天然覆盖采集窗口——取代旧"num_prompts 按吞吐预算"的做法。
`pressure-time = 采集窗口秒数 + 爬坡余量（约 30 s）`。

## 2. HTTP API profiler 采集

vLLM-Ascend 的 profiler 走 HTTP API 远程启停范式（来自
`ascend-profiler-collect-adaption/inference_best_practices.md`）。

**核心优势**：服务持续对外提供推理流量，稳态后用 curl 触发采集，无需重启
服务，采集窗口与压测窗口精确对齐。

采集时序：

```
gen_aisbench_cmd.py --mode pressure 启动持续负载
    │
    ├─ 爬坡阶段（客户端数升到 batch_size，不采集）
    │
    ├─ curl POST /start_profile  ← 并发达峰后启动采集窗口（启动后约 10-20 s）
    │
    ├─ 稳态负载持续 N 秒（采集进行中）
    │
    ├─ curl POST /stop_profile   ← 窗口结束前停止采集，落盘 ascend_pt
    │
    └─ 压力负载自然结束（pressure-time 到点），读 performances/ 结果
```

命令：

```bash
# 并发达峰后（启动 pressure 约 10-20 s，可用 _plot.html 并发图确认）启动采集
curl -X POST http://localhost:<port>/start_profile

# 稳态持续 N 秒后、pressure-time 到点前停止
curl -X POST http://localhost:<port>/stop_profile
```

落盘位置：`ASCEND_PROFILER_OUTPUT/`（见 `ascend-profiler-collect-adaption/SKILL.md`
交付件校验）。

**离线解析（必做）**：stop_profile 落盘的 ascend_pt 是 CANN 原始数据
（`PROF_*` 目录），服务进程内不能解析（torch_npu 提示 "cannot be parsed
during the daemon process"），必须另起进程离线解析后才生成
`ASCEND_PROFILER_OUTPUT/`（op_statistic.csv、kernel_details.csv、
trace_view.json、analysis.db 等交付件）：

```bash
# <ascend_pt 目录> = {torch_profiler_dir}/..._rank{N}_..._ascend_pt；每个 rank 各自解析
python3 -c "from torch_npu.profiler.profiler import analyse; analyse('<ascend_pt 目录>')"
# 注意：需用带 torch_npu 的 python 环境；数据量大时解析耗时 15–40 分钟（1–3 GB/卡），
# 超过单次工具调用时限时应 nohup 后台执行 + 轮询 analyse.done / ASCEND_PROFILER_OUTPUT 出现
```

## 3. 采集窗口对齐要点

- **达峰后再 start**：首请求触发 JIT 编译、KV cache 预热，耗时异常，必须
  等并发达峰后再 start_profile（pressure 模式启动后约 10–20 s，或先跑一轮
  小 perf 不采集做 warmup）。
- **稳态窗口内 start/stop**：采集窗口必须落在稳态负载段，不能覆盖启停。
- **窗口足够长**：采集窗口 ≥ 30 秒（太短会被调度噪声主导）。
- **vLLM Worker 内部 `profiler.step()` 在每个 `execute_model` 调用**（见
  `inference_best_practices.md`），所以采集窗口内的每个推理 step 都被记录。

## 3.1 采集窗口时长与负载时长（定量规则）

**窗口时长：推荐 30–120 秒，不要超过 5 分钟。** 依据（910B3 双卡 35B 级
模型实测）：

| 采集窗口 | 原始数据量/卡 | 离线解析耗时 | 适用 |
|---|---|---|---|
| 30–60 s | ~1–3 GB | ~15–40 分钟 | 单一负载形状的常规分析（推荐起点） |
| 60–120 s | ~3–6 GB | ~40–80 分钟 | 需要更多 step 样本（低吞吐/长 prefill 场景） |
| > 300 s | > 15 GB | 数小时，得不偿失 | 禁止：数据量与解析时间线性膨胀，不提升结论质量 |

**pressure-time 预算**（取代旧 num_prompts 预算制）：

```
pressure-time = 采集窗口秒数 + 爬坡余量（约 30 s）
```

实例：60 s 窗口 → `--pressure-time 90`；start_profile 在 pressure 启动后
10–20 s（达峰后）执行，stop_profile 在窗口结束前执行。pressure 模式会自动
轮询数据集补足请求，无需手工预算请求数（上限 86400 s）。

**负载形状**：至少覆盖两类场景、分别采集两轮（各自独立的 start/stop 窗口）：
- 短上下文 decode 型：`--input-len 128 --output-len 128`（看 decode/采样路径）
- 长 prefill 型：`--input-len 2048 --output-len 512`（看 prefill/attention/KV 路径）

**完整实操序列**（窗口 60 s 示例）：

```bash
# 1) warmup（不采集）：先跑一轮小 perf（如 --num-prompts 32 --batch-size 8）
#    触发 JIT/KV 预热
python3 <skill_dir>/scripts/gen_aisbench_cmd.py --mode perf --port <port> \
    --model-name "<name>" --num-prompts 32 --batch-size 8 \
    --work-dir e2e_perf/warmup --exec

# 2) 起持续负载（90 s > 窗口 60 s），后台执行
python3 <skill_dir>/scripts/gen_aisbench_cmd.py --mode pressure --port <port> \
    --model-name "<name>" --pressure-time 90 \
    --work-dir e2e_perf/profile_round --exec &

# 3) 达峰后（约 10-20 s）起采集窗口
sleep 15 && curl -X POST http://localhost:<port>/start_profile

# 4) 稳态 60 s 后、负载结束前停采集
sleep 60 && curl -X POST http://localhost:<port>/stop_profile

# 5) 等 pressure 自然结束，记录 "Base path of result&log" 时间戳目录；
#    ascend_pt 落盘后再等 10–20 s 才可开始离线解析
```

同一闭环的 baseline 与 optimized 两轮，窗口时长、pressure-time、负载形状、
warmup 方式必须完全一致。

## 4. 落盘校验

AISBench 单次运行的时间戳目录（命令输出 "Base path of result&log"）结构：

```text
<work_dir>/<时间戳>/
├── configs/                                  # 本次运行 dump 的完整配置（含渲染配置）
├── logs/performance/                         # 推理阶段日志
└── performances/<模型abbr>/
    ├── <数据集>.json        # 端到端 Common Metric（吞吐类聚合指标）
    ├── <数据集>.csv         # 逐请求性能分布（TTFT/TPOT/ITL 的 Avg/Median/P90/P99）
    ├── <数据集>_details.json/.h5  # 完整打点明细（本流程不消费）
    └── <数据集>_plot.html   # 请求并发可视化（确认稳态达峰用，浏览器打开）
```

profiler 交付件校验：

```bash
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/trace_view.json
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/op_statistic.csv
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv
ls {OUTPUTDIR}/*/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler_*.db
```

完整校验流程见 `ascend-profiler-data-validation` skill。

## 5. 解析指标

### 服务级（parse_aisbench_result.py 归一化）

```bash
python3 <skill_dir>/scripts/parse_aisbench_result.py \
    --run-dir <work_dir>/<时间戳> \
    --output e2e_perf/baseline/perf_normalized.json
```

AISBench 字段 → 规范字段映射（规范 schema 沿用旧 vllm bench 字段名，
`e2e_projection_report.py` 零改动消费）：

| 规范字段 | AISBench 来源 | 说明 |
|---|---|---|
| `output_throughput` | JSON "Output Token Throughput" | tok/s，服务级吞吐主指标 |
| `request_throughput` | JSON "Request Throughput" | req/s |
| `total_token_throughput` | JSON "Total Token Throughput" | tok/s（输入+输出） |
| `mean_ttft_ms` | CSV TTFT Average | ms |
| `mean_tpot_ms` | CSV TPOT Average | ms（逐 token 生成延迟，decode 主佐证） |
| `mean_itl_ms` | CSV ITL Average | ms |
| `max_e2el_ms` | CSV E2EL Max | ms，stable_stage 置信度核算用 |
| `p90/p99_ttft_ms` 等 | CSV 对应分位列 | ms |
| `failed_requests` / `total_requests` | JSON | 有失败请求须先排查再采信 |
| `benchmark_duration_ms` | JSON "Benchmark Duration" | 统一归一到 ms（落盘给秒会自动换算） |
| `metric_stage` | JSON/行 Stage | 实际采用的统计段（口径是 stable，优先取 stable 段） |
| `stable_confidence_ok` | max E2EL < Duration/3 | false 时吞吐数据置信度不足，加大压力复跑 |

解析器对值带单位（"41.62 token/s"、"41.62 s"）、JSON 行列表/按 stage 分组两种
落盘形态均做了兼容（stage 分组优先取 stable；CSV 指标名容忍 "(ms)" 等单位
后缀）；若字段对不上，先核对一次真实结果文件再改解析逻辑。

### 算子级（从 ascend_pt）

- 目标算子耗时占比：从 `op_statistic.csv` 按 op_type 聚合。
- 目标算子 MFU：从 `ascend_pytorch_profiler_*.db` 的 `MSTX_EVENTS` 表解析
  （复用 `op-mfu-profiler` 逻辑）。
- kernel 详情：从 `kernel_details.csv` 找目标 kernel 的 avg duration / 调用次数。

## 6. 噪声控制

参考 `ops-performance-tuning/SKILL.md` 的噪声判定：
- 进程级复跑 ≥3 次取中位（脚本单轮执行，多轮由 agent 编排，各轮落独立
  时间戳目录后逐一 parse_aisbench_result.py 归一化，再取中位）。
- run 间噪声 >5% 时，小于噪声幅度的收益不得归因。
- ±5% 内不算收益也不算劣化，需加采样轮次。
- stable_stage 置信度：最大单请求 E2EL < Benchmark Duration 的 1/3；不满足
  或 stable 段为空（未达峰）时该轮数字弃用，加大压力复跑。

### 6.1 性能达标判定（默认口径）

以 A 阶段用户给出的期望指标为准；未给出时按本节默认口径判定
（`e2e_projection_report.py --ttft-limit-ms 20 --noise-band-pct 5` 自动输出判定）：

1. **TTFT 有效性硬门**：baseline 与 optimized 两轮 **mean TTFT 均须 ≤ 20 ms**
   （平均值口径，统一值，不分模型大小）。
   - baseline 超限 → 该轮基准无效：先排查环境/口径（服务过载、输入长度、
     batch_size、stable_stage 置信度）再重跑，**禁止带病基线做前后对比**；
   - optimized 超限 → 直接判不达标（红线），其余性能指标不作数。
2. **性能达标（满足其一即可）**：`output_throughput` ↑ 或 mean TPOT ↓，
   任一改善超出 ±5% 噪声带（≥3 轮取中位）。
   - 锁定口径下吞吐 ≈ batch_size ÷ TPOT（定长输出 + ignore_eos + 稳态统计，
     两者近似互为倒数），不会一升一明显降；若出现必在噪声带内，按噪声处理
     （既不算达标也不算劣化）。
   - **反向越带即性能回归（regress）**：吞吐 ↓ 或 TPOT ↑ 超出噪声带 => 判
     regress，不宣称收益，按回滚处理并记录——不得把劣化误述为"噪声带内"。
3. **不参与判定的指标**：TTFT 改善本身不是提升项——纯 prefill 优化
   （吞吐/TPOT 不动、仅 TTFT 改善）不判达标，TTFT 改善仅在报告中如实记录；
   ITL / E2EL / p90 / p99 只进报告展示。
4. 精度回归时性能数字同时作废（SKILL.md 失败分流与红线）；golden 底座法
   **疑似**回归（低于底座下沿）须先加采样复测再定论，不得据此单次回滚
   （判定规则见 e2e-accuracy-verify.md §2a 与控制面 Q 阶段口径）。
