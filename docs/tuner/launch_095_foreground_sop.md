# 1.95 前台发车 SOP（0.5B 全域链冒烟·agent 运行态账验收）

> 适用：在 1.95 上手动发一车 0.5B 全域链 run（serving/quant/hyperparam/kernel 四槽全跑），
> 目的是看 `agent_runtime.md` 的实时账面形态。
> 前台＝`--foreground`，输出直接打终端，Ctrl-C 即停（run 目录与产物保留，可 resume）。
> **1209 起缺省即后台 detached**（会话拆线不连带杀驱动）；本 SOP 是前台调试场景，
> 长跑一律走缺省（不加旗标）。前台跑在 docker exec 会话里被拆线 SIGHUP 杀驱动
> 的实锤见 1209 案例（gpt-oss-120b-bf16-12111548）。

## 0. 前置认知（三坑，都会让你白发一车）

1. **必须在 container_xm 容器里跑**：vllm/torch_npu/AISBench 都在容器内。宿主直接跑
   PREFLIGHT 必死（PF-3 vllm 缺 + PF-7 torch_npu 缺），一败即停。判断自己在哪：
   `which vllm` 有输出才继续。
2. **发车前确认卡面干净**：卡 0-1 是这台车的租借面，有残余 vllm 进程占卡会撞
   gpus_busy_at_handoff。杀干净再发。
3. **配置三键（e2e_config.yaml）**——当前已调好，动过要核：
   - `serve_args.max_model_len: 4096`（GPQA 198 题最长 prompt 5755 字符，2048 装不下
     → 服务端 Bad Request → 精度基线拒收 → 一败即停）
   - `aisbench.performance_metric_stage: total`（缺省 stable 会被稳定窗复核门
     SUMMARY_TIMING_MISMATCH 拦死，AISBench 3.1.x 已知行为；total＝48 请求全收）
   - `tuning.max_rounds: 1`（冒烟血统，有意保留）

## 1. 进容器＋环境

```bash
ssh root@1.95.122.2
docker exec -it container_xm bash
source /data1/xm/tuner_launch_scripts/env_195.sh   # PATH/PYTHONPATH/ANTHROPIC 三键/TUNER_KERNEL_AGENT_CONFIG/MSMODELING_ROOT
```

`env_195.sh` 关键内容（缺了会撞各自 weird 死法）：
- `ANTHROPIC_BASE_URL/KEY/MODEL`（agent 网关三键）
- `TUNER_KERNEL_AGENT_CONFIG`（kernel 角色配置）
- `MSMODELING_ROOT=/data1/xm`（hyperparam 槽配置展开 `${MSMODELING_ROOT}` 用，
  缺了 spawn 直接 contract_violation；配套要有 `/data1/xm/.agents/skills/optix-assistant/SKILL.md` 桩）

## 2. 码面核对（装→验→起纪律的「验」）

```bash
cd /data1/xm/msagent
git log --oneline -1                # 应为 3817edd3（agent 运行态账刀）或其后
git status --short                  # 应干净
python3 -c "import sys; sys.path.insert(0,'src'); import tuner.state.agent_runtime; print('knife_OK')"
```

## 3. 发车（前台）

```bash
cd /data1/xm/msagent
python3 src/run.py tuner run \
  --model Qwen2.5-Coder-0.5B-Instruct \
  --config /data1/xm/orch-smoke/e2e_config.yaml \
  --dataset /data1/xm/orch-smoke/golden.jsonl \
  --npu-devices 0,1 \
  --budget-minutes 240 \
  --agent-max-turns 10000
# 前台跑：加 --foreground，Ctrl-C 停（产物保留可 resume）；缺省（不加旗标）＝后台 detached
```

预期时间线（按单轮耗时估算：基线 = 3 轮性能 + 3 轮精度）：
| 段 | 耗时 | 看什么 |
|---|---|---|
| INIT/PREFLIGHT | ~1 min | 全绿 PF-1~PF-10 |
| BASELINE service.start | ~7 min | vllm 冷加载 |
| BASELINE aisbench_perf | 3 × 单轮（计量 3，无独立预热轮） | `perf/r1..r3.json` 逐轮落盘，`perf_summary.json` 的 `rounds=3`、`warmup_dropped=null`，实测噪声带默认 ≤ 5.0% |
| BASELINE report.perf_aggregate + env.snapshot | ~1 min | 统计与现场快照 |
| BASELINE aisbench_gpqa | 3 × 单轮（198 题） | `accuracy/r1..r3.json`；`gpqa.json` 的 `rounds=3`、`dropped_rounds`、`outlier_rule` |
| BASELINE report.accuracy_aggregate + baseline_summary | ~1 min | `baseline.json` 落盘 |
| PROFILE | ~10 min | 归因 |
| DOMAIN_QUANT → KERNEL → HYPERPARAM | 每域 10-40 min | **每域收口后 agent_runtime.md 翻一条** |

## 4. 实时盯账（本刀的验收面）

另开一个终端：

```bash
# 账面（每 slot 一条最新态：running/delivered/failed）
watch -n 10 cat /data1/xm/msagent/tuner-Qwen2.5-Coder-0.5B-<时间戳>/agent_runtime.md

# 或事件流跟拍
tail -f /data1/xm/msagent/tuner-Qwen2.5-Coder-0.5B-<时间戳>/events/events.jsonl \
  | grep -E 'phase_decision|domain|kernel|run_stopped'
```

账面出现时机：**BASELINE/PROFILE 期间没有**（PRELUDE 无域 agent 不记账是设计正形）；
第一个域 agent（quant，链首）发车那一刻落盘，此后每域收口/异常翻一条。

## 5. 状态与停车后续

```bash
python3 src/run.py tuner status /data1/xm/msagent/tuner-...-<时间戳>   # 现状
python3 src/run.py tuner events /data1/xm/msagent/tuner-...-<时间戳> --since <seq>  # 增量
# blocked（needs_input/现场类）恢复（缺省即后台，无需旗标）：
python3 src/run.py tuner resume /data1/xm/msagent/tuner-...-<时间戳> --unblock
```

注意：**改过 serve 口径（max_model_len 等）后不能 resume**——基线服务一致性门
（"Original service changed after baseline performance"）会当场拒收精度基线，
必须重发新车。

## 6. 快速排障表

| 症状 | 根因 | 处置 |
|---|---|---|
| PREFLIGHT 即停 PF-3/PF-7 | 在宿主跑的 | 进 container_xm 重发 |
| spawn 即 contract_violation（MSMODELING_ROOT） | env 缺键 | source env_195.sh＋核 skill 桩在位 |
| perf 死于 SUMMARY_TIMING_MISMATCH | stable 口径门 | config 加 performance_metric_stage: total |
| gpqa 死于 ACC_PREDICTIONS_COUNT_MISMATCH＋Bad Request | max_model_len 装不下长题 | 调到 4096 重发新车 |
| gpqa 死于 "Original service changed" | 改配置后 resume | 重发新车，别 resume |
| 卡忙 gpus_busy_at_handoff | 上一个 run 的 vllm 没死透 | docker exec 杀 vllm 进程后再发 |
| 改配置/教学面后 resume 死于 "Frozen baseline evaluation differs" | 基线段已冻结在旧服务会话上，resume 数学上不可能过冻结等式门 | **重发新车**（resume 只救「现场类」停车，救不了基线冻结面） |
| perf 死于 "No such file or directory: 'results'" | agent 报告回填了事件里的相对路径 | 装含「绝对路径契约」的 AGENT.md（dbc44790 后的码面自带）；老码面手工 patch AGENT.md §4.2 |
