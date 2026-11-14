---
name: vllm-operator-e2e-test
description: Integrate an optimized operator (primarily Triton-Ascend) back into vLLM-Ascend and run end-to-end accuracy + performance validation with AISBench. Use when an operator has been tuned (e.g. by ops-performance-tuning) and the user asks to validate it inside a real vLLM serving workload — "集成到 vLLM 测试", "回灌 vLLM 验证", "端到端精度性能测试", "算子改完怎么验证". Covers redeploy, unit-level accuracy, E2E golden/loss check, serving throughput (AISBench perf with stable-stage metrics incl. TTFT/TPOT/ITL), profiling load (AISBench pressure), and an operator-speedup→serving-gain projection report. Do not use for pure single-operator benchmarking (use ops-performance-tuning) or for vLLM deployment planning (use msmodeling skills).
keywords: [vllm, vllm-ascend, e2e, end-to-end, redeploy, accuracy, throughput, projection, triton, aisbench]
---

> **独立 CC Kernel 模式**：技能中的 D/E/Q 等阶段、e2e_config 与旧回传文件属于旧 Tuner 语境；不调用旧控制器推进流程。以冻结 brief 的 launch、measurement_protocol、resource_grant、路径和预算为准，解析脚本的自动选卡/默认命令不能覆盖已授予的卡号、端口与起服条件。通过 `Bash` 执行本技能独立 CLI，跨技能读取使用 `Skill(skill="role-skills:<id>")` / `Read`；脚本成功不等于域 result 或正式 E2E 验收通过。缺少资源、参考或服务面时报告缺口；不得仅因装载技能就自行起服。


# vLLM-Ascend 算子端到端验证

把优化后的算子**回灌进 vLLM-Ascend 服务**，在真实推理负载下验证「精度不回归 + 性能有收益」，并产出「算子级 speedup × 服务级吞吐/MFU」投射报告。

所有端到端结论必须来自真实 vLLM 服务实测；本 skill 不替代 ops-performance-tuning 的单算子调优，只承接其产物（`comparison.md` + 优化后源码/diff）并完成服务级验证。

## 任务边界

> **在 Tuner 多轮闭环里运行时**（`msagent tuner run`），本 skill 的脚本分两类：
> **已被控制面接管**的（`resolve_e2e_config.py` 环境解析、`check_aisbench_env.py` 预检、
> 服务拉起与健康轮询、`gen_aisbench_cmd.py` 三模式基准、`parse_aisbench_result.py` /
> `compare_aisbench_predictions.py` 归一化与比对、`/start_profile` `/stop_profile` 采集与
> 逐 rank 离线解析、`e2e_projection_report.py` 投射报告）由控制面执行器调用，**AI 会话不要
> 手工跑**；**仍由 AI 会话执行**的只有 Step 1 回灌（按来源改源码 / `check_triton_cache.py`
> 清 JIT 缓存 / 重编译 / 重启 / 三层生效确认）。手工代劳被接管的步骤会使控制态与磁盘产物
> 不一致，而这种不一致当时不报错，到下一轮对账时才暴露。
>
> 下文的命令与参数仍然有效且需要读懂——它们是产物口径的定义，排查阻塞原因时要用到；
> 独立使用本 skill（不在 Tuner 闭环内）时按原样执行。

- 算子已通过 ops-performance-tuning 的三道精度门禁、单算子级 `precision=pass`：执行本流程。
- 单算子级精度未通过：停止，回到 ops-performance-tuning，不进入 E2E。
- 纯部署规划（吞吐预估、PD 配比、设备选型）：转 msmodeling skills，不在此跑端到端。
- 非 Triton DSL（Ascend C `.run` / CATLASS / SHMEM）：本 skill 给出回灌指引但默认人工执行，自动化范围以 Triton 为主。

## 必须解析的输入

| 字段 | 获取位置 | 缺失时处理 |
|---|---|---|
| DSL（triton / ascendc / ...） | operator-tuner 回传或用户声明 | Triton 为唯一全自动路径，其余降级为指引模式 |
| 优化后 kernel 源码路径 / diff | operator-tuner 的 `comparison.md`、git diff | 必须有，否则无法回灌 |
| vLLM-Ascend 工程根目录 | e2e_config.yaml 或用户输入 | 必须有；用于定位 kernel 在源码树中的位置 |
| 模型路径、tokenizer | e2e_config.yaml 或用户输入 | 启动 vLLM 服务必需 |
| 服务端口、设备卡号 | e2e_config.yaml（支持 auto 自动选卡）或用户输入，默认 8000 / auto | 多卡时需明确 |
| AISBench 运行环境 | e2e_config.yaml `aisbench.env_cmd` 或用户输入 | 先过 `check_aisbench_env.py`；未装经用户授权后安装再复检 |
| golden prompts（可选） | 用户提供或自动构造（qa jsonl，见 `assets/golden_prompts.example.jsonl`） | 无 golden 时退回"温度 0 重复生成稳定性 + loss 级对比" |
| 算子级 baseline/optimized 结果 | operator-tuner 的 result_saver JSON | 用于投射报告的算子级 speedup |

## E2E 配置文件（可选，免重复输入）

闭环多轮迭代时，把环境信息写进工作目录的 `e2e_config.yaml`（模板见
[assets/e2e_config.example.yaml](assets/e2e_config.example.yaml)，只有 model_path
必填），用确定性脚本解析（校验 + 默认值 + 按 HBM 占用自动选卡）：

```bash
python3 <skill_dir>/scripts/resolve_e2e_config.py --config e2e_config.yaml
# stdout 输出 resolved JSON：serve_command（可直接 setsid nohup 执行）、
# bench_args（服务连接信息）、aisbench_args（喂给 gen_aisbench_cmd.py 的
# AISBench 环境与口径默认值）、env.ASCEND_RT_VISIBLE_DEVICES
```

- **`profiling:` E 阶段整网采集口径**（定量规则见 e2e-perf-benchmark.md §3.1）：
  `window_seconds`（默认 60，推荐 30–120，>300 脚本报错禁止）、`warmup_rounds`（默认 3）、
  `loads`（负载形状列表，默认 decode 128/128 + prefill 2048/512，各自独立采集窗口）
- **`aisbench:` AISBench 基准配置（golden 精度 / perf 性能 / pressure 负载，喂给
  gen_aisbench_cmd.py）**：`env_cmd`（AISBench 环境激活命令，AISBench 要求 Python 3.10–3.12
  环境；先用 scripts/check_aisbench_env.py 复核——含运行时依赖探针，已知冲突的根因与
  修复矩阵见 [references/aisbench-env-setup.md](references/aisbench-env-setup.md)）、`work_dir`（输出根目录，每轮
  运行建时间戳子目录）、`golden_dataset`（golden prompts qa jsonl，不配置则精度验证退回
  loss 级对比）、`perf` 口径默认值（num_prompts / input_len / output_len / batch_size /
  request_rate / seed / temperature——即闭环口径锁定字段：D 基线与 Q 复验前后两轮必须
  逐项一致，改任何一项都要两侧重跑）

优先级：**对话中用户明确给出的值 > e2e_config.yaml > 脚本默认值**。model_path 不存在、
空闲卡不足时脚本直接报错退出，须按报错修正后再继续。共享集群上卡可能被抢占：serve 启动
失败且日志含 `Free memory ... less than desired GPU memory utilization` 时，重新解析
（auto 会换卡）或换一组空闲卡重试。

## 执行流程

> **Step 编号是口径定义的编号，不是执行顺序的授权。** 在 Tuner 闭环里，各 Step 由哪一步
> 执行、何时执行由控制面的阶段机决定（已接管的清单见文首"任务边界"）——本文件说的是
> **每一步的口径**：用哪条命令、取哪些字段、判定线划在哪。排查阻塞时要读懂它；独立使用
> 本 skill（不在 Tuner 闭环内）时按原顺序执行。
>
> 一句话区分：**"该做什么"在这里，"现在该做哪一步"不在这里。**

### Step 0：建立隔离产物目录

```text
e2e_artifacts/<operator>/
├── redeploy.log          # 回灌操作记录（diff 校验、cache 清理、重启）
├── unit_accuracy/        # 单算子级精度验证产物
├── e2e_accuracy/         # E2E 精度验证产物（golden 对比 / loss 日志）
├── e2e_perf/             # E2E 性能采集产物（bench 结果 + ascend_pt）
└── projection_report.md  # 最终投射报告
```

### Step 1：回灌（Redeploy）

按 DSL 分支处理，详见 [triton-redeploy-vllm.md](references/triton-redeploy-vllm.md)。

**Triton-Ascend（主路径，全自动）**：
1. 在 vLLM-Ascend 工程中定位目标 kernel 源码（`grep` 算子名 / kernel 函数名）。
2. 校验优化后源码已落到工程内（`git diff` 与 operator-tuner 产物对齐）；未落则直接 cp（diff 校验记录进 redeploy.log，无需用户确认）。
3. **清理 Triton JIT cache**（`check_triton_cache.py --clean`），避免旧 CCE 二进制污染重编译。
4. 重启 vLLM 服务（`vllm.entrypoints.openai.api_server`），首轮请求触发新 kernel JIT 编译，确认无 `207000` / `Custom hand fail` 启动失败。

**其他来源/DSL（指引模式，人工执行）**——完整矩阵见 [triton-redeploy-vllm.md §4](references/triton-redeploy-vllm.md)：

- vllm / vllm-ascend **Python 层**：改工程源码 → 重启服务（editable 安装即时生效，无需编译）。
- vllm-ascend **AscendC 算子**（`csrc/` 下）：改源码 → `build_aclnn.sh`（单算子增量，细节遵循 `ascend-op-rebuild` skill）或 `build.sh --pkg` → 产物同步 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer/` → 重启（torch adapter 仅在 aclnn 接口变化时重编）。
- **CANN 内置算子**：源码仓优先用用户提供的路径，未提供时可经用户确认后按 `ascend-op-rebuild` skill 自动克隆配套版本分支并单算子编译、隔离安装；无源码且不可拉取则不满足调优准入。
- 独立 Ascend C 工程：`bash build.sh --pkg` → 隔离安装并注入环境变量（细节遵循 `ascend-op-rebuild`；隔离不可行时改全局 `opp/vendors` 自动执行，config.ini 备份与回退路径记录进 redeploy.log）→ 重启 vLLM。
- TileLang / PyPTO / CATLASS / SHMEM：见 §4 指引。

**所有路径共同硬性要求**（机器推进门读的位置与口径，写错地方＝门读不到＝run 停泊；1.95 实证三处分叉）：

- `redeploy.log` 写在本轮目录 `round-<N>/` **顶层**——RD-2 与账本 evidence 读的都是这个位置，写进子目录＝门读不到。
- 手工重启 vLLM 后立即回写服务登记两件套（`baseline/serve.pid`＋`baseline/service_lease.json`，见红线）——RD-4 探活读这份登记。
- `diff_sha256` 用 diff 文件原样 `sha256sum`（与 measured 同约定）——勿自造 JSON 包装口径，对账侧虽容双口径但会话侧约定是原样口径。

### Step 2：单算子级精度对齐（E2E 前置门禁）

复用 `ascend-fusion-op-replace` 的两段式第一段，详见 [e2e-accuracy-verify.md](references/e2e-accuracy-verify.md)。

构造一组与 vLLM 实际 input shape/dtype **完全一致**的随机 tensor，分别送入：
- **参考实现**：CPU 侧等价算子（或 `torch` / `torch_npu` 原生 API）
- **优化算子**：回灌后的 NPU kernel

判定：`Cosine Similarity > 0.999` 或 `MAE < 1e-4`（dtype 自适应容差见 `compare-result-analyzer` 的 `_DTYPE_TOLERANCE`）。

**未通过即停止**，不进入 E2E。语义变更类算子须额外跑边界值 / 异常位型（NaN/Inf）用例。

### Step 3：E2E 精度验证

详见 [e2e-accuracy-verify.md](references/e2e-accuracy-verify.md)。

**有 golden prompts**：组织为自定义 qa 数据集 jsonl，用
`gen_aisbench_cmd.py --mode golden`（temperature 0 + 固定 seed + 默认并发 1
确定性生成）跑固定 prompt 集合，逐请求输出落盘 predictions/；用
`compare_aisbench_predictions.py` 按**底座法**对比——先建 baseline 自身轮间
一致率底座（≥3 轮互比），optimized 对各轮一致率中位数 ≥ 底座下沿判"无可
归因回归"；低于下沿不得单次判否，加采样复测后再定论。判定（passed）由该
脚本一处给出：baseline 仅 1 份的单配对模式也落 passed，按 match_rate 阈值
（≥100% 一致 pass、<99% fail、[99,100) 未知），与 `e2e_projection_report.py`
口径同款；`--optimized` 可重复传入（多份复测采样，聚合一致率＝配对全集中
位数），golden_compare.json 的 mismatch_count 是最差配对的真值计数。

**无 golden prompts（loss 级范式）**：在 vLLM 启动时打开 loss 日志，用
`gen_aisbench_cmd.py --mode perf/pressure` 跑 ≥50 次推理迭代，对比修改前后
loss 序列，要求：
- `loss diff ≤ 1%`（参考 `ascend-fusion-op-replace/verification_workflow.md`）。
- 早期迭代明显发散则提前结束并判定回归。

> **已知边界（编排器接管面，降级标注非实现）**：本范式是 skill 手册层的退路，
> 未机器化——编排器（tuner_orchestrator）里无 golden 时精度比对**整体跳过**
> （两侧对称理由），没有 loss 级对比的执行器派发。无 golden 的 run 在编排器
> 无人值守链上精度面裸奔属已知边界；要走本范式须人工按本节执行。

**校验链审计**（强制，参考 ops-performance-tuning SKILL.md）：跑通 ≠ 校验有效。须确认 golden 生成链真实可用、比对方式是位级还是数值转换、掩码/跳过分支是否真执行。FA 类算子尤其要检查 NaN/Inf 位型是否被"全一致即 pass"掩盖。

### Step 4：E2E 性能验证

详见 [e2e-perf-benchmark.md](references/e2e-perf-benchmark.md)。服务级基准
统一使用 **AISBench**（环境前置：先过 `check_aisbench_env.py` 检查链）。

1. **启动压测**：`gen_aisbench_cmd.py --mode perf`（渲染配置 + stable_stage
   稳态口径；固定 temperature 0/seed/定长 IO/batch_size/request_rate，
   `num_prompts >= 3-5 x batch_size` 保证达峰）。
2. **采集 profiling**：服务持续对外提供流量，`gen_aisbench_cmd.py --mode
   pressure --pressure-time <窗口+爬坡余量>` 持续供载；并发达峰后
   `curl POST /start_profile` → 稳态 30–120 s（**时长与 pressure-time 预算
   的定量规则见 [e2e-perf-benchmark.md §3.1](references/e2e-perf-benchmark.md)，
   > 300 s 禁止）→ `curl POST /stop_profile` 落盘 `ascend_pt/`（HTTP API
   范式来自 `ascend-profiler-collect-adaption/inference_best_practices.md`）。
3. **解析算子级 MFU**：从 `ascend_pt/ASCEND_PROFILER_OUTPUT/` 解析目标算子前后 MFU（复用 `op-mfu-profiler` 的解析逻辑）。
4. **记录服务级吞吐/延迟**：`parse_aisbench_result.py --run-dir <时间戳目录>`
   归一化 performances/ 结果（throughput / mean_ttft / mean_tpot / mean_itl
   及 p90/p99），多轮取中位。

### Step 5：投射报告

`e2e_projection_report.py` 汇总四级证据，产出 `projection_report.md`
（perf 输入为 `parse_aisbench_result.py` 的归一化 JSON，accuracy 输入为
`compare_aisbench_predictions.py` 的 golden_compare.json）。**性能达标判定**
（默认口径）：TTFT 有效性硬门（两侧 mean TTFT ≤ 20 ms，`--ttft-limit-ms`）
+ 吞吐/TPOT 任一改善超出 ±5% 噪声带（`--noise-band-pct`），完整规则见
[e2e-perf-benchmark.md §6.1](references/e2e-perf-benchmark.md)：

```text
## 端到端调优收益报告 — 算子 <name> vLLM 集成验证

### 算子级收益（来自 ops-performance-tuning）
- kernel_avg_us: 24.0 → 15.0, speedup 1.60x, precision pass

### 单算子级精度对齐
- Cosine Similarity: 0.9998, MAE: 3e-5 [pass]

### E2E 精度
- golden prompt 输出一致率: 100% (50/50) [pass]
- / loss diff: 0.3% (≤1% 阈值) [pass]

### E2E 性能
- serving throughput: 1200 tok/s → 1380 tok/s (+15.0%)
- mean TTFT: 15.0ms → 13.2ms (-12.0%)
- mean TPOT: 20.1ms → 17.5ms (-12.9%)
- 算子 MFU: 0.42 → 0.55 (+31.0%)

### 性能达标判定
- 判定: pass（吞吐 +15.0% > +5% 噪声带；TPOT -12.9% 亦超出噪声带）
- TTFT 硬门: baseline 15.0ms / optimized 13.2ms 均 ≤ 20ms

### 投射结论
- 算子 1.60x → 服务吞吐 +15.0%（非完全线性：算子占总耗时 28%，收益被通信/调度稀释）
- 精度未回归
- 下一轮建议：<建议>
```

## 失败分流与禁止事项

| 失败 | 处理 |
|---|---|
| Triton JIT 207000 / `Custom hand fail` | 停止；读 `compile-triton.md §2.7` 排障，多为版本配套问题，不在此调优 |
| 单算子级精度未对齐 | 停止；回 ops-performance-tuning 修 kernel |
| AISBench 环境检查不过（python 版本/包/CLI/运行时依赖） | 按 `check_aisbench_env.py` 的 problems 与 install_hint 处理：向用户索要环境激活命令，或经授权后安装再复检；不得自动激活他人环境。常见冲突（pyarrow≥21 × numpy<2 ABI、uv venv 无 pip 误报、PATH 未激活）的修复矩阵见 [references/aisbench-env-setup.md](references/aisbench-env-setup.md)——多为可修复项，勿急于回退基准工具；确需回退 vllm bench serve 时遵守其中的回退纪律（bench_lock 记录 + 全流程统一 + 口径声明） |
| AISBench 运行失败（任务名/参数/服务不通） | 读 `<时间戳目录>/logs/` 定位；仅命令语法或任务名错误允许一次纠正性重试（参考 run-aisbench-evaluation 的重试纪律），服务不通/数据缺失不得自动重试 |
| stable_stage 未达稳态（stable 段为空或 E2EL > Benchmark Duration/3） | 该轮数字弃用；加大 num_prompts/batch_size 或改用 pressure 模式复跑 |
| E2E 精度回归 | 回滚 kernel 源码，复跑确认回到基线，记录回归现象 |
| E2E 性能无收益或劣化 | 按 e2e-perf-benchmark.md §6.1 判定：吞吐/TPOT 任一超 ±5% 噪声带才达标；均不超则不宣称收益，标注"算子收益未投射到服务级"（prefill-only 的 TTFT 改善不判达标，仅如实记录） |
| baseline mean TTFT > 20 ms（硬门） | 该轮基准无效：先排查环境/口径（服务过载、输入长度、batch_size、stable_stage 置信度）再重跑；禁止带病基线做前后对比 |

禁止：单算子级未对齐就进 E2E；跳过校验链审计；跨 vLLM 版本 / 模型 / 设备 / 并行策略比较；照搬单算子加速比当服务级收益；只展示最快样本；D 与 Q 两轮基准口径不一致（任一项变更须双侧重跑）。

## 红线

- **改源码必须经用户确认**：回灌涉及改 vLLM-Ascend 工程源码，改动前向用户回显 diff 并获确认。
- **serve 生命周期一律用 PID 文件管理**：起服务 `echo $! > serve.pid`，停服务 `kill -- -$(cat serve.pid)`，绝不用 `ps aux | grep | kill` / `pkill -f` 模式扫杀（one-shot 任务文本在 agent 进程 argv 里，扫杀会自杀，实战已发生）；清理疑似残留进程时先 `ps -o pid,lstart,cmd -p <pid>` 核实归属再按精确 PID 处理。
- **手工路径起服后必须回写服务登记两件套**：`baseline/serve.pid`（协调器可探活的进程号）＋同目录 `service_lease.json`（pid/pgid/port/npu_devices/started_at/pid_namespace/stop_command，字段同 `resources/service.py` 的 `_write_lease`）。机器推进门 RD-4 探活读的就是这份登记——不回写＝登记缺席＝REDEPLOY 段按 `BLOCKED_SERVICE_REGISTRATION_MISSING` 停泊不推进，反复交回 AI 会话也补不了（1.95 r33~r35 三批循环实证）。
- **原 vLLM 业务逻辑不变**：只替换目标 kernel，不改调度/采样/批处理逻辑。
- **成本控制**：E2E 压测耗时高，每轮需用户确认；用有限 prompt 数 + 短采集窗口控成本。
- **精度优先于性能**：精度未通过时禁止继续性能验证；生效验证（kernel 真实加载）未通过时禁止开始测量——跑通 ≠ 生效。
