---
name: operator-performance-suite-generator
description: Generate performance benchmark suites for Ascend NPU operators across compute/memory/latency bound regions. Use when a tuned operator needs systematic performance characterization beyond a single shape — "生成性能测试套", "算子性能网格", "roofline 测试", "性能 shape 组合". Generates shape grids that deliberately cover compute-bound, memory-bound, and latency-bound regions (e.g. matmul M×N×K grid that spans small-M latency to large-M compute saturation), emits timing harness (aclrtEvent / torch.cuda.Event / msprof Task Duration) per DSL, runs with msprof op collection, classifies each shape's bound via Roofline, and produces a performance map report. Do not use for accuracy testing (use operator-accuracy-suite-generator) or for E2E vLLM serving benchmark (use aisbench-model-benchmark).
keywords: [performance, benchmark, roofline, bound, shape-grid, harness, aclrtEvent, msprof]
---

# 算子性能测试套生成

为算子生成**覆盖三种 bound 区域的性能测试套**，补齐仓内缺失的"shape 网格 + harness 自动生成"能力，复用 `ops-performance-tuning` 的 benchmark-harness 模板与 bound_analyzer 初筛逻辑。

## 为什么需要这个 skill

仓库现状（实测结论）：
- `ops-performance-tuning` 的 `benchmark-harness.md` 给了单 shape 的 aclrtEvent 计时模板，但**没有生成多 shape 网格的能力**。
- 现有性能测试**全靠工程自带 benchmark**（`SKILL.md:28`：「性能命令、warmup、repeat | 工程 benchmark | 无等价标杆时只做前后自对比」）。
- `bound_analyzer.py` 能从 `PipeUtilization.csv` 初筛 Bound，但**需要先把各 shape 的 msprof op 数据采出来**，没有"先采再筛"的自动化编排。

本 skill 补齐：**生成覆盖 compute/memory/latency-bound 三区域的 shape 网格 → 按 DSL 生成计时 harness → 逐 shape 采 msprof op → bound_analyzer 分类 → 性能地图报告**。

## 任务边界

- 算子已可运行（通过 ops-performance-tuning Step 2 编译）：执行本流程。
- 算子未编译通过 / 精度未对齐：停止，回 ops-performance-tuning。
- 单算子 E2E（vLLM 服务级）：转 `aisbench-model-benchmark`。
- 纯精度组合测试：转 `operator-accuracy-suite-generator`。

## 必须解析的输入

| 字段 | 获取位置 | 缺失时处理 |
|---|---|---|
| 算子类型 | 用户输入或 kernel 函数名推断 | 决定 shape 网格模板 |
| DSL（triton / ascendc / catlass / ...） | 用户声明 | 决定 harness 生成方式 |
| 支持的 dtype | 算子源码 | 默认 [fp16, bf16] |
| 目标 SoC / 设备 | `npu-smi` / 用户 | 决定理论峰值算力 |
| 工程 benchmark 入口（可选） | 工程自带 | 有则复用，无则用本 skill 生成的 harness |

## 执行流程

### Step 1：建立产物目录

```text
perf_artifacts/<operator>/
├── perf_grid.json            # 生成的 shape 网格
├── harness/                  # 按 DSL 生成的计时 harness
├── results/                  # 逐 shape 的计时 + msprof 结果
│   ├── shape_001_event.json
│   └── shape_001_msprof/
├── bound_classification.json # bound_analyzer 分类结果
└── perf_map.md               # 性能地图报告
```

### Step 2：生成覆盖三区域的 shape 网格

读取 [perf-shape-grid.md](references/perf-shape-grid.md)，用 `gen_perf_grid.py` 生成网格：

```bash
python3 <skill_dir>/scripts/gen_perf_grid.py \
    --op-type matmul \
    --dtypes fp16,bf16 \
    --grid "M=1,64,4096,16384;N=1024,8192;K=64,1024,16384" \
    --ensure-regions compute,memory,latency \
    --max-shapes 40 \
    --output perf_artifacts/matmul/perf_grid.json
```

**三区域覆盖原则**（参考 `diagnose/diagnose-roofline.md`）：
- **compute-bound**：大 M/N/K，算力饱和（如 matmul 4096×8192×16384）。
- **memory-bound**：小 M 大 K（权重搬运主导）或大 shape 低算力强度（如 matmul M=1, K=16384）。
- **latency-bound**：极小 shape（launch 开销主导，如 M=1,N=64,K=64）。

每个区域至少有 3 个 shape，确保 Roofline 能画出完整曲线。

### Step 3：生成计时 harness

读取 `ops-performance-tuning/references/profile/benchmark-harness.md`，用 `gen_benchmark_harness.py` 按 DSL 生成计时设施：

```bash
python3 <skill_dir>/scripts/gen_benchmark_harness.py \
    --grid perf_grid.json \
    --dsl triton \
    --timing-method event \
    --warmup 10 --repeat 100 \
    --output perf_artifacts/matmul/harness/
```

计时方法选择（口径锁定，前后两轮必须一致，见 benchmark-harness.md）：
- **event（首选）**：aclrtEvent 计时，适用于所有非极短 kernel。
- **multi-launch event**：µs 级短 kernel，stream 内多 launch 单 event 对放大可测时长。
- **msprof_task_duration**：ms 级长 kernel 且工程无 event 设施时，用 `OpBasicInfo` Task Duration，报告注明口径。
- **profiler_summary**：工程自带 profiler 对比框架（如 torch_npu op_summary）。

### Step 4：逐 shape 采集

对每个 shape：
1. 跑计时 harness（warmup 排除冷跑，稳态多轮取中位）。
2. 采 msprof op（参考 `profile/profile-msopprof.md`），落盘 `OpBasicInfo.csv` / `PipeUtilization.csv` / `Memory.csv` 等。
3. 调 `ops-performance-tuning/scripts/result_saver.py` 落盘标准化结果。

噪声控制（参考 ops-performance-tuning SKILL.md）：
- 进程级复跑 ≥3 次取中位。
- run 间噪声 >5% 时，小于噪声幅度的收益不得归因。
- ±5% 内不算收益也不算劣化。

### Step 5：Bound 分类

读取 [roofline-bound.md](references/roofline-bound.md)，用 `ops-performance-tuning/scripts/bound_analyzer.py` 对每个 shape 的 `PipeUtilization.csv` 初筛：

```bash
python3 <ops-performance-tuning>/scripts/bound_analyzer.py \
    --csv <shape_x_PipeUtilization.csv> \
    --output perf_artifacts/matmul/results/shape_x_bound.json
```

分类维度（参考 `diagnose/diagnose-roofline.md`）：
- **Compute / Memory / Latency**：算力强度 vs 算力峰值的交叉点位置。
- **MTE2/MTE3 带宽**：是否小包 / 非对齐 / 同步频繁（参考 `diagnose/diagnose-pipeline.md`）。
- **L2/GM 流量与工作集**：是否 L2 命中率低（参考 `diagnose/diagnose-l2-cache.md`）。

脚本只做初筛。最终结论必须包含 Bound、CSV 字段/数值/核或 kernel、排除其他 Bound 的反证、置信度。

### Step 6：输出性能地图报告

`perf_report.py` 汇总：

```text
## 算子 <name> 性能地图

### shape × bound 矩阵
| shape | dtype | kernel_avg_us | MFU | bound | 说明 |
|---|---|---|---|---|---|
| M=1,N=64,K=64 | fp16 | 8.2 | 0.01 | latency | launch 主导 |
| M=1,N=8192,K=16384 | fp16 | 1850 | 0.12 | memory | 权重搬运主导 |
| M=4096,N=8192,K=16384 | fp16 | 24.0 | 0.45 | compute | 算力饱和 |

### Roofline 曲线
横轴算力强度 [ops/byte]，纵轴实测 TFLOPS，三区域标注点见 perf_map.md 末尾。

### 关键发现
- compute-bound 区域 MFU 0.45，距峰值 0.55 有 10pp 空间 → 可优化方向
- memory-bound 区域 MTE2 带宽仅达峰值 30% → 数据搬运可优化
- latency-bound 区域 launch 开销占比 >60% → 减少 launch 次数或融合

### 前后对比（如有 optimized 数据）
- compute-bound: 0.45 → 0.55 (+22%)
- memory-bound: 0.12 → 0.18 (+50%)
- latency-bound: 噪声带内（无收益）
```

## 失败分流与禁止事项

| 失败 | 处理 |
|---|---|
| 某 shape 算子崩溃 | 标记 `crash`，不参与 Roofline 拟合，记录失败 shape |
| msprof op 采集失败 | 读 `troubleshooting.md`；该 shape 标记 `partial` |
| bound_analyzer CSV 字段缺失 | 降级为"仅 event 计时 + 手工判断"，注明 `degraded` |

禁止：跨 SoC / 频率 / dtype / TilingKey 比较（口径不一致）；用 smoke shape 替代目标网格；只展示 compute-bound 的好成绩隐藏 memory-bound 的差成绩；不标噪声带就宣称收益。
