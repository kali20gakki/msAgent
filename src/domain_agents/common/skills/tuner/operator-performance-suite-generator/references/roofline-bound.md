# Roofline Bound 判定

> 复用 `ops-performance-tuning/scripts/bound_analyzer.py` 做初筛，配合 `diagnose/diagnose-roofline.md` / `diagnose-pipeline.md` / `diagnose-l2-cache.md` 做最终判定。

## Roofline 模型

```
实测 TFLOPS = min(算力峰值, 算力强度 × 带宽峰值)
            算力峰值                带宽峰值
              ↘                    ↙
               ↘                  ↙
                ↘                ↙
                 ↘______________↙
                        ↑
                   拐点（算力强度拐点）
```

- 横轴：算力强度（ops/byte = FLOPs / Bytes_moved）
- 纵轴：实测 TFLOPS
- 拐点左侧（低强度）→ memory-bound
- 拐点右侧（高强度）→ compute-bound
- 极低强度 + 极小 shape → latency-bound（launch 开销主导，非 Roofline 模型能解释）

## bound_analyzer 初筛

从 `PipeUtilization.csv` 初筛（参考 ops-performance-tuning SKILL.md Step 5）：

```bash
python3 <ops-performance-tuning>/scripts/bound_analyzer.py \
    --csv <PipeUtilization.csv> \
    --output bound_report.json
```

初筛输出：Bound（compute/memory/latency）、关键 CSV 字段/数值、核或 kernel、置信度。

**初筛只做参考，不替代最终判定。**

## 最终判定要求

每个 shape 的最终 Bound 结论必须包含：

1. **Bound 类别**：compute / memory / latency（或混合，如 compute+memory）。
2. **证据**：CSV 字段 + 数值 + 核或 kernel 名。
3. **排除其他 Bound 的反证**：如判 memory-bound 须说明为何不是 compute-bound（mac_ratio 不高）。
4. **置信度**：高/中/低，低置信度须标注缺失指标。
5. **active bandwidth 校验**：高 busy 必须结合 active bandwidth，区分真实带宽上限 vs 小包 / 非对齐 / 同步频繁（参考 diagnose-pipeline.md）。

## 三类 Bound 的典型证据

### compute-bound

- `mac_ratio` 高（AI Core 算力占比大）。
- 实测 TFLOPS 接近算力峰值。
- Cube 指令占比高（`ArithmeticUtilization.csv`）。

### memory-bound

- `mte2_ratio` 高（数据搬运占比大）。
- 实测带宽低于峰值（`Memory.csv` 的 UB/L1/L2/主存读写速率）。
- MTE2/MTE3 流水有空泡或被阻塞（`diagnose-pipeline.md`）。
- L2 命中率低（`L2Cache.csv`，参考 `diagnose-l2-cache.md`）。

### latency-bound

- shape 极小，wall 耗时远大于 device 耗时（launch 开销主导）。
- 各类 ratio 都不高（无单一资源饱和）。
- 单 launch µs 级，多 launch 才能放大可测时长（benchmark-harness.md）。

## 混合 Bound 与反例

- **不要强制单一根因**（参考 `ascend-computation-analysis/SKILL.md`）：一个 shape 可能同时有 compute 和 memory 贡献。
- 高 busy + active bandwidth 低 → 不是真 compute-bound，是小包/非对齐。
- mac_ratio 高但实测 TFLOPS 低 → 可能是流水气泡 / bank conflict（`ResourceConflictRatio.csv`），不是纯算力瓶颈。

## 与性能测试套的衔接

`perf_report.py` 把每个 shape 的 Bound 分类 + 实测 TFLOPS + 算力强度画成 Roofline 散点图（markdown 表格 + 文字描述），用于：
- 识别"哪类 shape 算子表现差"→ 指导 ops-performance-tuning 的优化机制选择（`optimize-index.md`）。
- 前后对比时，按区域分别报告 speedup，避免只展示 compute-bound 的好成绩。
