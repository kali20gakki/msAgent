# LayerNorm 快捷逐层对比

## 什么时候用

训推一致性排查的第一步经常是：

> 从第几层的 LayerNorm 开始不一样？

完整流程是 `semantic-mapping.md` + `analyze_dump_boundaries.py`，需要先建语义映射。
如果只想快速确认 LayerNorm 这条主线，先用 `scripts/compare_layernorm.py`，它不需要
手写语义映射。

## 它做什么

- 扫描两侧 dump 的 `.pt` / `.safetensors`，识别 `input_layernorm`、
  `post_attention_layernorm`、`final_layernorm`、`q/k_layernorm` 等节点；
- 按层号和归一化类型对齐；
- 逐节点输出 `EXACT` / `CLOSE` / `MISMATCH` / `MISSING` / `SHAPE_DIFF` / `NONFINITE`；
- 给出 cosine、max_abs、mean_abs 和首个真实数值异常的层。

## 用法

```bash
python scripts/compare_layernorm.py \
  --train /path/to/train_dump \
  --infer /path/to/infer_dump \
  --out layernorm_report.json
```

严格逐位：

```bash
python scripts/compare_layernorm.py ... --exact
```

两侧 key 命名不同：

```bash
python scripts/compare_layernorm.py ... --name-map key_map.json
```

`key_map.json` 是 `{"训练侧完整 key": "推理侧完整 key"}`。它是**增量覆盖**，不是白名单：
映射表里列出的节点优先用映射；没列出的节点仍会按完整 key 同名匹配，再按
`(层号, 归一化类型)` 结构匹配。无法应用的映射项（训练 key 不存在、推理 key 不是
LayerNorm 节点、目标被重复使用）会写进报告的 `name_map.unused`，并在 Markdown 里列出。

## 怎么读

- `EXACT`：逐位一致；`CLOSE`：在 `atol/rtol` 内但不是逐位一致；
- `MISMATCH`：超出阈值；`SHAPE_DIFF`：形状不同；`NONFINITE`：NaN 分布不一致；
- `MISSING` / `EXTRA`：覆盖不完整，不等于数值失败；
- `first_divergence_layer`：只统计真实数值差异。它之前全部 EXACT/CLOSE 时，优先查
  这一层的输入、权重和算子实现，而不是下游。

## 与完整分析的关系

- 本脚本只比 LayerNorm 类节点，不做融合算子切片、不做语义边界映射、不做打桩隔离；
- 如果 LayerNorm 已经出现差异，继续用 `analyze_dump_boundaries.py` 追首差异和放大链；
- 如果 LayerNorm 全绿但最终 logits 有差异，差异在 LayerNorm 之外，直接走完整语义边界分析。

## 常见坑

- 训练侧 norm 可能融合进下游 GEMM（模块输入是 norm 前），推理侧是独立 norm。按名字
  找到的节点不一定在同一数学位置，必要时用 `--name-map` 明确指定。
- CP/pack 布局下每个 rank 只有局部 token，逐 rank 直接比会得到假差异；先用
  `normalize_parallel_layout.py` 还原统一布局，再跑本脚本。
- 多 rank 目录里同名 key 会保留第一份并写进 `duplicate_keys`；需要分 rank 对比时，
  分别对每个 rank 目录运行。