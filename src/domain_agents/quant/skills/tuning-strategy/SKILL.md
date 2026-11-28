---
name: tuning-strategy
description: 量化调优策略：整层回退的二分搜索（每轮定回退层数 k），禁止平滑/旋转等离群值抑制。
---

# tuning-strategy

本 skill 只提供方法；交付要求以调你的那份状态文档为准。

## 输入

- `context.states.GOAL`（含 `quant_spec` / `strategy_hint`，如果用户给了）
- `fp_baseline.json`、`history/history.yaml`、`history/accuracy.yaml`
- 上一轮 `round_<N>/quant_config.yaml`、`quant_manifest.json`、`eval_result.json`
- 模型结构/敏感层信息（有则用，没有不阻塞）

## 输出

- `round_<N>/quant_config.yaml`（格式由状态子 skill 的模板与 `validate_quant_config.py` 约束）
- `round_<N>/strategy.json`：`quant_config` 引用 + sha、`inputs`、`decision`
- 不产出 `decision.json`、`search_state.json`、`adapt_request`

## 唯一方法：按整层回退的二分

本 skill 的量化方案只有**一个**自由度：**哪些整层不量化**。精度恢复只能通过改变这个自由度达成，不许换别的旋钮。

- **粒度：整层。** 候选是 `model.layers.{i}.*`（i = 0 … `num_hidden_layers-1`），用 `linear_quant.exclude` 表达。
  不做单算子、单 proj、单 attention、只回退 `down_proj` 之类的更细粒度回退。
- **候选数 N** = 该模型 `num_hidden_layers`（读权重里的 `config.json`，不写死）。`lm_head` 默认不计入候选。
- **k** = 回退的候选数：`k=0` 是全量化，`k=N` 是全部回退（≈浮点模型）。
- **首轮**：先用与 `model_type` 匹配的已验证配置做 `k=0`（没有已验证配置就生成保守 W8A8）。
- **上界**：`k=0` 不达标后先测 `k=N`；N 仍不达标 → `no_solution`，不要再二分。
- **二分**：N 达标 → 在 `(0,N)` 上取 `k=(lo+hi)//2`，`lo` = 已知不达标的最大 k，`hi` = 已知达标的最小 k，
  直到 `hi-lo<=1`，边界 = `hi`。
- **决策必须用脚本算**，不手算：

  ```bash
  python scripts/binary_search.py --rows '[{"k":0,"score":54.0}]' --candidates <N> <fp_score> <target_loss>
  ```

- **单调性只作观察，不改变执行**：实测分数（含"回退越多反而越差"这种反例）只写进 `strategy.decision` 作为
  下一轮依据，不因此改方法、不改判据。

## 禁止

以下手段**一律不得**出现在本 skill 产出的量化配置里：

| 禁止项 | 具体形态 |
|---|---|
| 平滑 / SmoothQuant 类 | `iter_smooth`、`smooth_quant` 等"把激活离群值迁移到权重侧"的预处理 |
| 旋转类 | QuaRot / QuIP / 任意正交旋转或等价权重变换 |
| 其它离群值抑制 | `anti_cfg`、`mix_cfg`、per-op 混合精度、敏感层排序换精度等任何非"整层 exclude"的手段 |

理由（与结论绑定，不是风格偏好）：本项目的口径是"用**回退层数**换精度"。一旦引入平滑/旋转，产物就不再是
同一族量化配置，跨轮次的分数不可比，二分也就失去了判据。要提精度，只能回退整层，不能改标定方式。

**与 `goal.quant_spec` 的优先级**：如果 goal 里带了平滑/旋转/`anti_cfg` 之类的精度恢复参数，**不执行**，
仍按整层回退走，并在 `strategy.decision` 里写明这处冲突与取舍。状态子 skill 只规定交付物，不判断方法；这条
优先级由本 skill 负责。

## 校验

```bash
python ../model-quantization-run/scripts/validate_quant_config.py round_<N>/quant_config.yaml
```

## 边界

- 不改 flow、不决定终态；
- 适配由 `model-adaptation` 子 agent 负责，本 skill 不创建 adapter；
- 与 `model-adaptation` 的 `SMOOTH`/`ROTATE` 子状态无关：那是模型适配子流程的状态，当前 Qwen3-8B 命中 `REUSE`
  不启用；本 skill 的禁令只约束**量化方案本身**。
