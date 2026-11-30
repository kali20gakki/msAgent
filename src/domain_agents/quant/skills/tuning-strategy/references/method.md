# 调优方法（整层回退二分）

## 输入

- `context.states.GOAL`：数据集、target、预算、可选 `quant_spec` / `strategy_hint`
- `fp_baseline.json`
- `history/history.yaml`、`history/accuracy.yaml`
- 上一轮 `quant_config.yaml`、`quant_manifest.json`、`eval_result.json`
- 模型结构与敏感层信息（可选）

## 通用流程

1. 读目标与历史，先看有没有已验证配置可复用；
2. 没有就生成保守基线（与 `model_type` 匹配）；
3. 按本轮 k 生成 `quant_config.yaml`（`linear_quant.exclude` 写出回退的整层）；
4. 跑 `../../model-quantization-run/scripts/validate_quant_config.py` 自检；
5. 写 `strategy.json`（`quant_config` 引用 + sha、`inputs`、`decision`）。

## 二分回退（唯一方法）

说明：本 skill 只有这一个方法。精度只能靠"回退哪些整层"来换，见主 skill 的「禁止」表——平滑/旋转/其它离群值抑制都不许用。

二分假设指标对回退数单调；实测结果只记录，不改变二分执行。

1. 候选：该模型的整层 `model.layers.{i}.*`；`N = num_hidden_layers`（`lm_head` 默认不算候选），不写死层数；
2. 首轮 `k=0`（全量化，用与 `model_type` 匹配的已验证配置）；
3. `k=0` 不达标 → 测 `k=N`（全回退，≈浮点模型）；
4. `k=N` 仍不达标 → 目标不可达，写 `no_solution`，停止；
5. `k=N` 达标 → 在 `(0,N)` 二分：`lo`=已知不达标最大 k，`hi`=已知达标最小 k，`k=(lo+hi)//2`；
6. `hi-lo<=1` 时边界 = `hi`；
7. 用 `../scripts/binary_search.py` 计算，避免手算错：
   ```bash
   python ../scripts/binary_search.py --rows '[{"k":0,"score":54.0}]' --candidates <N> 49.13 1.0
   ```
   它返回下一轮 `k`、`lo/hi`、是否边界/`no_solution`；`--candidates` 用该模型实际层数。

参考已有 `msmodelslim-tune` 技能：`agfsm-register/examples/msmodelslim-tune/skills/msmodelslim-tune/SKILL.md`，它就是在 `1..len(layers)` 上二分。

回退在配置里的写法（k=2 为例，回退 layer 0 与 layer 1）：

```yaml
    - type: linear_quant
      qconfig: { ... }
      include: ["*"]
      exclude:
        - "model.layers.0.*"
        - "model.layers.1.*"
```

## 粒度红线

- 只允许**整层**粒度：`model.layers.{i}.*`。
- 不允许 `down_proj` / `q_proj` / `self_attn` 这种层内部分回退，也不允许 `lm_head` 单独当一档候选（要回退就整层回退，要保留就整层保留）。

## 交付

- `round_<N>/quant_config.yaml`
- `round_<N>/strategy.json`（decision 写清本轮 k、与上一轮 k 的差异、实测分数）

不产出 `decision.json`、`search_state.json`、`adapt_request`。

## 校验

```bash
python ../../model-quantization-run/scripts/validate_quant_config.py round_<N>/quant_config.yaml
```
