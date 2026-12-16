# 从 RL 日志/Hydra 提取并对比训推配置

## 为什么需要

`param-align.md` 阶段 5 解决的是“训练侧模型 provider 配置 vs 推理侧 HF config”是否
一致。这里解决另一个问题：同一次 RL 运行里，actor（训练）和 rollout（推理）实际
加载的配置是否一致，例如 dtype、并行方式、`max_model_len`、`enforce_eager`、量化
开关、模型路径。

配置来源按优先级：

1. `<run_dir>/.hydra/config.yaml`：verl+Hydra 写出的完整结构化配置，噪声最少；
2. 训练日志里 verl 早期打印的 `{'actor_rollout_ref': ...}` 配置树；
3. 用户显式提供的两个 JSON/YAML 配置文件。

## 用法

从 Hydra 运行目录或日志提取：

```bash
python scripts/config_from_log.py \
  --source /path/to/outputs/2026-12-08/10-00-00 \
  --out config_compare_report.json
```

或直接给日志：

```bash
python scripts/config_from_log.py --source /path/to/train.log --out config_compare_report.json
```

对比两个已有配置：

```bash
python scripts/config_from_log.py \
  --train-config train_provider.json \
  --infer-config infer_hf_config.json \
  --mapping config_mapping.json \
  --out config_compare_report.json
```

## 字段映射

默认只比较两侧同名字段（交集）。如果训练/推理字段名不同，传 `--mapping`：

```json
{
  "items": [
    {"semantic": "dtype", "train": "bf16", "infer": "dtype"},
    {"semantic": "max_model_len", "train": "data.max_seq_len", "infer": "max_model_len"},
    {"semantic": "tensor_parallel", "train": "tensor_model_parallel_size", "infer": "tensor_parallel_size"}
  ]
}
```

`train` / `infer` 使用扁平化后的点分路径；例如 `actor.foo` 会变成 `foo`（`--source`
模式只保留 actor/rollout 段内部路径），显式配置模式保留完整路径。

## 结果怎么读

- `DIFF`：两侧同语义字段值不同，优先确认哪一侧是实际生效值；
- `MISSING_SIDE`：一侧没有该字段；默认只提示，`--strict` 时算失败；
- `only_train` / `only_infer`：字段名不同不一定是错，先确认是否是同一语义的别名；
- `ambiguous_run=true`：日志旁有多个 `outputs/` run，脚本选了最新的一个；建议显式
  传 `.hydra/config.yaml` 或 run 目录，避免配错 run。

## 与阶段 5 的关系

- 本脚本：actor/rollout **运行配置**是否一致；
- `param_align_check.py`：训练模型 **provider 配置 / 结构 / 权重** vs 推理 HF config
  是否一致。

两者互补，不能互相替代。配置对齐不代表张量数值一致，最终仍以 dump 比对结果为准。