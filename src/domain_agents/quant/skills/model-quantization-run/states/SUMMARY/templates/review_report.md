# Review Report — <模型 / run_id>

结论: <pass|fail>

## 目标与验收

- 每个数据集允许的损失：<数据集: max_loss>
- 验收口径：<该数据集分数与 FP 基线之差是否在允许范围内>

## 环境与版本

| 项 | 值 |
|---|---|
| 容器 / 镜像 | <容器名、镜像 tag> |
| 设备 | <device_type、用了哪几张卡> |
| msmodelslim | <版本 + commit，来自 env_quant.json> |
| 推理框架 | <vLLM-Ascend 版本> |
| 评测工具 | <AISBench 版本> |
| 校准 / 评测数据 | <数据集名与样本数> |

## 基线（FP）

- 测于：<哪一步测的，fp_baseline.json>
- 分数：<数据集: FP 分数>
- 说明：<是否有同权重复测、噪声量级、是否换了数据集版本>

## 第 <N> 轮

- 决策：<为什么这么改、与上一轮差在哪>
- 量化配置：`round_<N>/quant_config.yaml`（见 review_index.md 的 `rounds/quant-config` 行）
- 产物：`round_<N>/quantized/`、`round_<N>/quant_manifest.json`
- 精度：<数据集: 基线 → 本轮分数，差多少（单位同该数据集分数）>
- 异常：<无 / 重试原因、恢复方式>

（有几轮写几节，按轮次递增）

## 未达项

- <数据集：差多少，从哪轮之后出现的>

## 证据

哈希与路径见 review_index.md。
