# ROTATE 验证与采集

本文件只管 rotate 口径：quarot 配置字段、比对判定、skip 条件、交付物。

采集机制（CLI 入口、YAML 约束、样本口径、采集尾部契约、减层工具、公共证据、失败模式）见
[`../common/capture_logits/SKILL.md`](../common/capture_logits/SKILL.md)（下称"公共 skill"）；量级档位见本文件 §3。

## 1. 两趟配置

- before：`spec.process: [{type: pass}]`；after：`spec.process: [{type: quarot}, {type: pass}]`（或 `adapt_rotation` / `online_quarot`）。
- 两趟 `spec.save` 都为 `[]`（`null` 会被 `PracticeConfig` 拒绝）；`runner` 用默认 `layer_wise`。
- `pass` 必须最后：它把管线从 data-free 的 visit 切到 forward，采集尾部才会执行。
- CLI 入口没有 `--algorithm` 参数；before/after 的区别完全由 YAML 的 `process` 决定。

`quarot` 的字段（`QuaRotProcessorConfig`，`spec.process[]` 内除 `type` 外的键）：

| 字段 | 默认 | 含义 |
|---|---|---|
| `type` | `quarot` | 处理器类型，固定 |
| `online` | `false` | 是否在线旋转；离线 LOAS-WM 实现使用 `false` |
| `block_size` | `-1` | 旋转块大小；`-1` 按 hidden_dim 整块，否则必须是 2 的非负次幂 |
| `down_proj_online_layers` | `[]` | 需要在线旋转的 down_proj 层索引 |
| `max_tp_size` | `4` | 最大 TP 并行度，必须为 2 的幂 |
| `export_extra_info` | `true` | 是否导出 `optional.quarot.global_rotation`（取 `pre_run_commands[0].rot`） |

## 2. 运行（5 层截断模型）

- 自验在 5 层截断模型上做：用公共 skill §6 的 `make_truncated_model.py` 截断到 5 层（层数按模型调整、通常取 5），`--model_path` 两趟指向同一截断目录，禁止只截一趟；记录截断目录与层数。
- 入口命令与 `--model_type`/`--device_id` 规则见公共 skill §2；两趟只差 `--config`。
- 两次 `--model_type` 必须相同，是 entry point 显示名（写错会静默回退 `DefaultModelAdapter`，logits 目录为空，见公共 skill §3）。
- 任一趟退出码非 0，或日志里没有 `SUCCESS` 与 `captured final logits`，就不能继续，按失败码归类（见公共 skill §5、§8）。

## 3. 末位比对

```bash
python references/common/scripts/compare_logits.py --algorithm quarot \
  --before $WORKDIR/logits-before.safetensors --after $WORKDIR/logits-after.safetensors \
  --output $WORKDIR/final_logits_comparison.quarot.json \
  --min-cosine 0.999 --max-relative-mse 1e-2
```

- 自验口径：`cosine_similarity >= 0.999`；`relative_mse` 只作诊断。
- 旋转改动的是残差流坐标系：单层旋转也会轻微改变全部下游 logits，且 `relative_mse` 被全宽度稀释，量级按 ROTATE 自己的实测与误差机制而定（见下表）。

| 档 | relative_mse | cosine | 处置 |
|---|---|---|---|
| 与舍入同量级 | ≲1e-3 | ≳0.9999 | 通过 |
| 临界累积 | 1e-3 ~ 1e-2 | 0.999 ~ 0.9999 | 通过；报告记层数与实测数值 |
| 低于自验线 | — | < 0.999 | 先按 §4 判读（更少层对照）：证明是累积漂移才允许 skip，否则按映射/方向排查 |
| 明显不一致 | ≳1e-1 | ≲0.99 | 直接判错：查映射、方向与左右配对 |

- 脚本默认按 `rel <= 1e-2 and cosine >= min` 给 `passed`；结果以 `cosine_similarity` 与两趟 safetensors 重算为准。若 rel 高但 cosine ≥ 0.999，按 cosine 记通过，报告里写清 rel。

## 4. 减层自验与判读

- 自验就在 5 层截断目录上跑 before/after 两趟 + 比对（同目录、同 sample、两趟同一层数）。5 层是常用层数，可按模型调整并记录。
- 判读：5 层达到 §3 通过档即通过；5 层 < 0.999 时用更少层（如 2 层）定位——前 2 层 `cosine ≈ 1` 且误差随层数单调增长 → 累积漂移；前 2 层就 < 0.999 或层间跳变 → 映射或实现错。
- 只在对照证明累积漂移、且自查无遗漏时才允许 skip（`skip_reason=cosine_below_threshold`），并在 `rotate_verify.json` 记录实测 cosine 与对照层数。

## 5. 收尾与交付

- 回退采集尾部改动：恢复原 forward，不留落盘副作用（editable 安装下改回源码即生效；copy 安装则重跑 `bash install.sh` 装回）。
- 写 `rotate_verify.json`、`rotation_map.json`、`anti_outlier_report.md`。报告必须含：映射摘要（残差宽度、层数、规则条数与展开后的 `left`/`right` 计数）、覆盖范围与 `excluded` 理由、两趟配置（含 processor 字段与 block_size）、截断层数与截断目录、比对数字、skip 依据（如果有）。
- 最终 forward 抽查：用已安装适配器跑一次不带采集尾部的 forward，确认收尾后模型仍正常。
- 审阅 `rotation_map.json` 不要整读：先看 `summary`，再按规则的层号表达式抽样展开一层核对；展开语法见 `rotation-mapping.md` §2.1。

## 6. 证据清单

公共证据（日志、YAML/process、样本 sha、`model_type`、logits 文件 sha/形状/argmax、尾部补丁与 sha）按公共 skill §9 收集。rotate 额外必交：

| 证据 | 何时存在 |
|---|---|
| `rotate_verify.json` | 必填 |
| `rotation_map.json` | 必填 |
| `logits-before.safetensors` / `logits-after.safetensors` | ok 必填；skip（cosine_below_threshold）也应有 |
| `final_logits_comparison.<algorithm>.json` | ok 必填 |
| `anti_outlier_report.md` | 必填 |
| 适配器源码 | 有改动时附 |
