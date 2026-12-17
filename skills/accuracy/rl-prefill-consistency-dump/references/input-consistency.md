# 训推输入一致性深度检查

## 为什么需要

阶段 4 已经做 token 序列对齐和去 padding，阶段 7 会验证两侧 token 序列和 shape。
但如果问题出在 token 之后、模型第一层之前，例如 embedding 输出、首层输入、位置
编码、多模态占位符或 processor 参数，只比 token/shape 是看不出来的。

`scripts/compare_inputs.py` 把“进入模型的数据”按层次拆开比较：

| 层 | 常见 key | 判定 |
|---|---|---|
| token | `input_ids` / `token_ids` / `tokens` | 逐位一致 |
| mask | `attention_mask` / `loss_mask` / `response_mask` | 逐位一致 |
| position | `position_ids` / `positions` | 逐位一致 |
| embedding | `inputs_embeds` / `embedding` | `EXACT/CLOSE/MISMATCH` + cosine/max_abs |
| 首层输入 | `first_layer_input` / `layer0_input` / `input_layernorm_input` | 同上 |
| 元数据 | `request_id` / `sample_id` / `image_token_id` / `processor` | 值相等 |

## 数据来源与前提

本脚本只做比较，不负责从 msprobe 原生 dump 里抽取输入。它期望输入是已经带语义 key 的
`.pt` / `.safetensors`，例如 `input_ids`、`attention_mask`、`inputs_embeds`、
`first_layer_input`。msprobe 原生 `dump_tensor_data/*.pt` 的文件名是算子路径
（如 `...forward.0.input.0.pt`），不能直接自动归类；如果只有原生 dump，需要先用一个
导出/映射步骤把目标输入整理成语义 dict，再跑本脚本。

## 用法

```bash
python scripts/compare_inputs.py \
  --train /path/to/train_inputs.pt \
  --infer /path/to/infer_inputs.pt \
  --out input_compare_report.json
```

两个参数都可以是目录；目录里可以放多个 `.pt` / `.safetensors`，也支持每 rank 一份。
同名 key 会保留第一份并写入 `duplicate_keys`。

严格逐位：

```bash
python scripts/compare_inputs.py ... --exact
```

两侧 key 命名不同：

```bash
python scripts/compare_inputs.py ... --name-map key_map.json
```

`key_map.json` 是 `{"训练侧 key": "推理侧 key"}`。`--name-map` 文件不存在或不是合法 JSON 时
返回退出码 `2` 并打印 `ERROR:`，不会抛出 traceback。

## 结果怎么读

- `tokens/mask/position_ids` 必须是 `EXACT`；`first_mismatch_index` 是第一处不同的
  扁平下标，可直接定位到样本/位置。
- `embedding/first_layer_input` 的 `CLOSE` 表示在 `atol/rtol` 内，但不是逐位一致；
  容差按元素判断（`|train - infer| <= atol + rtol * |infer|`，与 `torch.allclose` 一致），
  差值统计在 float64 精度下计算。如果 token 完全一致但 embedding 不一致，优先查
  embedding 权重、位置编码和 dtype/量化。
- `MISSING/EXTRA` 表示两侧覆盖的 key 数不同；先补采集或确认别名，不要把“没比到”
  当成“一致”。
- 元数据 `DIFF` 往往直接指向样本错位、request_id 关联错、图片占位符展开不同或
  processor 参数不同。

## 与阶段 4/7 的关系

- 阶段 4/7：负责把输入裁成可比形态（PROMPTS_ONLY、去 padding、shape 对齐）；
- 本脚本：负责在可比形态上做深度比对；
- 两者都通过，才能说明“训练和推理吃进去的是同一份数据”。

## 限制

- 不负责采集；输入文件必须来自真实 capture 或真实训练/推理进程。
- 不解析 msprobe 原生算子路径；原生 dump 需要先导出成语义 key。
- 不自动推导别名；复杂命名用 `--name-map`。
- 多模态图片本身不做像素级比较，只比较 `pixel_values` / `image_grid_thw` 等实际
  进入模型的张量和 processor 元数据；需要逐像素时另行扩展。
- CP/pack 布局下先还原统一布局，再跑本脚本。