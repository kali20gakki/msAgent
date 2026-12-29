# UNPACK

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：把 concatenated 的 3D packed 权重拆成逐 expert 的 2D 线性层，让后续量化能作用在每个线性层上。模型没有需要拆包的 packed 3D 权重时跳过。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无（拆包实现与示例在 [`../../references/unpack/`](../../references/unpack/)） |
| 交付物 | [`templates/unpack_verify.json`](templates/unpack_verify.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |
| skip 提交模板 | [`templates/observation.skip.json`](templates/observation.skip.json) |

**执行者：agent。** 本状态只交事实：原始权重里有哪些 3D 张量、逐层加载后拆成了哪些 2D 张量，以实际扫描和映射声明为准。

> **拆包实现位置**：不在 `init_model` 中，而在适配器的**逐层加载路径**中（`generate_decoder_layer` → `_load_decoder_if_not_exist` → `convert_experts_to_mlp`）。
> 详见 [unpack-implementation-guide.md](../../references/unpack/unpack-implementation-guide.md)。

> **拆包逻辑在这一步才写进适配器**：此前的适配器保持权重原样（键名与原模型严格相等），拆包代码在这里新增。
> **判定对象是 expert 子树**：`loaded_shapes.json` 中路径含 `.experts.` 的键必须全部为 `ndim <= 2`；attention 的 `conv1d` 等合法非 expert 3D 权重不要求降为 2D，在 `non_expert_3d` 中声明即可。
>
> **除了“expert 子树没有残留 3D”，形态一致性也要自己保证**：层间 expert 数一致、expert 下标连续（0..N-1）、每个 expert 的拆出权重齐全、同一层 source 与 target 的 shape 体积一致、3D 权重全覆盖。任一项不满足立即失败，不要留到后续阶段。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 回填 verify |
| `model_path` | `context` | 读原始 checkpoint 的 safetensors header 判有没有 3D 张量 |
| `practice_path` | `context` | 本状态不读，按 context 原样透传给下游 |
| 适配器源码 | 由 `model_type` 推出：`{main_workdir}/msmodelslim/model/<family>/` | 在其逐层加载路径里加拆包，不重建外壳 |

## 输出

### 交付物 `{workdir}/unpack_verify.json`

| 字段 | 含义 |
|---|---|
| `model_type` / `model_path` | 本次适配的目标，原样回填 |
| `original_shapes_path` | 原始 checkpoint 的 `{key: [dim, ...]}`，相对 workdir |
| `loaded_shapes_path` | 逐层加载 + 拆包后的 `{key: [dim, ...]}`，相对 workdir；skip 路径不需要 |
| `layout_map` | 数组，每项为 `{note, source, target, targets_per_expert}`；`note` 说明这条 source→target 映射覆盖什么；`source` 匹配原始 packed 3D 键，`target` 匹配 loaded 拆出键；两者用 `fullmatch` 匹配，`source` 与 `target` 都必须含命名捕获组 `layer`，`target` 还必须含 `expert` |
| `non_expert_3d` | 可选字符串数组，允许保留的 3D 权重正则（例如 attention 的 `conv1d`）；没有则省略或写 `[]` |

随交付物一起落盘的还有：

- `original_shapes.json`：原始 checkpoint 的 `{key: [dim, ...]}` 字典（完整 shape，不能只写 ndim）
- `loaded_shapes.json`：逐层加载 + 拆包后的 `{key: [dim, ...]}` 字典（完整 shape）
- adapter 源码（含拆包逻辑，如有修改），放在 `evidence/adapter.delivered.py`

字段模板见 [`templates/unpack_verify.json`](templates/unpack_verify.json)。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `skipped` / `failed` |
| `evidence[]` | `ok` 带 `unpack_verify.json`、`original_shapes.json`、`loaded_shapes.json`、`evidence/adapter.delivered.py`；`skipped` 带 `unpack_verify.json` 与 `original_shapes.json`；`failed` 至少带 `unpack_verify.json` |
| `skip_reason` | 仅 `skipped` 时写：`no_3d_tensor` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

1. 读**原始 checkpoint 文件**（safetensors header，不加载权重），扫描所有 tensor 的完整 shape，写 `original_shapes.json`（`{key: [dim, ...]}`）
2. 检查 `original_shapes.json` 中 `ndim >= 3` 的 tensor；对不需要拆包的 3D 权重（如 attention 的 `conv1d`）在 `non_expert_3d` 中声明；存在需要拆包的 packed 3D 权重则继续；若没有需要拆包的 packed 3D，写 `skip_reason: no_3d_tensor` 并按 `skipped` 提交
3. 在 adapter 的**逐层加载方法**中实现拆包逻辑 → [unpack-implementation-guide.md](../../references/unpack/unpack-implementation-guide.md)
   - 在 `_load_decoder_if_not_exist`（或等价的逐层加载方法）中，`load_state_dict` 后检查该层是否含 3D packed MoE 权重
   - 若是，调用 `convert_experts_to_mlp` 将 3D packed 权重拆为逐 expert 的 `nn.Linear`，替换 `layer.mlp`
   - 用 `isinstance` 防重复替换
   - 示例参考 [moe_unpacked_adapter_example.py](../../references/unpack/moe_unpacked_adapter_example.py) 和 [moe_unpacked_module_example.py](../../references/unpack/moe_unpacked_module_example.py)
4. 用适配器的 `generate_decoder_layer` 遍历所有层（触发逐层加载 + 拆包），收集加载后的 `named_parameters()`，扫描所有 tensor 的完整 shape，写 `loaded_shapes.json`（`{key: [dim, ...]}`）
5. 在 `unpack_verify.json` 中写 `layout_map`：每一项写明 `source`、`target` 与 `note`；`source` 匹配原始 packed 3D 键、`target` 匹配 loaded 拆出的 2D 键，`targets_per_expert` 声明每个 expert 拆出的 target 数量；同时写 `non_expert_3d`（如需要）
6. 写 `unpack_verify.json`：`model_type`、`model_path`、两个 shape 路径、`layout_map`、`non_expert_3d`

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`unpack_verify.json`、`original_shapes.json`、`loaded_shapes.json`、`evidence/adapter.delivered.py` | `skip_reason`、`state_failure` |
| `skipped` | `skip_reason`、`evidence[]`：`unpack_verify.json`、`original_shapes.json` | `state_failure` |
| `failed` | `state_failure`、`evidence[]` | `skip_reason` |

## skip 路径

- 触发条件：`original_shapes.json` 中所有 `ndim >= 3` 的键都被 `non_expert_3d` 覆盖，或原始没有 3D 键；不存在需要拆包的 packed 3D。
- `unpack_verify.json`：只写 `model_type`、`model_path`、`original_shapes_path`、`non_expert_3d`；不需要 `loaded_shapes_path`、`layout_map`，也不要求 `loaded_shapes.json`。
- observation 使用 [`templates/observation.skip.json`](templates/observation.skip.json)：`status: "skipped"`、`skip_reason: "no_3d_tensor"`、`evidence` 只放 `unpack_verify.json` 与 `original_shapes.json`。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `unpack_not_implemented` | 逐层加载后仍有 packed 3D 残留，或 `layout_map` 声明的 source 在 loaded 中找不到对应 target |
| `unpack_shape_mismatch` | 映射的 source 不是 3D、target 仍为 3D、每层 expert 数量/下标连续性/每 expert 的 target 数量/shape 体积不符，或原始 3D 键未被覆盖 |
| `module_replace_failed` | 逐层加载抛异常，traceback 指向 `convert_experts_to_mlp` 或模块替换逻辑 |
| `load_failed` | 逐层加载抛上述之外的异常（OOM、文件缺失、权重损坏） |

诊断前先实际执行逐层加载并检查 shapes，不能凭源码猜码。

## 参考资料

- [unpack-implementation-guide.md](../../references/unpack/unpack-implementation-guide.md) — 基于 qwen3_5_moe 真实实现的拆包指南
- [moe_unpacked_adapter_example.py](../../references/unpack/moe_unpacked_adapter_example.py) — 检测/拆包/模块替换示例
- [moe_unpacked_module_example.py](../../references/unpack/moe_unpacked_module_example.py) — 纯 Linear MoE module 定义
