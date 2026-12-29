# UNPACK 门禁语义定稿

## 状态说明

UNPACK 是适配子流程的第四状态（CALIB 之后、SMOOTH 之前）。Agent 确保模型加载后 3D packed 权重已被拆包为 2D 权重。拆包逻辑由 Agent 在 adapter 的逐层加载路径中实现，UNPACK 状态验证拆包结果正确。无需要拆包的 packed 3D 权重时 skip。

门禁不再硬编码 packed/unpacked 权重名称。Agent 在 `unpack_verify.json` 中用 `layout_map` 声明“哪些原始 3D 键拆成哪些 2D 键”，门禁用两份完整 shape 证据校验该映射。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `unpack_ok` | SMOOTH | 模型加载成功，packed 3D 权重已拆为 2D，映射与形状一致 | `layout_map` 非空且全部映射校验通过；原始所有 3D 键被 `source` 或 `non_expert_3d` 覆盖；loaded 中 `.experts.` 下无 3D 键 | `{"status":"ok"}` + evidence → unpack_verify.json |
| `unpack_skip` | SMOOTH | 模型没有需要拆包的 packed 3D 权重 | 原始所有 3D 键都在 `non_expert_3d` 白名单内（没有白名单外的 3D） | `{"status":"skipped","skip_reason":"no_3d_tensor"}` + evidence → unpack_verify.json |
| `unpack_retry` | UNPACK | 拆包失败，可重试，预算有余 | `status==failed` AND `unpack_retries > 0`（所有失败码均可重试，只看预算） | `{"status":"failed","state_failure":"<任意code>"}` |
| `unpack_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（codes:[]，预算耗尽时兜底） | `{"status":"failed","state_failure":"<任意code>"}` |

## 门禁脚本

### gates/unpack_route.py（两条 ok 边共用）

脚本只读取 work 目录下 agent 产出的 `unpack_verify.json`、`original_shapes.json`、`loaded_shapes.json`，不加载模型、不读取 checkpoint。

两份 shapes 文件都必须是 `{key: [dim, ...]}`；不接受只写 ndim 的旧格式。

成功路径的校验：

1. `layout_map` 每一项：
   - `source` / `target` 是合法正则，且 `source` 有命名组 `layer`，`target` 有命名组 `layer` 和 `expert`；
   - `source` 只匹配原始 shapes 中的 3D 键（`ndim >= 3`），且每个 source 层恰好一个 packed 张量；
   - `target` 只匹配 loaded shapes 中的 `ndim <= 2` 键；
   - 同一层 source 形状首维为 expert 数 `E`；target 的 expert 下标必须连续覆盖 `0..E-1`，每个 expert 恰好有 `targets_per_expert` 个 target 键；
   - 每层 source 的元素总数等于该层所有 target 的元素总数；
2. 原始 shapes 中每个 3D 键必须被某个 `source` 或 `non_expert_3d` 覆盖，未覆盖即失败；`non_expert_3d` 不能匹配 2D 键，也不能与 `source` 重叠；
3. **判定对象是 expert 子树**：loaded shapes 中所有含 `.experts.` 的键必须 `ndim <= 2`；attention 的 `conv1d` 等非 expert 3D 权重不在该子树内，不要求降为 2D。

skip 路径只需 `original_shapes.json`，不要求 `loaded_shapes.json`：满足“原始 3D 键全部被 `non_expert_3d` 覆盖（或原始没有 3D 键）”即可通过。`non_expert_3d` 的 pattern 必须只匹配原始 3D 键。

```python
# 伪代码
verify = json.read(workdir / "unpack_verify.json")
original_shapes = json.read(verify["original_shapes_path"])  # {key: [dim, ...]}

if mode == "skip":
    allowed = match_3d_keys(original_shapes, verify.get("non_expert_3d", []))
    passed = uncovered_3d(original_shapes, sources=set(), non_expert=allowed) == 0
else:
    loaded_shapes = json.read(verify["loaded_shapes_path"])  # {key: [dim, ...]}
    check each layout_map entry (regex fullmatch, source 3D, target <=2D,
                                 layer/expert contiguous, count, numel)
    check original 3D coverage by source ∪ non_expert_3d
    check no loaded key containing ".experts." has ndim >= 3
```

### gates/check.py（retry / fail 边，复用主流程 check.py）

retry 和 fail 边复用主流程的 `check.py`（retry 模式 + failure 模式）。unpack_retry 的 codes 列出全部已知码（让所有码都能匹配），只靠 budget 控制重试上限。unpack_fail 是 catch-all。

### Gate JSON

```json
// unpack_ok
{
  "kind": "script",
  "script": "gates/unpack_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// unpack_skip
{
  "kind": "script",
  "script": "gates/unpack_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "skip"
}

// unpack_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "state_failures": ["unpack_not_implemented", "unpack_shape_mismatch", "module_replace_failed", "load_failed"],
  "budget_key": "unpack_retries"
}

// unpack_fail
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "failure",
  "state_failures": []
}
```

## 职责边界

| 职责 | 归属 |
|------|------|
| 在 adapter 的逐层加载路径中实现 3D 权重拆包逻辑 | Agent |
| 实际加载模型，保存原始与加载后完整 shape 映射到 JSON | Agent（必须执行，不能只写文件） |
| 声明 `layout_map` 与 `non_expert_3d`，并为每条映射写 `note` | Agent |
| 诊断失败根因并报告 `state_failure` | Agent（按下表自判） |
| 产出 `unpack_verify.json`（两个 shape 路径 + `layout_map` + `non_expert_3d`） | Agent |
| 编译并校验 `layout_map`、shape 体积与 3D 覆盖 | 脚本（unpack_route.py） |
| 校验预算（unpack_retries > 0） | 脚本（check.py retry 模式） |

## unpack_verify.json schema

```json
{
  "model_type": "<model_type>",
  "model_path": "<path/to/model>",
  "original_shapes_path": "original_shapes.json",
  "loaded_shapes_path": "loaded_shapes.json",
  "layout_map": [
    {
      "note": "<这条 source→target 映射的说明>",
      "source": "<匹配原始 packed 3D 键的正则，含 (?P<layer>...)>",
      "target": "<匹配拆出 2D 键的正则，含 (?P<layer>...) 与 (?P<expert>...)>",
      "targets_per_expert": 2
    }
  ],
  "non_expert_3d": ["<允许保留的非 expert 3D 权重正则>"]
}
```

- `original_shapes_path` / `loaded_shapes_path`：`{key: [dim, ...]}` 完整 shape 映射 JSON。
- `layout_map`：至少一项；每项必须有 `source`、`target`、`targets_per_expert`；模板中每项带 `note` 说明。
- `source` 只匹配原始 packed 3D 键；`target` 只匹配 loaded 拆出的 2D 键；同一 `layout_map` 条目每层只能有一个 source 张量。
- `non_expert_3d` 可选；例如 Qwen3.5 的 `linear_attn.conv1d.weight`。
- 门禁只读取 agent 保存的 shapes，不重新扫描 checkpoint，也不加载模型。

## state_failure → 诊断 → 修复动作映射表

state doc 必须包含此表，指导 agent 在失败时如何自判并报告 code。所有码均可重试，retry 门禁只看预算：

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `unpack_not_implemented` | 逐层加载后仍有 packed 3D 残留，或 `layout_map` 的 source 在 loaded 中无 target | 检查 loaded_shapes 中是否仍有 3D 键，以及 `layout_map` 匹配结果 | 在 adapter 中实现 3D 权重拆包逻辑，或修正 `layout_map` |
| `unpack_shape_mismatch` | source 非 3D、target 仍为 3D、expert 数量/下标/每 expert target 数/每层 shape 体积不符，或 3D 未全覆盖 | 对照 `layout_map` 的 source/target 匹配结果与 shapes | 修正拆包逻辑或映射正则；补齐 `non_expert_3d` |
| `module_replace_failed` | 模块替换失败 | 检查目标模块属性是否存在、构造参数 | 确认模型结构，修正构造参数 |
| `load_failed` | 模型加载本身失败（OOM / 权重文件损坏 / config 不匹配） | 检查加载异常 traceback | 修复模型权重文件或降低加载精度 |

## 设计决策记录

1. **UNPACK 位于 CALIB 之后、SMOOTH 之前**：CALIB 验证 adapter 实现 PipelineInterface 并跑全回退量化（此时 3D 权重原样保存）；UNPACK 验证 adapter 逐层加载后能正确拆包 3D 权重为 2D，供后续 SMOOTH/ROTATE 的 msmodelslim 处理器使用。
2. **拆包在 adapter 逐层加载中实现**：UNPACK 状态不执行独立拆包脚本，只验证 adapter 拆包结果正确。
3. **门禁不硬编码键名**：Agent 用 `layout_map` 声明 source/target 正则与 `targets_per_expert`，门禁基于 shape 证据验证 ndim、层/专家覆盖、数量和体积。这样同时支持 `experts.gate_up_proj`、Step3.5 的 `moe.gate_proj/up_proj/down_proj`、Step3.7 的前缀重命名以及其他 packed 布局。
4. **shapes 必须完整**：`original_shapes.json` 与 `loaded_shapes.json` 都使用 `{key: [dim, ...]}`；只写 ndim 无法做数量与体积校验，不兼容旧格式。
5. **3D 白名单**：3D 权重不只在 MoE（如 attention `conv1d`），非 expert 的合法 3D 由 `non_expert_3d` 声明，skip 也只在这些 3D 全被声明时通过。
6. **脚本不加载模型**：gate 只读 agent 保存的完整 shapes，不实际加载模型。
7. **所有码均可重试**：retry 门禁只看预算（unpack_retries > 0），不做 code 白名单区分。预算耗尽 → retry 的 budget 检查失败 → 兜底 unpack_fail → FAILED。
8. **边顺序**：ok 边在前（proceed → skip），retry 边居中，fail 边最后。status=ok 只匹配 ok 边（proceed 或 skip 互斥），status=failed 先匹配 retry（预算有余则重试），预算耗尽则兜底 fail。
