# REUSE 门禁语义定稿

## 状态说明

REUSE 是适配子流程的入口状态。Agent 计算 5 维指纹，匹配 adapt_result.json，产出 adapt_plan.json，然后根据 `required` 数组的空/非空决定路由。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `reuse_done` | DONE | 全部算法已复用，adapt_plan.json 中 required 为空，指纹匹配 | adapt_plan.json 的 `required` 数组为空 | `{"status":"ok"}` + evidence 指向 adapt_plan.json |
| `needs_base` | BASE | 有未复用算法或 adapter 缺失，adapt_plan.json 中 required 非空 | adapt_plan.json 的 `required` 数组非空 | `{"status":"ok"}` + evidence 指向 adapt_plan.json |

两条边检查同一个 `required` 字段，互斥完备，不会卡死。

## 门禁脚本

### gates/reuse_route.py（两条边共用）

脚本读取 work 目录下的 adapt_plan.json，检查 `required` 数组的空/非空，根据 gate_config 中的 `mode` 参数判断当前边是否放行。

```python
# 伪代码
plan = json.read(work_dir / "adapt_plan.json")
required = plan.get("required", [])
if gate_config["mode"] == "reuse_all":
    passed = (len(required) == 0)
elif gate_config["mode"] == "needs_base":
    passed = (len(required) > 0)
```

### Gate JSON

```json
// reuse_done
{
  "kind": "script",
  "script": "gates/reuse_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "reuse_all"
}

// needs_base
{
  "kind": "script",
  "script": "gates/reuse_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "needs_base"
}
```

## 职责边界

| 职责 | 归属 |
|------|------|
| 计算 5 维指纹（model_fingerprint / algorithm / adapter_version / interface_version / calibration_fingerprint） | Agent |
| 匹配 adapt_result.json 缓存条目 | Agent |
| 产出 adapt_plan.json（stages 各 action + reused/required/skipped 三数组） | Agent |
| 验证 adapt_plan.json 的 required 空/非空 | 脚本（reuse_route.py） |

## 设计决策记录

1. **required 非 config.ini 检查**：needs_base 不检查 config.ini 是否已注册 model_type。config.ini 注册检查移到 BASE 状态的 base_ok 门禁中。原因：BASE=reuse 但 SMOOTH/ROTATE/EP=run 时，config.ini 已注册但 required 非空，needs_base 应放行——检查 config.ini 会导致卡死。
2. **一个脚本供两边共用**：reuse_route.py 内部根据 gate_config.mode 分支，而非两个脚本，因为两条边检查同一文件同一字段，只是判断方向相反。
3. **adapt_plan.json schema 不改**：保留 existing `required` 数组（不改名为 `new`）。
