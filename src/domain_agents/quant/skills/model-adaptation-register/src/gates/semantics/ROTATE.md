# ROTATE 门禁语义定稿

## 状态说明

ROTATE 做旋转适配（QuaRot / AdaptRotation / OnlineQuaRot）。Agent 实现/安装 rotate processor，运行单算法，产出浮点 logits 和仅 rotate 的 logits 供脚本比对。ROTATE 不验证量化精度——只验证 rotate patch 本身不破坏模型输出（末位 cosine ≥ 0.999）。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `rotate_ok` | EP | rotate 接口已实现，before/after 末位 logits 的 cosine ≥ 0.999（relative MSE 仅诊断） | (1) adapter isinstance rotate interface AND (2) 末位 `cosine >= 0.999`；comparison JSON 在场时核对其 `cosine_similarity` | `{"status":"ok"}` + evidence → rotate_verify.json + logits-*.safetensors |
| `rotate_skip` | EP | practice.yaml 的 spec.process 列表中无 rotate 家族算法 | 扫描 practice.yaml 的 `spec.process` 列表，不存在任何 rotate 家族 type（`quarot`/`adapt_rotation`/`online_quarot`） | `{"status":"ok","skip_reason":"no_rotate"}` |
| `rotate_retry` | ROTATE | rotate 适配失败，可重试，预算有余 | `status==failed` AND `state_failure in {capture_failed, logits_mismatch}` AND `rotate_retries > 0` | `{"status":"failed","state_failure":"<任意code>"}` |
| `rotate_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（codes:[]，预算耗尽时兜底） | `{"status":"failed","state_failure":"<任意code>"}` |

两条 ok 边互斥：`spec.process` 列表中无 rotate 家族 type 走 `rotate_skip`，有则走 `rotate_ok`（需要跑 rotate 验证）。

## 门禁脚本

### gates/rotate_route.py（两条 ok 边共用）

```python
# 伪代码
from msmodelslim.model import PluginModelFactory
from msmodelslim.model.interface_hub import (
    QuaRotInterface, AdaptRotationInterface,
    LAOSOnlineRotationInterface, OnlineQuaRotInterface,
)

practice = yaml.read(work_dir / "practice.yaml")
# spec.process 是 LIST，每个元素有 type 字段
process_list = practice.get("spec", {}).get("process", [])
process_types = [p.get("type", "") for p in process_list]

ROTATE_FAMILY = {"quarot", "adapt_rotation", "online_quarot"}
has_rotate = any(t in ROTATE_FAMILY for t in process_types)

if gate_config["mode"] == "success":
    verify = json.read(work_dir / "rotate_verify.json")
    # (1) 接口存在：脚本自己 isinstance
    adapter = PluginModelFactory().create(
        model_type=verify["model_type"],
        model_path=Path(verify["model_path"]),
    )
    rotate_interfaces = [
        QuaRotInterface, AdaptRotationInterface,
        LAOSOnlineRotationInterface, OnlineQuaRotInterface,
    ]
    interface_ok = any(isinstance(adapter, iface) for iface in rotate_interfaces)
    # (2) 末位分布：cosine 是硬门禁，relative_mse 仅诊断
    before = load_final_logits(verify["before_logits_path"])   # safetensors，取 [..., -1, :]
    after = load_final_logits(verify["after_logits_path"])
    relative_mse, cosine_sim = compare_last_position(before, after)
    recorded = json.loads((work_dir / verify["comparison_path"]).read_text())
    recorded_cos = (recorded.get("metrics") or {}).get("cosine_similarity", cosine_sim)
    passed = (interface_ok and cosine_sim >= 0.999 and recorded_cos >= 0.999)

elif gate_config["mode"] == "skip":
    passed = not has_rotate  # process 列表中无 rotate 家族 type
```

### gates/check.py（retry / fail 边，复用主流程 check.py）

- rotate_retry: retry 模式，codes 列 `capture_failed` / `logits_mismatch`，budget=rotate_retries
- rotate_fail: failure 模式，codes:[] catch-all

### Gate JSON

```json
// rotate_ok
{
  "kind": "script",
  "script": "gates/rotate_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// rotate_skip
{
  "kind": "script",
  "script": "gates/rotate_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "skip"
}

// rotate_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "state_failures": ["capture_failed", "logits_mismatch"],
  "budget_key": "rotate_retries"
}

// rotate_fail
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
| 实现/安装 rotate processor，运行 rotate 算法 | Agent |
| 在 adapter 的 `generate_model_forward` 尾部采集 before logits（`logits-before.safetensors`） | Agent |
| 用 `[{rotate}, {pass}]` 跑第二趟采集 after logits（`logits-after.safetensors`） | Agent |
| 产出 `rotate_verify.json`（model_type / model_path / rotation_map_path / before_logits_path / after_logits_path / comparison_path / capture_run_*）与 `rotation_map.json` | Agent |
| isinstance 检查 adapter 实现了 rotate interface | 脚本（rotate_route.py） |
| 比对末位 `cosine >= 0.999`（relative_mse 仅诊断），comparison JSON 在场时核对其 cosine | 脚本（rotate_route.py） |
| 检查 spec.process 列表无 rotate 家族 type 决定 skip | 脚本（rotate_route.py） |
| 校验预算（rotate_retries > 0） | 脚本（check.py retry 模式） |

## state_failure → 诊断 → 修复动作映射表

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `capture_failed` | rotate 配置缺失/非法、processor 或采集报错、未产出 logits、采集期位置/vocab/NaN 检查失败 | 看 `capture_run.<phase>.json` 的 `status`/`error`，对照 practice 的 process 与采集尾部 | 修配置/实现后重跑采集 |
| `logits_mismatch` | 两趟都跑完、形状一致且无 NaN/Inf，但末位 cosine < 0.999 | 比对 before/after 末位分布；先按 SKILL 自查顺序查消费者、方向、融合切分 | 修映射/实现后重跑；确认整体漂移才考虑 skip |

## 设计决策记录

1. **rotate_ok = 接口存在 + 末位 cosine ≥ 0.999**：不验证量化精度，只验证 rotate patch 本身不破坏模型输出。浮点 logits（无 patch）vs 仅 rotate logits（有 patch 无量化），余弦 ≥ 0.999 表示输出方向几乎不变；relative MSE 只作诊断。
2. **接口检查由脚本做 isinstance**：脚本用 PluginModelFactory 创建 adapter，对 interface_hub 的 4 个 rotate interface（QuaRotInterface / AdaptRotationInterface / LAOSOnlineRotationInterface / OnlineQuaRotInterface）做 isinstance 检查。不依赖 agent 自报。
3. **rotate_retry 只认两个码**：`capture_failed` / `logits_mismatch` 可重试，retry 门禁同时看 state_failure 与预算（rotate_retries > 0）；预算耗尽 → rotate_fail。
4. **rotate_skip 扫描 spec.process 列表**：practice.yaml 的 `spec.process` 是处理器列表（非 dict），每个元素有 `type` 字段。rotate_skip 检查列表中是否存在 rotate 家族 type（`quarot`/`adapt_rotation`/`online_quarot`），全不存在时跳过。
5. **LAOSOnlineRotationInterface**：不是独立 processor type，而是 quarot processor 的子功能（`processor/quarot/offline_quarot/laos_online.py`）。但 interface_hub 仍导出该 interface，故 isinstance 检查包含它。
6. **边顺序**：ok 边在前（proceed → skip），retry 边居中，fail 边最后。
