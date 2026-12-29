# SMOOTH 门禁语义定稿

## 状态说明

SMOOTH 做离群值抑制适配。Agent 实现/安装 anti-outlier processor，运行单算法，记录 patch provenance，产出浮点 logits 和仅 smooth 的 logits 供脚本比对。SMOOTH 不验证量化精度——只验证 smooth patch 本身不破坏模型输出（余弦相似度 > 0.99）。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `smooth_ok` | ROTATE | smooth 接口已实现，before/after 末位 logits 的 cosine ≥ 0.99 | (1) adapter isinstance smooth interface AND (2) 末位 `cosine >= 0.99`（`relative_mse` 只作诊断输出） | `{"status":"ok"}` + evidence → smooth_verify.json + logits-*.safetensors |
| `smooth_skip` | ROTATE | practice.yaml 的 spec.process 列表中无 smooth 家族算法；或 agent 判定该模型整体不能承受平滑 | (1) `spec.process` 中不存在任何 smooth 家族 type（`smooth_quant`/`flex_smooth_quant`/`flex_awq_ssz`/`iter_smooth`/`oasq`/`kv_smooth`）；或 (2) `skip_reason == "cosine_below_threshold"` 且实测 `cosine < 0.99` 且 adapter 确实实现了 smooth 接口 | `{"status":"skipped","skip_reason":"no_smooth"}` / `{"status":"skipped","skip_reason":"cosine_below_threshold"}` |
| `smooth_retry` | SMOOTH | smooth 适配失败，可重试，预算有余 | `status==failed` AND `smooth_retries > 0`（所有码可重试，只看预算） | `{"status":"failed","state_failure":"<任意code>"}` |
| `smooth_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（codes:[]，预算耗尽时兜底） | `{"status":"failed","state_failure":"<任意code>"}` |

两条 ok 边互斥：`spec.process` 列表中无 smooth 家族 type 走 `smooth_skip`，有则走 `smooth_ok`（需要跑 smooth 验证）。`smooth_skip` 另有一条 `cosine_below_threshold` 路径：算法确实存在、也跑了，但对照实验确认该模型整体不能承受平滑、本次决定不做——这条路径必须在说明里附实测 cosine 与对照实验记录，不允许用它掩盖「做完但对不上」（后者走 `failed` + `logits_mismatch`，可重试）。

## 门禁脚本

### gates/smooth_route.py（两条 ok 边共用）

```python
# 伪代码
from msmodelslim.model import PluginModelFactory
from msmodelslim.model.interface_hub import (
    FlexSmoothQuantInterface, IterSmoothInterface,
    SmoothQuantInterface, KVSmoothFusedInterface, OASQInterface,
)

practice = yaml.read(work_dir / "practice.yaml")
# spec.process 是 LIST，每个元素有 type 字段
process_list = practice.get("spec", {}).get("process", [])
process_types = [p.get("type", "") for p in process_list]

SMOOTH_FAMILY = {"smooth_quant", "flex_smooth_quant", "flex_awq_ssz",
                 "iter_smooth", "oasq", "kv_smooth"}
has_smooth = any(t in SMOOTH_FAMILY for t in process_types)

if gate_config["mode"] == "success":
    verify = json.read(work_dir / "smooth_verify.json")
    # (1) 接口存在：脚本自己 isinstance
    adapter = PluginModelFactory().create(
        model_type=verify["model_type"],
        model_path=Path(verify["model_path"]),
    )
    smooth_interfaces = [
        FlexSmoothQuantInterface, IterSmoothInterface,
        SmoothQuantInterface, KVSmoothFusedInterface, OASQInterface,
    ]
    interface_ok = any(isinstance(adapter, iface) for iface in smooth_interfaces)
    # (2) 末位分布：只看 cosine >= 0.99，relative_mse 只作诊断输出
    before = load_final_logits(verify["before_logits_path"])   # safetensors，只含一个位置
    after = load_final_logits(verify["after_logits_path"])
    relative_mse, cosine_sim = compare_last_position(before, after)
    passed = (interface_ok and cosine_sim >= 0.99)   # relative_mse 只作诊断输出

elif gate_config["mode"] == "skip":
    passed = not has_smooth  # process 列表中无 smooth 家族 type
```

### gates/check.py（retry / fail 边，复用主流程 check.py）

- smooth_retry: retry 模式，`state_failures` 只列 `capture_failed` / `logits_mismatch`（其余码不重试，直接落到 fail 边），budget=smooth_retries
- smooth_fail: failure 模式，codes:[] catch-all

### Gate JSON

```json
// smooth_ok
{
  "kind": "script",
  "script": "gates/smooth_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// smooth_skip
{
  "kind": "script",
  "script": "gates/smooth_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "skip"
}

// smooth_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "state_failures": ["capture_failed", "logits_mismatch"],
  "budget_key": "smooth_retries"
}

// smooth_fail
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
| 实现/安装 anti-outlier processor，运行 smooth 算法 | Agent |
| 在 adapter 的 `generate_model_forward` 尾部采集 before logits（`logits-before.safetensors`） | Agent |
| 用 `[{smooth}, {pass}]` 跑第二趟采集 after logits（`logits-after.safetensors`） | Agent |
| 产出 `smooth_verify.json`（model_type / model_path / before_logits_path / after_logits_path / comparison_path / capture_run_*） | Agent |
| isinstance 检查 adapter 实现了 smooth interface | 脚本（smooth_route.py） |
| 比对末位 `cosine >= 0.99`，`relative_mse` 只作诊断输出，不与 comparison 结论交叉核对 | 脚本（smooth_route.py） |
| 检查 spec.process 列表无 smooth 家族 type 决定 skip | 脚本（smooth_route.py） |
| 校验预算（smooth_retries > 0） | 脚本（check.py retry 模式） |

## state_failure → 诊断 → 修复动作映射表

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `capture_failed` | 采集没跑成：processor 执行失败、没有 logits 产出，或采集期位置 / vocab / NaN 检查失败 | 看 `capture_run.<phase>.json` 的 `status` / `error` 与运行栈 | 修 processor 实现或参数、补采集尾部，重跑该趟 |
| `logits_mismatch` | 两趟跑完、形状一致、无 NaN/Inf，但末位分布对不上（`relative_mse`/`cosine` 落明显不一致，或灰区对照实验后仍无改善） | 按 validation.md 的灰区流程做对照实验：逐类关闭 `enable_subgraph_type`、把 `include` 缩到少数层，看误差是否随范围缩小而下降 | 修映射（漏/多声明消费者、作用域写错）或修实现，重跑两趟 |

## 设计决策记录

1. **smooth_ok = 接口存在 + 余弦相似度 > 0.99**：不验证量化精度，只验证 smooth patch 本身不破坏模型输出。浮点 logits（无 patch）vs 仅 smooth logits（有 patch 无量化），余弦相似度 > 0.99 表示输出方向几乎不变。
2. **接口检查由脚本做 isinstance**：脚本用 PluginModelFactory 创建 adapter，对 interface_hub 的 5 个 smooth interface 做 isinstance 检查。不依赖 agent 自报。
3. **smooth_retry 所有码可重试**：同 CALIB 模式，retry 门禁只看预算（smooth_retries > 0），所有 4 个已知码都可匹配。预算耗尽 → 兜底 smooth_fail → FAILED。
4. **smooth_skip 扫描 spec.process 列表**：practice.yaml 的 `spec.process` 是处理器列表（非 dict），每个元素有 `type` 字段。smooth_skip 检查列表中是否存在 smooth 家族 type（`smooth_quant`/`flex_smooth_quant`/`flex_awq_ssz`/`iter_smooth`/`oasq`/`kv_smooth`），全不存在时跳过。
5. **边顺序**：ok 边在前（proceed → skip），retry 边居中，fail 边最后。
