# EP 门禁语义定稿

## 状态说明

EP（Expert Parallelism）做 MoE 模型的多卡并行适配。Agent 改造 adapter 代码使专家按 rank 分片、权重按 rank 加载、量化 mapping 本地化，并自行完成结构检查（EP_CHECK 日志，Check 1-6）与单卡/多卡 logits 对比；门禁只复算单卡量化 logits 与多卡 EP 量化 logits 的数值一致性。

非 MoE 模型或单卡场景跳过 EP。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `ep_ok` | DONE | 单卡量化与多卡 EP 量化 logits 一致 | 单卡量化 logits 与多卡 EP 量化 logits 余弦相似度 ≥ 0.999 且幅度偏差 ≤ 1e-3 | `{"status":"ok"}` + ep_verify.json + logits .npy |
| `ep_skip` | DONE | 非 MoE 模型或单卡场景 | config.json 无 routed experts（支持嵌套 config）→ 非 MoE；OR context.device_indices 缺省或只有一个索引 → 单卡 | `{"status":"skipped","skip_reason":"non_moe"|"single_card"}` |
| `ep_retry` | EP | EP 适配失败，可重试，预算有余 | `status==failed` AND `ep_retries > 0`（所有码可重试，只看预算） | `{"status":"failed","state_failure":"<任意code>"}` |
| `ep_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（codes:[]，预算耗尽时兜底） | `{"status":"failed","state_failure":"<任意code>"}` |

两条 ok 边互斥：非 MoE 或单卡走 `ep_skip`，MoE + 多卡走 `ep_ok`。

## 门禁脚本

### gates/ep_route.py（两条 ok 边共用）

```python
# 伪代码
import json
import numpy as np

if gate_config["mode"] == "success":
    verify = json.read(work_dir / "ep_verify.json")
    single_logits = np.load(verify["single_logits_path"])
    ep_logits = np.load(verify["ep_logits_path"])
    cosine_sim = cosine(single_logits, ep_logits)
    norm_dev = abs(single_logits.norm() - ep_logits.norm()) / single_logits.norm()
    passed = (cosine_sim >= 0.999) and (norm_dev <= 1e-3)

elif gate_config["mode"] == "skip":
    skip_reason = observation.get("skip_reason")
    if skip_reason == "non_moe":
        # config.json 递归检查嵌套 text_config/llm_config/language_config/decoder_config 等
        passed = is_non_moe(config)
    elif skip_reason == "single_card":
        # context.device_indices 缺省、非列表或长度 <= 1
        passed = len(state.context.get("device_indices") or []) <= 1
```

> 门禁不解析 `ep_check.log`，也不复验 Check 1-6；这些是执行侧自验证内容。

### gates/check.py（retry / fail 边，复用主流程 check.py）

- ep_retry: retry 模式，预算 `ep_retries`
- ep_fail: failure 模式，codes:[] catch-all

### Gate JSON

```json
// ep_ok
{
  "kind": "script",
  "script": "gates/ep_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// ep_skip
{
  "kind": "script",
  "script": "gates/ep_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "skip"
}

// ep_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "budget_key": "ep_retries"
}

// ep_fail
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "failure",
  "state_failures": []
}
```

## ep_verify.json schema

```json
{
  "model_type": "qwen2_moe",
  "model_path": "/path/to/model",
  "ep_size": 4,
  "ep_check_log": "work/ep_check.log",
  "single_logits_path": "work/single_quant_logits.npy",
  "ep_logits_path": "work/ep_quant_logits.npy",
  "first_diverged_layer": "model.layers.17"
}
```

`first_diverged_layer` 为可选诊断字段，gate 不验证。门禁 proceed 只读取 `single_logits_path`/`ep_logits_path`；skip 读取 `model_path` 以判断是否为非 MoE；`ep_check_log`、`ep_size` 等字段由执行侧交付契约使用，门禁不解析 `ep_check_log`。

## 职责边界

| 职责 | 归属 |
|------|------|
| 改造 adapter 代码（专家分片、权重按 rank 加载、mapping 本地化） | Agent |
| 运行结构验证，产出 EP_CHECK 日志（Check 1-6） | Agent（自验证） |
| 运行单卡量化，采集 logits .npy | Agent |
| 运行多卡 EP 量化，采集 logits .npy | Agent |
| 数值失败时跑逐层对比定位 first_diverged_layer | Agent（诊断，非 gate 职责） |
| 产出 ep_verify.json | Agent |
| 计算单卡/EP logits 的 `cosine >= 0.999` + `norm_dev <= 1e-3` | 脚本（ep_route.py） |
| 检查 config.json 无 routed experts → non_moe skip | 脚本（ep_route.py） |
| 检查 context.device_indices 缺省/长度 <=1 → single_card skip | 脚本（ep_route.py） |
| 校验预算（ep_retries > 0） | 脚本（check.py retry 模式） |

## state_failure → 诊断 → 修复动作映射表

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `capture_failed` | 单卡或多卡量化未产出 logits `.npy`，或读取/形状/NaN 检查失败 | 检查运行日志与 logits 目录，确认量化与采集是否完成 | 修复量化配置、加载或采集后重跑 |
| `ep_check_failed` | EP_CHECK 日志中 Check 1-6 任一为 FAIL，或日志中无 `[EP_CHECK]` | 检查 EP_CHECK 日志中哪项 Check 失败 | 修复对应 EP 代码改造（专家分片/权重加载/mapping 本地化） |
| `expert_coverage_miss` | 多卡专家区间未连续覆盖 [0, total_experts)，或有重复/遗漏 | 检查 EP_CHECK 日志中各 rank 的 expert_range | 修复专家分片逻辑，确保区间连续覆盖 |
| `device_mismatch` | 多卡通信失败（HCCL/DEVICE 相关错误），或设备数与 ep_size 不匹配 | 检查运行日志中 DEVICE/HCCL 错误 | 检查设备配置、HCCL 初始化、device_ids 与 ep_size 一致性 |
| `logits_mismatch` | 单卡与多卡 EP 量化 logits 均已产出且形状一致，但 cosine < 0.999 或幅度偏差 > 1e-3 | 先跑逐层对比定位 `first_diverged_layer`；检查专家分片/权重加载/all_reduce/shared expert 顺序与量化 mapping | 修复实现后重跑单卡与多卡 EP 量化 |

## 设计决策记录

1. **ep_ok 只看数值门禁**：门禁只比对单卡量化 logits 与多卡 EP 量化 logits 的 cosine 和幅度偏差；结构检查（Check 1-6）属于执行侧自验证，门禁不复验，也不解析 `ep_check.log`。
2. **数值门禁用 logits 对比**：agent 只采集最终输出 logits，不需 hook 每个 decoder layer。阈值更严（cosine ≥ 0.999，幅度偏差 ≤ 1e-3），因为 EP 是相同配置相同数学，理论应≈1.0。
3. **norm_dev 幅度护栏**：EP 独有风险是 `all_reduce` 翻倍/漏做/未平均——这类缺陷只改变幅度不改变方向，cosine 无法检出。幅度偏差 > 1e-3 直接 FAIL。在 Pre-Norm 架构（主流大模型）中，翻倍缺陷通过残差流传播到最终 logits，幅度偏差能抓住。
4. **first_diverged_layer 保留为诊断字段**：gate 用 logits 做 pass/fail，丢失逐层定位能力。agent 在失败时自行跑逐层对比填入 first_diverged_layer，供修复参考。gate 脚本不验证此字段。
5. **ep_skip 两个条件**：非 MoE（config.json 无 routed experts，支持嵌套 config）或单卡（context.device_indices 缺省或 ≤1 个）。两者都不需要 EP 适配。
6. **ep_retry 所有码可重试**：同 SMOOTH/ROTATE 模式，retry 门禁只看预算（ep_retries > 0）；预算耗尽 → 兜底 ep_fail → FAILED。
7. **结构检查由执行侧自验证**：EP_CHECK Check 1-6 由 agent 在真实多卡环境执行并写日志；门禁不信任、不解析日志，只复算最终输出，减少门禁对执行日志格式的耦合。
8. **边顺序**：ok 边在前（proceed → skip），retry 边居中，fail 边最后。
