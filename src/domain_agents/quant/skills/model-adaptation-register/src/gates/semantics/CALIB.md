# CALIB 门禁语义定稿

## 状态说明

CALIB 是适配子流程的第三状态（BASE 之后、UNPACK 之前）。CALIB 验证适配器的 `PipelineInterface`（= `ModelSlimPipelineInterfaceV1`）5 个方法能真实运行。验证方式不是单独测 5 个方法，而是**跑一次全回退量化（exclude:["*"] 的 fallback config）**——量化流程内部通过 runner 循环隐式调用这 5 个方法，端到端验证适配器 pipeline 可用。然后检查导出件是否包含原模型所有以 `.weight` 结尾的权重键（不比对数值，忽略非 `.weight` 键和导出件额外键；仅豁免 `mtp.*`）。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `calib_ok` | UNPACK | 全回退量化成功，导出件包含原模型全部 `.weight` 权重键 | 全回退量化退出码 0 AND 原模型所有以 `.weight` 结尾的权重键（豁免 `mtp.*`）都在导出件中 | `{"status":"ok"}` + evidence → calib_verify.json |
| `calib_skip` | UNPACK | 适配器已实现 PipelineInterface，或 apiversion 为 modelslim_convert，无需动态校准 | `isinstance(adapter, PipelineInterface) is True` OR `apiversion == modelslim_convert` | `{"status":"ok","skip_reason":"interface_already_adapted"|"modelslim_convert"}` + evidence → calib_verify.json |
| `calib_retry` | CALIB | 量化或验证失败，可重试，预算有余 | `status==failed` AND `calib_retries > 0`（所有失败码均可重试，只看预算） | `{"status":"failed","state_failure":"<任意code>"}` |
| `calib_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（codes:[]，预算耗尽时兜底） | `{"status":"failed","state_failure":"<任意code>"}` |

两条 ok 边互斥：`isinstance(adapter, PipelineInterface) is True` OR `apiversion == modelslim_convert` 走 `calib_skip`，否则走 `calib_ok`（需要跑全回退量化）。

## 门禁脚本

### gates/calib_route.py（两条 ok 边共用）

脚本读取 work 目录下 agent 产出的 `calib_verify.json`（含 fallback_quant_exit_code、model_path、export_path、model_type、apiversion），对 `proceed` 分支检查量化退出码 + 原模型 `.weight` 键是否都存在；对 `skip` 分支检查 `isinstance(adapter, PipelineInterface)` 或 `apiversion == modelslim_convert`。

```python
# 伪代码
from msmodelslim.model import PluginModelFactory
from msmodelslim.core.runner.pipeline_interface import PipelineInterface

verify = json.read(work_dir / "calib_verify.json")

if gate_config["mode"] == "success":
    quant_exit_ok = verify["fallback_quant_exit_code"] == 0
    # 只检查原模型 .weight 键在导出件中是否存在；不比对数值/非 .weight 键
    orig_keys = load_state_dict_keys(verify["model_path"])
    export_keys = load_safetensors_keys(verify["export_path"])
    required_weight_keys = {k for k in orig_keys if k.endswith(".weight") and not k.startswith("mtp.")}
    weight_keys_present = required_weight_keys <= set(export_keys)
    passed = quant_exit_ok and weight_keys_present

elif gate_config["mode"] == "skip":
    # 方式1: 适配器已实现 PipelineInterface（前一轮已适配）
    factory = PluginModelFactory()
    adapter = factory.create(model_type=verify["model_type"], model_path=Path(verify["model_path"]))
    if isinstance(adapter, PipelineInterface):
        passed = True
    # 方式2: apiversion 为 modelslim_convert，无需动态校准
    elif verify.get("apiversion") == "modelslim_convert":
        passed = True
    else:
        passed = False
```

### gates/check.py（retry / fail 边，复用主流程 check.py）

retry 和 fail 边复用主流程的 `check.py`（retry 模式 + failure 模式）。calib_retry 的 codes 列出全部已知码（让所有码都能匹配），只靠 budget 控制重试上限。calib_fail 是 catch-all。

### Gate JSON

```json
// calib_ok
{
  "kind": "script",
  "script": "gates/calib_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// calib_skip
{
  "kind": "script",
  "script": "gates/calib_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "skip"
}

// calib_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "state_failures": ["dataset_missing", "load_failed", "dequant_unsupported", "dequant_failed",
            "forward_failed", "kv_failed", "oom", "fallback_quant_failed", "load_save_failed", "desc_invalid"],
  "budget_key": "calib_retries"
}

// calib_fail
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
| 运行全回退量化（exclude:["*"] 的 fallback config） | Agent（必须实际执行，不能只写文件） |
| 检查导出件是否包含原模型全部 `.weight` 权重键（不比对数值） | 脚本（calib_route.py 的 proceed 分支） |
| 诊断失败根因并报告 `state_failure` | Agent（按下表自判） |
| 产出 `calib_verify.json`（fallback_quant_exit_code / model_path / export_path / model_type / apiversion） | Agent |
| 检查 isinstance(PipelineInterface) 或 apiversion==modelslim_convert 决定 skip | 脚本（calib_route.py 的 skip 分支） |
| 校验预算（calib_retries > 0） | 脚本（check.py retry 模式） |

## state_failure → 诊断 → 修复动作映射表

state doc（CALIB.md）必须包含此表，指导 agent 在失败时如何自判并报告 code。所有码均可重试，retry 门禁只看预算：

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `dataset_missing` | 校准数据集路径不存在/为空 | 检查 practice.yaml calib.data_path | 提供校准数据集或切换 data_free 模式 |
| `load_failed` | init_model 阶段模型加载失败 | 检查模型路径/权重文件完整性 | 修复模型权重文件 |
| `dequant_unsupported` | 原生量化权重格式/scale/shape 证据不足，或无法确认可逆反量化规则 | 检查原始 config、index、权重 dtype 与 scale 元数据 | 按反量化指南给出判定证据；无法确认时阻塞并请用户提供已验证脚本或浮点权重 |
| `dequant_failed` | 反量化脚本或适配接入执行失败（dtype 未回退、逐层/MTP/本地 expert 漏转等） | 检查 dequant_report.json 与运行日志 | 修复反量化脚本与 init_model/逐层加载/MTP 调用点后重试 |
| `forward_failed` | 前向失败（shape/dtype 异常） | 检查 forward 输出 shape/dtype | 修复 adapter 的 generate_model_forward 实现 |
| `kv_failed` | enable_kv_cache 失败 | 检查 KV cache 配置 | 修复 adapter 的 enable_kv_cache 实现 |
| `oom` | 显存溢出 | 检查 device 显存用量 | 降低 batch size 或换更大显存设备 |
| `fallback_quant_failed` | 全回退量化退出码 ≠ 0 | 检查量化日志 traceback | 修复 adapter pipeline 实现或量化配置 |
| `load_save_failed` | 导出件 safetensors 不可读 | 检查导出件格式 | 修复 save 逻辑 |
| `desc_invalid` | 导出件 description.json 缺失/格式错误 | 检查导出件 description | 补全/修复 description.json |

## 设计决策记录

1. **calib_ok = 全回退量化 + 必需 `.weight` 键存在性**：不单独测 5 个 PipelineInterface 方法，而是跑一次 exclude:["*"] 的全回退量化，端到端验证 pipeline 可用。量化流程内部隐式调用 handle_dataset/init_model/generate_model_visit/generate_model_forward/enable_kv_cache，任一方法实现有误都会导致量化失败。门禁只检查原模型全部 `.weight` 键都存在，不比对数值、非 `.weight` 键或导出件额外键。
2. **calib_skip 检查 isinstance 或 modelslim_convert**：CALIB 的 skip 边检查 `isinstance(adapter, PipelineInterface) is True`（前一轮已适配，接口已实现）OR `apiversion == modelslim_convert`（无需动态校准）。isinstance 判断从 BASE 移到 CALIB（BASE 简化为单 ok 边后不再做跨状态路由）。
3. **calib_retry 所有码均可重试**：retry 门禁只看预算（calib_retries > 0），不做 code 白名单区分。所有已知码（含 `dequant_unsupported`、`dequant_failed`）都可匹配 retry。预算耗尽 → retry 的 budget 检查失败 → 兜底 calib_fail → FAILED。
4. **adapt_result.json 是多条累积缓存**：统一用蓝图约定的 adapt_result.json（entries 数组），不再单独发明 adapt-history.json。ADAPT（父流程）每轮追加一条 entry，REUSE 遍历 entries 做指纹匹配。adapt_result.json 的写入是父流程 ADAPT 状态的职责，不在子流程门禁范围内。
5. **边顺序**：ok 边在前（proceed → skip），retry 边居中，fail 边最后。status=ok 只匹配 ok 边（proceed 或 skip 互斥），status=failed 先匹配 retry（预算有余则重试），预算耗尽则兜底 fail。
