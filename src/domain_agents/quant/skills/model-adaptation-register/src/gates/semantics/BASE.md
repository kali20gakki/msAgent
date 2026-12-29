# BASE 门禁语义定稿

## 状态说明

BASE 是适配子流程的第二状态。Agent 确保模型适配器类存在、已注册、可被 `PluginModelFactory` 实例化。BASE 门禁**只验证 factory.create() 成功**，不做跨状态路由判断（是否需要 CALIB 由 CALIB 自己的 skip 边决定）。

## 出边总览

| 边 | → 目标 | 原始语义 | 脚本检查条件 | Agent 提交 observation |
|---|---|---|---|---|
| `base_ok` | CALIB | 适配器可被 PluginModelFactory 实例化 | `factory.create(model_type, model_path)` 成功 | `{"status":"ok"}` + evidence → base_verify.json |
| `base_retry` | BASE | factory.create() 失败，失败码可重试，预算有余 | `status == failed` AND `state_failure ∈ [4 codes]` AND `base_retries > 0` | `{"status":"failed","state_failure":"<code>"}` + evidence |
| `base_fail` | FAILED | 不可恢复或预算耗尽 | catch-all（`state_failures:[]`，匹配任何 `state_failure`） | `{"status":"failed","state_failure":"<code>"}` + evidence |

## 门禁脚本

### gates/base_route.py（ok 边）

脚本读取 work 目录下 agent 产出的 `base_verify.json`（含 model_type、model_path），实际调用 `PluginModelFactory().create()` 尝试实例化适配器，成功即放行。

```python
# 伪代码
from msmodelslim.model import PluginModelFactory

verify = json.read(work_dir / "base_verify.json")
model_type = verify["model_type"]
model_path = verify["model_path"]

factory = PluginModelFactory()
adapter = factory.create(model_type=model_type, model_path=Path(model_path))
passed = adapter is not None  # create() 成功不抛异常即通过
```

### gates/check.py（retry / fail 边，复用通用 check.py）

retry 和 fail 边复用通用 `check.py`（retry 模式 + failure 模式），只做白名单 + 预算校验，不重新执行 `factory.create()`。

### Gate JSON

```json
// base_ok
{
  "kind": "script",
  "script": "gates/base_route.py",
  "expect": "pass",
  "gating": true,
  "mode": "success"
}

// base_retry
{
  "kind": "script",
  "script": "gates/check.py",
  "expect": "pass",
  "gating": true,
  "mode": "retry",
  "state_failures": ["class_import_failed", "register_missing", "model_type_mismatch", "config_invalid"],
  "budget_key": "base_retries"
}

// base_fail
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
| 编写/修复适配器类文件、注册 config.ini、安装 entry_point | Agent |
| 实际运行 `factory.create(model_type, model_path)` 验证可加载 | Agent（必须执行，不能只写文件） |
| 诊断失败根因并报告 `state_failure`（4 选 1） | Agent（按下表自判） |
| 产出 `base_verify.json`（model_type / model_path） | Agent |
| 调用 `factory.create()` 验证实例化成功 | 脚本（base_route.py） |
| 校验 `state_failure` 白名单 + 预算 | 脚本（check.py retry/failure 模式） |
| 判断是否需要 CALIB（isinstance PipelineInterface） | CALIB 状态的 calib_skip 边（不在 BASE 范围） |

## state_failure → 诊断 → 修复动作映射表

state doc（BASE.md）必须包含此表，指导 agent 在失败时如何自判并报告 code：

| state_failure | 失败现象 | 诊断方法 | 修复动作 |
|---|---|---|---|
| `register_missing` | `factory.create()` 抛 `UnsupportedError("No adapter found for '{model_type}'...")` | 检查异常消息中 model_type；确认 `config.ini [ModelAdapter]` 段是否有此 alias_key | 在 `config.ini [ModelAdapter]` 注册 model_type 对应的 adapter |
| `class_import_failed` | `factory.create()` 抛 `ImportError` / `ModuleNotFoundError` | 检查 `base_loader.py:135` `import_module(module_path)` 的 traceback | 修复 adapter 模块的 import 链（语法错误 / 缺依赖 / module path 写错） |
| `model_type_mismatch` | factory 静默 fallback 到 DEFAULT，`adapter.model_type` ≠ config.json `architectures` | 比对 `adapter.model_type` 属性与 `config.json` 的 `architectures` 字段 | 确认 `config.json architectures` 与注册的 model_type 一致 |
| `config_invalid` | `config.ini` 解析失败 | 检查 `[ModelAdapter]` / `[ModelAdapterEntryPoints]` / `[ModelAdapterDependencies]` 段格式 | 修复 `config.ini` 段结构 |

## 设计决策记录

1. **BASE 简化为单 ok 边**（用户 m01358）：每个状态门禁只验证自身任务完成，不做跨状态路由。BASE 只验证 factory.create() 成功。是否需要 CALIB（isinstance PipelineInterface）由 CALIB 自己的 skip 边判断。理由：跨状态路由不利于扩展——例如 CALIB 后面改为 UNPACK，base_ok_smooth 这条边就不合适了。
2. **isinstance 判断移到 CALIB**：BASE 不再检查 isinstance(adapter, PipelineInterface)。CALIB 的 calib_skip 边检查 isinstance(adapter, PipelineInterface) OR apiversion==modelslim_convert，决定是否跳过动态校准。
3. **retry/fail 边复用 check.py**：retry 和 fail 边只做白名单 + 预算校验，不需要自定义脚本。ok 边需要实际执行 `factory.create()`，用自定义 `base_route.py`。
4. **state_failure 是 agent 自判**：gate 只做白名单成员校验（`state_failure in codes`），不验证真实性。agent 必须先执行 `factory.create()`，捕获异常后按映射表诊断并报告 code。
5. **边顺序**：ok 边在前，retry 边居中，fail 边最后。引擎按顺序检查，status=ok 只匹配 ok 边，status=failed 先匹配 retry（白名单+预算），不匹配则兜底 fail。
