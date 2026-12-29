# SMOOTH

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：把 practice 指定的离群值抑制算法接进适配器并跑一遍，产出「未平滑」与「已平滑」两组末位 logits，用来确认这项变换没有破坏模型输出。不做量化精度评价。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无（接口签名、子图发现与验证方法在 [`../../references/smooth/`](../../references/smooth/)） |
| 交付物 | [`templates/smooth_verify.json`](templates/smooth_verify.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：算法跑没跑、logits 对不对得上，都以实际运行结果为准。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 回填 verify；创建模型时用插件 entry point 名，不是 `config.json` 的 `model_type` |
| `model_path` | `context` | 加载模型、跑 forward 采 logits |
| `practice_path` | `context` | 从 `spec.process` 里取出 smooth 家族那一条，确定本次要处理的算法及其参数 |
| 适配器源码 | 由 `model_type` 推出：`{main_workdir}/msmodelslim/model/<family>/` | 在其上加 smooth 接口与子图映射，不重建外壳 |
| 建模源码 | `model_path/config.json` 的 `architectures` 对应的 `modeling_*.py` | 提取 Smooth 子图、确定采集尾部的最后一步 |

## 输出

### 交付物 `{workdir}/smooth_verify.json`

| 字段 | 含义 |
|---|---|
| `model_type` / `model_path` | 本次适配的目标，原样回填 |
| `before_logits_path` | before 采集产出的 `logits-*.safetensors`，相对 workdir |
| `after_logits_path` | after 采集产出的 `logits-*.safetensors`，相对 workdir |
| `comparison_path` | `final_logits_comparison.<algorithm>.json`，相对 workdir |
| `capture_run_before` / `capture_run_after` | 两趟 `capture_run.<phase>.json`，相对 workdir |
| `algorithm` | 本次跑的 smooth 家族 type |
| `subgraph_map_path` | 子图声明清单 `subgraph_map.json`，相对 workdir |
| `adapter_captured_sha256` / `adapter_delivered_sha256` | 采集版与交付版适配器源码 sha256 |
| `cosine_similarity` | 跳过（`cosine_below_threshold`）时记录实测值 |

随交付物一起落盘的还有两趟 `capture_run.<phase>.json`、两份 `logits-*.safetensors`、`final_logits_comparison.<algorithm>.json`、`subgraph_map.json`，以及两份 adapter 源码副本（`evidence/adapter.captured.py` 跑 logits 的版本、`evidence/adapter.delivered.py` 最终交付版）。字段模板见 [`templates/smooth_verify.json`](templates/smooth_verify.json)。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `skipped` / `failed` |
| `evidence[]` | `ok` 带 `smooth_verify.json`、两份 `logits-*.safetensors`、`capture_run.before.json`、`capture_run.after.json`、`final_logits_comparison.<algorithm>.json`、`subgraph_map.json`、`anti_outlier_report.md`、`evidence/adapter.captured.py`、`evidence/adapter.delivered.py`；`skipped` 与 `failed` 至少带 `smooth_verify.json` |
| `skip_reason` | 仅 `skipped` 时写：`no_smooth` 或 `cosine_below_threshold` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」：`capture_failed` / `logits_mismatch` |

## 执行步骤

1. 读 practice.yaml 的 `spec.process` 列表，检查是否存在 smooth 家族 type（`smooth_quant`/`flex_smooth_quant`/`flex_awq_ssz`/`iter_smooth`/`oasq`/`kv_smooth`）
2. 如无 smooth 家族 type → 跳过，skip_reason=`no_smooth`
3. 阅读 [interface-quick-reference.md](../../references/smooth/interface-quick-reference.md) 了解接口如何适配，并用 [validate_anti_outlier_interfaces.py](../../references/smooth/scripts/validate_anti_outlier_interfaces.py) 产出 `interface_validation.<Interface>.json`
4. 按照 [subgraph-discovery.md](../../references/smooth/subgraph-discovery.md) 找子图并实现接口，产物 `subgraph_map.json`
5. 按 [validation.md](../../references/smooth/validation.md) 完成自验证的测量部分（5 层截断模型 → 采集尾部 → 两趟运行 → 数值比对），产出 `logits-before/after.safetensors`、`final_logits_comparison.<algorithm>.json` 与两趟 `capture_run.<phase>.json`
6. 按 [validation.md](../../references/smooth/validation.md) 的「收尾与交付」收尾：回退采集尾部、写 `smooth_verify.json` 与 `anti_outlier_report.md`

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`smooth_verify.json`、`logits-before.safetensors`、`logits-after.safetensors`、`capture_run.before.json`、`capture_run.after.json`、`final_logits_comparison.<algorithm>.json`、`subgraph_map.json`、`anti_outlier_report.md`、`evidence/adapter.captured.py`、`evidence/adapter.delivered.py` | `skip_reason`、`state_failure` |
| `skipped` | `skip_reason`、`evidence[]`：`smooth_verify.json` | `state_failure` |
| `failed` | `state_failure`、`evidence[]` | `skip_reason` |

做完但末位分布对不上，一律提交 `failed` + `state_failure=logits_mismatch`（可重试，预算 `smooth_retries`），不要用 `skipped` 掩盖：`skipped` 的语义是"这一步不需要做"，`cosine_below_threshold` 只留给"经对照实验确认该模型整体不能承受平滑、本次决定不做"的情形，并且必须在 `smooth_verify.json` 里写下实测 `cosine_similarity` 与对照实验记录。

`model_type` 一律填插件 entry point 名（如 `GLM-4.7-Flash`），不是 `config.json` 里的 `model_type`。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `capture_failed` | 采集没跑成：processor 执行报错、采集没有产出 logits（CLI 日志没有 `captured final logits` 或 logits 目录为空），或采集期位置 / vocab / NaN 检查失败 |
| `logits_mismatch` | 两趟都跑完、形状一致且无 NaN/Inf，但末位分布对不上：`relative_mse` / `cosine` 落「明显不一致」，或灰区对照实验后仍无改善，或对比结论与实测矛盾；可重试，用 `smooth_retries` 预算修映射/实现后重跑 |

诊断前先实际执行 smooth 算法运行并检查 logits，不能凭源码猜码。

## logits 对不上时的自查顺序

先查**消费者是否完整**：一条 `norm-linear` 的 `targets` 必须覆盖该 norm 的全部消费者——融合
QKV 的每个分区、dense MLP 的 `gate`/`up`、MoE 的 router + 全部 routed expert + shared
expert。只缩专家而漏掉 router 时，router 的 logits 幅度会变，softmax/topk 选中不同专家，
这是路由改变而不是数值扰动。
