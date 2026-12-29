# EP

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：在当前模型上完成 EP 适配；实现与验证方法见 [`../../references/ep/`](../../references/ep/)。非 MoE 或单卡时跳过。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无（改造指南与验证方法在 [`../../references/ep/`](../../references/ep/)） |
| 交付物 | [`templates/ep_verify.json`](templates/ep_verify.json) |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：结构检查日志与两组 logits 的实际测量值说了算，不预判它能否支撑量化。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 回填 verify |
| `model_path` | `context` | 加载模型、跑结构检查与量化 |
| `practice_path` | `context` | Check 7 读取量化配置、校准样本与前置变换；原样透传给下游 |
| `device_indices` | `context`（可选） | 不写或只写一张卡就按单卡跳过；多卡时元素个数决定 `ep_size` |
| 适配器源码 | 由 `model_type` 推出：`{main_workdir}/msmodelslim/model/<family>/` | 在其上加专家分片与按 rank 加载，不重建外壳 |

## 输出

### 交付物 `{workdir}/ep_verify.json`

| 字段 | 含义 |
|---|---|
| `model_type` / `model_path` | 本次适配的目标，原样回填 |
| `ep_size` | 实际使用的 EP 分片数 |
| `ep_check_log` | 结构检查日志路径，相对 workdir |
| `single_logits_path` | 单卡量化 logits 路径，相对 workdir |
| `ep_logits_path` | 多卡 EP 量化 logits 路径，相对 workdir |
| `first_diverged_layer` | 可选：数值不达标时逐层对比定位到的首层 |

随交付物一起落盘的还有 `ep_check.log`（含 `[EP_CHECK]` 与 Check 1-6 结果）、`single_quant_logits.npy`、`ep_quant_logits.npy`。字段模板见 [`templates/ep_verify.json`](templates/ep_verify.json)。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `skipped` / `failed` |
| `evidence[]` | `ok` 带 `ep_verify.json`、`ep_check.log`、`single_quant_logits.npy`、`ep_quant_logits.npy`；`skipped` 与 `failed` 至少带 `ep_verify.json` |
| `skip_reason` | 仅 `skipped` 时写：`non_moe` 或 `single_card` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

1. 检查是否需跳过：
   - 非 MoE：`num_experts`/`num_local_experts`/`n_routed_experts`/`num_experts_per_tok`
     全为 0 或不存在 → skip_reason=`non_moe`。**VLM 的 MoE 字段常嵌在 `text_config` /
     `llm_config` / `language_config` / `decoder_config` 里**，只看顶层会把 MoE 误判成 dense
     模型而错误跳过 EP；判断时也要按嵌套结构看全，写 verify 时用同样的口径。
   - 单卡：`context.device_indices` 没写或只有一个元素 → skip_reason=`single_card`（缺省即按单卡，
     多卡时才需要真做 EP；以 context 的值为准，不用 verify 里的自述）。
2. 按 [ep-implementation-guide.md](../../references/ep/ep-implementation-guide.md) 完成 EP 适配
3. 按 [ep-activation-check.md](../../references/ep/ep-activation-check.md) 完成 EP 适配验证
4. 写 `ep_verify.json`：`{"model_type", "model_path", "ep_size", "ep_check_log", "single_logits_path", "ep_logits_path", "first_diverged_layer"(可选)}`

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`ep_verify.json`、`ep_check.log`、`single_quant_logits.npy`、`ep_quant_logits.npy` | `skip_reason`、`state_failure` |
| `skipped` | `skip_reason`、`evidence[]`：`ep_verify.json` | `state_failure` |
| `failed` | `state_failure`、`evidence[]` | `skip_reason` |

## 失败码

| 码 | 什么时候写 |
|---|---|
| `capture_failed` | 单卡或多卡量化没跑成：未产出 logits `.npy`、读取/形状检查失败、或 logits 含 NaN/Inf |
| `ep_check_failed` | `[EP_CHECK]` 日志里 Check 1-6 任一 FAIL，或日志里没有 `[EP_CHECK]` |
| `expert_coverage_miss` | 各 rank 的 `expert_range` 没有连续覆盖 `[0, total_experts)`，或有重复、遗漏 |
| `device_mismatch` | 运行日志出现 DEVICE/HCCL 错误，或 device_ids 与 `ep_size` 不一致 |
| `logits_mismatch` | 单卡与多卡 EP 量化 logits 都有效，但 cosine < 0.999 或幅度偏差 > 1e-3 |

做完但数值对不上，一律提交 `failed` + `state_failure=logits_mismatch`（可重试，预算 `ep_retries`），不要用 `skipped` 掩盖。

诊断前先实际运行 EP 验证并检查日志与 logits，不能凭源码猜码。
