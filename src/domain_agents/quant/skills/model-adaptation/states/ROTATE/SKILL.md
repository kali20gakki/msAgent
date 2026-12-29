# ROTATE

> **状态子 skill（任务协议）**：本目录定义目标、执行者、交付物与提交格式；辅助技能只提供方法，不改变交付要求。

**本状态做什么**：把 practice 指定的旋转算法（QuaRot / AdaptRotation / OnlineQuaRot）接进适配器并跑一遍，产出「无 rotate」与「仅 rotate」两组末位 logits，用来确认这项数学等价变换本身没有破坏模型输出。不做量化精度评价。

| 项 | 内容 |
|---|---|
| 执行者 | agent |
| 辅助技能 | 无；接口签名见 [`interface-quick-reference.md`](../../references/rotate/interface-quick-reference.md)，推导见 [`rotation-mapping.md`](../../references/rotate/rotation-mapping.md)，验证见 [`validation.md`](../../references/rotate/validation.md) |
| 交付物 | [`templates/rotate_verify.json`](templates/rotate_verify.json)、`rotation_map.json` |
| 提交模板 | [`templates/observation.json`](templates/observation.json) |

**执行者：agent。** 本状态只交事实：算法跑没跑、logits 对不对得上，都以实际运行结果为准。

## 输入

| 事实 | 来源 | 用来做什么 |
|---|---|---|
| `model_type` | `context` | 回填 verify；创建模型时用插件 entry point 名，不是 `config.json` 的 `model_type` |
| `model_path` | `context` | 加载模型、跑 forward 采 logits |
| `practice_path` | `context` | 读 `spec.process` 判有没有 rotate 家族算法、算法参数从哪来 |
| 适配器源码 | 由 `model_type` 推出：`{main_workdir}/msmodelslim/model/<family>/` | 在其上加 rotate 接口，不重建外壳 |
| 建模源码 | `model_path` 下 `architectures` 对应的 `modeling_*.py`（多版本取主体） | 按 rotation-mapping 推导时读取；推导口径以参考文件为准 |

## 输出

### 交付物 `{workdir}/rotate_verify.json`

| 字段 | 含义 |
|---|---|
| `model_type` / `model_path` | 本次适配的目标，原样回填 |
| `algorithm` | 本次跑的 rotate 家族 type |
| `rotation_map_path` | 旋转关系清单 `rotation_map.json`，相对 workdir |
| `before_logits_path` | before 那一趟（无 rotate）的末位 logits，相对 workdir |
| `after_logits_path` | after 那一趟（只含 rotate、不量化）的末位 logits，相对 workdir |
| `comparison_path` | `compare_logits.py` 产出的比对结果 JSON，相对 workdir |
| `capture_run_before` / `capture_run_after` | 两次采集的运行记录，相对 workdir |
| `cosine_similarity` | 跳过（`cosine_below_threshold`）时记录实测值 |

随交付物一起落盘的还有 `rotation_map.json`、两趟 `logits-*.safetensors`、`final_logits_comparison.<algorithm>.json`、`anti_outlier_report.md`（含旋转推导与覆盖范围），以及 adapter 源码（含 rotate 接口实现，如有修改）。字段模板见 [`templates/rotate_verify.json`](templates/rotate_verify.json) 与 [`templates/rotation_map.json`](templates/rotation_map.json)。

### observation

| 字段 | 取值 |
|---|---|
| `status` | `ok` / `skipped` / `failed` |
| `evidence[]` | `ok` 带 `rotate_verify.json`、`rotation_map.json`、`logits-before.safetensors`、`logits-after.safetensors`、`capture_run.before.json`、`capture_run.after.json`、`final_logits_comparison.<algorithm>.json`、`anti_outlier_report.md`、adapter 源码；`skipped` 与 `failed` 至少带 `rotate_verify.json` |
| `skip_reason` | 仅 `skipped` 时写：`no_rotate` 或 `cosine_below_threshold` |
| `state_failure` | 仅 `failed` 时写，取值见「失败码」 |

## 执行步骤

1. 读 practice.yaml 的 `spec.process` 列表，检查是否存在 rotate 家族 type（`quarot`/`adapt_rotation`/`online_quarot`）
2. 如无 rotate 家族 type → 跳过，skip_reason=`no_rotate`
3. 读 [interface-quick-reference.md](../../references/rotate/interface-quick-reference.md)：确认要实现的 3 个接口的签名、返回值语义（`fused_map` / `bake_names` / `(pre_run_pairs, rotate_pairs)`）、左右方向与常见错误
4. 按 [rotation-mapping.md](../../references/rotate/rotation-mapping.md) 找到旋转点并实现接口（残差流旋转之外，按 §2.3 逐个判定块内中间张量——低秩中间、head 维、拼接分区——能否成对旋转），产出 pattern 形式的 `rotation_map.json`（`rules[]` + `summary`，按 §2.1 展开后在 §4 做自检）；用 [validate_rotate_interfaces.py](../../references/rotate/scripts/validate_rotate_interfaces.py) 产出 `interface_validation.<Interface>.json`（只校验实现 `QuaRotInterface` 与源码一致性；方法行为与映射正确性由两趟 logits 兜底）
5. 按 [validation.md](../../references/rotate/validation.md) 完成自验证的测量部分：5 层截断模型 → 采集尾部 → 两趟运行（before `[{type: pass}]`、after `[<rotate>, {type: pass}]`）→ 末位比对，产出 `logits-*.safetensors`、`final_logits_comparison.<algorithm>.json` 与两份 `capture_run.<phase>.json`
6. 按 [validation.md](../../references/rotate/validation.md) 的「收尾与交付」收尾：回退采集尾部、写 `rotate_verify.json` 与 `anti_outlier_report.md`

## 提交

按 [`templates/observation.json`](templates/observation.json) 填一份提交。

| `status` | 必填 | 必不填 |
|---|---|---|
| `ok` | `evidence[]`：`rotate_verify.json`、`rotation_map.json`、`logits-before.safetensors`、`logits-after.safetensors`、`capture_run.before.json`、`capture_run.after.json`、`final_logits_comparison.<algorithm>.json`、`anti_outlier_report.md`、adapter 源码 | `skip_reason`、`state_failure` |
| `skipped` | `skip_reason`、`evidence[]`：`rotate_verify.json` | `state_failure` |
| `failed` | `state_failure`、`evidence[]` | `skip_reason` |

做完但末位分布对不上，一律提交 `failed` + `state_failure=logits_mismatch`（可重试，预算 `rotate_retries`），不要用 `skipped` 掩盖：`skipped` 的语义是"这一步不需要做"，`cosine_below_threshold` 只留给"经减层对照实验确认该模型的旋转在 bf16 下整体漂移、本次决定不做"的情形，并且必须在 `rotate_verify.json` 里写下实测 `cosine_similarity` 与对照实验记录。

`model_type` 一律填插件 entry point 名（如 `GLM-4.7-Flash`），不是 `config.json` 里的 `model_type`。

## 失败码

| 码 | 什么时候写 |
|---|---|
| `capture_failed` | 采集没跑成：rotate processor 配置缺失或取值非法（`spec.process` 里 rotate 条目读不出来）、processor 执行报错、采集没有产出 logits（CLI 日志没有 `captured final logits` 或 logits 目录为空），或采集期位置 / vocab / NaN 检查失败 |
| `logits_mismatch` | 两趟都跑完、形状一致且无 NaN/Inf，但末位余弦相似度 < 0.999：左右旋转漏掉消费者、块内中间张量的成对旋转漏配/错配、方向/维度错、融合切分错或 bf16 漂移未排除；可重试，用 `rotate_retries` 预算修映射/实现后重跑 |

诊断前先实际执行 rotate 算法运行并检查 logits，不能凭源码猜码。

## logits 对不上时的自查顺序

1. **消费者是否完整**：残差流上的每个 norm 是否覆盖了全部消费者——融合 QKV 的每个分区、dense MLP 的 `gate`/`up`、MoE 的 router + 全部 routed expert + shared expert（含 `shared_expert_gate`）、embedding 与 `lm_head`。
2. **左右方向**：`W (out,in)` 的输入维乘 right、输出维乘 left；成对的 block 必须满足 `A R` 与 `R^T B` 同时成立，缺一侧 logits 会整体偏。
3. **融合切分**：融合 QKV/KV 的旋转矩阵必须按真实通道切片构造，切片维度之和等于融合维度。
4. **MTP/辅助 decoder**：路径前缀独立、不得复用主 decoder 的层号。
5. `rotation_map.json` 展开后每一层的 `left`/`right` 必须成对出现；`shared_expert_gate` 被漏掉时 MoE 路由会改变，症状是余弦明显掉但 dense 部分正常。
6. **块内中间张量的成对旋转**：低秩中间（`q_a/q_b`、`kv_a/kv_b`）、v head 等可成对旋转的分区是否已 `left`/`right` 成对且覆盖全部 consumer；RoPE/非线性子块是否用 `eye` 或 `excluded` 且给出理由。
