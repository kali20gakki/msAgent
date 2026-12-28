# 适配子 flow 注册记录（草稿）

## 适用性五问

| # | 问题 | 得分 | 理由 |
|---|---|---|---|
| A1 | 跨命令/会话记住做到哪 | 1 | 适配/验证小时级 |
| A2 | 多条合法路径需选 | 1 | 跳过/复用/重试 |
| A3 | 硬验收 | 1 | 每阶段 verify |
| A4 | 失败重试/恢复 | 1 | 每阶段 3 次 |
| A5 | 审计候选/证据 | 1 | adapt_plan + 证据 |
| | **合计** | **5** | 独立子 flow |

## 状态

| 状态 | Actor | 产出 | 终态 |
|---|---|---|---|
| `REUSE` | Agent | `adapt_plan.json`（reused/required/skipped） | 否 |
| `BASE` | Agent | `base_verify.json`、adapter 文件 | 否 |
| `CALIB` | Agent | `calib_verify.json`、forward 证据 | 否 |
| `SMOOTH` | Agent | `smooth_verify.json`、logits/patch | 否 |
| `ROTATE` | Agent | `rotate_verify.json`、structure_effective | 否 |
| `EP` | Agent | `ep_verify.json`、`[EP_CHECK]` | 否 |
| `DONE` | — | `adapt_result.json` | `outcome=pass` |
| `FAILED` | — | `failure_code` | `outcome=fail` |

## 转移表

| From → To | 边 | 门禁 | max_takes |
|---|---|---|---:|
| `REUSE → DONE` | `reuse_done` | `reuse_ok`：全部算法已复用，指纹匹配 | 1 |
| `REUSE → BASE` | `needs_base` | `needs_base`：有未复用算法/adapter 缺失 | 1 |
| `BASE → CALIB` | `base_ok_calib` | `base_ok && needs_calibration` | 1 |
| `BASE → SMOOTH` | `base_ok_smooth` | `base_ok && !needs_calibration` | 1 |
| `BASE → BASE` | `base_retry` | `base_fail` 且可重试 | 3 |
| `BASE → FAILED` | `base_fail` | 不可恢复/预算耗尽 | 1 |
| `CALIB → SMOOTH` | `calib_ok` | `calib_ok` | 1 |
| `CALIB → SMOOTH` | `calib_skip` | `skip_reason=data_free` | 1 |
| `CALIB → CALIB` | `calib_retry` | 可重试 | 3 |
| `CALIB → FAILED` | `calib_fail` | 不可恢复/预算耗尽 | 1 |
| `SMOOTH → ROTATE` | `smooth_ok` | `smooth_ok` | 1 |
| `SMOOTH → ROTATE` | `smooth_skip` | practice 无平滑算法 | 1 |
| `SMOOTH → SMOOTH` | `smooth_retry` | 可重试 | 3 |
| `SMOOTH → FAILED` | `smooth_fail` | 不可恢复/预算耗尽 | 1 |
| `ROTATE → EP` | `rotate_ok` | `rotate_ok` | 1 |
| `ROTATE → EP` | `rotate_skip` | practice 无旋转算法 | 1 |
| `ROTATE → ROTATE` | `rotate_retry` | 可重试 | 3 |
| `ROTATE → FAILED` | `rotate_fail` | 不可恢复/预算耗尽 | 1 |
| `EP → DONE` | `ep_ok` | `ep_ok` | 1 |
| `EP → DONE` | `ep_skip` | 非 MoE 或单卡 | 1 |
| `EP → EP` | `ep_retry` | 可重试 | 3 |
| `EP → FAILED` | `ep_fail` | 不可恢复/预算耗尽 | 1 |

每个多出边状态 `routing.kind=script`；同一状态的 `ok/skip/fail` 门禁互斥。阶段顺序固定 `BASE → CALIB → SMOOTH → ROTATE → EP → DONE`；不需要的阶段用 skip 边穿过。

## 跳过规则

- `REUSE`：全部算法已缓存且模型/算法/adapter/接口/校准指纹匹配 → `DONE`。
- `CALIB`：`needs_calibration=false`（数据无关量化/转换）→ `calib_skip`。
- `SMOOTH`：practice.process 无平滑算法 → `smooth_skip`。
- `ROTATE`：practice.process 无旋转算法 → `rotate_skip`。
- `EP`：非 MoE 或单卡 → `ep_skip`。
- 未知算法不跳过：走对应阶段，失败回父 `ADAPT → STRATEGY`。

## 门禁输入

- `REUSE`：模型/算法/adapter/接口/校准指纹、缓存证据。
- `BASE`：adapter 文件、import 日志、注册表、`model_type`。
- `CALIB`：calib 数据指纹、forward shape/finite、KV 日志。
- `SMOOTH`/`ROTATE`：前后 logits `.npy`、patch diff、revert 记录。
- `EP`：`[EP_CHECK]` 日志、device map、专家覆盖。

## 上限

- 每阶段自环 3 次；
- 父 `ADAPT → ADAPT` 5 次；
- 算法不支持由父 flow 走 `ADAPT → STRATEGY` 2 次；
- 所有 `max_takes` 是生命周期计数；耗尽只能 FAILED/新 run。

## 状态

草稿：转移表已明确；`graph.json`、gates、cases 尚未落。子 flow 后续通过 `agfsm --flow-root model-adaptation/flow` 单独跑，父 flow 只收 `adapt_result`/证据。
