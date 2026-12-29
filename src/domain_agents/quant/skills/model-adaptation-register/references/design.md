# 流程设计

这套模型适配子流程由哪些状态组成、每个状态靠什么判定能不能往下走、判完往哪里去。
表里英文是注册物里的 id（可直接搜代码），中文是这个 id 代表的意思。
改流程前先读本文；改造步骤与改完验证见 `extend.md`。

子流程的 flow id 是 `model_adaptation`，可以独立起 run（`init` 时给 `model_type` / `model_path` / `practice_path`），
也被主流程派来跑一轮；两种入口跑的是同一张图，区别只在于 context 里多带了几个从父流程透下来的事实。

## 状态

| 状态 | 谁执行 | 这一步要得到什么 |
|---|---|---|
| `REUSE` | agent | 复用结论：六个 stage 各自跑、复用还是跳过，写成 `adapt_plan.json` |
| `BASE` | agent | 专属 adapter 能被工厂建出来：`model_type` 命中注册表，拿到的是这个模型自己的类，不是 `default` 兜底 |
| `CALIB` | agent | 全回退量化跑通，且导出件的权重键与原模型严格一致（做了改动要能被量化证明等价） |
| `UNPACK` | agent | packed 3D 专家权重拆成 2D，且每层专家数与原始打包张量一致 |
| `SMOOTH` | agent | smooth 接口真实现，平滑前后 logits 余弦 > 0.99 |
| `ROTATE` | agent | rotate 接口真实现，旋转前后末位 logits 余弦 ≥ 0.999 |
| `EP` | agent | EP 检查 1-6 全 PASS，单卡与多卡 logits 一致 |
| `SUMMARY` | agent | 给人回收的交付件：`adapt_result.json` 与证据清单 |
| `DONE` / `FAILED` | — | 终态：`outcome=pass` / `outcome=fail`（交付件已在 `SUMMARY` 写出） |
| `UNEXPECTED` | — | 兜底终态（引擎侧，不在 `graph.json` 里）：某个状态所有出边门禁都不通过时落到这里 |

## 状态流转

| 当前状态 | 边 | 什么条件下走这条 | 去哪 | 判据 |
|---|---|---|---|---|
| `REUSE` | `reuse_done` | 六个 stage 全部不需要执行 | `SUMMARY` | `reuse_route.py` `mode=reuse_all`：`adapt_plan.json` 的 stages 六格齐全、`action ∈ {run,reuse,skip}`、reuse/skip 带 `reason`、三个数组与 stages 对得上，且 `required` 为空 |
| `REUSE` | `needs_base` | 至少一个 stage 要执行 | `BASE` | 同一个脚本 `mode=needs_base`：plan 合法且 `required` 非空 |
| `BASE` | `base_ok` | 拿到专属 adapter | `CALIB` | `base_route.py`：`status=ok`；`model_type` 命中注册表，且实例不来自 `msmodelslim.model.default` |
| `BASE` | `base_retry` | 可重试的失败 | `BASE` | `check.py` `mode=retry`：`status=failed`、预算 `base_retries` 有余额（`max_takes: 3`） |
| `BASE` | `base_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure`：任意 `state_failure`（`max_takes: 1`） |
| `CALIB` | `calib_ok` | 全回退量化跑通且导出件包含原模型全部 `.weight` 键 | `UNPACK` | `calib_route.py`：`status=ok`；`fallback_quant_exit_code=0`；原模型所有以 `.weight` 结尾的键（豁免 `mtp.*`）都在导出件中；不比对数值 |
| `CALIB` | `calib_skip` | 这一轮不需要重新校准 | `UNPACK` | `calib_route.py` `mode=skip`：`status=skipped` 且（`apiversion=modelslim_convert`，或适配器已实现 `PipelineInterface` 且 `CALIB` 在 `adapt_plan.reused` 里） |
| `CALIB` | `calib_retry` | 可重试的失败 | `CALIB` | `check.py` `mode=retry`：预算 `calib_retries` 有余额（`max_takes: 4`） |
| `CALIB` | `calib_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure` |
| `UNPACK` | `unpack_ok` | 拆包完成且专家数与原始一致 | `SMOOTH` | `unpack_route.py`：加载后无 3D 张量；原始 packed 的每一层都出现在拆包结果里；每层专家数等于原始打包张量的专家数；`gate/up/down` 三个投影齐全 |
| `UNPACK` | `unpack_skip` | 模型本来就没有 packed 专家权重 | `SMOOTH` | `unpack_route.py` `mode=skip`：`status=skipped` 且 `original_shapes` 里 `orig_packed_layers=0` |
| `UNPACK` | `unpack_retry` | 可重试的失败 | `UNPACK` | `check.py` `mode=retry`：预算 `unpack_retries` 有余额（`max_takes: 3`） |
| `UNPACK` | `unpack_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure` |
| `SMOOTH` | `smooth_ok` | 平滑生效且未破坏数值 | `ROTATE` | `smooth_route.py`：适配器实现 5 个 smooth 接口之一；`cosine(float_logits, smooth_logits) > 0.99` |
| `SMOOTH` | `smooth_skip` | 不需要平滑，或平滑对模型有害 | `ROTATE` | `smooth_route.py` `mode=skip`：practice 无 smooth 家族算法；或 `cosine < 0.99` 且 `skip_reason=cosine_below_threshold` |
| `SMOOTH` | `smooth_retry` | 可重试的失败 | `SMOOTH` | `check.py` `mode=retry`：预算 `smooth_retries` 有余额（`max_takes: 3`） |
| `SMOOTH` | `smooth_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure` |
| `ROTATE` | `rotate_ok` | 旋转生效且未破坏数值 | `EP` | `rotate_route.py`：适配器实现 4 个 rotate 接口之一；`cosine(float_logits, rotate_logits) >= 0.999` |
| `ROTATE` | `rotate_skip` | 不需要旋转，或旋转对模型有害 | `EP` | `rotate_route.py` `mode=skip`：practice 无 rotate 家族算法；或 `cosine < 0.999` 且 `skip_reason=cosine_below_threshold` |
| `ROTATE` | `rotate_retry` | 可重试的失败 | `ROTATE` | `check.py` `mode=retry`：预算 `rotate_retries` 有余额（`max_takes: 3`） |
| `ROTATE` | `rotate_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure` |
| `EP` | `ep_ok` | EP 单卡与多卡数值一致 | `SUMMARY` | `ep_route.py`：单卡量化 logits 与多卡 EP 量化 logits 的 `cosine >= 0.999` 且幅度偏差 `<= 1e-3`（不复验 EP_CHECK 结构日志） |
| `EP` | `ep_skip` | 这张模型不需要 EP | `SUMMARY` | `ep_route.py` `mode=skip`：非 MoE（`config.json` 无 routed experts）或按单卡判（未给 `device_indices`，或只给了一张卡） |
| `EP` | `ep_retry` | 可重试的失败 | `EP` | `check.py` `mode=retry`：预算 `ep_retries` 有余额（`max_takes: 3`） |
| `EP` | `ep_fail` | 重试用尽或不可恢复 | `FAILED` | `check.py` `mode=failure` |
| `SUMMARY` | `summary_pass` | 交付件齐、自洽、证据哈希对得上 | `DONE` | `summary_route.py`：`adapt_result.json` 存在且 `status=ok`；stages 七格且每格 `status ∈ {ok,skipped,reused}`；`adapter.key/source/code_path/registered`；`evidence` 每项文件存在且 sha256 相符 |
| `SUMMARY` | `summary_retry` | 交付件没写成 | `SUMMARY` | `check.py` `mode=retry`：预算 `summary_retries` 有余额（`max_takes: 2`） |
| `SUMMARY` | `summary_fail` | 证据缺失/对不上或重试用尽 | `FAILED` | `check.py` `mode=failure` |

边上的 `max_takes` 是整条 run 的硬上限，不是重试预算；预算在 `budgets` 里，靠边的 `on_take` 扣减。
`FAILED` 是子流程自己的终态：失败原因写进 `state_failure`，父流程按 `adapt_result` 缺失来处理（回到 `STRATEGY` 换配置）。

**判定权在本文件与 `src/gates/`，不在执行文档。** 执行文档（`skills/model-adaptation/**`）描述的是“这一步要做成什么样才算正确完成”，那是任务要求，供 agent 自己对照；
本表描述的是“机器凭什么判这条边成立”，两者可能写出同一个阈值，但职责不同：前者给动作定标准，后者在 agent 之外独立复算一遍，
防止偷懒或误判。执行文档不引用本表、不引用 `src/gates/` 路径，agent 也不该去读门禁脚本来反推判据；改判据只改 `src/gates/` 与本文件。

## 路由

一个状态有多条出边同时通过时，`routing/route.py` 按下面的顺序取第一条：

| 状态 | 顺序（英文 id（中文）） |
|---|---|
| `REUSE` | `reuse_done`（全复用） > `needs_base`（要适配） |
| `BASE` | `base_ok`（通过） > `base_retry`（重试） > `base_fail`（失败） |
| `CALIB` | `calib_ok`（通过） > `calib_skip`（跳过） > `calib_retry`（重试） > `calib_fail`（失败） |
| `UNPACK` | `unpack_ok`（通过） > `unpack_skip`（跳过） > `unpack_retry`（重试） > `unpack_fail`（失败） |
| `SMOOTH` | `smooth_ok`（通过） > `smooth_skip`（跳过） > `smooth_retry`（重试） > `smooth_fail`（失败） |
| `ROTATE` | `rotate_ok`（通过） > `rotate_skip`（跳过） > `rotate_retry`（重试） > `rotate_fail`（失败） |
| `EP` | `ep_ok`（通过） > `ep_skip`（跳过） > `ep_retry`（重试） > `ep_fail`（失败） |
| `SUMMARY` | `summary_pass`（通过） > `summary_retry`（重试） > `summary_fail`（失败） |

`DONE` / `FAILED` 没有出边，不走路由。跳过与失败都走门禁判出来的边，agent 只提供事实，不选边。

## 门禁判据

| 门禁 | 脚本 | 具体判什么 |
|---|---|---|
| `reuse_done` | `src/gates/reuse_route.py` | `adapt_plan.json` 形状合法（六 stage、`action` 三值、reuse/skip 带 `reason`、三个数组一致）；`required == []` |
| `needs_base` | `src/gates/reuse_route.py` | 同上，`required != []` |
| `base_ok` | `src/gates/base_route.py` | `observation.status=ok`；`model_type`/`model_path` 非空；`probe_caps` 报 `registered=true`、`default_fallback=false`，且 adapter 模块不是 `msmodelslim.model.default*` |
| `calib_ok` | `src/gates/calib_route.py` | `status=ok`；`fallback_quant_exit_code=0`；原模型所有 `.weight` 键（豁免 `mtp.*`）都在导出件中；不比对数值/非 `.weight` 键/额外键 |
| `calib_skip` | `src/gates/calib_route.py` | `status=skipped`；且 `apiversion=modelslim_convert`，或「适配器实现 `ModelSlimPipelineInterfaceV0/V1` 且 `CALIB ∈ adapt_plan.reused`」 |
| `unpack_ok` | `src/gates/unpack_route.py` | 加载后无 `ndim>=3`；原始 packed 层全部出现在拆包结果里；每层专家数与原始打包张量一致；三个投影齐全 |
| `unpack_skip` | `src/gates/unpack_route.py` | `status=skipped`；`original_shapes.json` 里 `orig_packed_layers == 0` |
| `smooth_ok` | `src/gates/smooth_route.py` | 适配器 `isinstance` 5 个 smooth 接口之一；`cosine(float_logits, smooth_logits) > 0.99` |
| `smooth_skip` | `src/gates/smooth_route.py` | `status=skipped`；practice 的 `spec.process` 无 smooth 家族算法，或 `cosine < 0.99` 且 `skip_reason=cosine_below_threshold` |
| `rotate_ok` | `src/gates/rotate_route.py` | 适配器 `isinstance` 4 个 rotate 接口之一；`cosine(float_logits, rotate_logits) >= 0.999` |
| `rotate_skip` | `src/gates/rotate_route.py` | `status=skipped`；practice 无 rotate 家族算法，或 `cosine < 0.999` 且 `skip_reason=cosine_below_threshold` |
| `ep_ok` | `src/gates/ep_route.py` | `status=ok`；`single_logits_path` 与 `ep_logits_path` 可读；`cosine >= 0.999` 且幅度偏差 `<= 1e-3`；不解析 `ep_check.log` |
| `ep_skip` | `src/gates/ep_route.py` | `status=skipped`；非 MoE，或按单卡判（context 无 `device_indices`，或其中只有一个索引） |
| `summary_pass` | `src/gates/summary_route.py` | `adapt_result.json` 存在、`status=ok`；`stages` 七格且取值合法；`adapter` 四字段齐（`source ∈ {builtin,added}`、`registered=true`）；`evidence` 文件存在且 sha256 相符 |
| `*_retry`（六个 stage + `summary`） | `src/gates/check.py` | `observation.status=failed`，且该 stage 的预算（`budget_key`）仍有余额 |
| `*_fail`（六个 stage + `summary`） | `src/gates/check.py` | `observation.status=failed`，`state_failures` 为空数组 = 任意失败码都算 |

`check.py` 是共用实现：`mode=retry` 多看一眼预算，`mode=failure` 只看 `state_failure` 白名单。
门禁 JSON 的字段含义（`mode` / `budget_key` / `state_failures`）见 [`../src/gates/README.md`](../src/gates/README.md)。

门禁一律读 `workdir` 下的 `<stage>_verify.json` 复算，**不信任** agent 自报的 `status`；
`BASE`/`CALIB`/`SMOOTH`/`ROTATE` 还会真的 import 适配器、建实例、比 logits。

## 上下文

`init` 时按 `graph.json` 的 `context_schema` 校验：`model_type` / `model_path` / `practice_path` /
`main_workdir` / `round` 必填，`device_type` / `device_indices` / `quant_config_sha256` 可选
（后者用于补充证据，缺了不影响判定）。`additionalProperties: true`，多给的键不报错。

| 事实 | 从哪来 | 谁在用 |
|---|---|---|
| 模型类型与路径 | `context.model_type` / `context.model_path` | `BASE` 的 `probe_caps`、各 stage 的 verify 对账 |
| 量化方案 | `context.practice_path` | `SMOOTH`/`ROTATE` 判「practice 里有没有这类算法」 |
| 显卡数 | `context.device_indices` | `EP` 判单卡跳过（只有一个元素即单卡） |
| 本轮配置摘要 | `context.quant_config_sha256` | 适配侧只做记录，不参与选边 |

模型仓根（`msmodelslim` 源码目录）不是 `context_schema` 的键：它由 `main_workdir` 推出，固定为
`{main_workdir}/msmodelslim`。与 `round` 由上下文关口置入同属一类——派生事实不进 schema，
执行侧直接按这个路径取，调用方不必也无法单独指定。

## 失败码

只写执行者控制不了的外部条件；自己能修的问题（plan 写歪、verify 字段缺、adapter 没注册上）由门禁打回，不写码。

| 状态 | 码 | 含义 |
|---|---|---|
| `BASE` | `register_missing` | `model_type` 没登记，`factory.create()` 抛 `UnsupportedError` |
| `BASE` | `class_import_failed` | adapter 模块导入失败（依赖缺失、语法错） |
| `BASE` | `model_type_mismatch` | 建出来了但 `adapter.model_type` 与 `config.json` 的 `architectures[0]` 不一致 |
| `BASE` | `config_invalid` | `config.ini` 解析失败或缺段 |
| `CALIB` | `dataset_missing` / `load_failed` / `forward_failed` / `kv_failed` / `oom` | 校准数据、加载、前向、KV cache、显存问题 |
| `CALIB` | `dequant_unsupported` / `dequant_failed` | 原生量化权重格式或证据不足、反量化/适配接入执行失败 |
| `CALIB` | `fallback_quant_failed` / `load_save_failed` / `desc_invalid` | 全回退量化退出码非 0、导出件读不出、description 缺失 |
| `UNPACK` | `unpack_not_implemented` | 逐层加载后仍有 3D 张量（拆包没生效） |
| `UNPACK` | `unpack_shape_mismatch` | 无 3D 了，但 per-expert 形状与 `original_shapes` 推出来的不符 |
| `UNPACK` | `module_replace_failed` | `SparseMoeBlockWithLinearExperts` 替换失败 |
| `UNPACK` | `load_failed` | 逐层加载本身失败（OOM、文件缺失、权重损坏） |
| `SMOOTH` | `capture_failed` / `logits_mismatch` | 采集没跑成（processor 报错、无 logits 产出、采集期检查失败）、末位分布对不上 |
| `ROTATE` | `capture_failed` / `logits_mismatch` | rotate 配置/采集失败、末位 cosine < 0.999 |
| `EP` | `ep_check_failed` / `expert_coverage_miss` / `device_mismatch` | Check 失败、专家区间不连续、多卡通信或设备数不匹配 |

码的取值与触发条件以 `../model-adaptation/states/<STATE>/SKILL.md` 的「## 失败码」为准；
注册侧只维护这张汇总表，执行侧不另存一份。

`source` 里写原始 code/type/message，供审计与人工解释，不参与路由。

## 预算

| 键 | 值 | 含义与扣在哪 |
|---|---:|---|
| `base_retries` | 3 | BASE 重来次数（`base_retry`，边 `max_takes: 3`） |
| `calib_retries` | 4 | CALIB 重来次数（`calib_retry`，边 `max_takes: 4`） |
| `unpack_retries` | 3 | UNPACK 重来次数（`unpack_retry`） |
| `smooth_retries` | 3 | SMOOTH 重来次数（`smooth_retry`） |
| `rotate_retries` | 3 | ROTATE 重来次数（`rotate_retry`） |
| `ep_retries` | 3 | EP 重来次数（`ep_retry`） |
| `summary_retries` | 2 | SUMMARY 重写次数（`summary_retry`） |

`max_takes` 是边在整条 run 上的硬上限，用尽后只能新 run；resume 不重置。

## 落地

- 父 flow 只收 `adapt_result.json`；本子流程对外就是这一份交付件，`FAILED` 时它不存在。
- `adapt_result.json` / `adapt_plan.json` / 各 `<stage>_verify.json` 的字段定义以执行侧的 `states/SUMMARY/SKILL.md`、`states/REUSE/SKILL.md` 与 `templates/` 为准，本文件不重复。
- 契约字段（`adapter{}`、`protocols`、`conversion`、`stages`）的取值规则同样在执行侧；本文件只规定“谁读它、缺了怎么判”。
