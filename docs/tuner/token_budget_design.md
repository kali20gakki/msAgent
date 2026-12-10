# Token 预算：配置、实时计量、超限停牌与改预算续跑

run 级第三预算维度 `token_budget`，与轮次/时间预算并存且相互独立。用户启动时设本次 run 的 token 消耗上限；编排器实时计量消耗（follow 看板 / pane / world_checks 三处展示）；超限时把超限的 agent 优雅停出、run 停泊；停泊后可修订预算续跑。

## 1. 配置

三个输入口，与 `time_budget` 同构：

- CLI：`tuner run --token-budget 500000`（支持 `k`/`m` 单位后缀，不区分大小写：`30k`＝30,000、`2M`＝2,000,000）；resume 子命令同款旗标用于修订；
- YAML：`e2e_config.yaml` 顶层 `token_budget.total_tokens`（正整数或同款单位写法；段写成 null＝显式不设）；CLI 覆盖 YAML；
- resolver：`resolve_e2e_config.py` 把合并结果写进 `resolved.json` 并记 `value_source`。

计量口径 `token_budget.metric`（缺省 `total`）：

- `total`：input＋output＋thinking＋cache 写入＋cache 读，全字段原样计数、无折算——「消耗了多少 token」就是字面意义的全部流量；
- `io`：不计 cache 读（约束新工作量的视角），显式配置才生效。

账面各分量始终照记，预算线按口径取数。

## 2. 预算账（`token_budget.py`）

`state/token-budget.json`——与轮次/时间的冻结计划刻意分离的可变账：

- 单一写者：run/resume 的编排器进程独占写。run 启动时写一次；盘上已有账时幂等沿用（resume 沿用原预算，与时间预算同语义）；
- 修订：只在 run 停泊态开放（`budget_exhausted`/`stopped`/`paused`/`blocked`/`crashed`/`stalled`/`tick_limit`/`closed`）；`amendments` 追加链式记账（谁/何时/旧值/新值），`effective_tokens` 即刻翻新；活驱动在场时修订被拒（防双写账面）；
- 不设预算＝不落文件，计量照跑（消耗统计与预算正交）。

## 3. 计量口径（`token_meter.py`）

计量器在编排器侧读 SDK 落盘的 invocation trace（`agent-sdk/invocations/<sha256(invocation_id)[:24]>/events.jsonl`），agent 授权写面是工作区、写不到该目录——无法谎报。三件套分项：

- **input**：`AssistantMessage` 行 `usage.input_tokens`，单次 API 调用增量；同一响应的流式 chunk 行共享 `message_id`，按消息去重取一份；
- **thinking**：`SystemMessage(subtype=thinking_tokens)` 通知的 `estimated_tokens`，消息内累计、收口取末值；
- **output**：`usage.output_tokens` 通道真值优先（真值链路上已含 thinking，不再加估算防双算）；恒 0 的链路按 `text_chars ÷ output_chars_per_token`（缺省 2.6）估算，真值出现时滚动校准比率（跨链路自愈，不靠人工调参）。

账面按 `accounting_scope`（`output_exact` / `output_estimated`）如实标注；展示面不把估算冒充真值。

补充规则：

- **真值补账**：`ResultMessage` 的 `model_usage` 是 session 累计真总账；逐消息 usage 全零的链路按差额式补账（报出 − 已计，只补缺口；逐消息本来就准的链路差额≈0，不双算）。被中断/被杀的 invocation 没有终局真值，以逐消息自累计为准；
- **下界外推**：零逐消息链路（input/cache 真值全零）会话尾才有真值，会话中段靠外推提前停牌——每轮 input ≥ 当时上下文规模（逐轮全量重读是下界）；上下文规模 ≈ 内容字符（工具结果＋assistant 文本）÷ `CONTENT_CHARS_PER_TOKEN`（3.5）＋ thinking 估算；外推 ≈ 轮数 × 当前上下文 / 2（梯形近似）。真值落地后该会话外推缺席（判定吃真值，不引入估计误差）；
- **停牌对账**：停牌标记落盘时定格判定值快照（`spent_at_stop`），真值到达后与快照比对误差率（`reconcile` 面）——不与继续变化的账面比。

纪律：

- **fail-open**：trace 读不到/解析失败只记 `meter_error`（展示面如实标注「计量失明」），不抛、不拦、停牌不点火——探针故障≠世界故障，宁可不杀，不可错杀；
- **增量读**：offset 游标持久化在账面自身，只追增量不全量重扫（thinking 通知洪流使 events.jsonl 一次 run 可达 11 万行）；在飞消息状态持久化在 `files[].msg`，跨刷新边界不断链、不重计；
- **续跑不双算**：复用同一 `session_id` 的会话按 session 幂等累计；
- **角色归属**：父调用从盘上事实推导（`invocation_id = brief_id:reap_mark`，目录名同 `trace.py` 的 sha256[:24] 式）；基线 agent 无 spawn 记账，读 invocations 根下的 `<digest>.invocation.json` 握手件（不进 trace 目录——trace 目录以 mkdir 独创，抢先建目录会让部署崩）；native 子代理目录扫盘归入总量（per_role 只认可推导出的父调用）。

## 4. 账面（`state/token-usage.json`）

`version` / `updated_epoch` / `sessions`（每 session 分项：turns、input、cache 两分、output 真值与估算、thinking、context_chars）/ `files`（offset 游标与在飞消息）/ `calibration` / `budget`（effective、spent、remaining、exhausted、lower_bound_spent_tokens、metric）/ `per_role` / `accounting_scope` / `reconcile` / `meter_error` / `inflight_tokens` / `extrapolation` / `final_usage`（reported 真值合计与 meter 口径合计并排）。

在飞消息的已知量以临时派生值计入 spent：每次刷新从 `files[].msg` 现算、不落账，后续 chunk 到达只是替换该派生值——单条长消息生成期间账面也是活的，收口后自然进正式账。

## 5. 超限停牌

判定挂编排器每 tick，双信号任一破线即点火：

- **真值信号**：`spent_tokens`（活账，含真值补账与在飞派生值）≥ 生效额；
- **下界信号**（仅零逐消息链路激活）：`lower_bound_spent_tokens` ≥ 生效额——宁早停（误杀可豁免重发），不放烧（不可追回）。

梯次：

1. **停牌标记**：编排器向超限 invocation 的工作区落 `token_stop.json`（reap_mark 锚定，幂等不重写，重试换号后旧标记不冒充）；
2. **看门狗中断**：entry 侧后台线程轮询标记（2.5s），见到即调 SDK `interrupt()`（控制通道，平台一致），收流按 `terminal_reason=aborted_streaming` 中断签名走既有 finally 链收尾；
3. **硬梯背书**：标记落下后 agent 在宽限窗（`TOKEN_STOP_GRACE_S` 60s）内没退出，交既有 `kernel_stop` 收队梯；窗内退出的绝不升级。

配套：

- **拒发闸**：预算耗尽时 spawn 不再发新车（停牌豁免≠无限重试，掐断停牌-重发-再停牌循环）；
- **停泊**：域机与控制机的 token 门判 BLOCKED 停泊而非 CLOSE 收口——时间预算的「墙到了收口」是终局，token 预算的「烧穿了等修订」是停泊（等人工动作后继续）；两门同开时 BLOCKED 优先于 CLOSE；
- **豁免**：停牌死按人工停同款豁免（不占发车预算、熔断过滤），`stopped-by.json` source=token_budget；
- **失效面**：计量失明时不点火；老 run 的 token 键缺席时门 inert。

## 6. 改预算续跑

```bash
tuner resume <run_dir> --token-budget 50M
```

- 校验停泊态 → append amendment → `effective_tokens` 翻新 → 走既有 resume 驱动链（席位锁、spawn/collect 崩溃恢复、budget rebuild 全部复用）；
- 剩余 = 新预算 − 已耗（meter 账续跑自然继续累计，按 session 幂等不双算）；
- 拒发闸读 `effective_tokens`——修订落地后自动解除；改小预算同样合法（remaining 为负即首个 tick 停牌）。

## 7. 展示

- **follow 看板**：`progress_lines` 后接 token 预算行（「Token 预算 已耗 41.2万/80万（51%）」）＋ per_role 分项；
- **pane**：bridge watcher 读 `token-usage.json`、整档去重、emit `token_budget` 协议行；view 冻结头行画 Token 进度（含 per_role）；
- **world_checks**：查6 token 面（spent/effective/remaining/exhausted/scope/meter_error），每 tick 顺带跑一次计量增量刷新；
- **基线阶段**：基线 agent 在一个 tick 内 await 到底，配 5s 伴飞心跳刷计量（fail-soft），BASELINE 阶段消耗也实时可见。

口径标注只留账面 JSON 的 `accounting_scope` 字段，不上界面文字；计量失明时界面如实标注。无账面＝无行：老 run、未启用预算的 run 三处展示零打扰。

## 8. 与既有不变式的关系

- **plan 冻结**：token 账是独立控制面文件，修订即 append 链式记账；`budget-plan.json` 一字不动，冻结纪律只管辖轮次/时间维度；
- **「workflow 不因预算发 TERM/KILL」**：token 维度是唯一破例——时间超限的代价是等待（可追回），token 超限的代价是持续烧钱（不可追回）；停牌梯有宽限窗，杀是最后手段；时间/轮次维度的观察面立场原样保留；
- **停泊不清场**：停牌只收超限的那一个 invocation（reap_mark 锚定），其他 role 子进程一律不动；
- **防谎报**：trace 由编排器侧的 SDK 适配层写，与 round validator「从盘上证据重算」同纪律；
- **平台不对称**：中断走 SDK 控制通道（Windows 也有优雅形态）；硬梯照旧不对称，如实记录。

## 9. 已知边界

- 零逐消息网关：会话内 input 不可见，中段停牌靠下界外推（`CONTENT_CHARS_PER_TOKEN=3.5` 是内容混合形态的标定值，跨链路由停牌对账面校准）；真值信号停牌在会话尾；
- 停牌重试会改写 spawn/brief 产物摘要，续跑需 `--unblock` + `--accept-artifact`（停牌侧产物改写走登记豁免是待做项）；
- output 估算按固定字符比，文本语种/形态变化时有误差，靠真值出现即校准缓解；预算≠计费承诺，展示面不宣称对账到分；
- 网关 usage 上报保真度存在常态差异（有的逐消息全零、有的不转述 output），meter 一律按「带内可见即计＋如实标 scope」处理，不做网关特判；
- 多机形态未覆盖（域 agent 在远端机器时 trace 落盘位置取决于 run_dir 挂载）。
