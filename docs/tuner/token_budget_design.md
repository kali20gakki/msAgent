# Token 预算

run 级 token 预算：用户启动时设上限，编排器实时计量消耗（follow 看板、pane、world_checks），超限时停出超限的 agent 并把 run 置为 BLOCKED 停泊，改预算后续跑。

## 1. 配置

CLI：`tuner run --token-budget 500000`，支持 `k`/`m` 单位（`30k`＝30,000、`2M`＝2,000,000）；`tuner resume` 用同一旗标修订预算。

YAML：`e2e_config.yaml` 顶层 `token_budget.total_tokens`，写法同 CLI；段为 null 表示显式不设。CLI 覆盖 YAML。

resolver 把合并结果写进 `resolved.json` 并记录 `value_source`。

计量口径 `token_budget.metric`：

- `total`（缺省）：input＋output＋thinking＋cache 写入＋cache 读，全字段原样计数；
- `io`：不计 cache 读，显式配置才生效。

账面各分量始终照记，预算线按口径取数。

## 2. 预算账

`state/token-budget.json`，`token_budget.py` 读写：

- 写者只有一个：run/resume 的编排器进程。run 启动时写一次；盘上已有账时沿用原值（resume 语义，与时间预算一致）；
- 修订只对停泊态开放（`budget_exhausted`/`stopped`/`paused`/`blocked`/`crashed`/`stalled`/`tick_limit`/`closed`）。修订在 `amendments` 链上追加一条（时间、操作者、旧值、新值），`effective_tokens` 更新为新值；活驱动在场时拒绝修订；
- 不设预算时不落文件，计量照常运行。

## 3. 计量

`token_meter.py` 读 SDK 落盘的 invocation trace（`agent-sdk/invocations/<sha256(invocation_id)[:24]>/events.jsonl`）。trace 由编排器侧的适配层写，agent 的授权写面是工作区，写不到该目录。

三个分项：

- input：`AssistantMessage` 行的 `usage.input_tokens`，单次调用增量。同一响应的流式 chunk 行共享 `message_id`，按消息去重；
- thinking：`SystemMessage(subtype=thinking_tokens)` 通知的 `estimated_tokens`，消息内累计，收口取末值；
- output：`usage.output_tokens` 有值时直接用（该值已含 thinking，不再加估算）；恒为 0 的链路按 `text_chars ÷ output_chars_per_token`（缺省 2.6）估算，出现真值时滚动修正比率。

账面用 `accounting_scope` 标注 output 是真值（`output_exact`）还是估算（`output_estimated`）。

补充规则：

- 真值补账：`ResultMessage` 的 `model_usage` 是 session 累计值。逐消息 usage 全零的链路按差额补账（报出值减已计值，只补缺口）；逐消息本来准的链路差额约为零。被中断或被杀的 invocation 没有终局真值，用逐消息累计值；
- 下界外推：逐消息 input/cache 全零的会话，会话尾才有真值。会话进行中按每轮 input 至少为当时的上下文规模来估计消耗：上下文规模 ≈ 内容字符（工具结果加 assistant 文本）÷ 3.5 加 thinking 估算；外推值 ≈ 轮数 × 当前上下文 ÷ 2。真值落地后该会话不再外推；
- 停牌对账：停牌标记落盘时记录当时的判定值（`spent_tokens_at_stop`）。真值到达后与之比对，误差率记入 `reconcile` 面。

运行规则：

- fail-open：trace 读不到或解析失败时记 `meter_error`，展示面标注计量失明，停牌判定不点火；
- 增量读：每个 trace 文件的读取 offset 存在账面里，只追新增行。同一消息的 chunk 可能跨刷新边界，在飞消息的状态存在 `files[].msg` 里；
- 按 session 聚合：复用同一 `session_id` 的会话累计不重复；
- 角色归属：域 agent 的目录名从 `spawn.json` 加 `handoff_brief.json` 推导（`brief_id:reap_mark` 的 sha256 前 24 位）；基线 agent 没有 spawn 记账，读 invocations 根下的 `<digest>.invocation.json` 握手件；native 子代理目录扫入总量，不计入 per_role。

## 4. 账面

`state/token-usage.json`（时间戳均为 ISO 8601 字符串）：

- `sessions`：每会话分项（turns、input、cache 读写、`output_reported_tokens` 网关真值、`output_estimated_tokens` 字符折算估算、`thinking_estimated_tokens` CLI 估算、context_chars）；
- `files`：各 trace 文件的 offset 与在飞消息；
- `calibration`：output 字符比率的当前值与样本数；
- `budget`：effective、spent、remaining、exhausted、lower_bound_spent_tokens、metric；
- `per_role`：按 slot 的消耗分项；
- `accounting_scope`、`reconcile`、`meter_error`、`inflight_tokens`、`extrapolation`、`final_usage`（报出真值合计与 meter 合计并列）。

在飞消息的已知量计入 spent：每次刷新从 `files[].msg` 现算，不落账；后续 chunk 到达时替换该值，消息收口后转入正式账。

## 5. 停牌

判定在编排器每 tick，两个信号任一触发即停：

- 真值信号：`spent_tokens`（含补账与在飞值）≥ 生效额；
- 下界信号：`lower_bound_spent_tokens` ≥ 生效额。只在逐消息全零的链路激活。

停出的梯次：

1. 编排器向超限 invocation 的工作区写 `token_stop.json`（按 `reap_mark` 锚定；已存在不重写）；
2. entry 侧后台线程每 2.5s 轮询该标记，见到后调 SDK `interrupt()`（控制通道，Windows 可用），SDK 按既有收尾链退出；
3. 标记落下 60 秒（`TOKEN_STOP_GRACE_S`）后进程仍在的，交给 `kernel_stop` 收队梯。

配套：

- 拒发闸：预算耗尽后 spawn 拒绝发车，防止停牌-重发-再停牌循环；
- 停泊：域机与控制机的 token 门判 BLOCKED。与时间预算门同时触发时 BLOCKED 优先：时间预算收口是终局，token 停泊等修订后可续；
- 豁免：停牌死亡的记录走人工停同款豁免（不占发车预算、熔断过滤），`stopped-by.json` 的 source 为 `token_budget`。

## 6. 续跑

`tuner resume <run_dir> --token-budget 50M`：校验停泊态，追加 amendment，`effective_tokens` 更新，走既有 resume 驱动链。剩余 = 新预算 − 已耗。拒发闸读 `effective_tokens`，修订后自动解除。改小预算合法：remaining 为负时首个 tick 即停。

## 7. 展示

- follow 看板：token 预算行加 per_role 分项；
- pane：bridge watcher 读 `token-usage.json`，内容变化时整档 emit `token_budget` 行；view 在冻结头画一行进度加 per_role；
- world_checks：查6 记录 token 面（spent/effective/remaining/exhausted/scope/meter_error），每 tick 顺带刷新计量；
- 基线阶段：基线 agent 在一个 tick 内跑完，配 5s 心跳刷计量。

口径标注只进账面 JSON 的 `accounting_scope` 字段，不进界面文字；计量失明时界面显示原因。无账面时不显示：老 run 与未设预算的 run 三处展示不变。

## 8. 与既有机制的关系

- plan 冻结：只管轮次/时间维度。token 账是独立文件，修订不动 `budget-plan.json`；
- 预算停进程：既有立场是轮次/时间预算不杀进程，token 是唯一例外，理由是 token 超限的消耗不可追回。停牌有宽限窗，硬杀是最后手段；
- 停泊不清场：停牌只停超限的那一个 invocation，其他 role 的子进程不动；
- 平台差异：中断走 SDK 控制通道，Windows 也有优雅形态；硬梯在 Windows 上无优雅形态（`taskkill /T /F`），如实记录。

## 9. 已知边界

- 逐消息全零的网关：会话内 input 不可见，中段停牌靠下界外推。`CONTENT_CHARS_PER_TOKEN=3.5` 是该链路的标定值，跨链路由停牌对账校准；真值信号停牌在会话尾；
- 停牌重试会改写 spawn/brief 产物摘要，续跑需 `--unblock` 加 `--accept-artifact`。停牌侧产物改写走登记豁免是待做项；
- output 估算按固定字符比，文本语种或形态变化时有误差，靠真值出现即校准缓解。预算不等于计费承诺；
- 网关 usage 上报有差异（有的逐消息全零、有的不报 output），meter 按带内可见即计处理，不做网关特判；
- 多机形态未覆盖。
