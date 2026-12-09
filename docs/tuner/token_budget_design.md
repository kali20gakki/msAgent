# Round Token 预算:实时计量、优雅退出与改预算续跑方案

状态:设计建议,尚未实施。前置事实核已于 2026-12-08 完成:存量 trace 静态标定 + 1.95.122.2 实机 P0 标定(计量层级/interrupt 语义/原生预算行为,证据档 `scripts/p0_events_195.json`,结论入 §2.1)。

需求原文:「支持用户在输入的时候,输入本次 round 的 token 预算。我们的编排器实时监控这个当前预算的消耗,能够做到在前端展示,然后以及如果预算超标之后,可以让 Agent 优雅退出,退出之后呢,也还支持用户去改这个预算,然后再续跑。」

## 1. 设计结论

新增 run 级第三预算维度 **`token_budget`**,与既有轮次/时间预算并存。四条主张:

| # | 主张 | 一句话 |
|---|---|---|
| D1 | 预算形态 | run 级总量池,用户启动时输入;配置结构与 `time_budget` 同构,但走**独立可变账**(`state/token-budget.json`),停泊后可修订——冻结纪律只保留给轮次/时间 |
| D2 | 计量 | 编排器侧计量器读 SDK invocation trace(逐消息实时落盘的 `events.jsonl`),按 `message_id` 去重、按 session 聚合——agent 无法谎报,与 round validator「从盘上证据重算」同纪律 |
| D3 | 展示 | 计量器每轮聚合落 `state/token-usage.json`;follow 看板、pane、world_checks 三层前端各按既有管道加一条预算线 |
| D4 | 执行 | 超限退出走三梯:协作预警 → 停牌(SDK `interrupt()` 中断 + 中断语义收尾)→ 硬梯背书(既有收队梯);run 停泊 `budget_exhausted`,修订后续跑零新门槛 |

与既有立场的一处**显式决裂**:`budget.py` 模块 docstring「never terminates a role」只对轮次/时间预算继续成立;token 维度是用户点名要 enforcement 的控制面——时间超限的代价是等待(可追回),token 超限的代价是持续烧钱(不可追回),故停牌梯成立。决裂范围仅限 token 维度。

## 2. 「本次 round」与 token 口径

**预算池单位 = 本次域链执行(一次 run 从发车到收口的全部域 agent 租约)**。用户 `/msagent-tuner --token-budget 500000` 表达的是「这次任务总共最多烧 50 万 token」。消耗按发生顺序滚动扣减同一池子;展示面按 role 分列各自消耗。按角色分池(`weights`/`exact_tokens`)结构上对齐 `time_budget`,留作后续扩展,不进首版。

**token 口径(实测标定)**:预算线计「四字段总和」:

```text
total_tokens = input_tokens + output_tokens + cache_creation_input_tokens + cache_read_input_tokens
```

去重与聚合规则(在真实 trace 上验证):

- 逐消息 usage 是**每轮增量**,不是累计值(实测 input 21498→6368 递减、cache_read 0→235392 增长);
- 同一轮的流式 chunk 行共享同一 `message_id`,**按 `message_id` 去重**(实测 307 行 → 128 轮);按行 `uuid` 去重会重复计数,不能用;
- session 总量 = 该 session 全部去重轮之和;一次 run 的总量 = 全部 invocation 目录(root + native 子代理)全部 session 之和;
- 展示面同时给 input/output/cache 拆分,预算线只看总和。

实测样例(超参联调真实 run):307 条 AssistantMessage 行去重为 128 轮,总账 input 147,909 + cache_read 20,418,816 + output 0 = **20.57M**。cache_read 占比 99.3% 是常态(上下文逐轮重读),这正是预算线必须写明口径的原因;计费加权口径(cache 读打折)记入开放问题。

**网关保真度告警**:该样例跑在自定义 LLM 网关上,`output_tokens` 恒 0——计量上限受后端 usage 上报保真度约束。自定义网关(如 1.95 链路)接入前必须先做口径标定(P1 验收项)。

### 2.1 P0 实测标定结论(2026-12-08,1.95.122.2 / container_xm / newapi 网关 / GLM-5.3-Flash / SDK 0.2.182)

标定工具:`scripts/probe_token_metering_p0.py`(变体阶梯 + 多轮 + interrupt + 原生预算四阶段),证据档 `scripts/p0_events_195.json`。四条硬结论:

**① 计量层级——三个带内数字,三个含义,别混用:**

| 层级 | 含义(实测) | 用途 |
|---|---|---|
| `AssistantMessage.usage` | 单次 API 调用的增量(本链路 input 有值、output 恒 0) | **实时**计量的唯一带内源 |
| `ResultMessage.usage` | 该笔 query(非 session)的聚合 | query 边界对账 |
| `ResultMessage.model_usage` | **session 累计**真总账:per-model `inputTokens/outputTokens/thinkingTokens/costUSD` | 终局精确账 + 侧调账 |

实测递进:同 session 三笔 query,A1 model_usage input 5,429 → A2 10,035 → A3 14,774(累计);而各自 ResultMessage.usage 只有本 query 的量(A3:4,739)。**interrupt 死亡的 invocation 拿不到任何带内账**(B 段 result 的 usage/model_usage 全空、cost 0)——停牌梯的 launcher 必须自己从逐消息增量累计落账,不能指望终局 ResultMessage。

**② output/thinking 的链路保真度是分模式的**:`claude -p` 直跑能报 output(19)与侧调(modelUsage 里出现 DeepSeek-V4.1-Flash 1017 一笔 50/42 token 侧调);SDK 流式路径当天 output 恒 0。**本链路实时可精确的只有 input 消耗**;output/thinking 只在部分模式下上报,预算口径按「带内可见即计」并如实显示「口径受限」。

**③ interrupt() 语义定型**:in-flight 中断 → 流干净收口为 ResultMessage `subtype=error_during_execution`、`terminal_reason=aborted_streaming`、is_error、result None;SDK 收流不抛异常。launcher 识别 `aborted_streaming` 即走中断收尾(自落账 + partial 外壳)。**中断后 session 可 resume**:同 session_id 新客户端续话成功(subtype success),但模型会延续中断前的任务上下文——续跑提示必须显式重定向,或走既有 checkpoint 重入(默认)。

**④ CLI 原生 `max_budget_usd` 在本链路可用**:`max_budget_usd=1e-6` → 干净收口 `subtype=error_max_budget_usd`、`terminal_reason=budget_exhausted`、is_error、带部分 model_usage。CLI 按 GLM-5.3-Flash ≈ $4/M input 计价(costBasis=unknown 也有默认表)。token 预算的美元换算在未知模型上不可靠,但该机制可作为**额外背书**或未来 USD 口径预算的原生路径。

工程纪律一则(标定过程自身踩的坑,记下来防 P1 重踩):`ClaudeSDKClient` 流式会话常驻,收到 root ResultMessage 必须 `break`(生产 `execute()` 的写法);傻等流自然结束 = 永久挂起。最初四次探针「超时」全是这个,链路本身全通。

### 2.2 P0 第二轮标定(同日):output/thinking 的带内源(网关带外对账已被否,本节即最终口径)

用户裁定:① 预算口径必须含 output+thinking;② 网关带外对账(newapi 日志)不可用。第二轮三变体(W1 默认 settings / W2 关思考 / W3 生产配方 setting_sources=[])定谳:

**① output 上报差异的根源是两个网关,不是 settings 键**:容器 `~/.claude/settings.json` 的 env 块指向另一网关(113.46.219.251:8080,W1/W2 走的,output 有真值 97/126),生产 `env_195.sh` 的 8787 隧道(W3 走的)不转述 output。**生产链路不换**,计量规则必须带内自足。顺带破案:此前那笔 DeepSeek-V4.1 侧调是 `ANTHROPIC_SMALL_FAST_MODEL`(标题生成等小活)烧的——生产配方下无此键,CLI 退回主模型,侧调缺口有界。

**② thinking 的带内源是 CLI 的分词器级估算通知**,任何时候都在流(实测 thinking disabled 时 GLM 服务端照样思考、通知照样流,三变体 65/36/33 条):`SystemMessage(subtype=thinking_tokens)` 的 `data.estimated_tokens` 是**当前消息的累计估算**(1→95),配 `estimated_tokens_delta`。每条 AssistantMessage 的 thinking 量 = 该消息流内通知的最后一条 `estimated_tokens`;消息间累计求和。三组实测与 thinking 文本字符量吻合(131c/48est、144c/52est、256c/95est ≈ **2.7 字符/token**,即 CLI 用真分词器而非粗除)。

**③ output 的带内规则分两档**:网关报 `usage.output_tokens`(部分链路有)→ 用真值,`accounting_scope=all_exact`;网关报 0(本生产链路)→ 从流式文本估算:`text_chars / output_chars_per_token`,缺省 **2.6**(W1 336c/126t≈2.7、W2 224c/97t≈2.3 的折中,可配),账面标 `accounting_scope=output_estimated`。**自动校准**:当链路报出 output 真值时,meter 用 `真值/字符数` 滚动修正本 run 的比率——跨链路自愈,不靠人工调参。

**④ 预算三件套各记各的精度**:`token-usage.json` 的 session 账面按 input(通道真值)/thinking(CLI 估算)/output(真值或估算)分列并标 `accounting_scope`;预算线总和 = 三者相加。展示面诚实标注估算件,不把估算冒充计费真值。

## 3. 现状盘点(核过的事实)

| 事实 | 位置 | 对本方案的意义 |
|---|---|---|
| token 用量今天零消费;SDK 逐消息实时落 trace,编排器不读 | `agent_sdk/claude.py:74`(每条消息 `trace.event` → `<run_dir>/agent-sdk/invocations/<sha256(invocation_id)[:24]>/events.jsonl`) | **实时计量管道已存在**,只差一个读者 |
| 终局 usage 只取 ResultMessage 汇总 | `claude.py:401-410` | 收尾对账的独立源 |
| `invocation_id` 是 uuid4,编排器今天算不出 trace 路径 | `sdk.py:132`、`trace.py:18-19` | 需要 entry 落 `invocation.json` 握手(§4.2) |
| 编排器循环不阻塞等 agent;collect 有界轮询 60s 窗、5s 步进,每 tick 重派;每 tick 头跑 world_checks | `executors/domain.py:118-121/1364`、`coordinator.py:442` | 预算监控挂点:每 tick 一查,秒级延迟 |
| 预算面已进 world_checks(查5,纯观察) | `state/checks.py:209-217` | token 面并列进查5 |
| 现有预算纯观察,超时角色自己停,workflow 不发 TERM/KILL | `budget.py` docstring、`budget_control.md:56` | token 维度破例的理由与边界 |
| plan 冻结后改配置直接抛错;resume 无预算旗标;resume 参数从库内 intent_json 取 | `budget.py:49-50`、`cli.py:170-212` | 「改预算续跑」输入面不存在,须新建(§4.5) |
| 人工停不占发车预算(发车 2 次上限豁免、熔断豁免),走 `stopped-by.json` 锚定 | `graceful_stop_design.md:144-152` | token 停牌死**必须**复用同款豁免,否则改预算续跑会被 2 次上限挡死 |
| 停机梯已存在:POSIX SIGINT→宽限→SIGKILL;Windows `taskkill /T /F` 无优雅形态 | `kernel_stop.py:236-267` | 硬梯背书照抄;Windows 不对称如实记录 |
| SDK 客户端有 `interrupt()`(流式模式专用,走控制通道) | venv `claude_agent_sdk/client.py:308` | **平台一致的优雅中断**,不依赖信号 |
| `budget_exhausted` 是既有可 resume 停泊态,停泊不清场 | `coordinator.py:2193`、graceful_stop_design §3 不变式 2 | token 超限停泊复用该语义,resume 零新门槛 |
| session_id 早写 trace `session.json`,SDK 支持 resume 会话 | `claude.py:393-400`、`claude.py:272` | P3 续话优化(改预算后同 session 续跑省重入成本) |
| 前端:bridge 0.35s 轮询读盘、协议行 `msagent-pane/v1`、pane 160ms 合帧;加一个展示面 = 写侧落文件 + watcher 加 emit + model/view 加 case | `bridge/watcher.py:318`、`hooks/register.ts:43` | token 预算线的最小改动面(§4.3) |
| 预算展示现在只在 follow 终端看板(`progress_lines`),pane 无预算面 | `round_budget.py:280-294`、`monitor_render.py:125-127` | follow 先行,pane 并行跟进 |

## 4. 方案

### 4.1 配置与可变账

三个输入口,与 `time_budget` 完全同构:

```yaml
# e2e_config.yaml 顶层
token_budget:
  total_tokens: 500000      # 不配 = 不限(缺省)
```

- CLI:`tuner run --token-budget 500000`,覆盖 YAML;`/msagent-tuner` 原样透传旗标(`register.ts:717`),插件用户直接可用;
- resolver:`resolve_e2e_config.py` 合并进 `resolved.json` 并记 `value_source`(与 `--total-rounds` 同路,`executors/env.py:102-105`);
- 修订:`tuner resume <run_dir> --token-budget 800000`(§4.5)。

**可变账** `state/token-budget.json`(独立文件,不进 `budget-plan.json`,不动其 sha256):

```json
{
  "version": 1,
  "total_tokens": 500000,
  "amendments": [
    {"epoch": 1800014400, "actor": "user", "old": 500000, "new": 800000, "note": "预算不够,续跑加量"}
  ],
  "effective_tokens": 800000,
  "sha256": "…(amendments 逐条链式摘要,防篡改与 budget-plan 同纪律)"
}
```

- 单一写者:编排器进程(run/resume)独占写;amendment 只允许 run 处于停泊态时落(修订一个在飞的 run 不支持——单写者纪律);
- 与冻结计划的关系:**正交**。`ensure_plan` 的「budget configuration changed after plan freeze」校验范围不含 token;token 不参与轮次/时间分配,不进 brief 的 `round_budget`/`budget_control`(那两份契约的 validator 词表不动)。

### 4.2 计量器:编排器侧的 ground truth

新模块 `src/tuner/token_meter.py`,由 collect 轮询路径与 world_checks 每 tick 各调一次(幂等、fail-soft):

```text
读 <run_dir>/agent-sdk/invocations/*/events.jsonl
  → AssistantMessage 行按 message_id 去重取每轮 usage
  → 按 session_id 聚合,跨 invocation 目录求和(覆盖 native 子代理)
  → 落 state/token-usage.json(原子写)
```

`state/token-usage.json` 形态:

```json
{
  "version": 1,
  "updated_epoch": 1800014400,
  "budget": {"effective_tokens": 800000, "spent_tokens": 412367, "remaining_tokens": 387633,
              "exhausted": false, "exhaust_ratio": 0.515},
  "sessions": {"c79e2e82-…": {"turns": 128, "input_tokens": 147909, "output_tokens": 0,
                                "cache_read_input_tokens": 20418816, "cache_creation_input_tokens": 0}},
  "per_role": {"kernel": {"spent_tokens": 98231, "last_session_id": "c79e2e82-…"}},
  "meter_error": null
}
```

关键纪律:

- **握手**:entry 启动即落 `<workspace>/invocation.json`(`invocation_id`/trace 目录/role),解决编排器算不出 uuid4 路径的问题;meter 主路径读握手文件,兜底 mtime 扫描;
- **实时账自累计**(P0 ①:interrupt/被杀的 invocation 拿不到终局账):meter 不依赖 ResultMessage——从逐消息增量自己累计成 session 账;正常收尾时用 `model_usage` 对账(session 累计真总账,含 costUSD/侧调),差值落 `token_usage_calibrated` 事件;**被停牌/被杀的 invocation 以 meter 自累计账为准**;
- **三件套分列**(P0 第二轮,用户裁定预算含 output+thinking、网关带外不可用):input 用通道真值;thinking 用 CLI 估算通知(§2.2 ②,消息内取最后 estimated_tokens,消息间求和);output 通道有真值用真值、恒 0 时按 `text_chars/output_chars_per_token`(缺省 2.6)估算并在真值出现时自动校准比率;账面按 `accounting_scope`(如 `all_exact` / `output_estimated`)如实标注,展示面不把估算冒充真值;
- **防谎报**:trace 由 SDK 适配层(`claude.py`,编排器侧代码)写,agent 授权写面是工作区,写不到 `run_dir/agent-sdk/`(既有不可信纪律);
- **fail-open**:trace 读不到/解析失败 = `meter_error` 落账、展示面显示「计量失明」、**停牌梯不点火**(探针故障≠世界故障,与 world_checks 两处刻意 fail-open 同立场)——宁可不杀,不可错杀;
- **增量读**(P0 强化:thinking 通知洪流使 events.jsonl 实测一次 run 达 11.6 万行):meter 持久化各文件的读 offset,只追增量,不全量重扫——这是性能必修不是优化;
- **续跑不双算**:session 续话(P3)复用同一 `session_id`,meter 按 session 幂等累计,天然去重。

### 4.3 前端展示

| 层 | 改动 | 位置 |
|---|---|---|
| follow 看板 | `progress_lines` 增 token 行:「Token 预算:已耗 41.2万/80万(51.5%);计量失明时如实标注」 | `round_budget.py:280`(或 `budget.summary` 面) |
| world_checks | 查5预算面并列 token 键(`token_exhausted`/`token_remaining`) | `state/checks.py:209` |
| pane | watcher 加 `_emit_token_budget()`(仿 `_emit_quant_state`:读 `token-usage.json`、内容去重、emit 新 kind)→ `model.ts` 加 case → `view.tsx` 冻结头画一行 Token 进度 | `bridge/watcher.py`、`hooks/model.ts`、`hooks/view.tsx` |
| 事件流 | meter 每 tick 落 `token_usage` 事件(增量),bridge tail events.jsonl 免费获得 | `store.append_event` |

bridge 纪律照旧:无文件 = 无行(老 run、未启用预算的 run 不受影响);协议新 kind 自动透传,无需注册表。

### 4.4 超限优雅退出:三梯

停牌判定挂在编排器每 tick:collect 轮询步进内(5s 粒度)读 meter → `spent ≥ effective_tokens` 即点火。梯次:

**梯1 预警(纯协作,不杀)**。达到阈值(缺省 80%,`token_budget.warn_ratio` 可配)时把预算余量写进该 invocation 工作区的预算面文件;agent 侧两处既有机制自然消费:kernel `operator-start` 轮边界检查(「预算不足开新实验先检查点判定」,`agent.md:227`)看到 token 余量不足即正常收尾交付;进度工具返回预算提醒(`budget_control.md:64` 既有机制)。协作型角色在轮边界干净退出,交付完整 result——最优雅的形态,零代码强杀。

**梯2 停牌(主动 enforcement,平台一致)**。超限时编排器向当前超限 invocation 的工作区落 `token_stop.json`(reap_mark 锚定,同 `stopped-by.json` 纪律);entry 侧新增**看门狗**(后台线程,2-5s 轮询标记):

1. 看到 token_stop → 调 `ClaudeSDKClient.interrupt()`(SDK 控制通道,**Windows 也能优雅**,与信号面无关);
2. 收流按 P0 ③ 定型语义走:ResultMessage `terminal_reason=aborted_streaming` 即中断签名——launcher 走中断收尾:自累计的 meter 账封盘落 workspace、checkpoint 进度(`role_progress` 置 interrupted)、写 result 外壳 `shortfall_reason: token_exhausted` / `provenance.budget_exhausted: true`(kernel 走既有 exit-protocol),进程正常退 0。**不指望中断 result 的带内 usage(实测全零)**;
3. collect 认 `token_stop.json` + `aborted_streaming` 退出形态 → **不重试、不占发车预算**(复用人工停豁免机制:`stopped-by.json` source=token_budget → `_retry_or_fail` 退款账同款),role 记 `finished/shortfall=token_exhausted`;
4. run 停泊 `stop_reason=budget_exhausted`(既有停泊态:不清场、不扫其他 role 子进程、resume 无额外门槛),落 `run_stopped` 事件。

另(P0 ④):CLI 原生 `max_budget_usd` 在网关链路上可用且干净收口——留作**可选背书**:按网关单价把剩余 token 折 USD 传给 `ClaudeAgentOptions.max_budget_usd`,让 CLI 自己兜一层;token 精确停牌仍以编排器 meter 为准(未知模型单价不可靠,不承担主路径)。

**梯3 硬梯背书(最后手段)**。停牌标记落下后 agent 若在宽限窗(缺省 60s,对齐 `CLOSE_AGENT_GRACE_S` 品格,参数键 `token_stop_grace_s`)内没退出,走既有 `kernel_stop` 收队梯(POSIX SIGINT→5s→SIGKILL;Windows `taskkill /T /F`)。宽限窗内退出的绝不升级。硬梯致死同样不占发车预算(它就是停牌的延长线,不是故障)。

**不变式对照**:停泊不清场不破坏——token 停牌只收「超限的那一个 invocation」(reap_mark 锚定),与 `stopped` 全局收队语义不同;其他 role 子进程一律不动。收尾账目照旧走 `_finalize_round_usage`(reason 已在 `budget_exhausted` 集合内,`coordinator.py:2193` 零改动)。

### 4.5 改预算续跑

```bash
tuner resume <run_dir> --token-budget 800000
```

- 修订流:校验 run 处于停泊态(`budget_exhausted`/`stopped`/`paused` 均可)→ append amendment → 重算 `effective_tokens` → 落账 → 走既有 `_resume_drive`(驱动席位锁、spawn/collect 崩溃恢复、`budget.py rebuild` 全部复用);
- 剩余预算 = `effective_tokens − spent`(spent 来自 meter 账,续跑后自然继续累计);
- 被停牌的 role 续跑:工作区检查点在(kernel `.kernel-checkpoints/latest.json` 等既有续跑材料),新 invocation 按「修订后的预算面」发车;缺省走**新会话重入**(既有 retry 路径的正规形态);
- **P3 优化:session 续话**。brief 增 `process.resume_session_id`(trace `session.json` 已有值,`claude.py` options 已支持 `resume`),被停牌的 role 用 `--resume` 续同一 Claude 会话——省掉重读上下文的 token,对「预算已烧大半才停」的场景收益显著;计量按 session 幂等,不双算。风险与标定记 §7;
- 改小预算同样合法:remaining 变负即立即按停牌梯处理(resume 首个 tick 就停)。

### 4.6 与既有不变式的冲突消解表

| 既有不变式 | 关系 | 消解 |
|---|---|---|
| plan 冻结后不可改配置 | **表面冲突** | 冻结纪律管辖轮次/时间维度;token 账是独立控制面文件,修订即 append+链式摘要;`budget-plan.json` 一字不动 |
| workflow 不因预算发 TERM/KILL | **显式破例(仅 token)** | 理由见 §1;停牌梯有协作前置(梯1)与宽限窗,杀是最后手段;时间/轮次维度的观察面立场原样保留 |
| 停泊不清场 | 兼容 | 停牌只收超限 invocation;停泊态照旧不清场 |
| 发车 2 次上限/熔断 | **需接线** | token 停牌死复用人工停豁免(退款账/熔断过滤),否则改预算续跑会被 2 次上限挡死 |
| 防谎报(validator 从盘上重算) | 对齐 | meter 从编排器侧 trace 读数,agent 不可达写面;收尾对账差值落事件 |
| 探针故障≠世界故障 | 对齐 | 计量失明 fail-open:不展示假数、不点火停牌 |
| 平台不对称如实记录 | 改善 | 梯2 走 SDK 控制通道,Windows 也有优雅形态;梯3 照旧不对称,docstring 如实写 |

## 5. 分阶段实施

| 阶段 | 内容 | 行为变化 | 状态 |
|---|---|---|---|
| **P1 观察面** | 配置口(yaml/CLI/resolver)+ meter 模块 + `token-usage.json` + follow/pane/world_checks 展示 + 对账 | **零**——只计量展示,不停不杀;可独立合入,立刻有用 | ✅ 已实施(`token_meter.py`/`token_budget.py`/`--token-budget`/查6/collect 挂点/看板面板/pane 行) |
|---|---|---|
| **P1 观察面** | 配置口(yaml/CLI/resolver)+ meter 模块 + `invocation.json` 握手 + `token-usage.json` + follow/pane/world_checks 展示 + 校准事件 | **零**——只计量展示,不停不杀;可独立合入,立刻有用 |
| **P2 停牌** | 梯1 预警面(kernel stopping 消费 token 余量)+ 梯2 看门狗/interrupt()/中断收尾 + 梯3 宽限窗接硬梯 + stopped-by source=token_budget + 发车预算豁免 + `budget_exhausted` 停泊接线 | 超预算的 agent 被优雅停;其余行为不变 |
| **P3 改续** | resume `--token-budget` 修订账 + 修订事件流 + session 续话(`resume_session_id`)+ 计量幂等回归 | 用户改预算续跑闭环 |

每阶段独立可验收、可回滚;P1 不合入则 P2/P3 无从谈起(没有 ground truth 的 enforcement 是谎报温床)。

## 6. 测试与验收

**P1**:
- meter 单测:chunk 重复行去重(message_id)、多 session 聚合、多 invocation 目录求和、坏 JSON fail-open、增量幂等;
- 标定测试:对真实形态 trace(含 307 行→128 轮样本)断言总账;自定义网关 output=0 形态如实计数不崩;
- 握手:entry 落 `invocation.json` 后 meter 命中;缺握手走 mtime 兜底;
- 展示:老 run(无 token 账)follow/pane 输出零变化(C4 additive 同纪律)。

**P2**:
- 停牌:超限 → `token_stop.json` 落盘 → agent 在窗内退出 → 不重试、不占发车预算、run 停泊 `budget_exhausted`;
- 宽限窗尽 → 硬梯收队 → 同样不占预算;
- 计量失明 → 梯不点火(fail-open);
- Windows:interrupt 路径平台一致;硬梯不对称如实记录;
- 不超限的 run 全程行为与 P0 基线零差异。

**P3**:
- 修订:停泊态 resume --token-budget → amendment append、remaining 重算、事件落账;在飞 run 修订被拒(单写者);
- 续跑:token 停牌 → resume → 新 invocation 起动、meter 继续累计不双算;
- session 续话:同 session_id 续跑,turn 数与 token 账连续、无重复计数;
- 改小预算:resume 首个 tick 即停牌。

## 7. 风险与开放问题

1. ~~interrupt() 语义需 P0 标定~~ **已标定**(2026-12-08,1.95 实机,结论入 §2.1/§4.4):`terminal_reason=aborted_streaming` 收口、session 可 resume、中断 result 无带内账。残留开放项:中断时**在飞工具的处置**(工具执行到一半被打断,工作区可能的半写状态)——P2 验收必须覆盖「中断后工作区一致性」用例;以及 resume 续话时模型延续旧任务上下文的行为(P0 实测),续跑提示必须显式重定向。
2. ~~cache_read 口径~~ **已裁(2026-12-09,用户)**:缓存 token 不折算,raw 1:1 进总量——缺省 `total`(全四字段,「消耗」即字面全部流量,透明可解释);`metric: io`(不计 cache 读)留作显式可配项。业界是打折计费+单列展示,本仓取字面总量口径,预算额须按链路缓存量级设定(实测该网关 59 轮 agent 会话滚 2.7M cache 读)。
3. **native 子代理计量**:子代理各自开独立 invocation trace 目录,meter 全目录求和已覆盖;但 root ResultMessage 对账时不含子代理用量——校准事件的阈值要按「root+children」算,否则恒告警。
4. **`events.jsonl` 体量**:实测一次 run 可达 11.6 万行(thinking 通知洪流,即使 thinking disabled 仍可能出现)。meter 增量读(文件 offset 游标持久化)是 P1 的性能必修,不是优化项。
5. **多机形态**:域 agent 在远端机器跑时,trace 落在谁的盘上取决于 run_dir 挂载——与既有产物路径契约(`相对路径契约钉`)同域,首版单机,多机标注不覆盖。
6. **预警面的角色覆盖**:kernel 有轮边界检查消费预算;未接入 round 协作的角色(quant 等)只有梯2/梯3 兜底,「优雅程度」因角色而异——如实写进文档,不假装全员优雅。
7. **output 估算误差**(P0 第二轮裁定后的主残差):`output_chars_per_token` 固定比率在文本语种/形态变化时有误差(实测 2.3~2.7),靠「真值出现即校准」缓解;thinking 的 CLI 估算与网关计费口径可能有常数级出入。预算 enforcement 用这套口径自洽可行,**预算≠计费承诺**,文档与展示面均不宣称对账到分。
8. **网关差异是常态**:同一台机器两个网关(8787 不转述 output / 另一个全报),`claude -p` 与 SDK 路径上报也有差异。meter 一律按「带内可见即计+如实标 scope」处理,不做任何网关特判;换网关不换 meter。

## 8. 涉及文件清单(预估)

| 文件 | 内容 |
|---|---|
| `src/tuner/token_meter.py` | 新:计量、聚合、token-usage.json、校准事件 |
| `src/tuner/token_budget.py` | 新:可变账读写、amendment、链式摘要 |
| `src/tuner/cli.py` | `--token-budget`(run)、resume 修订旗 |
| `src/tuner/executors/env.py` / `scripts/resolve_e2e_config.py`(resolved 合并) | 配置口 |
| `src/tuner/executors/domain.py` | collect 轮询挂 meter;停牌判定;stopped-by source |
| `src/tuner/state/checks.py` | 查5 token 面 |
| `src/tuner/state/agent_runtime.py` / `monitor_render.py` / `round_budget.py` | 展示线 |
| `src/tuner/coordinator.py` | tick 停牌接线、发车预算豁免、停泊 reason |
| `src/tuner/kernel_stop.py` | 梯3 宽限窗复用 |
| `src/tuner/domains/sdk_entry.py` + `agent_sdk/claude.py` + `agent_sdk/sdk.py` | invocation.json 握手、看门狗、interrupt、中断收尾、resume_session_id(P3) |
| `bridge/watcher.py` + `hooks/model.ts` + `hooks/view.tsx` | pane token 预算线 |
| `tests/tuner/test_token_meter.py` / `test_token_budget.py` / 停牌与续跑用例 | 见 §6 |
