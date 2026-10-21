# Tuner 归因与算子调优的代码走查

## 修订记录

| 日期 | 修订版本 | 修改描述 | 作者 | RFC文档 |
| -- | -- | -- | -- | -- |
| 2026-10-21 | 1.0 | 按代码实现逐步走查 ATTRIBUTION 与 OPERATOR_TUNING 两阶段，标注文件与行号 | | |
|  |  |  |  |  |

## 文档说明

本文走查 `tuner_orchestrator` 控制面中**归因**（ATTRIBUTION）与**算子调优**
（OPERATOR_TUNING）两个阶段的实现，逐步标注代码位置（`文件:行号`）。

这两个阶段是整条流水线上唯一有 AI 参与的部分，其余阶段（INIT、PREFLIGHT、BASELINE、
PROFILE、E2E_VALIDATE、DECIDE、ROLLBACK、CLOSE）的动作序列确定，由协调器直接派发。

> 代码基线：`tuner-orchestration` 分支 `3f5cf9d`。行号随代码演进会漂移，核对时以
> 函数名与注释内容为准。

全文的核心结论一句话：**代码决定"现在走到哪一步、下一步该派什么"，AI 只在代码派不出
任务的那几个点上出手（选候选、定 bound、写 patch），而它的每一次出手都要经门禁、转成
任务、由代码执行。**

---

## 1. 阶段分类：三类阶段，三种控制方式

控制面把十二个阶段分成三类，分类依据是"谁决定下一步"。

| 类别 | 阶段 | 控制方式 | 定义位置 |
|---|---|---|---|
| 确定性 | INIT / PREFLIGHT / BASELINE / PROFILE / E2E_VALIDATE / DECIDE / ROLLBACK / CLOSE | 规划器按"缺什么产物"排任务，AI 不出场 | — |
| 交接 | ATTRIBUTION / REDEPLOY | 下一步取决于一个判断，不走规划器 | `handlers.py:41` |
| 混合 | OPERATOR_TUNING | 确定性任务与判断类动作交替 | `handlers.py:44` |

`tick()` 开头即据此分流：

```text
coordinator.py:228   if phase in handlers.HANDOFF_PHASES:   → 交接分支
coordinator.py:250   if phase in handlers.MIXED_PHASES:     → 混合分支（先推进子状态）
```

---

## 2. 归因阶段（ATTRIBUTION）

### 2.1 入口与交接分支

`coordinator.py:228` 判出交接阶段后，本阶段不经规划器，直接进交接流程。

`HANDOFF_PHASES`（`handlers.py:41`）= `{ATTRIBUTION, REDEPLOY}`。两者的共同点是
"下一步取决于一个判断"。

### 2.2 第一步：吸收回传产物

```text
coordinator.py:229   self._absorb_handoff(phase, round_no)
实现               coordinator.py:581
```

AI（或人工接管）把产物落回同一目录后，这一步读入并登记。设计上**不需要额外的
"我做完了"信号**——产物在就是完成（`coordinator.py:224-227` 注释）。

### 2.3 第二步：冻结事实并跑出口谓词

```text
coordinator.py:230   inputs = self._freeze(phase, round_no)      # 实现 coordinator.py:732
coordinator.py:231   decision = decide_next_phase(inputs)        # 实现 predicates.py:683
```

六道门禁（`predicates.py:686-693`）：

| 门禁 | 判什么 | 行号 |
|---|---|---|
| AT-1 | 候选清单落盘且 schema 通过 | `predicates.py:686-687` |
| AT-2 | 分流判定已做出（注意是"已做出"，不是"是算子问题"） | `predicates.py:688` |
| AT-3 | 存在 TOP1 候选 | `predicates.py:689` |
| AT-4 | 重复准入通过 | `predicates.py:690` |
| AT-5 | 源码已定位 | `predicates.py:691` |
| AT-6 | 实际调用 shape 已交接 | `predicates.py:692` |

五种去向：

| 条件 | 去向 | 行号 |
|---|---|---|
| AT-1 不过 | 返回 `None`，停留（归因仍在进行） | `predicates.py:694-695` |
| 非算子瓶颈 | `CLOSE`（原 N 路径，输出建议不改源码） | `predicates.py:698-706` |
| 候选池耗尽 | `DECIDE`，走 `stop_exhausted` | `predicates.py:708-711` |
| 六道全过 | `OPERATOR_TUNING` | `predicates.py:712-713` |
| 有 TOP1 但 AT-5/AT-6 不过 | 本阶段自环，转次候选 | `predicates.py:715-716` |

### 2.4 第三步：谓词不放行时调起 analyst

```text
coordinator.py:232-233   if decision is None: self._invoke_agent(...)
实现                     coordinator.py:444
```

`_invoke_agent` 的内部步骤：

| 步骤 | 位置 |
|---|---|
| 检查 `auto_agent` 开关 **与** runner 是否注入（两个条件） | `coordinator.py:466-470` |
| 检查调起次数是否达上限（跨 resume 累计） | `coordinator.py:472-480` |
| 按阶段查角色 | `coordinator.py:487` → `registry.py:135` |
| 装配状态投影 | `coordinator.py:491` → `projection.py` `project()` |
| 构造写入通道（绑定到本 run 与本流程位置） | `coordinator.py:494` → `channel.py` `IntentChannel` |
| 渲染提示词 | `coordinator.py:501` → `prompts.py` `render_role()` |
| 取步数上限（按角色，analyst 为 120） | `coordinator.py:508` → `registry.py:71` |
| 调起序号进会话标识（每次调起都是新会话） | `coordinator.py:510` → `registry.py:180` |
| 真正调起 | `coordinator.py:520` |

**默认不开自动调起**（`coordinator.py:450-451` 注释）：需同时给出 `auto_agent=True`
与 `agent_runner`——两个条件而非一个，是为了让"忘了关开关"和"忘了注入 runner"都不会
意外起会话。

**一次 run 最多调起一次**（`coordinator.py:460-464` 注释）：agent 跑完若仍不放行，
本 tick 停在交接点，下次 `resume` 才会再起。理由是这是唯一烧 token 的动作。

角色定义（`registry.py:88-96`）：

```text
analyst  承接 ATTRIBUTION
         工具  四个（get_state / get_artifact / why_denied / emit_intent）
         skills  profiler:* · tuner:hotspot-op-attribution
         禁止  写文件 · 发起采集 · 跑 benchmark
```

### 2.5 第四步：analyst 在自己回合内循环

工具目录由 `tools.py:110 build_tool_catalog()` 按角色构造：

| 工具 | 行号 | 作用 |
|---|---|---|
| `emit_intent` | `tools.py:131-147` | **唯一写入路径** |
| `get_state` | `tools.py:149-165` | 状态投影 |
| `get_artifact` | `tools.py:167-183` | 读 run 目录内产物 |
| `why_denied` | `tools.py:185-200` | 查自己被拒的历史 |

analyst 可提案的三个动作（`actions.py:367-397`）：

| 动作 | 行号 | 必填 evidence | 必填 args |
|---|---|---|---|
| `attribution.analyze` | `actions.py:375-384` | `profile_manifest` | `scope` |
| `attribution.locate` | `actions.py:385-394` | `kernel_details`、`source_path` | `op`、`source_path`、`shapes_topn` |
| `attribution.select` | `actions.py:395-405` | `score_pct`、`shapes_topn`、`capability` | `op` |

> `actions.py:392` 记了真机教训——执行器的原话是"缺少算子名，不知道把定位结果写回
> 哪个候选"。这是 `args_required` 与 `evidence_required` 分成两项的由来：evidence
> 回答"据什么判断"，args 回答"作用在谁身上"，两者缺失的后果与 hint 都不同。

### 2.6 第五步：提案过门禁

`emit_intent` → `channel.py` `emit()` → `router.py:65 route()`。

路由第一件事是校验：

```text
router.py:84   decision = pg.validate_intent(intent, available_evidence=...)
实现           gate.py:131
```

**准入层**（`gate.py:153 _check_admission()`）：

| 检查 | 行号 |
|---|---|
| intent 类型已知 | `gate.py:158-166` |
| payload 必填字段齐备 | `gate.py:169-181` |
| 动作存在且 `proposable`（不可提案时 hint 指向 REQUEST） | `gate.py:189-208` |
| 动作在当前阶段 scope 内 | `gate.py:211-220` |

**产物层**（`gate.py:240 _check_products()`）：

| 检查 | 行号 |
|---|---|
| args 齐备（读 `payload.get("args")`，与路由取参位置一致） | `gate.py:249-290` |
| evidence 齐备 | `gate.py:291-316` |
| 路径沙箱 | `gate.py:320-323` → `gate.py:335` |
| 产物类型与约定落点 | `gate.py:326-327` → `gate.py:375` |
| 封闭词表取值 | `gate.py:330` → `gate.py:408` |

> `gate.py:260` 的注释记了第一版的错误：args 查了 payload 顶层，而路由从
> `payload.args` 取——门禁说齐了而路由取到空字典。两个地方对"参数在哪"有两套理解，
> 正是这次要修的那类缺陷本身。

**一次返回全部不合规项而非第一条**（`gate.py:93-94`）：逐条反馈等于让 AI 每轮只改
一个字段，一个缺三项的提案要三轮才能对。

### 2.7 第六步：通过转任务，被拒写事件

| 结果 | 处理 | 行号 |
|---|---|---|
| 被拒 | `_record_denials()` 逐条写 `policy_denial` 事件 | `router.py:99-106` → `router.py:248` |
| 通过（PROPOSE_ACTION） | `_to_task()` 转成任务 | `router.py:108-109` → `router.py:120` |
| 通过（SUBMIT_RESULT） | 登记产物，合规性留给阶段谓词判 | `router.py:110-111` → `router.py:160` |
| 通过（REQUEST） | 就地答复只读数据，**不产生任务** | `router.py:112-113` → `router.py:189` |
| 其余 | 只记事件 | `router.py:114` → `router.py:224` |

转任务时的关键设计（`router.py:126-145`）：

```python
meta = ac.action(intent.action_name)
requires_resources=list(meta.requires_resources),   # 查目录
side_effects=list(meta.side_effects),               # 查目录
```

资源与副作用**全部取自动作目录，不信提案内容**（理由见 `router.py:15-18`）——否则 AI
声明一句"我不需要卡"就绕开了租约互斥，两个占卡任务会同时跑。

### 2.8 第七步：任务由协调器派发

```text
coordinator.py:526   dispatched = self._dispatch_agent_tasks(channel, outcome)
实现                 coordinator.py:552
```

通道自己不派发（`coordinator.py:556-558` 注释）：提案转成的任务与协调器直派的任务走
**同一条派发路径**——同样申请租约、同样受幂等与超时约束、同样记事件。提案方唯一的特权
是"能决定做什么"，不是"能绕过派发层"。

### 2.9 第八步：执行器落盘

| 动作 | 执行器 | 注册 |
|---|---|---|
| `attribution.analyze` | `proposal.py:72` | `proposal.py:374` |
| `attribution.locate` | `proposal.py:94` | `proposal.py:375` |
| `attribution.select` | `proposal.py:130` | `proposal.py:376` |

### 2.10 第九步：重新冻结再判

```text
coordinator.py:236-238   重新吸收产物 → 重新冻结 → 再判一次
coordinator.py:239-244   仍不放行 → 停在交接点，输出交接提示（_handoff_detail，coordinator.py:662）
```

---

## 3. 算子调优阶段（OPERATOR_TUNING）

### 3.1 入口：混合分支先推进子状态

```text
coordinator.py:250   if phase in handlers.MIXED_PHASES:
coordinator.py:251       self._advance_op_state(round_no, self._op_facts(round_no))
coordinator.py:252       inputs = self._freeze(phase, round_no)
```

顺序是**冻结 → 推进子状态 → 用新子状态重新冻结 → 规划**（`coordinator.py:247-248`
注释），因为"现在该派什么"取决于走到哪一步了。

| 函数 | 位置 |
|---|---|
| `_advance_op_state` | `coordinator.py:376` |
| `_op_facts` | `coordinator.py:853` |
| `_read_op_state` / `_write_op_state` | `coordinator.py:417` / `:435` |

### 3.2 子状态机：九个子状态

定义在 `op_machine.py:49-58`：

```text
OP_BASELINE → OP_PROFILE → BOUND_ANALYSIS → CANDIDATE_EDIT
            → OP_ACCURACY → OP_PERF → OP_REVIEW → CRITIC_GATE → ACCEPT / REJECT
```

子状态机与顶层阶段机**同构但不共用**（`op_machine.py:4-7` 注释）：子状态迁移频次比
阶段高一个量级（每个候选内多轮迭代），混进顶层迁移表会让阶段历史被 patch 轮次淹没，
`tuner replay` 也就读不出流水形状了。

判定入口 `op_machine.py:380 decide_next_op_state()`，输入冻结
`op_machine.py:156 freeze_op_inputs()`——与顶层同一套做法，先冻结成扁平数据再交纯
函数，故可离线重放。

各子状态门禁：

| 子状态 | 门禁 | 行号 |
|---|---|---|
| OP_BASELINE | OT-1（scope 落盘）、OT-2（基线 + 进入精度门禁） | `op_machine.py:394-397` |
| OP_PROFILE | OT-3（msOpProf 交付件非空） | `op_machine.py:415-417` |
| BOUND_ANALYSIS | OT-4（bound 判定带证据与置信度） | `op_machine.py:441-452` |
| OP_ACCURACY | OT-5 前半（精度 pass） | `op_machine.py:474-482` |
| OP_REVIEW | OT-6（comparison + precision）、OT-7（收益超门槛） | `op_machine.py:510-515` |

### 3.3 规划器：混合通道的分界就在这个函数里

`handlers.py:384 _operator_tuning()`，注册于 `handlers.py:809`。

| 子状态 | 派什么 | 行号 |
|---|---|---|
| 回传产物已在 | **不派**（向下兼容人工接管的既有 run） | `handlers.py:402-403` |
| 无选中候选 | 不派（由 OT 门禁判） | `handlers.py:405-407` |
| `OP_BASELINE` | `op.baseline`，占 npu + worktree | `handlers.py:415-438` |
| `OP_PROFILE` | `op.msopprof`；**`plan.msopprof_args` 缺则不派** | `handlers.py:440-454` |
| `BOUND_ANALYSIS` | `op.bound_analyze`（初筛是确定性的） | `handlers.py:456-460` |
| `CANDIDATE_EDIT` | **`return []`**——机制选择与写 patch 全是判断类 | `handlers.py:462-463` |
| `OP_ACCURACY` | `op.accuracy`；**`plan.accuracy_command` 缺则不派** | `handlers.py:465-481` |
| `OP_PERF` | `op.perf` | `handlers.py:483-489` |
| `OP_REVIEW` | `op.delta_report` + `op.stop_eval` | `handlers.py:491-513` |
| `CRITIC_GATE` | `op.critic` | `handlers.py:517-518` |

三条设计纪律写在函数头部：

- **分界线**（`handlers.py:386-389`）：能派出任务的子状态是确定性的（采集、精度、
  性能、停止准则、审查），派不出的是判断类的（Bound 判定、机制选择与写 patch）。
- **派不出任务 ≠ 无事可做**（`handlers.py:391-392`）：故不能让空转计数把它判成停滞，
  协调器据 `MIXED_PHASES` 区分这两种空。
- **参数一律取自产物**（`handlers.py:394-396`）：选中候选来自 `hotspots.json`，采集
  参数与精度命令来自 `plan.json`（由 `op.plan` 提案落盘）。**不从 run 级参数取**——
  那一层没有产出方，E2E_VALIDATE 的五个判定字段就是栽在这上面。

### 3.4 派不出任务时调起 operator

```text
coordinator.py:310-311   if phase in MIXED_PHASES and not outcome.tasks:
                             invoked = self._invoke_agent(...)
```

`coordinator.py:306-309` 的注释说明了为什么走同一条路：混合通道阶段派不出任务、门禁
又不放行，意味着**它在等一个判断**——这与交接阶段是同一种等待。不这么做它只会空转到
停滞，而"停滞"会让人去查门禁输入缺失，方向完全指向别处。

角色定义（`registry.py:97-109`）：

```text
operator  承接 OPERATOR_TUNING · REDEPLOY
          工具  四个 + operator skills / cannbot / ascend-op-rebuild / vllm-operator-e2e-test
          禁止  跑精度·性能测试 · 宣称整网收益 · worktree 租约外写文件
```

可提案的三个动作（`actions.py:398-429`）：

| 动作 | 行号 | 必填 evidence | 必填 args |
|---|---|---|---|
| `op.plan` | `actions.py:406-420` | `shapes_topn` | `op`、`msopprof_args` |
| `op.bound_verdict` | `actions.py:421-430` | `msopprof_metrics` | `op`、`bound`、`evidence`、`confidence` |
| `op.edit` | `actions.py:431-442` | `bound_verdict` | `op`、`edit_round`、`diff`、`variable` |

`op.edit` 是唯一声明 `workspace_write` 副作用并要求 `worktree` 租约的可提案动作
（`actions.py:436-437`）。

执行器：`proposal.py:176`（plan）、`proposal.py:252`（bound_verdict）、
`proposal.py:293`（edit）。

### 3.5 度量主权：这些动作 AI 一个都提不了

`actions.py:308-373` 整段 `proposable=False`：

| 动作 | 行号 | 动作 | 行号 |
|---|---|---|---|
| `op.baseline` | `actions.py:311-318` | `op.perf` | `actions.py:345-352` |
| `op.msopprof` | `actions.py:319-329` | `op.delta_report` | `actions.py:353-359` |
| `op.bound_analyze` | `actions.py:330-336` | `op.stop_eval` | `actions.py:360-366` |
| `op.accuracy` | `actions.py:345-352` | `op.critic` | `actions.py:367-373` |

理由写在 `actions.py:309-310`：提案能决定改什么、怎么改，决定不了自己跑一遍精度或
性能——**那两个数字一旦可由提议方产出，三道门禁就全是自证。**

`op.msopprof` 的 description（`actions.py:324-327`）把边界说得更细：采集**参数**可由
`op.plan` 提案，执行权在代码——自己跑一次采集会与基线不同口径。

### 3.6 出口谓词：OT-6 / OT-7 / OT-8

`predicates.py:719 _operator_tuning()`：

```text
predicates.py:722-723   OT-6  comparison_present and op_precision_pass
predicates.py:724       OT-7  op_gain_above_threshold
predicates.py:725       OT-8  critic_verdict in ("approve", "advise")
```

五种去向：

| 条件 | 去向 | 行号 |
|---|---|---|
| 编译或工程正确性全集失败 | 回 `ATTRIBUTION`，转次候选 | `predicates.py:727-734` |
| 子状态机仍在迭代 | `None` 停留 | `predicates.py:735-736` |
| 三道全过 | `REDEPLOY` | `predicates.py:737-738` |
| OT-7 不过（收益未超回灌门槛） | 回 `ATTRIBUTION`，记 `aborted(candidate)` | `predicates.py:739-746` |
| OT-8 不过（critic 不同意） | 回 `ATTRIBUTION` | `predicates.py:747-754` |

---

## 4. 完整链路

```text
PROFILE 完成
    ↓
ATTRIBUTION                              coordinator.py:228  判出交接阶段
  吸收产物                                coordinator.py:229 → :581
  冻结 + AT-1~AT-6                        coordinator.py:230-231 → predicates.py:683
  不放行 → 调起 analyst                   coordinator.py:233 → :444
    get_state / get_artifact               tools.py:149 / :167
    emit_intent(attribution.*)             tools.py:131 → channel.emit
    门禁双层校验                           router.py:84 → gate.py:131
    转任务（资源查目录）                   router.py:120-145
    协调器派发                             coordinator.py:526 → :552
    执行器落盘 hotspots.json               proposal.py:72 / :94 / :130
  重新冻结 + 再判                          coordinator.py:236-238
  六门全过 → OPERATOR_TUNING              predicates.py:712-713
    ↓
OPERATOR_TUNING                          coordinator.py:250  判出混合阶段
  推进子状态                               coordinator.py:251 → op_machine.py:380
  规划（按子状态）                         handlers.py:384
    OP_BASELINE    → op.baseline           handlers.py:417
    OP_PROFILE     → op.msopprof（要 plan） handlers.py:442
    BOUND_ANALYSIS → op.bound_analyze      handlers.py:458
    CANDIDATE_EDIT → 不派，等提案          handlers.py:464
    OP_ACCURACY    → op.accuracy           handlers.py:467
    OP_PERF        → op.perf               handlers.py:485
    OP_REVIEW      → delta_report/stop_eval handlers.py:493
    CRITIC_GATE    → op.critic             handlers.py:517
  派不出任务 → 调起 operator               coordinator.py:310-311
  OT-6 / OT-7 / OT-8                       predicates.py:719
  三门全过 → REDEPLOY                      predicates.py:737-738
```

---

## 5. AI 的能力边界汇总

### 5.1 能做的

| 能力 | 载体 | 位置 |
|---|---|---|
| 提交 intent（六种） | `emit_intent` | `intents/model.py:51-58` |
| 提案七个动作 | `PROPOSE_ACTION` | `actions.py:458` `PROPOSABLE_ACTIONS` |
| 读状态投影 | `get_state` | `tools.py:149` |
| 读 run 目录内产物 | `get_artifact` | `tools.py:167` |
| 查被拒历史 | `why_denied` | `tools.py:185` |
| 索取 internal-only 动作的**结果**（六类） | `REQUEST` | `intents/model.py:85-92` |
| 建议升级方向（五种，封闭词表） | `ESCALATE` | `intents/model.py:96-102` |

### 5.2 不能做的

| 限制 | 实现位置 |
|---|---|
| 不能提案度量类动作（度量主权） | `actions.py:200-262`、`:300-365` 的 `proposable=False` |
| 不能提案状态写入与回退 | `actions.py:291-307` |
| 不能越阶段 | `gate.py:211-220` |
| 不能自报流程位置（phase/round 由控制面绑定） | `registry.py:158-160` 注释 |
| 不能自己声明占什么资源 | `router.py:126-145`（查目录不信提案） |
| 不能写 run 目录之外 | `gate.py:323 _check_path()` |
| 不能自选产物落点 | `intents/model.py:74-81` + `gate.py:363` |
| 不能编造证据（shape 须可溯源） | `actions.py` 各动作的 `evidence_required` |
| 不能改变阶段（ESCALATE 只是建议） | `router.py:224-242` |
| critic 零工具、不走 intent 通道、只有否决权 | `registry.py:120-129`、`intents/model.py:22-23` |

### 5.3 被拒之后

软拒绝，不阻塞：

```text
gate.py:93-94       一次返回全部不合规项（而非第一条）
router.py:248-271   逐条写 policy_denial 事件（rule + hint）
                    事件被状态投影读走，下一轮装配进提示词 → 自纠回路闭合
```

防空转的机制是**时间预算**而不是拒绝计数。

---

## 6. 两条值得单独记录的设计教训

### 6.1 同一件事不能有两套标准

`actions.py:68-85` 记录：agent 三条提案的 evidence 全给对了，门禁判合格、路由成任务、
派发，**执行器才说"缺少算子名"**。两个任务以 `contract_violation` 失败，而 agent 侧
`denied: 0`——它收到的全部反馈都是"提案被接纳"。

更要紧的是**自纠回路在这里断开**：门禁拒绝走 `policy_denial`，带 rule 与可操作 hint，
agent 读了能改；而执行器拒绝是**任务失败**，不走那条通道，agent 收不到任何可据以修正
的东西。

结论：必填参数要在门禁这一侧声明。**同一件事不能有两套标准，而只有一方的拒绝会被
反馈给提案方。**

### 6.2 每次调起都是新会话

`registry.py:172-179` 记录：会话标识只按 phase/round 取时，三次调起共用一个会话，
第三次恢复的是第二次的历史——而那段历史里全是"工具不存在"的既有事实。于是修好之后
在原地复验，拿到的仍是失败的表象，且看起来像"修了还是不行"。

改法是把调起序号纳入会话标识。这也与本设计一致：事实一律从状态投影拉取
（`get_state`），被拒原因从事件流拉取（`why_denied`）——两者都不依赖对话记忆，故跨
调起的历史只会带来污染与 token 开销，不带来连续性。
