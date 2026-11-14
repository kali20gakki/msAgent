# 域插件接入指南（SB2-6 · 域对外接口 v1）

> 规范单源＝`docs/方案设计/tuner-域代理黑盒契约-schema-1112.md`（契约档
> v1.2）；本档是它的**接入实操面**——外部域插件作者从注册到交卷的完整
> 路径。字段级接口参照（逐键型/必填/词表/样例）见姊妹篇
> `domain_agent_io_contract.md`（接口文档）；两档分工＝本档讲「怎么接」、
> 那份讲「长什么样」。
> **多 agent 定位（契约裁⑩）**：本规约面向未来接入的**所有**
> agent——SERVING/QUANT/HYPERPARAM 域 agent 与 kernel agent 共用同一份
> brief/result schema、同一验账流程、同一工程纪律；KERNEL 槽位特化面
> （全闭环单元/E′ 内化/config_snapshot 交付/重测窗后置面）见
> `tuner-KERNEL槽位化方案设计-1112.md` §4，与本档正交。码面对号
> （截至 SB2 收口）：
>
> * `src/msagent/tuner_orchestrator/domains/`：`registry.py`（注册装载）／
>   `brief.py`（输入装配）／`handoff.py`（输入校验）／`result.py`＋
>   `verify.py`（输出 schema＋验账）
> * `src/msagent/tuner_orchestrator/executors/domain.py`：spawn（调起）／
>   collect（收账）
> * 活样例：`domains/serving_config_stub.py`（参考插件——真实全链，
>   确定性内容）；测试面
>   `tests/skills/tuner-orchestrator/test_domain_reference_plugin.py`（全链
>   一弧）与 `test_domain_untrusted_discipline.py`（三重防线八钉）。
>
> 本档描述的每条纪律都有机器钉——指南与码面分叉时，以测试与码面为准。

## 0. 心智模型：你是黑盒，脊柱是唯一的账本方

编排器（脊柱）把一个调优域槽位的本轮工作**外包**给你（GEAK 黑盒）：
给你一份输入文件（handoff brief），你跑完，交一份输出文件（result）。
三条防线定义了这个黑盒的边界——**接入即受这三条约束**：

1. **零内部工具面**：脊柱的内部接口（MCP、agent 工具、intent/emit 通道、
   凭证）对域会话**结构性不可达**——env 注入差集封闭（§2）、调起 argv
   ＝注册件原样（§1）、brief 键面无内部接口名。不要试图找它们：找不到
   是设计，不是疏漏。
2. **Exploration-only 缺省**：外部插件默认只有「探索＋提案」权，没有
   晋升/审批/归档权。这些动作不是你能**申报**的——result/proposal 词表
   里没有承载它们的键（§3.3、§4.3），加键是契约变更不是配置面（§1.2）。
3. **测量只在脊柱**：你交的是**声明**（claims／expected_effect），权威
   E2E 读数永远由脊柱在同窗同机 pair 上实测。自带 `measurements` 会被
   拒收；工作区里的「测量件」永不入账。

一句话：**你负责找方向，脊柱负责判真伪。**

## 1. 注册：`domain_plugins.json`

run 目录根放一份 `domain_plugins.json`，每个域槽位一条目：

```json
{
  "serving": {
    "entry": "serving-config-stub",
    "invocation": [
      "/opt/venv/bin/python", "-m",
      "msagent.tuner_orchestrator.domains.serving_config_stub",
      "--brief", "{brief}"
    ],
    "form": "propositional",
    "lease_window_s_default": 3600,
    "min_run_window_s": 1200
  }
}
```

* **键词表封闭**（fail-closed）：条目只认
  `entry／invocation／form／lease_window_s_default／min_run_window_s`
  五键，表外加键＝契约变更，装载期具名拒收（`_ENTRY_KEYS`）。
  **没有任何能表达授权的键**——审批/晋升不在配置面。
* `entry`：插件标识（审计与账本用，脊柱不解释它）。
* `invocation`：argv 模板，**必含 `{brief}` 占位**（spawn 替换成本次
  brief 的落盘绝对路径；缺席装载期拒）；可选携带 `{run_root}` 占位
  （替换成 run 目录绝对路径——需要 run 级坐标的插件如 kernel agent
  弹头用它；不带则零行为差异）。
* `form`：`propositional`（提议型——不租卡不起服，只交增量提案）／
  `leased`（租借型——§5）。**分型只影响 `resource_grant` 段**，其余
  契约两型全同。
* `lease_window_s_default`（≥1）／`min_run_window_s`（≥600，发车闸
  全局下限）：预算账本缺省输入，不给取模块缺省。
* **槽位词表**：`framework／serving／quant`。**链位现开
  `serving→quant`**——`framework` 是「词表在、链位未开」的形态：注册
  它会被具名拒绝（「v1 链位未开放…开此槽位链位须用户点名」）而非
  静默忽略。装载校验 fail-closed：清单里任何一条目坏，整份注册
  `None` 降级（run 走无域路径），**不会**静默跳过坏条目用剩下的。

### 1.1 HYPERPARAM 槽位注册样例（链位开放候令）

契约档 §0.2 的域序定位：HYPERPARAM 是「数值面」槽位（serving 结构面 →
quant 精度面 → **hyperparam 数值面**），注册形与 serving 同构：

```json
{
  "hyperparam": {
    "entry": "my-hp-agent",
    "invocation": ["/opt/venv/bin/python", "-m", "my_hp_agent",
                   "--brief", "{brief}"],
    "form": "propositional"
  }
}
```

**现状注记（S4a 收口已更新）**：槽位集**已开放**（S4a-7 落毕 11-12：
`DOMAIN_HYPERPARAM` 真相位入相位词表、转移行与槽位链序
`serving→quant→hyperparam` 齐；SWEEP 仍占位不建——11-11 午后裁维持）。
上表注册形直接装载即可；驱动机制（域相位链）不变，你的插件零改动。

### 1.2 SDK 弹头注册样例（argv 换弹头、机器面零改）

插件体内要用 agent 会话跑的，可把 `invocation` 指向 SDK 启动器
（`msagent.tuner_orchestrator.domains.sdk_entry`）——spawn/collect、
租约梯、REAP、崩溃恢复等机器面**一行不动**，回退＝argv 指回确定性桩：

```json
{
  "serving": {
    "entry": "serving-agent",
    "invocation": [
      "/opt/venv/bin/python", "-m",
      "msagent.tuner_orchestrator.domains.sdk_entry",
      "--config", "/data1/xm/orch-smoke/<run_dir>/.msagent/agent-sdk.yml",
      "--role", "serving-agent",
      "{brief}"
    ],
    "form": "leased",
    "lease_window_s_default": 14400,
    "min_run_window_s": 3600
  }
}
```

* `--config` 指 **run 级冻结副本**（`<run_dir>/.msagent/agent-sdk.yml`，
  装配期已知绝对路径——SDK 每次调用重读并全量校验所有角色，坏配置在
  发车闸前死）；`--role` 与槽位一一对应。
* YAML 骨架按分型两式（工具授权矩阵：提议型无测量设施吃 brief 出提案；
  租借型租期内自跑实验闭环）：

```yaml
version: 1
backend: {adapter: claude, model: sonnet}
roles:
  serving-agent:                      # 提议型
    system_prompt: {inline: "你是 serving 域代理……"}
    tools: {builtin: [read_file, search, write_file, edit_file]}
  serving-agent-leased:               # 租借型＝左列 + shell
    system_prompt: {inline: "你是 serving 域代理（租借期自测）……"}
    tools: {builtin: [read_file, search, write_file, edit_file, shell]}
```

* 启动器职责：读 brief（我方 schema 校验）→ prompt＝brief 全文＋指路 →
  路径围栏（workspace/result_path 须在 run 根内）→ `AgentSDK.run_role`
  调起 → **对账**（结构化声明 vs 盘上 `result.json`，不一致＝域违约
  非零退出；启动器不代写不代改）。
* `invocation_id`＝`brief_id:REAP 标`（启动器从 spawn 注入的
  `TUNER_DOMAIN_REAP_MARK` 取）——同轮重发车不撞 trace 目录；SDK trace
  落 `<run_dir>/agent-sdk/invocations/<hash>/`（审计面，collect 永远只看
  盘上事实）。
* 会话纪律：每次调用新会话（CC 原生 resume 不接——**产物即状态**，
  续跑＝新 brief 新调用）；`subagents`/`tool_registry` 不配（v1 单兵）。
* 轮次帽缺口：SDK 公共参数暂无 `max_turns`（索件中）——过渡期靠时限
  硬闸兜底（`TUNER_DOMAIN_E2E_TIMEOUT_S`＝租约−收队余量）。
* CLI 单源：机器用 `TUNER_CLAUDE_EXE` 钉非缺省 claude 时，spawn 会同值
  透传 `CLAUDE_CODE_EXECUTABLE`（SDK 弹头与老弧跑同一份 CLI）。

### 1.3 KERNEL 槽位 impl=agent 注册样例（外部 kernel agent 接入）

KERNEL 槽位的 `impl=agent` 形态走**同一注册面**（`impl` 键见 §1；`{run_root}`
为 argv 可选占位，仅需要 run 级坐标的插件携带）：

```json
{
  "kernel": {
    "entry": "kernel-agent",
    "impl": "agent",
    "form": "propositional",
    "invocation": [
      "/opt/venv/bin/python", "-m",
      "msagent.tuner_orchestrator.domains.kernel_agent_entry",
      "--config", "/data1/xm/msagent/resources/configs/agent-sdk.yaml",
      "--brief", "{brief}", "--run-root", "{run_root}"
    ]
  }
}
```

* **弹头分工**：`kernel_agent_entry` 是进程桥——spawn/collect/租约梯/REAP
  照旧；它把 argv 桥到 `msagent.kernel_agent.launcher.invoke_kernel`
  （async 库函数），独立审查回调＝脊柱验账器（只看交付证据不看会话）。
  agent 的全链行为规范见其角色 prompt（`resources/configs/default/prompts/
  roles/kernel/agent.md`）与支持库 CLI（`python -m msagent.kernel_agent
  --brief <路径> --run-root <根> <子命令>`）。
* **租约单源**：spawn 租约＝brief 的 `process.deadline_wall_clock_s`＋
  flush 让位（agent 自停预算同源，与注册件 `lease_window_s_default`
  不互抢）。
* **测试计划书策展（v1 人工）**：agent 消费一份由脊柱侧预先准备的
  kernel_context（隔离源码树/文件清单/cases/测量命令/独立 reference）。
  摆放约定＝run 根 `kernel_context/` 目录：其中每份文件由入口物化钩
  自动进 brief 的 `shared_evidence.prior_artifacts` 与
  `process.read_only_paths`（agent 侧两道引用检查都过）。**目录缺席＝
  零注入＝agent 大概率报 needs_input 停车等补料**（BLOCKED 可解除：
  补料＋移走该次调用的 `kernel_result.json` 后 resume --unblock）。
* **凭证纪律（装机硬性要求）**：agentcallsdk 的凭证面支持工作目录
  `.env`——**NPU 机与 run 目录禁写 `.env`**；API key 一律经启动环境
  变量注入（`ANTHROPIC_API_KEY` 等，导出面优先级高于 .env，不写文件
  机制照跑）。「key 现抓不落盘不打印」纪律优先于任何便利配置。
* v1 边界：`form=propositional`（grant null——租借型让渡/收回/
  baseline_inventory 策展候重测窗同批）；msprof/cannbot 两 MCP 是外部
  服务，装机现场缺了 agent 会如实报错、不阻塞交卷。
* **impl A（internal）冻结政策**：进程内 kernel 实现不再演进（bug-fix
  only）——新 run 一律按上表注册 `impl=agent`；`impl=internal` 仅保留给
  老 run resume 兼容与 A↔B 回退（可插拔验收定义要求两向切换）。进入
  internal 形态时事件流自报 `kernel_impl_notice`（新 run 误走冻结路径
  当场可辨）。
* **needs_input 恢复**：agent 报缺料停车（BLOCKED_KERNEL_NEEDS_INPUT）
  后，补齐所缺材料（如 `kernel_context/` 策展目录）＋移走/改名该次调用
  工作区的 `kernel_result.json`，`resume --unblock` 续跑——首拍 collect
  确认旧进程无可收后自动换发车尝试号重调 agent。

## 2. 输入：`handoff_brief.json`

spawn 把 brief 落盘到你本轮工作区
`<run_dir>/domains/<domain>/c<cycle>-r<round>/handoff_brief.json`，
并把**你的进程 cwd 设为该工作区**。只经 `{brief}` 给你路径——不要
假设别的取道。

结构（装配器 `build_domain_brief`，`schema_version` 恒 `"1.3"`）：

| 段 | 内容 |
|---|---|
| `identity` | 模型（name/path/dtype/quantization/parallelism——旗标单源抄送）／框架（name/versions）／硬件（**v1.2④ `nodes[]` 拓扑**，单机＝恰一项；缺席键不臆造） |
| `objective` | `user_goal`（显式目标或 `{"declared": false}`）／`maximize` 主轴／`constraints`（golden 门槛、无回退轴、禁改面） |
| `workload` | 负载形态（isl/osl/conc/anchor_point） |
| `baseline_reference` | `effective_config`（serving_flags/env/launch_recipe/code_edits）＋ **v1.2① `launch`**（完整可复现起服面：argv/env/recipe_ref/multi_node）＋ `metrics` ＋ `noise_band_pct` ＋ `artifacts_dir` |
| `measurement_protocol` | judge 判式／scoring 文字钉（same-window same-machine pair, median of 3, candidate vs baseline）／warmup_runs/measure_runs／golden_check／bench_protocol（**v1.3 引用形**：`{tool, tool_version, spec_file{path, sha256}}`——量具口径全量在 run 级 `bench_spec.json`，各域同引同 hash、经 read_only_paths 只读、全段锁定；自测复现读它，旋钮是服务参数不是量具参数） |
| `resource_grant` | **分型面**：propositional＝`null`；leased＝§5 租借面 |
| `shared_evidence` | **v1.2③ `prior_artifacts`**：上一轮产物路径数组（首轮空）。只引**真读过**的（§4.2） |
| `process` | `workspace_dir`／`scratch_dir`／`evidence_dir`／`result_path`（你交卷的唯一路径）／`read_only_paths`（读侧白名单：resolved/baseline/prior/spine 自家产物）／`deadline_wall_clock_s`／`budget.max_turns`／`prior_state` |

**读侧纪律（fail-closed）**：brief 读不出/关键面缺失＝stderr 报因、
退出码 2、**不写 result**。半份回账比没有回账危险——collect 侧按
「无卷退出」处置，不会把坏卷错记成失败轮。不要猜、不要补缺键。

## 3. 环境契约：恰好五键

你的进程 env＝底表整表（编排器不删你继承的 PATH 等）＋注入差集，差集
封闭为五键（`spawn_env_table`）：

| 键 | 语义 |
|---|---|
| `NPU_VISIBLE_DEVICES`／`ASCEND_RT_VISIBLE_DEVICES` | 租借卡面（**leased 型才注入**；propositional 不租卡故不注入） |
| `TUNER_DOMAIN_E2E_TIMEOUT_S` | **内层自停预算**（秒）。真插件**必须读它**：到期前把自己的 result flush 出来。之后还有 180s 宽限——那是给 collect 让位的，**不是你的余量** |
| `TUNER_DOMAIN_REAP_MARK` | 收割标记：脊柱超窗后用它核账/清残。别依赖自己被温柔等待 |
| `TUNER_COMPONENT` | 归因标记：黑盒内 LLM 花费按它归因到域轮。诚实申报你的轮次（§4.2） |

## 4. 输出：`result.json` ＋ `proposals/`

### 4.1 交付纪律

* **原子落盘**：临时件＋rename（`os.replace`）——读到的必是完整件。
  半写卷会被 spawn 闸①隔离重发，原子写从源头杜绝「读到半份」。
* **路径制**：提案逐支先落 `proposals/<id>.json`，result 的
  `proposals` 字段只放**相对路径**数组（相对 `workspace_dir`）；
  result 最后交。
* **priority 序即回账序**：小者先测（脊柱按此序吸收进测量队列）。

### 4.2 诚实面（参考插件的示范价值）

* `internal_validation.self_tested=False`——没自测就不冒充自测过
  （`protocol`/`observed` 相应置 null）；
* `claimed_summary` 全 null（无内部迭代时）——claims 列归脊柱实测，
  **双锚记账**：claims 与 measurements 两列分记，声明永不冒充判定。
  有内部迭代的代理才填 `iteration_log`（路径）与
  `claimed_summary.best_round`（**v1.2②**）；
* `provenance` 如实申报：`agent.runtime`（"python-stub"/"llm-agent"…）、
  `turns_used`（LLM 轮数）、`timing.wall_clock_s`（**整秒口径**——
  预算账本扣账依据）、`budget_exhausted`；
* `expected_effect` 是**声明位**：有启发式数值就给，`confidence`
  如实标（确定性启发式＝low）。

### 4.3 词表门（拒收即验账）

* **result 顶层十键**：`schema_version/brief_id/status/status_detail/
  identity_echo/proposals/iteration_log/private_state/claimed_summary/
  provenance`，表外键具名拒。**控制面（control/state_summary/requests 等）
  与审批面（approved/promotion/archival）没有键位**——四动由脊柱自判
  （五裁①）。自带 `measurements` 同样拒收（测量主权在脊柱）。
* **private_state＝自寄信盲转槽（§2 段语义 4）**：域私有载荷的指针
  （null 或**相对工作区**的非空路径串——绝对路径拒）；载荷本体
  （内容/格式/大小）全归你，脊柱不解析不校验。唯一脊柱动作＝同域
  reloop 时原样挂进下一轮 brief 的 `read_only_paths`——**单消费者铁律**：
  只同域下一轮读，盲转通道不是域间暗道（跨域共享走 shared_evidence）。
  缺失/坏路径＝无续跑记忆、代理自负其咎、不拦终审。**记忆面三通道**：
  `prior_state`（上一轮 result 路径——读上轮全卷）、
  `shared_evidence.prior_artifacts`（脊柱策展的跨域产物）、
  `private_state`（自寄信盲转——只有你自己读得懂的那份）。
* **status 五态**：`completed/partial/exhausted/failed/needs_input`。
  合法负路径：`exhausted`＝确定性扫描面穷尽，**不得携带提案**，
  `status_detail` 点名穷尽面。
* **提案四型**：`config_snapshot/serving_flags/env/files`；提案键全
  closed，`approved/adopted/outcome/measured_delta_pct` 一律拒
  （自晋升与自测读数无键位）。
* `identity_echo` 从 brief.identity 抄送（值比对挂 v2——五裁⑤），但
  回声键不齐＝brief 不成形，fail-closed。

## 5. 分型：propositional 与 leased

**分型只差 `resource_grant` 段**。leased 型拿到租借面（v1.2④）：

```json
{
  "nodes": [{"host": "npu115", "cards": [4, 5]}],
  "service_ports": {"npu115": [8008, 8009]},
  "lease_window_s": 3600,
  "ownership": "租借期内卡/端口/服务全权…",
  "release_terms": "到期或交卷即收回；脊柱收回后验占用清零",
  "self_test": "租借内允许自测；数值只作 internal_validation（声明），终审归脊柱 pair"
}
```

* 租借三契约：期内**全权**（起停自由；脊柱自家 serve 已让渡停机）；到期
  **收回**；自测**只算声明**（internal_validation），终审归脊柱 pair。
* **leased 快照纪律（开放点五）**：leased 型的 `proposals` 必须是**恰
  一支可装载的 `config_snapshot`**——快照不拆支。propositional 型才交
  多支增量提案。
* 交卷即视为释放：到 `result_path` 写完整卷就结束，不要留占用。
* **分型景观（KERNEL 槽位化档裁⑫）**：目标态＝**全槽位租借型**——
  SERVING/QUANT/HYPERPARAM 域真 agent 与 kernel agent 各自自带实验闭环；
  提议型＝过渡/测试形态（SB2 参考插件与现役 KERNEL impl A 是仅有的
  两个提议型实现）。切换经注册面（届时按契约变更流程入键）、脊柱
  码面零改——你的插件按本档契约写好，从提议型测试载体切到租借型
  真 agent 时 I/O 面不变。

## 6. 多机接入注意事项（v1.2④）

* **v1 机器面按单机全弧先行分期**（契约档开放点 10）：`identity.hardware`
  的 `topology` 恒 `"single_node"`、`nodes` 恒恰一项、
  `baseline_reference.launch.multi_node` 恒 `null`；`interconnect`
  无单源、缺席不臆造。多机插件作者**按单机全弧开发**，键面结构已为
  `nodes[]` 备好——多机机器面开放时输入结构不翻版。
* 节点键控以 `host` 为准：`nodes[i].host`／`service_ports` 的 host 键、
  `identity_echo.nodes[i].host` 三处必须对得上——回声逐节点抄送，
  不臆造拓扑。
* `NPU_VISIBLE_DEVICES` 是**本机视角**的卡面：租借多节点时每节点进程
  各拿各的卡面，不要假设跨节点可见性。
* 多机（跨节点）凭证不落盘、不进 brief、不进 env——黑盒内一切凭证
  走运行时凭据链（脊外侧），插件侧不存在可持有凭证的键位。

## 7. 调试：常见拒收形态对照

| 形态 | 机制 | 处置 |
|---|---|---|
| 「不在 result 顶层词表内」 | 你加了 v1 词表外的顶层键 | 删键；确需→契约变更流程（契约档），不是多写一个键的事 |
| 「不在条目词表内（注册清单不挂 mapper…）」 | `domain_plugins.json` 条目加键 | 同上——表外键具名拒，**fail-closed 整份降级**，别指望静默跳过 |
| exhausted 携带提案被拒 | 「exhausted 不得携带提案」交付纪律 | 穷尽就空手交卷＋`status_detail` 点名穷尽面 |
| 交卷后再被重发 | 半写卷被 spawn 闸①隔离重发 | 原子写（§4.1）根治；确认无 `.partial-*` 残件 |
| 无卷退出（stdout 尾回传） | 退出码 2＝brief 不可用、未写 result | 读工作区 `spawn.stderr.log` 报因；brief 关键面缺失时别猜别补 |
| 坏一支拒一支、整轮照走 | collect 对提案逐支验账 | 坏支会被点名（`proposals_rejected`），好支照收——别因怕坏支而少交 |

## 8. 活样例与机器钉

* **参考插件**：`msagent.tuner_orchestrator.domains.serving_config_stub`
  ——确定性参数扫描桩，注册真装载、调起真子进程、回账真验账，只有
  插件内容是确定性的。它的 docstring 即一份「拿到 brief 之后怎么交一份
  过验账的 result」的范文。
* **全链一弧测试**：`test_domain_reference_plugin.py`
  `::test_full_chain_registered_stub_through_a_real_process`——从注册
  到脊柱吸收的完整弧，拿它当集成环境的样读。
* **三重防线八钉**：`test_domain_untrusted_discipline.py`——§0 三条
  防线的机器形态。改脊柱域面时它先红；接插件时它是你要遵守的边界。
