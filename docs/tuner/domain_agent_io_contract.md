# 域代理 I/O 规约（接口文档）· v1.4

> 当前轮次／时间语义见 [预算控制](budget_control.md) 和 [角色接入流程](role_budget_integration.md)：process.budget_control 同时传递两类上限；cap 允许提前结束；workflow 不按预算强制终止角色。下文租约超时及精确配额描述仅供旧任务兼容参考。

> 新轮次模式使用 brief schema `1.5`（`process.round_budget`）与 result schema `1.4`（`round_usage`）；字段、持久化验证器接口及兼容规则见 [总业务轮数控制](round_budget.md)。下文旧 schema 说明用于未分配轮次的调用。

> 当前接入流程见 [Role 接入开发指南](role_integration_guide.md)。brief schema 为 `1.4`，result schema 为 `1.3`。当前 kernel 已进入统一域链，各角色在租期内自行测量并选择最佳方案；本文部分“交卷后脊柱 pair 终审”的历史流程描述不代表现役域轮行为。字段与校验边界以实现及新指南为准。

> **面向对象**：接入 tuner_orchestrator 的外部 agent 作者（kernel、serving、quant、hyperparam）。
> **定位**：字段级接口参照——每个键的型、必填性、词表、语义，与本仓实现
> （`src/tuner/domains/`：`brief.py`／`result.py`／
> `verify.py`／`handoff.py`）**同 commit 同版**；字段以本仓实现为准，
> 档码漂移时同步修正文档。
> **上手向姊妹篇**：`domain_plugin_guide.md`（怎么写一个插件、环境契约、
> 租借纪律与调试）——本档不重复其内容，只做查表面。

---

## 0. 调用模型（一页总览）

```
脊柱（tuner_orchestrator）                      域代理（你）
─────────────────────────────                  ─────────────────────
1. brief 落盘 workspace/handoff_brief.json
2. 按注册件 invocation 调起你          ──────►  3. 读 brief（唯一输入通道）
   （{brief} 替换为绝对路径，                  4. 干活（读侧只碰白名单）
    cwd＝你的 workspace）                     5. 正结果写恰一份 `config_snapshot` 提案；负结果可不写提案
                                              6. result.json 原子写到
                                                 process.result_path（唯一
                                                 输出通道），最后交
7. collect 收账＋verify 验账        ◄──────
8. 脊柱 pair 实测判卷（测量主权在脊柱）
```

**三条铁律**（全部有机器门，违者具名拒收）：

1. **handoff 是唯一输入通道**——brief＋env 五键＋read_only_paths 白名单；
   脊柱内部接口不经任何面渗入（env 注入差集封闭、argv＝注册件原样）。
2. **result 是唯一输出通道**——顶层词表封闭，控制面/审批面/自带测量
   没有键位。
3. **测量只在脊柱**——claims 永不进门（判卷入参无 claims 通道）；
   你的一切数值声明只进 `claimed_summary`/`iteration_log` 诊断位。

### 0.1 KERNEL 槽位（同一租借型契约）

KERNEL 与其他域一样，通过代码登记表接入外部 agent，复用 `domain.spawn`、
`domain.collect`、任务书和回账验收。它在 `DOMAIN_KERNEL` 相位运行：

- 任务书落在 `kernel/c<cycle>-r<调用次数>/kernel_brief.json`，其中
  `resource_grant` 包含卡、端口和租期；调用次数由 KERNEL 槽位独立计数。
- agent 在租期内自己迭代、测量并选择最佳配置；正结果交一支
  `config_snapshot`，负结果（`needs_input`／`exhausted`／`failed`）可零提案。
- PRELUDE 只完成环境核对与模型基线，随后直接进入 KERNEL。profiling 采集、
  解析与分析由各角色自行组织；编排器不生成画像，也不自动扫描旧采集目录。
  需要传递的已有证据须显式列入 `shared_evidence.prior_artifacts` 和读取白名单。
- `process.result_path` 指向同工作区的 `kernel_result.json`；回账仍由
  `verify_domain_result` 验收。旧的内置实现和提议型切换已删除。

### 0.2 中断与续跑协议（KERNEL 槽位，2026-11-18 起）

brief／result 两条通道之外，KERNEL 的进程面另有两份**工作区内**的状态件。
它们不是契约输入输出（不进 brief、不进 result），而是「这次调起活着没有、
走到哪了」的记账面——脊柱据此决定是重发、续跑，还是停下来叫人。

| 件 | 写者 | 内容 |
|---|---|---|
| `kernel_exit.json` | kernel 进程（启动时落 `running`，终态原子改写） | `state`（running/succeeded/failed）、`reason`、`message`、`signal`、`exit_code`、`attempt_id`、`pid`、`last_completed_round`。脊柱显式停止主进程时另带 `stop_source`。若主进程已退出且显式停机实际清理了残留子进程，则保留原退出原因，并附 `orphan_cleanup`（`source` 和 `reaped_pids`）。 |
| `.kernel-checkpoints/latest.json` | kernel 进程，经 `python -m domain_agents.kernel … checkpoint` 发布 | `round`（已完成轮号；`-1`＝尚未过基线）、`decision`（baseline/keep/rollback）、`best_round`、`evidence`，以及该轮工作区内容的内容寻址快照 |

`reason` 词表：`invalid_brief`（brief 读不出或不合法）／`invalid_state`（开跑前
的状态门拒收：检查点坏、工作区属于别的 brief、已交过终态回执）／`oom`／
`interrupted`（SIGINT）／`signal`／`timeout`／`cancelled`／`sdk_error`／
`exception`／`process_exit`／`process_lost`（进程没来得及记终态）。

**脊柱这侧的规则**（实现在 `executors/domain.py` 与 `coordinator.py`）：

1. **收账等终态**：result 文件在场也不算交卷，要等 `kernel_exit.json` 落终态
   ——agent 可能先写完 result 才死在 SDK 收尾或独立审查上。
2. **重试即续跑**：第 N（>1）次发车前核对冻结 brief 与上次进程记账**一字
   不差**（不一致＝契约拒，机器不改冻结面）；归档上次死因到
   `kernel-exit-attempt-{N-1}.json`、按上次的收割标识清残留子孙、有检查点
   就给 argv 追加 `--resume`。续跑时 agent 的 scratch／evidence／登记过的源码
   目录从检查点整体恢复，半截 result 删除，提示词告知从第 `round+1` 轮开始。
3. **一败即停 vs 自动重试**：死因结构性不可自愈（`invalid_brief`、
   `invalid_state`、检查点读不出）或与上次逐键一致时，第一次失败就停泊并
   点名判据；其余死因按既有失败上限自动重试（瞬时网关信号另走退避面）。
4. **事件面**：中断落 `kernel_attempt_interrupted`（带尝试号、`reason`、
   `last_completed_round`、是否判了人工类），续跑落
   `kernel_attempt_resumed`（带尝试号与接点轮号）。停泊文案（含续跑承诺与
   工作区路径）落 `run_stopped.detail`，也经 `tuner status` 回显。

**两条边界**：没有已发布轮次时续跑等于用同一份 brief 从零重做（不许许诺
「从第 N+1 轮继续」）；处置若需要改 brief（资源授权／计划／目标）就**不能**
续跑，只能新调一次 agent（新工作区，本次检查点作废）。

本协议目前只对 KERNEL 槽位生效（判据＝登记表 `invocation` 指向
`domain_agents.kernel.kernel_agent_entry`）。其他域 agent 不写这两份件时，
行为与此前完全一致（无卷退出／租约到期两条既有路径）。

### 0.3 其他域 agent 接入中断续跑：前置条件与要实现的三件

想获得「中断后从已完成轮次续跑」的能力，一个域 agent 要满足以下全部条件。
**前半件是脊柱侧的前置改动，agent 单方面做不了**；后三件是 agent 侧的完整义务。

**前置（脊柱侧）**：两处生效判据目前都钉死在 kernel——spawn 侧
`_is_kernel_entry`（`executors/domain.py:544`，要求槽位名是 `kernel` 且 argv
含 `-m domain_agents.kernel.kernel_agent_entry`）与 collect 侧
`slot == "kernel" && spawn.json 的 kernel_exit_protocol == 1`
（`executors/domain.py:1193`）。接入前须先把这两处泛化成登记表声明（例如给
`DomainEntry` 加协议位），属于脊柱侧改动；泛化时两个文件名（`kernel_exit.json`、
`.kernel-checkpoints/`）当前是脊柱的固定读点，不随槽位变。

以下三件为泛化后 agent 侧的义务（kernel 的现役实现可作参照：
`domain_agents/kernel/lifecycle.py` 与 `checkpoints.py`）。

**件一：退出报告 `<workspace>/kernel_exit.json`**——每次尝试的生死记账。

生命周期：agent 进程**启动即写** `state:"running"`；退出前原子改写终态。
原子写纪律＝先写临时文件再 `os.replace`——任何时刻盘上都是完整一代，
被杀在写一半也不留半份。格式（JSON，全键）：

```json
{
  "version": 1,
  "domain": "<注册键，如 serving>",
  "run_id": "<与 brief 同源>",
  "brief_id": "<与 brief 同源>",
  "brief_sha256": "<冻结 brief 全文的 sha256，64 位十六进制>",
  "attempt_id": "<本次尝试标识＝发车时注入的环境变量 TUNER_DOMAIN_REAP_MARK>",
  "pid": "<agent 进程本体的 os.getpid()>",
  "state": "running | succeeded | failed",
  "reason": "<失败原因，词表见 §0.2；成功时为 null>",
  "message": "<错误原文，上限 4096 字符>",
  "exit_code": 1,
  "signal": null,
  "last_completed_round": "<已发布的最后完整轮号；从未发布过＝null>"
}
```

**身份三键对不上＝白写**：脊柱按 `pid`＋`attempt_id`＋`brief_sha256` 核对这份
报告是不是本次发车那个进程留下的。对不上时脊柱只能判 `process_lost`，真实
死因被丢弃。由此两条硬纪律：报告必须由 agent 进程**本体**写（经会另起子进程
的壳转发启动的进程，壳的 pid ≠ 本体 pid，报告必对不上）；`attempt_id` 必须取
自 `TUNER_DOMAIN_REAP_MARK` 环境变量而不是自己生成。

`reason` 决定脊柱什么时候停：`invalid_brief`／`invalid_state`（结构性不可
自愈）一败即停；其余 reason 两次相同才停。agent 不实现停泊，但要预期自己
写的 reason 有这个后果。

**件二：检查点 `<workspace>/.kernel-checkpoints/latest.json`**——已完成轮次
与该轮工作区内容的快照。

语义先说清：**发布＝轮边界**。续跑时脊柱把快照 `roots` 列的目录**整体换回**
快照内容，快照之外的一切剪除——中断那一轮没发布就丢、该轮重做，这是设计。
想要保住的中间状态，必须在轮末发布进检查点。格式（JSON，全键）：

```json
{
  "version": 1,
  "brief_sha256": "<同退出报告>",
  "round": -1,
  "decision": "initial | baseline | keep | rollback",
  "summary": "<非空人话：本轮结论、当前 best、下一步>",
  "evidence": "<本轮证据文件，相对 evidence_dir 的路径>",
  "best_round": null,
  "model_best_round": null,
  "plan_ref": null, "plan_sha256": null, "plan_paths": null,
  "source_dirs": [],
  "roots": ["evidence", "proposals", "scratch"],
  "entries": { "<相对路径>": {"sha256": "<64位>", "mode": 420} },
  "checksum": "<以上全部字段（除 checksum 自身）整体的 sha256>"
}
```

- `round`：`-1`＝初始（尚未过基线），`0`＝基线，此后逐轮 +1、不许跳号；
  `decision` 与 `round` 联动（`-1` 只能配 `initial`，`0` 只能配 `baseline`，
  之后 `keep`/`rollback`）。`best_round` 记检查点所保留的实现轮号，基线和保留取本轮。
  kernel 的证据 JSON 可选 `scope`，默认 `operator`，此时回退沿用当前最佳实现。
  `scope: "model"` 表示模型外层判定，模型保留更新独立字段 `model_best_round`，
  模型回退使用该轮作为目标。基线发布后模型最佳轮初始为 0。旧检查点及其他域可省略
  `model_best_round`，kernel 读到缺省字段时以第 0 轮作为已知模型基线。
- `entries` 是 `roots` 各目录的逐文件清单，三种条目形态：目录 `{"dir": true}`、
  常规文件 `{"sha256": …, "mode": <权限位>}`、软链 `{"link": "<目标>",
  "directory": <bool>}`。文件内容存在同目录 `objects/<sha256>`——内容寻址、
  写后不可变（先写临时件、校验 hash 相符、再 `os.replace` 落位）。
- `plan_ref`/`plan_sha256`/`plan_paths` 是 kernel 的隔离计划设施专用键，
  其他域恒 `null` 即可；`source_dirs` 用于「默认三目录之外的可改源码目录」
  登记（登记时机＝基线发布前），全在 scratch 内干活则恒空表。
- 发布纪律：`evidence` 必须是 evidence_dir 内**已落盘且非空**的实文件；
  写入走原子发布。建议开跑前先发一份 `round:-1` 的初始检查点（kernel 的
  做法），让开场即死的尝试也有恢复基底。
- 续跑时的工作区恢复由 agent 自己实现（参照 `checkpoints.py` 的 `_restore`：
  全部先物化到临时目录校验、逐件核对 sha、再整根换装——中途被杀则快照仍是
  权威、下次重做恢复）。

**件三：argv 认 `--resume`**。脊柱判定有检查点时会给 argv 追加该旗标：

- 带 `--resume` 且检查点在场：恢复工作区、删除半截 result（一份旧 result
  会被当成已交卷，必须清掉重新交）、从 `round+1` 继续、重置自己的预算时钟。
- 带 `--resume` 但检查点不在场：如实报错退出（落退出报告，
  `reason` 用 `invalid_state` 形态），**不静默从零跑**——从零跑冒充续跑会
  把「已完成到第几轮」的账做乱。
- 不带 `--resume` 而工作区已有检查点或终态报告：**拒收退出、一个字节不写**
  ——那是误发的车，写了会覆盖上一次尝试的真死因（历史不可复得）。

脊柱侧已实现、agent 无需关心但要有预期的行为：收账等终态（result 写完不算
交卷）、重试核对冻结 brief 一字不差、归档上次死因到
`kernel-exit-attempt-{N-1}.json`、按收割标识清残留子孙进程、停泊与事件面
（见 §0.2 规则 3/4）。


---

## 1. 输入：`handoff_brief.json`

- **位置**：`<run_dir>/domains/<domain>/c<cycle>-r<调用次数>/handoff_brief.json`
  （KERNEL 槽位为 `<run_dir>/kernel/c<cycle>-r<调用次数>/kernel_brief.json`）；
  两者均在 `process.workspace_dir` 内，你的进程 **cwd＝该工作区**。
- **型**：单 JSON 对象；`schema_version` 恒 `"1.4"`（result 仍为 `"1.3"`——
  本次加键只动 brief 侧，两侧版本各自独立）。
- **顶层 14 键全必填**（元信息 6 键＋八大段），表外加键＝契约变更。

### 1.1 元信息（6 键）

| 键 | 型 | 语义 |
|---|---|---|
| `schema_version` | `"1.4"` | 版本对账（更版＝契约变更） |
| `brief_id` | str | `brief-<domain>-c<cycle>-r<round>`——result 对账键；同轮重生成不换（崩溃恢复重发车场景） |
| `run_id` | str | run 目录名 |
| `domain` | str | 槽位名：`serving`/`quant`/`hyperparam` 或 `kernel`（同一 schema） |
| `cycle` | obj | `{macro_cycle: int, round: int}`——`round`＝该槽位**自己**被调起的第几次（各槽位独立计数，不是盘面候选弧轮），`macro_cycle`＝宏周期锚点 |
| `caller` | str | `spine:tuner_orchestrator@<code_id>`（码面指纹，审计面） |

### 1.2 `identity`——我是谁

| 路径 | 型 | 语义 |
|---|---|---|
| `identity.model.name` | str | 模型名 |
| `identity.model.path` | str | 模型绝对路径 |
| `identity.model.dtype` | str? | 旗标单源抄送（解析不出＝缺席，不臆造） |
| `identity.model.quantization` | str? | 同上 |
| `identity.model.parallelism` | obj? | `{tensor_parallel: int, …}`（int 旗标面） |
| `identity.framework.name` | str | 恒 `"vllm-ascend"` |
| `identity.framework.versions` | obj | `{vllm, vllm_ascend, torch_npu, cann}`（盘面键名已归一） |
| `identity.hardware.topology` | str | v1 单机恒 `"single_node"` |
| `identity.hardware.nodes[]` | list | 每节点 `{host, role, npu, cards[], memory_gb_per_card?, container?}`——多机键面备好不翻版（开放点 10） |

### 1.3 `objective`——干什么

| 路径 | 型 | 语义 |
|---|---|---|
| `objective.user_goal` | obj | 显式目标＝`{metric, op, value, declared: true}`；未声明＝`{declared: false}`（判式回落「打过基线读数」） |
| `objective.maximize` | str | 主轴（缺省 `throughput_qps`） |
| `objective.constraints.golden_pass_required` | bool | 精度门槛在不在 |
| `objective.constraints.no_regression_axes` | [str] | 无回退轴（轴词 `ttft`/`tpot`/`itl`）——**相对**基线不许涨超 5% |
| `objective.constraints.latency_slo` | obj | **v1.4**：延迟**绝对**上限 `{ttft?: ms, tpot?: ms}`；空对象＝未声明。轴词封闭（`ttft`/`tpot`），值须正数。**只有 hyperparam 的 brief 会填充**（来源 `e2e_config.optix`）；kernel/quant 恒为空对象 |
| `objective.constraints.forbidden_changes` | [str] | 禁改面（缺省含 `tp_degree`） |

**延迟 SLO 的作用域**：声明面在 `e2e_config.yaml` 的 `optix` 段，只作用于
hyperparam（OptiX 服务参数寻优）；kernel/quant 不感知，`no_regression_axes`
也不由其派生。**两道延迟门并列**（由拿到非空 `latency_slo` 的域评估器判）：
`no_regression_axes` 比基线（相对，5% 带），`latency_slo` 比用户给的绝对数。

### 1.4 `workload`——什么负载

| 路径 | 型 | 语义 |
|---|---|---|
| `workload.isl`/`osl`/`conc` | int | 输入/输出长度、并发 |
| `workload.anchor_point` | str | `"host:cards-4-7"` 单机坐标 |
| `workload.dataset_ref` | str? | 负载数据集指针（有才在场） |

### 1.5 `baseline_reference`——跟谁比

| 路径 | 型 | 语义 |
|---|---|---|
| `.effective_config.serving_flags` | obj | 现役旗标面（键＝去 `--` 旗标名） |
| `.effective_config.env` | obj | 现役环境面 |
| `.effective_config.launch_recipe` | str | resolved.json 绝对路径（**必在 read_only_paths 内**——起服完整性契约） |
| `.effective_config.code_edits` | [obj] | 现役代码编辑账 |
| `.launch.argv`／`.launch.env` | — | v1.2① 完整可复现起服面（argv 直抄 serve_command） |
| `.launch.recipe_ref`／`.launch.multi_node` | str/null | 同 recipe 指针／单机恒 null |
| `.metrics` | obj | 轴→基线读数（同窗同机实测）。轴名自带单位：`throughput_qps`／`ttft_ms`／`tpot_ms`／`itl_ms`（延迟三轴 v1.4 起在场，基线无延迟面时缺席——不补零） |
| `.noise_band_pct` | float | 噪声带——增益判读的门槛 |
| `.artifacts_dir` | str | 基线量具目录 |

### 1.6 `measurement_protocol`——怎么算数

| 路径 | 型 | 语义 |
|---|---|---|
| `.judge` | obj | `{metric, op, value}` 终审判式 |
| `.scoring` | str | 文字钉：same-window same-machine pair、median of 3、candidate vs baseline |
| `.warmup_runs`/`.measure_runs` | int | 预热/测量轮数 |
| `.golden_check` | bool | 精度比对在不在 |
| `.bench_protocol` | obj | 量具口径引用（两形，见下） |

**`bench_protocol` 两形（v1.3）**：新 run＝**引用形**
`{tool: "aisbench", tool_version, spec_file: {path, sha256}}`——量具口径
（打多少、怎么打）全量外挂 run 级 **`bench_spec.json`**：PREFLIGHT 冻结
（e2e_config → 上游名翻译＋请求总数缺省规则）、各域 brief 同引同 hash、
经 `process.read_only_paths` 只读。键名对齐上游（`formal_requests`/
`input_tokens`/`output_tokens`/`concurrency`/`shared_prefix_ratio`…）；
spec 全段锁定、域 agent 无一键可改——改量具＝口径变更＝基线重建＋brief
重发。存量 run resume（无冻结件）＝内联形 `{tool: "aisbench", …perf 参数}`，
按现行 resolved 面走，不回改不补冻。spec 文件的字段全量见
《tuner-基准口径spec文件方案-1112》（parent-level 设计档）§2。

### 1.7 `resource_grant`——租借凭证

所有接入的 agent 均为租借型；任务书必须包含卡、端口与租期：

| 键 | 型 | 语义 |
|---|---|---|
| `nodes[]` | list | `{host, cards[]}` 租借卡面 |
| `service_ports` | obj | 逐节点端口表 `{host: [int]}` |
| `lease_window_s` | int | 租借窗（秒） |
| `ownership`/`release_terms`/`self_test` | str | 期内全权／到期收回、交卷即释放／自测只算声明（终审归脊柱 pair） |

### 1.8 `shared_evidence`——跨域共享

| 键 | 型 | 语义 |
|---|---|---|
| `prior_artifacts` | [str] | 上一**域**轮产物绝对路径（跨域续链，首轮＝空数组）。只引**真读过**的 |

### 1.9 `process`——在哪干、交到哪

| 键 | 型 | 语义 |
|---|---|---|
| `workspace_dir` | str | 你的隔离工作区（一切写入面的根） |
| `scratch_dir`／`evidence_dir` | str | 草稿/证据子目录（约定，不设门） |
| `result_path` | str | **交卷唯一路径**（域槽位通常为 workspace/result.json；kernel 为 workspace/kernel_result.json，必须按 brief 给出的路径写） |
| `read_only_paths` | [str] | 读侧白名单（resolved/baseline/prior_artifacts/**bench_spec.json 量具口径冻结件**/**上轮 private_state 盲转指针**）；预蒸馏热点摘要不再注入 |
| `deadline_wall_clock_s` | int | 墙钟预算（＝本轮租约窗） |
| `budget.max_turns` | int | 会话步预算 |
| `time_budget` | obj?null | **v1.4**：run 级时间账 `{total_s, elapsed_s, remaining_disposable_s}`；`null`＝本 run 不设预算墙 |
| `prior_state` | str?null | 上一域轮 result.json 路径（指针非内容） |

**`time_budget` 怎么用**：`lease_window_s`（本轮租约）是从
`remaining_disposable_s`（run 级可支配余量）里切出来的一片——余量里已扣掉
收尾窗与终审测量价。读它是为了知道「这是不是最后一轮」：余量只够一轮时
别开长线试验，余量为负＝连收尾都吃紧（脊柱侧发车闸已关），手上的东西收卷
交掉。不设预算墙的 run 该键为 `null`，按「没有墙钟压力」处理。

**读侧纪律（fail-closed）**：brief 读不出/关键面缺失＝stderr 报因、退出码
2、**不写 result**。不要猜、不要补缺键。

---

## 2. 环境变量（注入差集恰五键）

你的 env＝底表整表保留＋五键注入差集；资源相关键随租借凭证提供：

| 键 | 何时注入 | 语义 |
|---|---|---|
| `NPU_VISIBLE_DEVICES`／`ASCEND_RT_VISIBLE_DEVICES` | 租借期 | 租借卡面（逗串） |
| `TUNER_DOMAIN_E2E_TIMEOUT_S` | 租借期 | 内层自停预算（秒）——**必须读它**，到期前 flush result；其后 180s 宽限是给 collect 让位的，不是你的余量 |
| `TUNER_DOMAIN_REAP_MARK` | 恒 | 收尸标记（孤儿进程识别——勿改勿传子进程） |
| `TUNER_COMPONENT` | 恒 | `"domain"` |

---

## 3. 输出：`result.json`

- **写到 `process.result_path`**，**临时件＋rename 原子落盘**，**最后交**
  （提案产物件先落，result 收尾——collect 见 result 才收账）。
- **顶层十键**，词表封闭（表外加键＝契约变更）：

| 键 | 必填 | 型 | 语义 |
|---|---|---|---|
| `schema_version` | ✓ | `"1.3"` | 版本对账 |
| `brief_id` | ✓ | str | 抄 brief 的 `brief_id`（**值比对挂 v2**，v1 形状必填） |
| `status` | ✓ | enum | 五态，见 §3.1 |
| `status_detail` | — | str? | 人可读补充 |
| `identity_echo` | ✓ | obj | `{model_name, framework_name, framework_version, nodes[{host, cards}]}`——从 brief.identity 抄送；键不齐＝形状坏 fail-closed（值比对挂 v2） |
| `proposals` | ✓ | [str] | 提案产物件**相对路径**数组（相对 workspace_dir）；`[]` 合法（负结果形态） |
| `iteration_log` | — | str?null | 内部迭代账**路径**（相对工作区）；无内部迭代如实 null。账里该写什么见 §3.3 |
| `private_state` | — | str?null | **自寄信盲转槽**，见 §3.2 |
| `claimed_summary` | ✓ | obj | `{best_proposal_id, claimed_e2e_delta_pct, claimed_vs, best_round}`——全 null 合法（声明位，永不冒充判定）；可选 `claimed_latency`（§3.4）与 `claimed_throughput`（§3.5） |
| `provenance` | ✓ | obj | 仅接收嵌套结构：`{agent{name,version,runtime}, timing{started,ended,wall_clock_s,turns_used}, budget_exhausted}`；`runtime/wall_clock_s/turns_used` 不得平铺到 `provenance`，验账器会拒收；`wall_clock_s` 为整秒（预算账本扣账依据） |

### 3.1 status 五态×交付纪律（schema 层硬规则）

| status | 语义 | proposals |
|---|---|---|
| `completed` | 本轮工作毕 | **必须有**（≥1 支） |
| `partial` | 还有料可交但预算尽了 | **必须有** |
| `exhausted` | 确定性扫描面穷尽 | **必须空**（负结果不带半成品） |
| `failed` | 崩了 | **必须空**（交付不可信） |
| `needs_input` | 缺料没开工 | **必须空**（缺什么写 `status_detail`） |

### 3.2 `private_state`（v1.2 §2 段语义 4）——自寄信盲转

域私有载荷的**指针**：值＝null 或**相对工作区**的非空路径串（绝对路径
拒收；非字符串拒收）。规则：

- **载荷本体全归你**——内容/格式/大小脊柱不解析、不校验（想放什么放
  什么：内部搜索状态、缓存索引、上轮教训笔记…）。
- **唯一脊柱动作**＝同域 reloop 时**原样**挂进你下一轮 brief 的
  `read_only_paths`——不解析、不校验、不进任何门。
- **单消费者铁律**：只同域下一轮的你读得到；盲转通道不是域间暗道
  （跨域共享走 `shared_evidence.prior_artifacts`，那是脊柱策展的）。
- **失败面自负**：缺失/坏路径＝无续跑记忆，代理自负其咎，**不拦终审**。

**记忆面三通道**（一个代理能记住什么，三条道各管一段）：

| 通道 | 谁放进去 | 谁读 | 装什么 |
|---|---|---|---|
| `process.prior_state` | 脊柱 | 你 | 上一域轮 result.json 路径（上轮全卷） |
| `shared_evidence.prior_artifacts` | 脊柱（策展） | 你 | 跨域产物（链上一域的输出物） |
| `private_state`（result）→ `read_only_paths`（下轮 brief） | **你** | **你**（同域下轮） | 只有你自己懂的那份 |

### 3.3 `iteration_log` 里该写什么（算子级账）

账本体是你自己的文件，脊柱容错解析、坏件不拦终审。形状只有一条硬要求：
顶层含 `rounds` 列表。每轮建议带下面这些键——**带了脊柱就能把它汇总进
判定件与终报，不带就只能靠人去翻你的 workspace**：

| 键 | 语义 |
|---|---|
| `round` / `title` | 轮号与这轮改了什么（候选标识——起个能看懂的名字，`cand-1` 这种事后谁都认不出是哪个算子） |
| `kernel_avg_us` | 这轮的算子级耗时读数（你的测量口径，声明位） |
| `kernel_delta_pct` | 相对基线轮的算子级变化，**降耗为正**（与吞吐同向，读者不必换算符号） |
| `kernel_vs` | 跟谁比（通常 `"baseline"`） |
| `precision_pass` | 这轮精度判读结论（未判＝不写该键，不要写 false 冒充判过） |
| `measured_ok` | 这轮测量本身是否成立（崩了/超时＝false，与精度分开记） |
| `kept_internally` | 你自己有没有留下这轮 |
| `validation` | 该轮详细判据件的相对路径（逐 case 读数、命令日志等放这里，账里只放指针） |
| `ttft_ms` / `tpot_ms` | **轮级** E2E 延迟读数（毫秒）——自己跑过 E2E pair 才有；**与同行的 `kernel_avg_us` 分属两个层级**（那是算子级微秒、这是整服务毫秒），键名自带单位以示区别 |
| `ttft_reduction_pct` / `tpot_reduction_pct` | 相对 baseline 轮同轴的降幅，**正＝变快**（支持库会按 baseline 轮读数自动折算，你也可自己写） |

**算子级与 E2E 分列**：`claimed_e2e_delta_pct` 是 E2E 口径字段——算子快
20% 不等于 E2E 快 20%，没做过 E2E 测量就留 null，把算子级数字填进去会被
读成你没做过的 E2E 声明。顶层 `best_round` 填真正留下的那轮（没有就 null）。

**轮级延迟怎么交**：支持库自己测不到 E2E 延迟（它的 plan 没有 E2E 阶段），
所以两条路都行——①把 `ttft_ms`/`tpot_ms` 直接写进本地账的轮条目；②交卷时用
`--round-latency '{"baseline": {"ttft_ms": 110.2}, "cand-1": {"ttft_ms": 101.3}}'`
注入（label → 轴读数）。降幅由 baseline 轮同轴读数自动折算，缺席则不落键。
与 §3.4 的 `claimed_latency` 分工：那个是**最佳候选**的一个点，这个是**逐轮
的过程**——吞吐涨了但 TPOT 一路抬，只有逐轮账看得出来。

**负结果同样交账**：`exhausted` 说明「这些都试过、都不行」——那份试过的
清单正是它最有价值的部分。支持库的 `negative-result` 子命令会在本地账在场
时自动汇总，手写 result 的话请自己带上。

### 3.4 `claimed_latency`——TTFT/TPOT 声明面（可选）

自己跑过 E2E pair 的代理用这里交延迟数，**不要自造顶层键**：表外键一律被
验账器拒收，真测出来的数字会连带整卷一起被拒（真机实锤）。整段缺席或
`null` 都合法——没测就不填。

| 键 | 型 | 语义 |
|---|---|---|
| `ttft_ms` / `tpot_ms` | num? | **候选侧**读数（毫秒）——与 `objective.constraints.latency_slo` 的绝对上限对得上的那两个数 |
| `baseline_ttft_ms` / `baseline_tpot_ms` | num? | **基线侧**同轴读数——相对回归判读的对照面 |
| `ttft_reduction_pct` / `tpot_reduction_pct` | num? | 降幅％，**正＝变快**（名字自带方向：同一段里 `claimed_e2e_delta_pct` 是吞吐 delta、升高为正，延迟若也叫 delta 必被误读）。负值合法——变慢是诚实声明 |
| `measured_vs` | str? | 测量口径/对照说明（如 `"same-window sequential pair, 4 base / 5 cand rounds"`） |

**这仍是声明列**：脊柱的两道延迟门（`latency_slo` 绝对上限、
`no_regression_axes` 相对回归）判的是**脊柱 pair 实测列**，两列分记、永不
互换（§0 铁律三：claims 永不进门）。填这里不会让候选更容易过门，但会让
「测了什么、结果如何」在判定件里有账。

支持库：`deliver`/`negative-result` 子命令的 `--claimed-latency '<JSON>'`
旗标传整个对象。

### 3.5 `claimed_throughput`——吞吐绝对读数声明面（可选）

`claimed_e2e_delta_pct` 是吞吐的**百分比**位，但算出那个百分比的两个绝对
读数此前没有位置。真机实锤（联调 run …20261118-153829）：代理测到
`AISBench adjacent pair 157.33 -> 169.78 qps (+7.91%)`，交卷时把基线值塞进
了 `claimed_vs` 的自由文本（`"same-window AISBench baseline (base-r2,
157.33 qps) on card 8"`），而候选的 169.78 qps **一个字都没留下**——塞进
自由文本的数字机器读不出来，等于只在人眼前存在。整段缺席或 `null` 合法。

| 键 | 型 | 语义 |
|---|---|---|
| `throughput_qps` | num? | **候选侧**吞吐（每秒请求数）——键名自带单位，与 brief 的 maximize 轴同一套词汇 |
| `baseline_throughput_qps` | num? | **基线侧**同轴读数——`claimed_e2e_delta_pct` 就是这两个数算出来的 |
| `measured_vs` | str? | 测量口径说明（如 `"same-window AISBench adjacent pair on card 8"`） |

**这里不设百分比键**：吞吐的相对口径只有 `claimed_e2e_delta_pct` 一个位置。
两个能各自独立填写的百分比迟早互相矛盾，而对不上的时候没有任何判据能说哪个
对——所以本段只放原始读数，比值仍只有一个来源。写 `gain_pct` 这类键会被
按表外键拒收。

与 §3.4 同纪律：**这是声明列**，权威数在脊柱侧账本，claims 永不进门。

---

## 4. 提案产物件：`proposals/<id>.json`

路径制：result 的 `proposals` 只放相对路径，装载器逐支读盘判形——
**一支坏/重号不拦其余支**（拒一支记一支）。全键词表封闭：

| 键 | 型 | 语义 |
|---|---|---|
| `id` | str | 支标识（跨支唯一在装载层判） |
| `priority` | int | 回账序（**小者先测**） |
| `title` | str | 一行摘要 |
| `kind` | enum | `config_snapshot`/`serving_flags`/`env`/`files` |
| `change.serving_flags` | obj | 旗标面改动 |
| `change.env` | obj | 环境面改动 |
| `change.files[]` | [obj] | `{path, sha256, content}`——sha256 十六进制 64 位（防篡改门） |
| `rationale` | str | 为什么 |
| `evidence_refs[]` | [str] | 证据指针——**只引真读过的面** |
| `expected_effect` | obj | `{metric, delta_pct, confidence, conditions}`——**声明位**；confidence ∈ `high`/`medium`/`low` |
| `internal_validation` | obj | `{self_tested, protocol, observed}`——没自测就 `self_tested: false`＋后两键 null，不冒充 |
| `reversible` | bool | 可回退性申报 |
| `artifacts[]` | [str] | 随支产物路径 |

**没有** `approved`/`adopted`/`outcome`/`measured_delta_pct` 键——自晋升
与自测读数无键位（读数列归脊柱实测）。

**快照纪律**：`completed`／`partial` 的 `proposals` 必须是恰一支可
装载的 `config_snapshot`。负结果（`exhausted`／`failed`／`needs_input`）
允许零提案，不要求快照。

---

## 5. 拒收对照（验账器会说什么）

验账错误统一 `FieldError(path, field, message)` 流回（修后重交即可，
一个错误面不搞两套对账）。高频拒收形：

| message 片段 | 原因 | 怎么改 |
|---|---|---|
| `不在 result 顶层词表内` | 加了 v1.2 外的顶层键（control/approved/measurements…） | 删键；确需→契约变更流程 |
| `缺失（必填）` | 顶层必填键缺席 | 补键 |
| `应为 null 或非空字符串（载荷指针，相对工作区` | `private_state` 非字符串 | 指针是路径串 |
| `应为相对工作区路径` | `private_state` 给了绝对路径 | 改相对（锚定归脊柱） |
| `status=… 而提案为空` | completed/partial 没带提案 | 改 status 或补提案 |
| `status=… 不得携带提案` | exhausted/failed/needs_input 带了提案 | 还有料可交就用 `partial` |
| `不拆支`／`config_snapshot` | 正结果不是恰一支快照 | 按 §4 快照纪律重交 |
| `config_snapshot 不完整：快照须覆盖基线全部旗标` | 快照只带了增量旗标——整体替换语义下「没提到」等于「摘掉」，起出来的服务不是被测的那个配置 | 以 `baseline_reference.effective_config.serving_flags` 全量为底，改动在其上覆盖（§4 快照纪律） |
| `轴名不在词表内`（`objective.constraints.latency_slo`） | brief 侧延迟 SLO 轴写错（只认 `ttft`/`tpot`） | 按 §1.3 轴词改；这是**脊柱发给你的**面，出现即脊柱装配 bug，报回来 |
| `缺失（必填；不设预算墙写 null）`（`process.time_budget`） | 同上，brief 侧 run 级时间账缺键 | 同上，报回脊柱 |
| `不在 claimed_summary.claimed_latency 词表内` | 延迟声明面加了表外键（自造 `single_op_validation` 这类） | 按 §3.4 七键填；要装的东西没有键位＝走契约变更，不要自造 |
| `应为 null 或数值（毫秒）`／`毫秒读数不应为负` | `claimed_latency` 的毫秒位给了字符串/布尔/负数 | 数值型；没测该轴就不填该键 |
| `不在 claimed_summary.claimed_throughput 词表内` | 吞吐声明面加了表外键（如自造 `gain_pct`） | 按 §3.5 三键填；百分比只有 `claimed_e2e_delta_pct` 一个位置，不要再开第二个 |
| `应为 null 或数值（每秒请求数）`／`吞吐读数不应为负` | `claimed_throughput` 的吞吐位给了字符串/布尔/负数 | 数值型；没测就不填该键 |

调试总表与 stderr 取证见 guide §7。

---

## 6. 最小合法样例

**result.json**（租借期内完成优化，交付一支完整配置快照）：

```json
{
  "schema_version": "1.3",
  "brief_id": "brief-serving-c0-r3",
  "status": "completed",
  "identity_echo": {
    "model_name": "Qwen3-30B-A3B",
    "framework_name": "vllm-ascend",
    "framework_version": "0.10.1rc1",
    "nodes": [{"host": "115", "cards": [4, 5, 6, 7]}]
  },
  "proposals": ["proposals/prop-001.json"],
  "iteration_log": null,
  "private_state": null,
  "claimed_summary": {
    "best_proposal_id": null,
    "claimed_e2e_delta_pct": null,
    "claimed_vs": null,
    "best_round": null,
    "claimed_latency": {
      "ttft_ms": 101.3, "tpot_ms": 10.9,
      "baseline_ttft_ms": 110.2, "baseline_tpot_ms": 10.65,
      "ttft_reduction_pct": 8.1, "tpot_reduction_pct": -2.3,
      "measured_vs": "same-window sequential pair, 4 base / 5 cand rounds"
    }
  },
  "provenance": {
    "agent": {"name": "my-agent", "version": "0.1.0", "runtime": "llm-agent"},
    "timing": {"started": "2026-11-12T09:00:00Z", "ended": "2026-11-12T09:41:00Z",
               "wall_clock_s": 2460, "turns_used": 18},
    "budget_exhausted": false
  }
}
```

**proposals/prop-001.json**：

> **样例勘误（11-18）**：本样例原先 `kind: config_snapshot` 却只带一个旗标
> ——那是**落不了面的残缺快照**（整体替换语义下其余基线旗标会被摘掉，真机
> 曾因此起出一个监听错端口的服务、烧掉三轮 900s）。下面是改正后的形态：
> 快照以基线全量旗标为底，改动在其上覆盖。

```json
{
  "id": "prop-001",
  "priority": 1,
  "title": "max-num-batched-tokens ×2",
  "kind": "config_snapshot",
  "change": {"serving_flags": {"max-num-batched-tokens": "16384",
                               "port": 8008,
                               "served-model-name": "demo",
                               "tensor-parallel-size": 4,
                               "max-model-len": 32768},
             "env": {}, "files": []},
  "rationale": "批窗扩大摊薄调度开销",
  "evidence_refs": [],
  "expected_effect": {"metric": "throughput_qps", "delta_pct": 3.0,
                      "confidence": "low", "conditions": "静态启发式"},
  "internal_validation": {"self_tested": false, "protocol": null, "observed": null},
  "reversible": true,
  "artifacts": []
}
```

**带私载的形态**（只差两处）：result 加
`"private_state": "evidence/_state.json"`，载荷本体你自己写到
`evidence/_state.json`（内容随意）——下一轮同域 brief 的
`read_only_paths` 里会出现它的绝对路径。

完整 brief 实样：guide §2 段表＋`tests/tuner/
test_domain_brief_and_verify.py`（装配对账用例即活文档）。

---

## 7. 版本与变更

- 现行 `schema_version`：**brief＝1.4**（v1.4 增量＝目标与预算面两键：
  `objective.constraints.latency_slo` 延迟绝对上限、`process.time_budget`
  run 级时间账；v1.3 增量＝`bench_protocol` 用冻结 spec 文件引用），
  **result＝1.3**。result 侧 11-18 加过一个**可选**键
  （`claimed_summary.claimed_latency`，§3.4）而未升版——判据是**向后兼容**
  而非「形状未变」：可选键缺席合法，旧 agent 交的卷原样仍过；若改成必填
  就必须升版，因为那会让每个已接入 agent 的现有卷当场被拒。
  `iteration_log` 的算子级键面（§3.3）同理——它是外挂文件，脊柱容错解析，
  加键不动 result 形状。
  KERNEL 和其他域使用同一份契约；旧内置实现已退役。
- **进程面状态件不占 schema 版本**：§0.2 的 `kernel_exit.json` 与
  `.kernel-checkpoints/latest.json` 既不进 brief 也不进 result，加它们
  不动两侧形状、不升版；不写它们的域 agent 行为零变化。
- **加键/改语义＝契约变更**：先过 schema 评审（上游契约档更版），
  再动 `brief.py`/`result.py` 与本档——同 commit 落，不留漂移窗口。
- 词表封闭是分层的：顶层键、段结构键、枚举值（status/kind/confidence）
  各自封闭，任一层加面都是变更面。


## Kernel 补丁安装与部分交付

Kernel 的 SDK 业务返回使用正式结果文件作为唯一来源。模型只生成 text 收尾说明，SDK 自动填充完整 data_json 与 AgentResult.data，不比较两份独立生成的 JSON。宿主在安装前可将 completed 降为 partial 并追加过程缺项说明，最终结果和处理原因保存在已有交付回执。

清场、身份/完整快照、被测源码与交付版本对应、正确性、性能收益、实际安装目标和原始指纹是安装条件。搜索覆盖不足、停止凭证缺失或过期、检查点落后、Git 缺失但可靠测量快照有效时，可记录缺项并以 partial 安装；未知错误、测量损坏、版本冲突不能降级。

沿用 runtime-install.json 与 invocation_receipt.json，安装成功后直接收集。安装中断先核验并收尾或回滚，再决定是否恢复检查点；已安装版本不能被旧检查点覆盖。partial_delivery 是 Kernel 部分交付的轮次缺口原因，额度和已完成轮数仍来自正式检查点。
