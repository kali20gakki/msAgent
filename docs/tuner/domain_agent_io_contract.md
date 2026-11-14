# 域代理 I/O 规约（接口文档）· v1.3

> **面向对象**：接入 tuner_orchestrator 域槽位的代理作者（serving/quant，
> 及后续 HYPERPARAM/KERNEL 等槽位开放后的接入方）。
> **定位**：字段级接口参照——每个键的型、必填性、词表、语义，与本仓实现
> （`src/msagent/tuner_orchestrator/domains/`：`brief.py`／`result.py`／
> `verify.py`／`handoff.py`）**同 commit 同版**；上游规范单源＝
> 《tuner-域代理黑盒契约-schema-1112》（parent-level 设计档，不入 repo），
> 档码漂移以码为准并回写本档。
> **上手向姊妹篇**：`domain_plugin_guide.md`（怎么写一个插件、环境契约、
> 分型、调试）——本档不重复其内容，只做查表面。

---

## 0. 调用模型（一页总览）

```
脊柱（tuner_orchestrator）                      域代理（你）
─────────────────────────────                  ─────────────────────
1. brief 落盘 workspace/handoff_brief.json
2. 按注册件 invocation 调起你          ──────►  3. 读 brief（唯一输入通道）
   （{brief} 替换为绝对路径，                  4. 干活（读侧只碰白名单）
    cwd＝你的 workspace）                     5. 提案逐支落 proposals/*.json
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

### 0.1 KERNEL 槽位（同一契约的内部实现）

KERNEL 调优单元是**同一份契约的第一个内部实现**（impl A＝进程内提议型），
不是例外：

- **brief**：同一生成器、同一十段——跨外层进 KERNEL（PRELUDE 首入／
  域链 reloop 重入）时物化 `kernel/c{cycle}-r{slot_round}/kernel_brief.json`
  （`slot=KERNEL`、`entry=first|reloop`、`resource_grant=null`＝提议型、
  `process.result_path` 尾段＝`kernel_result.json`）；装配失败＝具名停车，
  不带半份接口进槽。
- **result**：出槽时由 adapter 物化——status 按 exit reason 五态分流
  （goal/target/handoff→completed；exhausted/no_gain/non_operator→
  exhausted；budget/max_rounds→partial；error 族→failed）、Best 的
  `config_snapshot` 提案恰一支、内部候选弧账本转 `iteration_log`
  （verdict 链差分，claim 诊断线永不进门）、`claimed_summary` 带
  best_round。**经同一验账器**（`verify_domain_result`）——多 agent
  一份契约的往返有测试钉死。
- **换实现**（impl B＝kernel agent，已接线）：经注册面切换（`impl=agent`）、
  脊柱码面零改——本节描述的 I/O 面就是两个实现共用的边界。impl A
  （internal）为冻结维护面：新 run 一律注册 impl=agent，internal 仅老
  run resume 兼容与 A↔B 回退保留（进场自报 `kernel_impl_notice` 事件）。

---

## 1. 输入：`handoff_brief.json`

- **位置**：`<run_dir>/domains/<domain>/c<cycle>-r<round>/handoff_brief.json`
  （KERNEL 槧位为 `<run_dir>/kernel/c<cycle>-r<round>/`；即你的
  `process.workspace_dir` 内）；你的进程 **cwd＝该工作区**。
- **型**：单 JSON 对象；`schema_version` 恒 `"1.3"`。
- **顶层 14 键全必填**（元信息 6 键＋八大段），表外加键＝契约变更。

### 1.1 元信息（6 键）

| 键 | 型 | 语义 |
|---|---|---|
| `schema_version` | `"1.3"` | 版本对账（更版＝契约变更） |
| `brief_id` | str | `brief-<domain>-c<cycle>-r<round>`——result 对账键；同轮重生成不换（崩溃恢复重发车场景） |
| `run_id` | str | run 目录名 |
| `domain` | str | 槧位名（域注册键 `serving`/`quant`/`hyperparam` 或 `"kernel"`——域/KERNEL 共用本 schema，闭合词表校验，分型只在 `resource_grant`） |
| `cycle` | obj | `{macro_cycle: int, round: int}`——`round`＝该槧位名**自己**被调起的第几次（各槧位名独立计数，不是盘面候选弧轮），`macro_cycle`＝宏周期锚点 |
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
| `objective.constraints.no_regression_axes` | [str] | 无回退轴 |
| `objective.constraints.forbidden_changes` | [str] | 禁改面（缺省含 `tp_degree`） |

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
| `.metrics` | obj | 轴→基线读数（同窗同机实测） |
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

### 1.7 `resource_grant`——分型面

`propositional` 型＝**null**（不租卡不起服）。`leased` 型＝租借三契约：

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
| `result_path` | str | **交卷唯一路径**（workspace/result.json） |
| `read_only_paths` | [str] | 读侧白名单（resolved/baseline/prior_artifacts/脊柱热点件/**bench_spec.json 量具口径冻结件**/**上轮 private_state 盲转指针**） |
| `deadline_wall_clock_s` | int | 墙钟预算 |
| `budget.max_turns` | int | 会话步预算 |
| `prior_state` | str?null | 上一域轮 result.json 路径（指针非内容） |

**读侧纪律（fail-closed）**：brief 读不出/关键面缺失＝stderr 报因、退出码
2、**不写 result**。不要猜、不要补缺键。

---

## 2. 环境变量（注入差集恰五键）

你的 env＝底表整表保留＋注入差集。**leased 型（租卡＋自停预算）五键
全注入；propositional 型只注入后两键**（不租卡、无自停预算）：

| 键 | 何时注入 | 语义 |
|---|---|---|
| `NPU_VISIBLE_DEVICES`／`ASCEND_RT_VISIBLE_DEVICES` | leased | 租借卡面（逗串） |
| `TUNER_DOMAIN_E2E_TIMEOUT_S` | leased | 内层自停预算（秒）——**必须读它**，到期前 flush result；其后 180s 宽限是给 collect 让位的，不是你的余量 |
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
| `iteration_log` | — | str?null | 内部迭代账**路径**（相对工作区）；无内部迭代如实 null |
| `private_state` | — | str?null | **自寄信盲转槽**，见 §3.2 |
| `claimed_summary` | ✓ | obj | `{best_proposal_id, claimed_e2e_delta_pct, claimed_vs, best_round}`——全 null 合法（声明位，永不冒充判定） |
| `provenance` | ✓ | obj | `{agent{name,version,runtime}, timing{started,ended,wall_clock_s,turns_used}, budget_exhausted}`——`wall_clock_s` 整秒口径（预算账本扣账依据） |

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

**leased 快照纪律**：leased 型 result 的 `proposals` 必须是**恰一支可
装载的 `config_snapshot`**（快照不拆支）；propositional 型才交多支增量。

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
| `不拆支`／`config_snapshot` | leased 交付不是恰一支快照 | 按 §4 快照纪律重交 |

调试总表与 stderr 取证见 guide §7。

---

## 6. 最小合法样例

**result.json**（propositional、一支提案、无内部迭代、无私载）：

```json
{
  "schema_version": "1.3",
  "brief_id": "brief-serving-c0-r3",
  "status": "partial",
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
    "best_round": null
  },
  "provenance": {
    "agent": {"name": "my-agent", "version": "0.1.0", "runtime": "llm-agent"},
    "timing": {"started": "2026-11-12T09:00:00Z", "ended": "2026-11-12T09:41:00Z",
               "wall_clock_s": 2460, "turns_used": 18},
    "budget_exhausted": true
  }
}
```

**proposals/prop-001.json**：

```json
{
  "id": "prop-001",
  "priority": 1,
  "title": "max-num-batched-tokens ×2",
  "kind": "serving_flags",
  "change": {"serving_flags": {"max-num-batched-tokens": "16384"},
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

完整 brief 实样：guide §2 段表＋`tests/skills/tuner-orchestrator/
test_domain_brief_and_verify.py`（装配对账用例即活文档）。

---

## 7. 版本与变更

- 现行 `schema_version`：**brief＝1.3**（v1.3 增量＝`bench_protocol` 改引用形＋
  KERNEL 槧位接入）、**result＝1.3**（随契约同步抬位，字段零改——KERNEL
  侧 adapter 已按本 schema 落）。
- **加键/改语义＝契约变更**：先过 schema 评审（上游契约档更版），
  再动 `brief.py`/`result.py` 与本档——同 commit 落，不留漂移窗口。
- 词表封闭是分层的：顶层键、段结构键、枚举值（status/kind/confidence）
  各自封闭，任一层加面都是变更面。
