# CLAUDE.md — msagent tuner 优化流程与修问题操作依据

> **现役入口与历史边界（2026-11-16）**：本次独立化重构后，入口是 `python run.py tuner …`，安装包不提供 `msagent` 命令。现役流程为 PRELUDE（INIT/PREFLIGHT/BASELINE/PROFILE）→外部租借型 KERNEL agent→可选域 agent→CLOSE；旧 analyst/operator 意图通道和七阶段算子流程已删除。本文 §2、§5–§7 的旧算子操作及旧命令案例是**历史取证记录，不是新 run 操作指南**；不要用新代码续跑旧相位 run，也不要手动清理任何老 run。现役命令见 `docs/tuner/tuner_cli_reference.md`，接入方式见 `docs/tuner/domain_plugin_guide.md`。部署依旧遵守“装→验→起”分开、mid-run 不装机。

> 本档由 2026-10~11 调优弧（0.5B / 27B / 30B，含 27B 复选 run#2 与生效门刀全程）实证经验固化，供后续会话跑优化流程、修问题、验证与恢复时作决策依据。结合 git log 与 run_dir 现场使用；与 `~/.claude` 记忆体系互补，本档以自足为先。

## 0. 一分钟定位

- 本仓的现役调优编排器在 `src/msagent/tuner_orchestrator/`，Python 入口为 `python run.py tuner …`；历史上曾包含昇腾 NPU Agent 工作台与 `msagent` 命令，均不是现役入口。
- 优化 run 一律在远端 NPU 机的 docker 容器内跑；本机（Windows）只写码、取证、协调。**取证真源在远端盘上，不在任何会话的转述里**。
- 现役码面：`tuner-orchestration` 分支；刀面 commit 对号见 §7。其他长命分支：`feat/tuner`（他家线，合并面见 §7 末）、`master`。

## 1. 机器与环境事实

| 机器 | 地址 | 用途 |
|---|---|---|
| 115 | `ssh root@115.120.29.0`，docker 容器 `container_xm` | 主 NPU 机：27B/30B 调优 run、skill 线 |
| 1.95 | `ssh root@1.95.122.2` | 0.5B 链、pyflow 冒烟（run195） |

- run 区：`/data1/xm/orch-smoke/tuner-<Model>-<ts>/`
- 历史 run 的存档结构（**旧七阶段 run，仅供取证，不代表新 run 的产物布局**）：
  - `events/events.jsonl` — 事件流（seq、ts、type、round_no、payload），时间线第一手
  - `state/coordinator.db` — **SQLite 取证真源**（任务 params/报文/状态，DB 直读优先）
  - `state/op-rN.json` — 轮状态（op_state、profile_retries、collect_args_signature）；`health.json`、`phase.json`、`rejected_ops.json`、`code_id.json`、`preflight.log`
  - `baseline/` — 基线量具；`round-N/tuning/<op>/` — 候选工作区（`plan.json`、`baseline.log`、`msopprof/`、`comparison.md`、`rounds/`）
  - `baseline/env_versions.json` — 软件版本快照（torch_npu/vllm/vllm-ascend/CANN），「环境变可重开」条款的基线证据（d31e589）
- CANN toolkit 9.1.0：内核系为预编译遗留件、tiling 闭源、ops-nn 全仓无源码（M0 判死依据，见 §6）。
- `max_rounds` 勘误（11-06 已根治）：launch 未传 flag 时旧面走 CLI 默认 20 而非 1；90f10ca 后五面缺省翻 None（不设上限，与 skill 模式 stop_eval 同口径），勿按 flag 名义值报数。

## 2. 历史优化弧标准链（旧七阶段；现役请勿照此操作）

```
launch 发车 → ATTRIBUTION 热点归因（候选排序）→ 选型（用户裁）→ op.plan 过门
→ op.baseline（量具基线）→ op.msopprof（剖析）→ CANDIDATE_EDIT（编辑）
→ run_test（先测后提）→ SUBMIT_RESULT → verdict 判卷 → 下一候选/下一轮/收口
```

判定门与纪律：
- **op.plan 门**：payload.args 须含 op、msopprof_args、benchmark_command、work_dir（缺一被拒 args_incomplete）。
- **先测后提契约**：编辑树会话内必须先 run_test 再 SUBMIT_RESULT，否则 op.edit 层 contract_violation（M1 假阴性教训：三方共误把好编辑判进 rejected 桶，见 §6）。
- **⑥e 申报负 FIRST**：REJECT_DECLARED_NEGATIVE 是正式负结果出口，**只认 tuning_result 的 declared_negative 字段（966d29b 分家后 converged 纯表工作态不再触发它）**、不在 env_or_build/below_threshold 豁免列表；判死档案 run 级（本 run 内判死不可复活，**新 run 可复选**——零跨 run 黑名单，候选池/判死档案全在 run_dir）。
- **熔断**：同一动作同轮失败 3 次即 run_stopped blocked（典型：msopprof 三败）。熔断≠终局，处置见 §5。
- 服务时序：run 起服后 vllm 冷加载约 5 分钟才 healthy；停泊释放端口（8007/8008）后才能复用。

## 3. 量具与判读纪律

- **噪声带先行测定**再判增益（27B E2E 实测 ~1.0-1.3%）。增益在噪声带内＝无增益（27B 终裁案例：基线中位 79.1161 vs 候选 78.3575，-0.96%≈噪声带内判无增益）。
- **E2E 判读**：同窗、同机、两侧对照；基线中位 vs 候选中位。「基线污染」误读需翻案时重跑干净窗。
- **op 级判读**：op benchmark 直读对比，不走 E2E。
- 精度 FAIL 定位观察项，不挡性能 verdict（回退判决下不影响结局）。
- 量具口径变更（如 msopprof 量具第 4 更）后，基线可比性必须重建后才能跨轮比数。

## 4. 验证 SOP（所有验证面）

**代码面**：
- 新用例 + 全量回归（当前全量基线 3084 passed，口径 `--ignore=tests/whl_validator`——该目录采集错系环境预存、validator_core 不在 venv，stash 实证与码面无关）；Windows 预存败**逐名一致＝零新增**才可豁免（storage_layout 家族系预存、历史 4↔5 摆动）；ruff 预存错不修（bf7f99a 定谳，新码面零差即可）；修 bug 须配双向对照用例（防 expected 构造错误型——修前任何正确实现都 fail 的 bug，修复用例要两个方向都验证）。

**commit 面验收制**（11-02 拍板即时生效）：
- 落码毕自 commit＋push 报 hash；验证方验 **commit 面**（不验工作区）；报数错位要认账重走。

**刀面分级**：A 级全链验收 / B 级简查，裁量归验证窗（17）。

**装机与真机**：
- **装→验→起三步分开**——验的是装进去的那份，合并执行曾换来一整轮白跑。
- **mid-run 勿装机**：run 进行中不动 NPU 机现场；装机排 post-run/停泊窗，可捎带。
- 装机单 **hash 真源化**（只列本批新刀）；装机后逐名 HIT 核对；Windows 永败项 marker 化由验证窗自落。
- 真机首验排窗由验证窗排（新码面首验跟在修面之后）。
- 预授权/无人值守链须用户当面预授，战报后置追认。

## 5. 历史算子流程修问题 SOP（只用于旧 run 取证；现役流程先查新接口）

1. **取证先行，不信报文**（OT-3b 族铁律）：执行器报文有硬编码叙事；失败 stdout 不落档；msprof 退出码 0 对坏参数也退 0。一律 DB 直读 coordinator.db、盘上真相、日志尾取证；报文只当线索不当证据。
2. **分层定位**：成稿侧（agent 写错，如转义多逃）／通道侧（转义、转运、落层）／验收侧（约定不匹配）——用**同链路成功案例对照**定谳（如 run#1 单反斜杠成功 vs run#2 双反斜杠三死＝成稿侧过转义、通道中性）。
3. **机制穷尽法**：假设逐一列举、逐个实测证伪留账（PyHccl 直调实测 -25.19% 证伪；四机制穷尽 4:0 定 M1 注入面死）；证据不足判死时列三证据清单。
4. **最小手术**：改最少的面（单键手术先例：effective 指针原值保留零洗账）；手术范围与 run 现场解耦。
5. **修复自证**：双向对照验证；改 harness 判定面时先证 bench 计时段未动、基线可比。
6. **负结果正式收口**：走 ⑥e REJECT_DECLARED_NEGATIVE，占位披露（零候选读数必须在终报披露）；判死结论写清边界（「够得着的仓库内没有」而非绝对死）。
7. **假阴性排查**：先查契约门误伤（contract_violation 是否三方共误），再查通道（claimed 失明族）。

**熔断/停泊后处置与重跑流程**：
- blocked 后先取证定根因；修复链跑通后 `resume --unblock`；**数据零重采零重解析可放行**（msopprof 案例：rank1-4 产物已新鲜在手，只补「转运进验收约定层」的末跳）。`--unblock` 后失败计数自解除重起、分界按点名快照不受时钟粒度 tie 影响（b592e2e＋f98116a）——旧账不压重试头上，同量具再两连败先停派把修法递给 agent 会话，修不好烧满新账再熔断。
- 换 run 重发模式：判死/量具问题导致整轮不可信时裁停重发新 run（新 run 可复选一切候选）；go 面把新纪律带上（防同坑重踩）。
- rollback 三连败时改单键手术；「环境变可重开」须比对 env_versions.json 基线证据。

## 6. 坑库（判读依据，遇到先查这里）

| 坑 | 机制 | 判据/修法 |
|---|---|---|
| msopprof 落层 | 验收只认**时间戳子目录**；多 rank（通信算子 TP4）产物落 `msopprof/rankN/` 层不认 | 末跳转运进时间戳目录；单 rank 计算算子（mode=device）不触发 |
| msopprof 在线解析 | torch_npu daemon worker 拒在线解析 | 离线 analyse；4 rank 并行 analyse 可成 |
| msprof 退出码 | 坏参数也退 0，退出码不可信 | 空交付件按采集失败处理；核对 msopprof.log 命令行与输出尾 |
| regex 转义多逃 | 成稿侧把 `\s` 写成 `\\s`（repr 双反斜杠），accuracy_regex 匹配不上 ACC_JSON 输出 | plan.json 盘上现值 vs DB 运行时值对照定谳 |
| M0 死路 | 内核系 9.1.0 预编译遗留件、tiling 闭源、ops-nn 无源码 | 唯一杠杆 M1＝host 层 C++ 路由，须进栈、无重建环不可测 |
| M1 注入面 | libtorch_npu 按名 dlopen 系统 44MB 自包含 libopapi.so，自建件注不进栈 | 四机制穷尽 4:0；M1 编辑存 `m1-edit-preserved.patch`，「环境变可重开」 |
| barrier 死锁 | lease 无 TTL 设计缺口 | 0056 手术；勿再撞 |
| claimed 失明 | 测量通道选树交接 claimed 不透传，第三棵树两通道不同口径 | c5b7416 修复面 |
| 权限卡（本机） | `&&` 复合命令掉 allowlist→飞书 MCP 权限卡 1800s；绝对路径 python、短路径 Read 同族 | **单条简单命令**＋规范形态；卡死先看飞书待批卡 |
| 量具污染 | 基线窗混入候选面读数 | 同窗重跑干净基线；两侧同窗同机 |
| 冒烟配置血统 | 0.5B 冒烟的 `max_rounds: 1 / no_gain_rounds: 1` 被逐字复制进正式配置（「与 27B run 逐字一致」类注释把传播正当化）；run 在首个 E2E 判定轮即 `stop_max_rounds` 收口、机制未穷尽即关账 | 读 run 先核三层解析：launch `--max-rounds` 显式值 > baseline user_goal（源＝yaml tuning 段）> 缺省（90f10ca 后＝不设上限；旧面 CLI 20/内置 10）——yaml 改了 launch 旗标还在＝白改；resolve_e2e_config 落 `warnings` 字段（72b3cf1）照出冒烟口径 |
| 双装机面漂移 | 1.95 上 uv tool 快照面（/root/.local/bin/msagent）与源码树面（/data1/xm/msagent）各自演化；resume 走哪个入口就跑哪个面（events code_change 实锤：resume24 曾以此回退到 88a036e 旧面） | 发车/resume 前先 `msagent tuner code-id` 核对面与预期 commit；修复直推期以源码树面为现役 convention；装机时源码树＋uv tool 双面刷同一 commit 根治 |

## 7. 历史刀面对号（旧算子流程；配 git log 决策）

| commit | 刀 | 状态 |
|---|---|---|
| a7111b5 | retire 自动化刀（11-08 run B 三连崩定谳后用户设计质疑「是产物就该机器自己清掉」、批「修吧」＝机器化阶梯第二步＋第三步并一件）：①closed 终态自动退役——_record_stop 的 closed 分支自动调 retire_run(purge=False, deps 自建 ExecutorDeps 与手动 CLI 同构)，跨 run 遗留温床「收了口、忘了清」根治；停泊类 blocked/budget_exhausted/paused/stalled 不触发（resume 还要续跑）；产物删除留显式（mtime 严侧防得住「被覆盖」、防不住「被别的 run 复用」，那层留人裁）；fail-soft＝清理异常不拦收口（收口是判定结论、清理是善后）、落 auto_retire_failed 事件人工补跑 retire 即可 ②账外面机器点名＋provenance 判据——retire 报告盘点 stamp 产物共同目录（commonpath）里账外的文件（机器此前只字不提的出厂标配正是 170606 人工 rm -rf 误判的盲区），--provenance-root（同构产物目录对照路径、可多次）判 standard_suspect（对照在位＝出厂标配嫌疑勿删）/unknown（来历不明、删前人工定谳），机器不删任何账外件（「只报告」纪律延伸）、事件面带瘦身版（dir/count/分类点名）；盘点边界照录＝共同目录须在可编辑树内（跨树产物没有「旁边的标配」、也防共同根高悬整盘大扫）、单笔产物共同目录退化为文件本身不盘点（退父目录会扫出不可界浅根）、多产物跨子目录共同根（170606 形）才是靶面 | 自落、新钉 5（retire 2：账外盘点＋provenance 对照〔factory 判嫌疑/leftover 判 unknown、账外件一个不删〕／账外面缺省静音〔无 claims、共同目录全账内〕；coordinator 3：closed 当刻自动落 run_retired〔noop 清也要留证〕／blocked 停泊不触发／retire 抛异常 closed 照走＋auto_retire_failed）、orchestrator 套件 2337→2342 恰 +5、全量 3241→3245/5/7（storage_layout 族 4 恒败逐名一致＋concurrent_init 摆动族当日翻红、stash A/B 干净树同语境同败名实证与本刀无关、族外零新增）、ruff 触面五文件零差；**装机候 run B 下个停泊边界（mid-run 勿动、验证窗随批捎带）**；真机判读＝后续 run closed 当刻 events 自落 run_retired（树面回退＋产物盘点＋账外面点名）、停泊 resume 不清、人工想动产物目录前有机器 provenance 报告可对照 |
| 0b8f59e | retire 账本完整性刀（11-08 验证窗刀 3 真机首验残面两候选、用户裁「落」并一件）：①stamp 产物记账全量——rebuild.py 落盘 fresh[:20] 截断（170606 首验实锤：20 项照删、数百文件残余靠人工 rm）；rebuild.log 产物行另持 20 条上限（账与日志两回事；redeploy.py:851 证据采样/rebuild.py 生效门摘录＝诊断面 adjudicated 保持截断）②编辑账三键 tree/touched/created 随 stamp 持久——工作树现抄通道（run_test 会话内、编辑未提交）的 EditFacts 此前只用于当次判定不落轮产物，提交前死/退役的 run 树账必缺（run B 净树门被上一代遗留堵死实锤）：EditFacts 增 created（新建件子集、两通道各落）、stamp_payload 三键；retire _claim_stamp 先于链路分支记 stamp 自带编辑账（两类链路都落源码树）、csrc 产物归属优先级＝stamp tree ＞ edit_facts tree_hint ＞ 可编辑树前缀、老 stamp 无三键按缺席降级行为不变；_scan 树账两源照录（轮产物 patch.diff＋stamp 三键，同树并集合覆盖）。**已知边界照录**：python-only 现抄编辑无重建即无 stamp 仍不入账 | 自落、新钉 3（25 产物全量＋round 通道三键／worktree 通道 created 直调钉／170606 形 stamp-only 两段式：守卫照拦账外→撤走后按账 reverted＋created 删件＋产物 purge）、orchestrator 套件 2334→2337 恰 +3、全量 3238→3241/4/7（storage_layout symlink 族 4 败预存逐名一致、族外零新增）、ruff 触面零差；**装机候 run B 下个停泊边界（mid-run 勿动，装机归验证窗、随五刀批捎带）**；真机判读＝后续退役 run 的 stamp 带 ≥20 产物全进 purge 账、无 patch.diff 的退役 run 报 reverted 而非无账 |
| 48cfb6f | 刀 3＝retire 退役清理钩子（#57 同族第三支、11-08 用户直令「1+3 并落」刀 3；115 run B 净树门案的「让遗留根本不发生」面）：退役 run 的账内改动（csrc 源文件编辑＋包内重编产物）跨 run 遗留共享工作树，清理此前只能人肉两步（checkout 声明的源文件＋手删 vendors 束）。修法＝`msagent tuner retire <run_dir>` 按 run 自己记的账（edit.json/patch.diff/rebuild_stamp.json）精确撤销、账外一律不动只报告：树面子集守卫（当前 porcelain 已跟踪改动 ⊆ 账内集〔patch 头 b/ 侧∪未入 diff 名单∪stamp 产物〕才执行 revert_tree——它是整树洗，账外在场即整树跳过逐条点名 skipped_foreign 交人工；live 回退无此守卫有退役场景的理由：那时基线门刚验过净、退役面对共享残局）；产物面报告优先 --purge 才删、分界＝盘上 mtime vs 该 run 最近一次 built_at（同 path 多 stamp 取 max）：早于＝本 run 构建所写 candidate、不早于＝已被后续构建覆盖 spared 一律不动（时钟 tie 严侧）、missing＝gone；隔离安装（ops 链）随 run 目录留底不占树不删；归不进任何可编辑树的产物 stray 只报告不删且不进清点（--purge 也绕不过「只报告」）；只认轮产物（工作树现抄通道没记过账不猜不碰、其 stamp 产物面仍收）；幂等（clean/gone 不翻账、run_retired 事件每次执行各落一条、phase/round 取控制态冻结面）；活 run 拒收在 CLI（run.pid 判活同 stop 口径、报「先停再清」）；退出码＝树面全收口且产物面无未竟动作为 0。**落点修正照录**＝独立模块 retire.py 而非呈报的 Coordinator.retire()——协调器 __init__ 调 _observe_code_identity 会给退役 run 补记 code_change（那是 resume「换码续跑」的语义），事件污染进退役档案比省一个模块贵 | 自落、新钉 8（test_retire 6 真仓同 test_patch 纪律：账外守卫跳过字节不动＋人工撤走后重跑收口＋名单外 ?? 不碰／clean 两次执行 2 事件 payload·phase·round_no／空账诚实 noop／candidate-spared-gone 三分＋--purge 尊 mtime＋隔离留底／无 patch stamp 前缀归账＋stray --purge 不动／幂等两刀＋test_cli 2：拒活进程「先停再清」＋空 run rc 0 事件落）、orchestrator 套件 2326→2334 恰 +8、全量 3230→3238/4/7（storage_layout symlink 族 4 败逐名一致、族外零新增）、ruff 触面四文件零差；**装机随下批（两 run 皆活、mid-run 勿装机、择停泊窗）**；真机首验判读＝115 run B 停泊后 retire 报树面 reverted/skipped_foreign（账外点名）＋产物面 candidates、--purge 删本 run 构建所写、events 出 run_retired、下一 run op.baseline 过净树门不再遇跨 run 遗留 |
| 3a05087 | 刀 1＝净树门拒收喂修复环（#57、11-08「1+3 并落」刀 1）：environment 类拒收进不了任何失败窗（bench 窗只数 build 类）、不召唤修复环——「回退」在 agent 环结构性不可达（115 run B 实锤＝170606 退役遗留 PrefetchX csrc 编辑跨 run 堵门、op.baseline 三连拒直落熔断、--unblock 只清计数洗不掉树面事实）。修法五面：执行器章（净树门拒收随失败行落 metrics dirty_tree/dirty_modified——此前只留文案无从取「现场是什么」）→ om.gate_failure_state 单源取账（本轮 op.baseline 失败行按章取最近、纯读 rows 与 bench/prof 同纪律、装刀前无章旧行不入账；进 SINGLE_SOURCE_NAMES）→ 窗键＝现场非败次（确定性失败一败即具备停派条件；协调器实盘复核「章与当前树一字未变」才窗开，树净/有变/探不出即窗关、下一 tick 自动重派基线复测自证、再拒落新章窗按新章重开＝自洽无死锁；探不出窗关与净树门执行器「探不出不拦」同降级纪律）→ 冻结三键 op_gate_window/op_gate_trees/op_gate_tails 进三消费方（handlers 停派／投影渲染／停泊文案同源；投影侧不实盘〔无执行器依赖〕有章即渲染、短窗期多渲染一句由文案预教兜住）→ pending_proposal 开窗分支渲染修法（回退指引＋跨 run 遗留对账指路＋自动重派承诺＋「树已净无需动作」预教）、排量具窗之前——门没过根本没测到量具；op_gate_refused 审计事件按（现场×败次）键控留名、实盘复核结论当场落账 | 自落、新钉 5（窗开停派＋渲染＋审计／窗随实盘走＋复测重开＋探不出降级／装刀前旧行不起账／手拼渲染／真投影链接线）＋2 测试扩展断言（op_results 章落库）、验收契约登记 gate_failure_state 单点；orchestrator 套件 2321→2326 恰 +5、全量 3224→3230/4/7（storage_layout 族 4 败逐名一致、concurrent_init 闪面本次绿＝败数 5→4、族外零新增）、ruff 触面零差（test_op_results 预存 F811 六错照录不修）；**装机随下批（mid-run 勿装机、择停泊窗）**；真机首验判读＝净树门拒收后 run 不再熔断而是 op_gate_refused 事件＋agent 会话带「回退已跟踪改动」指引、树净后窗关自动重派基线复测 |
| 5dc6fe4 | 终报被吸收 selected 点名小刀（11-08 验证窗裁、close 定性回件残面）：run A round-4 真机样本（select-0011 CausalConv1d score_pct 1.41 刚 succeeded、analyze 宣告 non_operator 即 close；定性＝analyze 宣告优先＝设计正形、close 谓词不被 select 成功否决）但终报 _non_operator_lines 只汇编布尔声明、被吸收的 status=selected 不在任何终报段点名（docstring 自证「含未选候选」系挂账升级绑 C1/C2）——读终报者不知道有合格选型被吸收可复选。验证窗 DB 直读＝1.41% 落 ~2pp 噪声带（ConcatD r4 1.65 同带）＝「延迟一轮」价值不存在、定性再铁一档。修法＝non_operator 轮逐条点名池内 status=selected（分数照录、噪声带判读归读者、「被本轮 close 吸收（未判死，新 run 可复选）」指路）；pending 不点名、非 non_operator 轮不掺和；run A 本体 final_report 系已生成历史件不重生成（局限随裁决记录） | 自落、新钉 1（selected 带分数/无分数两形态点名、pending 不点名、非吸收轮不掺和）、orchestrator 套件 2320→2321 恰 +1、全量 3224/5/7（storage_layout 族五名逐名预存豁免、族外零新增）、ruff 触面零差；装机随下批（验证窗装机单＝9f3f546＋f98116a＋本刀）；真机判读＝后续 close_non_operator 形态 run 的终报对吸收轮点名 selected 且带「新 run 可复选」指路 |
| f98116a | unblock 失败账分界点名快照刀（件1 b592e2e 时钟粒度补刀）：件1 新钉 test_unblocked_retry 两次闪败（套件/全量语境各一、复跑即过＝时序竞态）根因三重实证＝①本机 datetime.now(timezone.utc) 量化实测 300000 次紧循环读仅 306 值（Windows 时钟步长毫秒级）×②解除前末笔失败 finished_at 与 run_unblocked 事件 ts 落进同一时钟步等值、rows_since 严侧 >= 把确定在解除前的旧账数进新账→段2 两败即熔断、断言 2*MAX==6 落空（实际 5）×③修前红面跑当场撞上既有测试再现＝活体复现。修向判据＝算子 >= 不动（unblock 后同钟步落账的新失败也靠它计入、改 > 是放水），病根＝边界用可 tie 的时钟 ts 做代理判据。修法＝点名快照优先于时刻：unblock 真解除事件随带 stale_task_ids＝解除时刻 tasks_by_state("failed") 行 id 全集、_repeated_failures 按行身份排除（确定事实不受时钟粒度影响）、_unblock_stale_ids 最近事件键说了算（失败行终态、最近快照含全部历史残留）；老事件无键/格式坏＝None 回退时刻判法＝宁多算不赦免严侧兜底、不翻版不炸老 run；_failure_account_since 时刻判法退居兜底与老事件回退面、代码分界仍由它独立承担 | 自落、新钉 3（tie 确定性注入主钉 patch store._now 钉在段1 末笔 finished_at→修前红 5≠6/修后绿 6 双向对照＋快照全集钉＋老事件回退钉）、5 连压 25 次确定性 tie 全绿、orchestrator 套件 2317→2320 恰 +3、全量 3223/5/7（storage_layout 族 5 败逐名＝4 恒败＋concurrent_init 闪面、族外零新增）、ruff 触面零差；装机归验证窗（同件1 批）；真机判读＝--unblock 失败账分界不受时钟粒度影响、老事件回退面与 b592e2e 原面零回退 |
| 9f3f546 | redeploy 形态分派 csrc 支修正（11-08 验证窗定性单、run A ConcatD +45.612% 候选误杀案定谳 (b) 缺口）：ConcatD ACCEPT 后死在 REDEPLOY 生效验证——redeploy_class=vllm_ascend_csrc 恒走 compiled 三键合取（binary_mtime_ok/maps_path_ok 对纯 .py 必然 false）→effective_verified=false→RD-5 假→ROLLBACK verify_failed 回退收口。定谳 (b) 四证：①57fa492 解耦刀 triton 支按「类别×树面」判、csrc 支却按「声明即载体」恒 compiled＝刀自身原则未完成；②真机实锤声明 dsl=ascendc×实际改动纯 .py（gdn.py＋patch_qwen3_5.py）；③同一棵树同一个 diff、rollback 面 _tree_has_compiled_changes（树事实键）判 python 形态、redeploy 面按声明判 compiled＝代码内部同 diff 异判；④CLASS_PYTHON_LAYER（同仓 dsl=torch）走重启即生效合法路径＝同一 .py 改动声明 torch 可部署、声明 ascendc 不可部署＝(a) 强形式被架构自身驳斥。修法＝_csrc_carrier 载体事实判据（csrc/ 路径域∪C++ 源后缀 .cc/.cpp/.cxx/.c/.h/.hpp/.cu/.cuh）；已跟踪改动产物后缀并入载体（diff 真带编译产物＝真 compiled 形态、triton 提交缓存件同款）；untracked 两分——源码/路径面认载体（新建 .cc 编译步会编进去）、产物后缀不认（本地构建残渣，认了会把纯 .py 编辑误翻回 compiled 与 rollback 面同 diff 异判）；声明与载体不一致按载体走、声明面进 note 交回执勘误（round-6 Cast source×dsl 交叉同一事实优先哲学）；部署步序仍按类别（build_aclnn 照做＝增量判无改动快速通过）；回退路径文案随形态走（纯 .py 不指人去重编）；maps 层结构性不适用照记 False 摘除合取（python 形态两键＝binary 新 pid＋冒烟）——按形态换证据面不是少验 | 自落、新钉 5（python 载体分派＋声明不一致 note＋回退文案／真载体保三键／untracked 残渣不翻形态／untracked 新建 .cc 算载体／state 层 verify_form=python_layer×redeploy_class schema 零错）、orchestrator 套件 2312→2317 恰 +5、全量两跑 3219/3221 新钉全过（storage_layout 族预存败照录）、ruff 触面零差（test_redeploy 两预存命中照录不修）；**装机归验证窗（两 run 皆活、mid-run 勿装机、择停泊窗）**；真机首验判读＝python 载体候选 REDEPLOY 走 verify_form=python_layer 两键判、正增益候选不再死于验证形态不匹配 |
| b592e2e | 件1 unblock＝失败账分界点（11-08 修问题工单三件之一、验证窗转来用户直令）：熔断失败计数不跨解除累计。真机 r11 实锤＝DT_DOUBLE 量具病熔断（service.start 计数 3）后 resume --unblock、计数跨解除累计 3→4、首个重试当场再熔断、零 agent 会话——量具修复环（停派递修法）结构性轮不到开。修法＝_repeated_failures 起算线两条分界取较晚者（代码分界 ts vs 最近 run_unblocked 事件 ts＝_failure_account_since；断点解析不了不认＝宁多算不赦免）；unblock 真解除落 run_unblocked 事件、认两层（机器层 BLOCKED 或 run 级 stop_reason=="blocked"——熔断类不进机器 BLOCKED、旧面该旗标被整体忽略；两层都无＝幂等空操作不落分界）；cli._resume --unblock 补熔断类分支＋续跑告示；熔断文案补处置指路（计数自解除重起、同量具两连败先停派递修）。不做「unblock 强制开 agent 会话」形＝计数重置后量具窗机制保证两败内 agent 环可达 | 自落、新钉 5、本刀时点树独占 orchestrator 全套件 2300/5 skipped、ruff 触面 3 文件零差；**装机归验证窗（三刀齐上 1.95 宿主 uv＋容器 uv 双面、修毕 resume r12 续跑）**；真机首验判读＝resume --unblock 后 events 出 run_unblocked、首个重试再败时计数自解除起算不续旧账（两连败开修复环而非当场再熔断） |
| 0d281dc | 件2 任务行 append-only＋序号预留计数器（同工单件2）：succeeded 重放拒收。真机 r2 实锤＝op.plan-0036 13:00 succeeded 落终稿（libcust_opapi.so 判据面）→13:09 同 task id 重放带旧判据（libopapi_nn.so）静默覆盖回旧版、attempt-9 seq156 自诊、plan-0038 重修解冻。根因两层＝seq 在 route 期按 tasks_by_round 行数＋1 推算而任务行 drain 期才落库（pending 缓冲期对推算隐形、同批第二条同 kind 拿同号＝同 task_id）＋insert_task INSERT OR REPLACE 洗终态行。修法三件＝insert_task 翻 bool（IntegrityError 返 False）＋submit 撞号落 task_submit_refused 事件（两份 params 指纹/既有行状态/幂等复用指路 hint）＋两派发路径与 5 工具路径（run_test 触发/起服、caller/bound/lab）拒收回程；task_seq 预留计数器（round_no 主键、BEGIN IMMEDIATE 分配即持久化、7 取号点统一切 store.next_task_seq＝router._next_seq/PlanContext/run_test×2/caller/bound/lab、老库首取号从行 id 尾段反解补种宁跳号不回撞、CREATE TABLE IF NOT EXISTS 零翻版不杀老 run 含停泊中）；同内容重放仍由既有幂等复用盖（只认 succeeded、execute 门禁在幂等之前、side_effects 不复用）；tasks_by_round docstring 钉死勿据此推算序号 | 自落、新钉 7、commit 面经 worktree 中间态全套件复验 2307/5 skipped、ruff 触面 13 文件零差；装机归验证窗（同件1）；真机首验判读＝正常弧不遇 task_submit_refused（出现即控制面取号异常、事件 payload 两份 params 指纹可对账） |
| 15c56f0 | 件3 op.plan 修订教育板＋emit 期预检（同工单件3 低优）：整面复用、禁手拼字段集。真机 r2 三连撞＝修订手拼 0034 连 align_command 都丢、0036 带旧判据把判据面静默覆盖回旧版，各烧一整轮才自诊；emit 回执零预检、丢失要到测量门才暴露。修法三面（warning 正交于接纳不拦截、与 SUBMIT_RESULT 预检同纪律）＝prompts 按修订形态条件渲染教育板（StateProjection 增 plan_present 与规划器同一份 plan 读取、pending op.plan 且盘上有已接纳 plan.json 时点名真机两案例＋「预检 warning 点名丢键——当场补齐重提不要收工」）；actions 目录 op.plan 描述追加修订口径（无条件面）；channel emit 三核对进 answer.warning（accuracy_regex 须与 accuracy_command 成对／work_dir 须现存目录／盘上 plan.json 有值而 args 没给的键点名＋整面复用指路；machine_keys prof_epoch/prof_fingerprint 不指望提案方复述、盘上 None 键不算丢、读不出静默跳过＝无对照面不告警） | 自落、新钉 5、orchestrator 全套件 2312/5 skipped、全仓全量 3215/5/7（storage_layout 五名逐名一致＝惯例豁免、较 81e805c 基线 3198 恰 +17＝三刀新钉总数）、ruff 触面零差；装机归验证窗（同件1）；真机首验判读＝修订 op.plan 的 emit 回执带 warning 面（丢键点名/regex 成对/work_dir）且 agent 当场补齐重提 |
| 81e805c | analyst 分析实验沙箱刀（11-08 用户拍板「要放宽」、放宽范围＝analyst 放宽刀计划即度量主权切线）：分析计算放开×测量不放开，`analysis_run` 第五条 thin-trigger 通道落地（agent 调、机器执行：Dispatcher 门禁幂等全复用、origin=coordinator、事件 analysis_run_triggered/refused 拒绝也留痕、不抛异常、预算 LAB_RUN_BUDGET=20 随实例且复用也烧）；触发层与执行器共用一份 validate_lab_inputs（两套标准必漂移，contract_violation 双面拒）；沙箱事实＝纯 CPU（env 清 ASCEND_RT_VISIBLE_DEVICES 无卡、torch_npu 即败＝「测量不放开」沉在 env 层）、cwd 焊死 analysis-lab/{task_id}、读侧开放 run 目录、写侧只在沙箱、4KB 预览直接回传＋全量 lab_result.json get_artifact 可读；非零退与超时都算服务成功（metrics 带 exit_code/timed_out/stdout_tail/stderr_tail、不进失败计数不重试，LabTools 直调 dispatcher 不经 planner 熔断路径）；毕即查双守护＝已登记产物全量 sha 重算（lab_artifact_dirty）＋已知树（editable_trees resolved 树＋plan.json work_dir 双源、_anchor_work_dir 归一、含 lab_root 的树排除）porcelain --untracked-files=all 前后比对（lab_tree_dirty，延迟爆发变当场归因）；幂等键盖 files+entry+timeout_sec 全集改一字即新跑、复用应答从盘上 lab_result.json 重建预览与产物路径（caller 族规「读数入口不因复用消失」）、保留策略稳态 N+1；operator 不挂 lab（LAB_TOOLS 独立不并 TRIGGER_TOOLS、LabTools 只绑 analyst＝无 shell 的 analyst 唯一自己动手算入口）；actions 目录 proposable=False ATTRIBUTION 单相零资源零副作用＝可复用契约。教育面四文件：prompts ATTRIBUTION 阶段任务＋红线（沙箱＝辅助证据、score_pct 仍引控制面采集件、冲突写 key_findings 或 ESCALATE 不静默改序、测量与 NPU 不经沙箱也不复刻测量）＋analyst.md 写入路径两通道改写＋沙箱节＋TunerAnalyst.yml 注释重写（patterns 零变化、impl:deepagents 仍不开＝放宽不在通用写与 shell）＋SKILL.md「分析实验沙箱」节与 roofline 方法（FLOPs/bytes per-family 公式标注待验启发式、峰值取数＝官方 SoC 规格优先/msnpureport 验证窗可跑，**诚实偏离＝数值表不硬编码、repo 无可靠源不臆造、候验证窗补录**） | 自落、全量 3198 passed/5 failed/7 skipped（口径 --ignore=tests/whl_validator；storage_layout 五名 stash A/B 逐名一致零新增＝族预存；较 73cfdec 基线 3176 恰 +22＝新钉数：test_lab_tools 18＋test_agent_tools 4）、orchestrator 套件 2295/5 skipped、ruff 触面 11 文件零差、刀面 14 文件 +1589/-18；**装机排下个停泊窗**（mid-run 勿装机：P1 首验 run 停泊 blocked 候裁中、验证窗协调）；真机首验判读＝analysis_run_triggered 事件在场且参数 sane／analysis-lab/{task_id}/lab_result.json 在场 files sha 一致／主权守恒（入池 score_pct 仍引控制面采集件、沙箱数字不静默改序）／排名质量无回退 |
| 6b1bcf6 | 候裁五件裁定落刀（11-07 用户裁定「和skill保持一致 修复完推测试」，对账件 c9c4be8 候裁五件全数销案）：缺省帽四件翻 None＋④分层保留。①run_test 预算 12→None（超限拒答门 None 守卫；CLI `--agent-run-test-budget`/params 显式给值才设帽）②MAX_EDIT_ROUNDS 8→None（超轮 REJECT_EXHAUSTED 门 None 守卫；budget 快照 max_rounds=None 走 stop_eval 既有 isinstance 守卫天然不触发）③baseline_max_age_hours 48→None（resolver DEFAULT_TUNING＋handlers 兜底同翻、笔误同判关门而非回落 48——开门须显式正数；存量 run resolved.json 冻结面不受影响）⑤CRITIC_TIMEOUT_SEC 300→None（runner `wait_for(None)` 不限时；任务参数显式 timeout_sec 仍 reject＋timed_out 留痕语义不变，fail-open 转 BLOCKED 不在本刀范围）；④no_gain 两层口径**分层保留数值零改**（模型级 3 轮/2%＝ft tuner_workflow_eval 直系×op 级 2 轮/5%＝stop_condition_eval＋DEFAULT_NOISE_BAND_PCT 同值——两脚本两口径系 skill 线自身形态非编排器自加，分层理由落 decision.py 常量注）。教学面同步 tools/prompts/cli×2/SKILL.md「缺省不设、显式配置才生效」口径 | 自落、全量 3119/7 skipped/5 失败（stash A/B 当日 HEAD 基线 3114 恰 +5＝新钉数：run_test 缺省 13 连触不拒／op_machine 缺省深迭代不判弃＋critic 超时缺省 None/显式透传双向对照／envsnap 缺省关门／resolver 显式透传；storage_layout 五名逐名一致零新增）、ruff 触面 16 文件零差、机制帽用例全数 monkeypatch 装回；**装机毕（11-07 晨用户当面授权三件套、qwen 窗执行：1.95 12c2ca5→3a02c04 双面＋115 b4f5236→3a02c04，双机四面 code-id 同码 65a33a766c582efd；A 线新 run tuner-Qwen3.8-27B-20261107025619 发车面即此（seq1 code_change 实证）、四帽在该 run 不设、intent 直读 max_rounds/budget_minutes 双 null；30B 停泊 run 同令 resume）**；docs 伴刀＝对账件裁定注＋本行 |
| 90f10ca | max-rounds 缺省不设刀（11-06 用户直令「这个max-rounds也需要和skill模式对齐 skill模式 停止条件是根据stop_eval脚本的运行结果 那我们编排器也要保持一致 不要擅自加这种max-rounds」；skill 线 stop_condition_eval 默认 max_rounds=None 不限制、仅四条件判定）：编排器却**五面自带缺省帽**——decision 内置 10／CLI 旗标默认 20／resolver DEFAULT_TUNING_ARGS 10（流 user_goal）／facade 默认 20 且 argv **无条件追加**（CLI 缺省翻 None 后仍会强加显式 20）／report 渲染按数值写死；1.95 27B run 六轮即 stop_max_rounds 收口＝冒烟血统终点站。修法＝五面缺省翻 None（上限须显式配置才生效：CLI 旗标/yaml tuning 段/user_goal 三层任一，与 746c713 budget 同型）；decision ④门 None 守卫＋reason 文本保留 legacy 原文保差分契约＋derived_state 回显 null；resolver 校验/告警 None 守卫（照妖镜只照显式小值）；facade argv 按需追加。**存量 run 冻结值不受影响**（resume 按登记值重臂） | 自落、全量 3109/7 skipped/5 失败（storage_layout 摆动族逐名一致零新增，较 966d29b 基线 3105 恰 +4＝本刀新钉数：默认帽已亡 12 轮仍 rollback_then_continue＋derived_state None 钉 1.95 round-6 案／yaml 显式 null 过校验／intent 两层 None／CLI 旗标默认 None）＋差分与 real_data `_normalize` 抹 derived_state.max_rounds（有意分歧同 warnings 附加面；显式上限样本仍受逐字段比对保护）、ruff 触碰 12 文件全绿；**装机毕**（1.95 双面 12c2ca5＝11-06 空窗；115 随 11-07 授权三件套至 3a02c04）；**真机首验毕＝A 线新 run 20261107025619 intent 双 null**（qwen DB 直读、无 20 无 10） |
| 966d29b | ⑥e 负结果申报字段分家刀（converged 回归纯工作态、申报走 declared_negative，11-06 用户裁定「还在不在干活」与「是否申报负结果」不能一个布尔承载）：一个布尔两个方向各咬一次真机——咬一 CRITIC_GATE 四面死锁（提前 converged=true 锁死派发）、咬二 round-5 误烧（redirect 环诚实 converged=false＋机制清单默认收口＋⑥e 排序抢占 patch→CRITIC_GATE，+6.164% 合格候选被判弃 OT-8=false）。修法＝十字段契约（九→十）：schema 增必填布尔 declared_negative（机制清单收口且无收益可保留的终局写 true、须同时 converged=true；互斥交叉校验「仍在迭代」×「申报终局负结果」）＋converged 文档改纯工作态（终稿交卷 true／仍在迭代 false，结局正负不由它承载）；op_machine ⑥e freeze op_negative_result 改读 declared_negative（键名保留、机制清单收口共检不动、教学文案全链改口）；predicates B① 收口门 converged 不再要求 true（负收益终局忘写申报由正负号路由 REJECT_NON_POSITIVE 拦下转次候选，不合入不回灌）；prompts 红线节重写＋handoff 十字段＋model 注释分野。附带解耦：死锁逃生面（true→false 翻转）不再武装 ⑥e，两个失败模式互不再牵连；死锁根因（提前 true 锁派发）另挂账「零派发门豁免 CRITIC_GATE 机器任务」候 | 自落、orchestrator 套件 2210/5 skipped＋全量 3105/7/5（storage_layout 摆动族逐名一致零新增）、ruff 触碰 15 文件全绿（预存 8 错在未触文件：test_op_results 6×F811＋test_redeploy 2 错）；新钉＝freeze 级 round-5 复刻（修前 converged=false 即判负）＋决策级合格候选不烧＋schema 三钉（缺失/互斥/两形态）；**装机毕**（随 90f10ca 同窗捎带、1.95 双面）＋**真机首验毕**（11-07 晨 30B 停泊 run resume 后 round-1 收口：operator 申报 declared_negative→op_decision REJECT reject_declared_negative 正常转段、converged 不再承载申报——qwen 窗取证） |
| 2a4b835 | golden_compare 配对错位刀（空串保位，1.95 27B round-6 golden 析因终局定谳与 qwen 互证）：baseline 帧 id=8 prediction 空串（11-04 采集时零产出＝先天坏帧、与 ConcatD 无关）被 from_record 的 `isinstance(v, str) and v` 当不可提取**静默 drop**→baseline 列 15 帧对 optimized 16 帧逐 index 错位→index 8 起整段错位比对＋末帧 `<missing>`＝8 帧假象，账面一致率 37.5% 而逐位真值 81.25%（真差仅 id3/id6 两帧 logit 微扰翻转＋id8 基线空帧）；pair_match 本身逐 index 干净、`_parse_records` 按 id 排序防护在位——病灶只在装载层。修法＝load_predictions **保位提取**（空串是真实生成结果原样保留；键缺席/值非串＝None 占位）；pair_match 三态分家展示 `<missing>`（越界）／`<unextractable>`（记录在产出不可提取）／`<empty>`（空串），顺带修旧 `(va or "<missing>")` 对空串的 falsy 误显示；main 落 `unextractable_counts` 按侧点名（底座法下各轮同位同丢连底座互比都测不出的洞不再静默）；双侧同空＝字面一致 | 自落、9/9（既有 7 钉零改零动全过）＋全量 3105/5 摆动族零新增族外败、ruff 零差；**装机毕**（1.95 双面、run closed 后空窗验进程后装）；挂账候选＝mismatch 按 id 标注非裸 index、长度不等按 id 对齐（qwen 析因读报告面定夺）；关联挂账＝kernel 动态 shape 数值面精查（id3/id6 与 11-03 精度 FAIL 同族方向） |
| 4fe2276 | projection 推算跟随护送态候选（EV-4 结构口续刀，1.95 27B round-6 实锤）：89214cb 推算兜底 `_selected_op` 只认 selected×保底回桌按设计改写 qualified_pending_review（防 ATTRIBUTION 把送审候选当活候选再调）＝**两套词汇没对账**，护送流 E2E 终审段结构性推不出折算五参（EV-4 双缺席 BLOCKED，同族先例 run [5540]/刀4）。修法＝两段式扩词汇（selected 优先、无则护送态、按状态不按池序）；折算推算＋算子级 MFU 链两消费方同修；docstring 三套口径分野（读取面喂终审谁就报谁／协调器 `_op_facts` **有意**只认 selected 喂子状态机迭代控制／predicates 重选池不动）；换码后 aggregate/golden 按第六刀设计幂等重派、bench.perf 走 plain done 不重测；DB 直写 intent_json 手术被权限面拒（live-state 直写无用户点名授权＝拒得对）转树面刀路 | 自落、175/175＋全量 3103/5 摆动族零族外败、ruff 零差；**装机毕＋resume36 真机兑现全链**（树 checkout 连带 72b3cf1/8f5d4dd；projection-0028 首产、EV-4 真、DECIDE rollback_then_stop_max_rounds、护送终审 qualified_rejected ConcatD 走完、rollback verified、run closed stop_max_rounds——72b3cf1 告警文本随 reason 首验）；MFU 链按设计空转（round-6 归因走 op.msopprof 无 profile.collect 原始件、三段全穿透非新病） |
| 72b3cf1 | 冒烟口径照妖镜（resolve_e2e_config 告警双通道刀，30B 双 run 对拍收口题③）：0.5B 冒烟的 `max_rounds:1/no_gain_rounds:1` 被逐字复制进 27B/30B 正式配置（1.95 `launch_pyflow_195.sh` 显式 `--max-rounds 1`＋两机七份 yaml 实锤），run 在首个 E2E 判定轮即 `stop_max_rounds` 收口、机制未穷尽即关账；旧告警只打 stderr，编排器 env.resolve 机器派发无人读→冒烟值静默生效。修法＝告警进 resolved JSON `warnings` 字段（stderr 双通道保留）：`tuning.max_rounds<3`（带三层解析提醒——launch 旗标优先于 yaml 段、冒烟值两处一起清）＋`no_gain_rounds<2` 新增；既有 bench(perf_rounds/num_prompts)/profiling(window_seconds) 三条 WARN 同步入收集器不丢失；main 入口清空保同进程幂等；example 资产两键注释同步。只照不拦（冒烟是合法用途） | 自落、全量 3102/4 全败在 storage_layout 摆动族（b192295 已录族、5→4）零新增族外败、ruff 触面零差；两机七份 yaml＋launch 脚本冒烟值机器面手工清理同步落（11-06，.bak 备份）；**装机毕**（随 4fe2276 树 checkout 连带、真机首验＝round-6 DECIDE reason 带覆盖提示文本） |
| b192295 | 生效门加载账 PID 前缀刀（真机 1.95 A 线 round-5 判负盲区，qwen 两问②的失明族实锤）：glibc LD_DEBUG=files 实机每行带 PID 前缀（`    616461:\tfile=… [0]; …`，平台直证）而 `_LEDGER_LINE_RE` 旧形 `^\s*file=` 吃不了前缀→`_load_ledger` 恒空→生效门对首个 csrc 轮**结构性判负**（op.accuracy-0016~0018 腿崩系 agent 自迭代域、0019 判负 ledger=[] 系本刀病灶）；夹具喂无前缀合成形态＝夹具盲区、测试全绿掩盖。修法＝正则加 `(?:\d+:\s*)?` 可选前缀段（无前缀旧形照旧命中）；探针夹具 stderr 翻真形（PID 前缀行）；双向对照用例钉真形＋守旧形。姊妹挂账（未落刀）＝探针失败摘要被 LD fini 噪声吞（`error_summary` 尾 400 字/`_log_command` 尾 2000 字全链不留真实 traceback＝b29ea90 家族 LD_DEBUG 形态；agent 有会话内手跑自救通道、0016-0018 即靠此自纠故暂观察） | 自落、全量 3097/5 storage_layout 摆动族零新增族外败（基线 3096/5 恰 +1 新用例）、ruff 触面零差；**装机排下个停泊窗**（mid-run 勿装机、A 线 attempt-3 自驱中）；装机后判据＝csrc 轮探针 ledger 非空、0019 形判负消失（命中与否归 artifact 实况） |
| 2949bd0 | 回退收获面完备层（qwen 装机前定谳题）：机器两轮 edit.json 均无 `untracked_not_in_diff` 键——agent 先 add 后取 diff，新文件进索引与 patch、未跟踪名单空（proposal 只在非空时写键）→57fa492 存盘字段收获面活体上名单空。修法＝动态层：`revert_tree` 名单段后嵌 `_discard_index_new`（整树 porcelain 带 A 码＝A /AM/AD/ A intent-to-add＝索引 HEAD 外新条目，逐名 `_discard_created` 连索引摘除；C1 形态三面全盲也收得住、严格宽于 patch 解析）；`_discard_created` 分派改 `A in code`（前导空格 intent-to-add 旧 startswith 落 checkout HEAD 分支报 pathspec 错）；**纪律翻案＝归因分层**：?? bystander 不可归因保留（宽扫禁区不变），A 家族＝基线净树后索引手术＝可归因（与 checkout -- . 无差别回退已跟踪改动同一条「恢复到基线」原则）；revert_round 不嵌动态扫（跨轮保留物不属本轮、名单段已盖、残余 fail-closed） | 自落、全量 3096/5 摆动侧零新增族外败、ruff 触面零差；**装机窗捎本刀**（与 57fa492 同批双面装；staged 残留活体验刀判据＝resume 后 rollback steps 出现「动态摘除」节、A 态残页 git rm 连索引、porcelain 归零） |
| 57fa492 | 回退/redeploy 双修（真机 1.95 A 线 round-4 熔断、qwen 取证两根因）：①回退矩阵第三格＝staged 新文件（A 态）——checkout -- . 从索引落回、按名单只 unlink 留 AD 残页→复验三连「仍有已跟踪改动未恢复」熔断；patch 新原语 `_discard_created`（按名 porcelain 三分：`??`→unlink／`A*`→`git rm -f -q` 连索引摘除／HEAD 跟踪史→`checkout HEAD` 恢复）＋rollback 增 `_run_created_names`（round-*/tuning/*/rounds/*/edit.json 收获 `untracked_not_in_diff`、REJECT 弧同一份账）经 `_restore_tree` 传 created；名单外 staged 纪律后被 2949bd0 翻案为归因分层（?? 保留、A 家族动态扫接管）。②REDEPLOY 形态/类别解耦——triton 的 .py 载体旧判据只认类别恒三键合取，maps（纯 .py 不经 mmap＝c1 同根）与 JIT 缓存扫描（缓存路径按 kernel 函数名落盘、扫描按算子名过滤）结构性测不到→零证据被合取成「未生效」；判据＝类别×树面（python_layer 类别即含形态、triton 按 `COMPILED_SUFFIXES` 判、csrc 恒编译），部署步序仍按类别、证据面按形态（python 两键＋payload/metrics 落 `verify_form`）；`COMPILED_SUFFIXES` 单源化 patch；schema 读序 verify_form→redeploy_class→双缺三键（手写面零变化）＋词表封口 | 自落、全量 3093/5 storage_layout 摆动侧零新增族外败、ruff 触碰行零差（test_redeploy 预存 2 错行未触不修）；**装机与 budget 手术同窗**（A 线 run 双面装捎 746c713/4a06656/本刀；runs 行 budget_minutes→NULL 单键手术＝11-05 用户直令「空了把时间限制也拿掉」；staged 残留留给修后 rollback 活体验刀） |
| 746c713 | 预算缺省不设（`--budget-minutes` 默认 480→None）：cli 旗标/handler 打印与 deadline 计算加 None 守卫＋facade 词表同口径（argv 按需追加，与 dataset 同型）＋docs/tuner/tuner_stop_conditions.md 两行同步＋用例 4 新（intent 两层 None／dispatch 无预算→deadline=None／显式 60→会话窗区间／facade 缺省不带旗标）。来历＝11-05 用户直令「skill 模式没有我们也不该有、至少默认不该有」（skill 线 yk run 17h57m 无墙钟截断实证）；**存量 run 存储预算不受影响**（resume 按登记值重臂、本 run 120min 系 launch 显式传值）；缺省关时挂死回归「零事件零日志」形态，兜底＝events 盯守/杀进程（请求级看门狗＝skill 线启示①挂账候选） | 自落、全量 3084/4 storage_layout 预存败零新增（族内历史 4↔5 摆动；whl_validator 采集错经 stash 实证系树面预存、全量口径 --ignore=tests/whl_validator）、ruff 四文件零差；**装机排下个停泊窗**（mid-run 勿装机，A 线 live） |
| cb67879 | 调起额度取消（MAX_AGENT_INVOCATIONS 默认 None、机制保留设整数即恢复）：coordinator 检查点 None 守卫＋prompts 额度节「调起次数不设上限、会话步预算才是真预算」渲染＋机制用例 monkeypatch 钉 3＋None 默认双向对照 3 新例；来历＝10 月编排器 bug 期防「反复提案被拒的 agent 空烧额度」止损护栏，11-05 用户直令一次跑到底、不再靠「烧完转人工」兜底；外层 docs/tuner/tuner_stop_conditions.md 三行同步 | 17 自落、全量 3079/5 预存败零新增（storage_layout 家族逐名一致）、ruff 四文件零差；**11-05 装机毕（1.95 A 线停泊窗，树 checkout 64a932e＋uv tool --force 重装，双面 HIT 核对过；resume24 误走 uv-tool 面随 resume25 code_change 2b8d→0452537 纠正）** |
| 1be27b9 | AT-4 判死禁令进 agent 初始视野：StateProjection 增 readmission_banned（project() 逐 op **复用门禁 readmission_ban_reason 单源取禁令**、豁免口径不分叉）＋_section_facts 渲染禁令清单与硬禁规则（豁免外拒因无论占比/新证据 select 必被门拒、池条目 selection_rationale 系历史记录不构成复活依据、翻案只能开新 run；role/handoff 两面共用；有 selected 时结转池节不渲染而禁令清单仍在场）。动因：1.95 r2-r3 三波复活各烧一场调起额度（判死信息不在初始视野＝「证据不在渲染面＝不存在」家族） | 17 自落、全量 3075/4 预存败零新增；**装机毕＋resume22 起跑**（1.95 A 线、code-id 36300583c6ed4a70）；刀真机首验点＝新段 operator 事实节带禁令清单 |
| d73700e | A 线自环空转双刀：select 提案门核 AT-4 禁令（拒文教育「换候选重新归因」）＋coordinator 自环重入护网。真机 1.95 r2：判死候选结转标 exhausted 后 schema 合法无 selected、analyst 判「件已齐」零提案烧额度 | 17 自落、装机毕（b6f30f47 段）；serial 4/5 教育闭环真机兑现（serial 5 消化三重指路选 MatMulV3 过门） |
| 88a036e | 归因缺选缺口双面修复：missing_facts 补 ATTRIBUTION（缺 selected 入缺失事实）＋交接面不再教「直接 resume」（说破 AT-3 缺口） | 17 自落、装机毕（code-id 2b8d88f1）；真机兑现（serial 4 推动「不重提→真提案」、r3 教育链三连） |
| 36bd34a | A 线归因视野刀：ANALYTICAL_DELIVERABLES 分析件全集 canon（skill 线等价视野）＋LoadFact.analysis_files 投在场件＋state 通道带清单＋prompts 事实段多源排行口径注记（op_statistic 零通信行／kernel_details COMMUNICATION 行／communication 件语义）＋TASK/ROLE_TASK 钉「不得单源排行」＋analyst.md 纪律1＋SKILL.md 前置输入扩全集。动因：27B 归因通信热点整族缺席（口径漂移四层定谳） | 17 自落（小活规则）、全量 3056 passed/4 预存败零新增；**装机排下个停泊窗**（A 线 live 中）；机器预聚合表与非算子条目结构化＝挂账后备 |
| b29ea90 | 反馈通道三件套（op.accuracy 三失败分支留证：accuracy.invalid.json＋metrics 带判据原文与双流尾＋路径进拒文；regex 未中带过转义签名 hint 与「改参经 op.plan 重提即新任务」指路／accuracy_regex 过转义提交门：`\\[sdwbnSDWBN]` 形态拒提，把「跑三次才死」提到提交期／actions.py 单层转义教学），经 5ed5893 merge --no-ff 并入主树 | **17 验收通过**（六面照录；merge-tree 零冲突预判与 auto-merge 实况一致；op 级新 run 的 accuracy_regex 过转义高危面由提交门正面覆盖） |
| b34f948 | 生效门：op.edit 后先验编辑进栈（ensure_effective：LD_DEBUG=files 加载账、按申报 {artifact,check} 核、**any-hit 禁止**、未命中 ERROR_BUILD 拒文带账） | **A 级验收通过**（真机首验排 post-run 窗） |
| ec263e5 | 收口侧守卫：判卷先核账，账不齐扣压轮次不烧候选 | 验收通过（装机排 post-run 窗） |
| a6779df | op.plan 的 msopprof --output 提取优先读结构化键 | 真机兑现 |
| 1c68b7d / a3ba22f | 测量通道按位置发现编辑树（歧义不猜不静默）／算子工程形态判据放宽到仓内限深找 op_host | 已验 |
| c5b7416 | 测量通道 claimed 透传（装机面 tuner-27b-m1-claimed＝a5f8d3c） | 已验 |
| 66d332e / 62aa050 | 标注批（cannbot ②级实况＋缺口 D 无 golden 边界）／缺口 C 三层（FLOPs 打点面裁本批不开、挂账真机首验后） | B 级验收通过 |
| d31e589 | PREFLIGHT 落 env_versions 快照 | 已验 |
| 20b7403 | A 型刀：重建环（触面判据/双链矩阵共享/stamp 幂等/隔离安装注入）＋Step 2 对齐门（语义参考两腿/ALIGN_* env/alignment.json 指纹幂等）＋口径流 | 复选 run 锁定码面 |
| bf7f99a | B 级 skill 导入（resources/skills 随包分发、code-id 资源侧可覆盖） | B 级验收通过 |

- 27B 复选 run 历史读数落 20b7403 码面；本仓与 `feat/tuner`（他家线）有主干 74 commit 待合并带（用户已拍板随合并带入、装机窗零 cherry-pick）。
- 排队未开面：FLOPs 打点面小批（候真机首验后）；B-band 74 合并（候排期）。

## 8. 会话协作纪律（多窗作业）

- 三窗分工：开发窗（写码）/验证窗 17（真机+验收，用户只对接 17）/盯守窗（loop 拍报）；本档所述机器现场归验证窗与执行窗管，开发窗只知会不接手。
- 定案方案一次性移交开发者、不当传声筒；有结论不回问（短指令按语境直接执行、依据照录可否决）。
- 会话换代机制：压缩续行换代 name+ref/pipe；旧代窗可活（peer 表 ghost 行、裸旧名发件落死队列）；跨窗发件带现役 ref。
- 战报纪律：晨检交接单、战报后置追认；离开前当面预授权无人值守链（一次性单链）。

## 9. 快命令参考

```bash
# 全量回归（Windows 预存败豁免规则见 §4）
.venv/Scripts/python.exe -m pytest tests/ -q

# 历史远端只读取证（单条简单命令，勿用 && 复合）
ssh root@115.120.29.0 'tail -20 /data1/xm/orch-smoke/<run>/events/events.jsonl'
ssh root@115.120.29.0 'docker exec container_xm <只读命令>'

# 档案检索：17 系流水总档（会话档）正文按编号段检索，本 repo docs/ 不含
```
