# 编排器 vs skill 线自加机制全量对账（候裁件）

> 11-06 用户令②的对账件：「除了这些东西 你还偷偷加了哪些skill里没有的机制 等你把
> 这个问题解决了之后 好好梳理并汇总给我 我再过一遍」。「这些东西」＝已浮面的三件
> 帽（max_rounds / budget_minutes / 调起额度），均已按直令清缺省（见 §2）。本档为
> 其余全部自加机制的穷举盘点，供逐条过目。档内「候裁」标记＝缺省带牙、建议用户
> 拍板的件；其余为照录（无牙、或 BLOCKED 可恢复、或属编排器本体形态）。
>
> **11-07 用户裁定（候裁五件全数销案）**：「和skill保持一致 修复完推测试」——
> ①②③⑤ 缺省翻 None（机制保留、显式配置才生效，与已清三件同型）；④ 分层保留
> （两层口径均 skill 线自身形态，数值不动）。逐件裁定注见 §3 各节，落刀 hash 与
> 验收记 CLAUDE.md §7。本档自此转为历史对账档案。

## 0. 基准与口径

- **skill 线基准**＝`msagent-ft @ f82ff5d`（1.95 `/data1/xm/msagent-ft`，B-ft 线真源）。
- **我线**＝`tuner-orchestration @ 12c2ca5`（90f10ca max-rounds 刀＋补刀后的现役码面）。
- 判别「skill 里没有」的方法：ft 的判定脚本（`tuner_workflow_eval.py`）、op 级停止脚本
  （`stop_condition_eval.py`）、resolver（`resolve_e2e_config.py`）、controller SKILL.md 四件
  全文比对，加上两线共享脚本族（vllm-operator-e2e-test / 两个 suite-generator /
  ops-performance-tuning scripts）逐一 diff/grep 实证。**凡 ft 已有一律记共享血统，不算自加。**
- 三条比较轴：判定面（ft `tuner_workflow_eval.py` ↔ 我 `state/decision.py`）；解析面
  （两线 `resolve_e2e_config.py`）；控制面（ft SKILL.md 散文纪律 ↔ 我
  coordinator/phases/executors 机器化）。
- 用户 11-06 直令的对齐目标是 **op 级 stop_condition_eval**（skill 模式停止条件＝该脚本
  四条件判定、`max_rounds` 缺省 None）。其四条件缺省：`max_consecutive_no_gain=2`、
  `noise_band_pct=5.0`、`hardware_limit_evidence=False`（仅记录不终止）、`max_rounds=None`。
- 审判焦点＝**数值阈值/上限/缺省带牙的停止件**。字母门、状态机、policy 层是「把 skill
  散文纪律机器化」这一任务本身（编排器本体形态），档内照录备查但不作「偷偷加」论处。

## 1. 共享血统清单（diff 实证 ft 已有，全部不算自加）

先排除法减桌——以下机制两线同源（ft @ f82ff5d 逐文件验证）：

- **e2e 判读全簇**（`e2e_projection_report.py`，我线仅加了 median 键链兜底）：
  TTFT 有效性硬门 20ms（红线）、噪声带 ±5%（吞吐/TPOT 任一超带才算改善、劣化超带判
  regress）、精度兜底阈值（match_rate 100%→pass / <99%→fail / 中间态 unknown、
  loss_diff ≤1.0%→pass）、底座下沿纪律（低于底座下沿不得单次判否、先加采样）。
- **golden 判读**（`compare_aisbench_predictions.py`）：底座地板法（≥2 基线轮取 pairwise
  最小值为地板，中位数 ≥地板→pass）、单对阈值 100/99。
- **稳态置信门**（`parse_aisbench_result.py`）：max_e2el < duration/3 才算达稳态。
- **AISBench 环境门**：Python 3.10-3.12 版本门、探测超时。
- **自动选卡**：空闲卡判据 HBM ≤8192MB＋npu-smi 探测。
- **pressure 时长界** (0, 86400]s；**triton cache 清理显式 opt-in**（--probe 默认/--clean 才删）。
- **两个 suite-generator 全套**（accuracy/performance）：逐字节与 ft 相同——dtype 容差表、
  --max-cases 60、--warmup 10/--repeat 100（口径锁）、--max-shapes 40、异常值用例默认附。
- **op 级 stop_condition_eval 四条件本体**：语义与缺省未动（我线差异仅判读文案与形态
  诚实化，见 §6）。
- 模型级判定的骨架（goal 5% / no_gain 族 / exhausted / rollback 三触发 / 优先级序）＝
  ft `tuner_workflow_eval.py` 直系继承。

## 2. 已清件（用户直令销案，机制保留、缺省全不设）

| 机制 | 清刀 | 现状 |
|---|---|---|
| max_rounds 五面缺省帽（内置 10/CLI 20/resolver 10/facade 20/渲染） | 90f10ca＋补刀 12c2ca5 | 五面缺省 None；上限须显式配置（CLI/yaml/user_goal 三层任一）。注：内置 10 与 resolver 10 系 **ft 继承**（ft 同名默认即 10），CLI 20 与 facade 20 才是我线自加 |
| budget_minutes 墙钟（缺省 480） | 746c713 | 缺省 None；skill 线无墙钟（yk run 17h57m 实证） |
| MAX_AGENT_INVOCATIONS 调起额度 | cb67879 | 缺省 None |
| 候裁五件（11-07 裁定「和skill保持一致」） | 本刀（11-07，hash 见 CLAUDE.md §7） | ①②③⑤ 缺省翻 None（run_test 预算/MAX_EDIT_ROUNDS/baseline_max_age/critic 超时，均机制保留设值即恢复）；④ 分层保留（两层均 skill 自身口径，数值不动） |

## 3. 候裁主表（仍在的缺省带牙停止/限额件——本档核心，请逐条过）

### 3.1 run_test 测量预算＝12
`tasks/run_test.py:60`（P2.7 落）。单次 agent 调起会话内的 run_test 测量次数上限，超限
拒绝再测。CLI `--agent-run-test-budget` 可覆盖。**skill 线无对应**（agent 会话内自由跑测）。
动机＝防「反复测量烧卡」与步数预算分权。无真机触发案（各 run 均在预算内）。
**候裁**：对齐 None（与三件已清同逻辑）或保留（防御件、已有 CLI 覆盖口）。

> **11-07 裁定**：对齐 None（候裁①清案）。`DEFAULT_RUN_TEST_BUDGET` → None，超限拒答
> 门加 None 守卫；CLI `--agent-run-test-budget` / run 级参数显式给整数才设帽
> （机制保留，与已清三件同型）。

### 3.2 MAX_EDIT_ROUNDS＝8（单候选 patch 轮数帽）
`phases/op_machine.py:106`。单候选编辑轮 >8 → REJECT_EXHAUSTED（按「机制耗尽」收交次
候选）。**skill 线 Step 7 无数值帽**（停止只靠 stop_eval 四条件）。无真机「8 轮内正常
候选被截」案（M1 弧成稿在预算内）。**候裁**。

> **11-07 裁定**：对齐 None（候裁②清案）。`MAX_EDIT_ROUNDS` → None，超轮
> REJECT_EXHAUSTED 门加 None 守卫；设整数即恢复（机制保留）。

### 3.3 baseline_max_age_hours＝48（基线新鲜度，resolver 缺省带值）
`resolve_e2e_config.py` DEFAULT_TUNING。基线龄 >48h → 判 stale 强制重测基线。
**skill 线无新鲜度概念**（一个 run 一个基线到底）。牙＝长 run / 停泊 >48h 后 resume 会
mid-run 重烧基线。动机正当（跨天可比性存疑）但属「缺省带牙」。无真机触发案（历 run
均在 48h 内）。**候裁**：缺省翻 None（显式配置才启用）或保留。

> **11-07 裁定**：缺省翻 None（候裁③清案）。resolver DEFAULT_TUNING 值改 None；handlers
> 兜底口径同翻（配置笔误同判关门而非回落 48）——开门须显式正数。存量 run 的
> resolved.json 冻结面不受影响（「新默认只对装后新 run 生效」，同 cann_auto_clone 条款）。

### 3.4 no_gain 族两层口径不一致
模型级（`decision.py:55-56`，ft 继承值）：`no_gain_rounds=3` / `no_gain_pct=2.0`。
op 级（用户直令对齐目标 stop_condition_eval）：`max_consecutive_no_gain=2` /
`noise_band_pct=5.0`（我线 op_machine `DEFAULT_NOISE_BAND_PCT=5.0` 已同值）。
即模型层与 op 层两套「无进展」判据并存且不一致。参考实测：27B E2E 噪声带
~1.0-1.3%（模型级 2% 阈值已在带外；op 级 5% 为 skill 线保守缺省）。
**候裁**：模型级对齐 op 级（2 轮 / 5%）统一口径，或分层保留并写清分层理由。

> **11-07 裁定**：分层保留（候裁④清案）——「和skill保持一致」＝两层照 skill 原样：
> 模型级 3 轮/2% 与 op 级 2 轮/5% 均为 skill 线自身两脚本口径（ft tuner_workflow_eval /
> stop_condition_eval），非编排器自加，数值不动；分层理由落 `state/decision.py` 常量注。

### 3.5 critic 调用超时 300s＝fail-closed（超时即烧候选）
`executors/operator.py:96`。批评家子进程 >300s → 候选直接判拒。**skill 线无 critic 机器
角**（评审在 agent 会话内完成、无超时）。方向上与收口守卫「账不齐不烧候选」哲学相逆
（超时烧候选）。无真机触发案。**候裁/观察**：改 None（不设超时）或加长，或至少改
fail-open 转 BLOCKED。

> **11-07 裁定**：改 None（候裁⑤清案，最小手术）。`CRITIC_TIMEOUT_SEC` → None（不设
> 机器超时，runner `wait_for(None)`＝不限时）；任务参数显式 `timeout_sec` 仍按超时办——
> reject＋`timed_out=True` 留痕语义不变。fail-open 转 BLOCKED 的重设计不在本刀范围。

## 4. 熔断与重试族（全部 BLOCKED 形态——可 `resume --unblock`、非终局、不烧数据）

| 机制 | 位置 | 触发 | 真机案 |
|---|---|---|---|
| MAX_KIND_FAILURES=3 | coordinator.py:60 | 同动作同轮 3 败 → blocked | msopprof 三败熔断（27B round-2） |
| 量具打击窗 2→开窗 / 4→reject | op_machine.py:123-124 | 同量具身份连败 | #51 刀（量具自爆窗） |
| 剖析打击窗 2 | op_machine.py:147 | 同采集基准连败 | — |
| MAX_SERVICE_STARTS=3 | handlers.py:59（BL-1） | 起服三败 | — |
| MAX_RETRY=2 / MAX_PROFILE_RETRIES=2 / 派发尝试 2 | predicates.py:92 / op_machine.py:109 / dispatcher.py:48 | 有限重试；仅 timeout/resource_busy/transient_io 可重试 | — |
| MAX_IDLE_TICKS=3 | coordinator.py:56 | 同相位零推进 3 tick → stalled | A 线自环空转（d73700e） |
| PINGPONG_LIMIT=3 | coordinator.py:72 | 同 (from,to,reason) 第三次迁移且轮未动 | 同上 |
| MAX_QUEUED_PER_KIND=2＋在飞去重 | coordinator.py:76 | 排队深度/重复派发 | — |
| run_test 单会话一起服 | tasks/run_test.py:104 | 界定副作用 | — |
| DENIED_REPEAT_STRIKES=3 | agents/runner.py:280 | 同指纹批权限重试 3 次杀循环 | — |

skill 线无熔断（失败靠 agent 自纠，如 27B r5 自纠两轮）。设计取向＝「停比烧好」：
全部走 BLOCKED 留档取证，修复链跑通后 resume --unblock 放行。**整族照录，无需逐条裁**。

## 5. 门禁与契约族

**5.1 skill 纪律的机器化（对应关系在案，sanctioned）**
- OT-2/OT-5/OT-6 三道门（skill 线 SKILL.md 明文「已接入」）。
- 回退纪律：RB-1/RB-2＋`state/rollback-<N>.json` ↔ ft SKILL.md「回退规则」四条散文。
- 量具口径锁：BENCH_LOCK_KEYS 11 参数＋CALIBER_KEYS＋EV-1 ↔ ft bench_lock 概念
  （D 锁定 Q 复用、改任何一项两侧重跑）。
- 磁盘策略 keep-2-rounds ↔ ft SKILL.md 明文（profiling 原始数据保留最近 2 轮）。
- 回退复验、候选池 exhausted 记账、final_report 规范：散文→机器。

**5.2 skill 有概念、我线硬化**
- AT-4 判死禁令：skill＝agent 纪律「同算子重选须新证据（>2pp 或新 shape）」，可翻案；
  我线＝run 级硬禁（豁免仅 env_or_build/below_threshold）＋选型时拦截＋禁令清单进
  agent 初始视野（1be27b9/d73700e）。新 run 可复选（零跨 run 黑名单）。真机案＝
  r2-r3 三波复活烧额度。硬化件，照录。

**5.3 我线新增、无 skill 对应（判卷/账目/防呆门）**
- 收口守卫 closure_withholds＋mechanism_closure：判卷先核账，账不齐扣压轮次不烧候选
  （ec263e5；M1 假阴性教训的机器化）。
- ⑥e 负结果申报十字段契约（966d29b）。
- 生效门 ensure_effective：op.edit 后先验编辑进栈（b34f948，**用户直令**）。
- regex 过转义提交门＋精度失败反馈三件套（b29ea90，op.accuracy 三死案）。
- 先测后提契约＋测量指纹（M1 假阴性案反过来证明必要）。
- 内容键身份门：measured_diff_sha256 重复编辑门、plan 拒绝摘要门、collect_args_signature
  幂等键、量具指纹（plan sha＋bench 文件指纹）、plan_epoch 交付件新鲜度。
- 代码边界幂等：成功复用拒跨码（count_since_code/done_by_current_code）、RETEST_*
  三失效集、reset 三钩（基线丢/编辑丢/基线漂 >5%）。
- 护送流（qualified_pending_review→ESCORT_FINAL_REVIEW）。
- schema 严格 blocked：ft 宽松（缺字段跳过该轮），我线阻断并报字段名（P0 库化收紧；
  real_data 测试以 _normalize 抹平的历史产物兼容面）。
- 不可比轮三态（incomparable 3 轮→BLOCKED_ENV）、needs_review 处置策略、衰减 keep
  阈值（可选模式 0.1+0.9/N）。
- 环境可比门 envsnap TOLERANCES（默认表：温度 15°C/负载 4/HBM 8GB/RSS 8GB）。
- policy 层：意图准入/产物校验规则、动作宇宙封口（仅编目动作可派、仅 PROPOSABLE 可
  提）、词表封口、taskgate 重放检测＋输入件哈希验。
- REDEPLOY 手工类停点、JIT fallback 标记验证（"207000"/"Custom hand fail"）。
- denied-command 否决表（rm -rf / git push / pkill 一律否决）、critic 失败 fail-closed。
- SCHEMA_VERSION 存储门、PATCH_APPLY_MARKER 崩溃恢复、租约 CONFLICTS 矩阵、
  approval TTL 30min（过期视同否决）。
- CLOSE 终态设计（closed run 不可 resume、新 run 续）＝10-30 拍板已裁。

**5.4 视野/渲染/字节/扫描帽（无判定牙，防病态）**
- projection 渲染帽 12 候选/10 轮/5 拒文；AGENT_MESSAGE_CHARS 2000；拒文字段错截 8；
  error_tail 200 字。
- 字节帽：验件 8MiB/备份 8MiB（超限隔离）/bench 件 4MiB/评证 32KiB/artifact 读
  256KiB/timing JSON 尾窗 256KiB。
- 扫描帽：MAX_SCAN_ENTRIES 20000/OP_HOST_MAX_DEPTH 3/dirs 4000/caller-scan 四帽。
- 历史/清单帽：codeid 50、health 20、事件 --limit 1000、MAX_AUTO_APPROVALS
  max(50, 2×max_turns)。

## 6. 我线对共享脚本的增量（diff 实证，均无新牙）

- `resolve_e2e_config.py`（+131 行）：DEFAULT_TUNING 五新键
  （candidate_readmission_ban=True / health_timeout_sec=None 自校准（×2、地板 900 帽
  3600）/ baseline_max_age_hours=None（§3.3 已裁，11-07 翻 None）/ env_tolerances={} /
  accuracy_suite_error_codes=[]）＋warnings 收集器与冒烟照妖镜（72b3cf1，只照不拦）＋
  max_rounds None（90f10ca）＋校验扩展。
- `compare_aisbench_predictions.py`（+222 行）：golden_compare 保位提取/三态分家
  （2a4b835，配对错位刀——判读更准，非新机制）。
- `stop_condition_eval.py`（判读面）：方向感知文案（真机 #28 符号误读案）、候选键形态
  诚实化（真机 1.95「? ?」案，**判定维持保守**：非列表形态不臆造成空）、符号语义文档。
  四条件判定逻辑与缺省零改。
- `bound_analyzer.py`：时间戳 CSV 全量聚合＋单 launch 分母（真机 50 份案）。
- `delta_report.py`：--direction 收益方向（吞吐/带宽类分子分母对调）。
- `env_check.sh`：新增文件（环境探测，无判定）。
- 其余（gen_aisbench_cmd/parse/check_aisbench/check_triton/gen_* 全套）：判定阈值已证
  共享，残余差异为渲染/结构面。

## 7. 反向缺口（skill 线有、我线没有——补齐考量）

1. **op 级停止条件④ hardware_limit_evidence**（skill 默认关、仅记录不终止）——我线
   DECIDE 无对应。
2. **precision_repair 修复环**（skill op 级：max_attempts 2 / budget_pct 0.2，精度 FAIL
   先修再判）——我线精度 FAIL 直接回退轮、无修复尝试。
3. **op 级独立时间预算 elapsed_minutes**——我线只有 run 级 budget_minutes（现已缺省
   不设）。
4. **--evaluator 外部评估器接入钩子**（skill stop_condition_eval 预留模型评估接入）——
   我线 DECIDE 无对应。

## 8. 防烧/防挂死族（照录）

- 控制循环 tick 帽 1000（run/step CLI 缺省；超→budget_exhausted 停）。
- agent 步帽 RoleSpec.max_turns=120（可 --agent-max-turns 覆盖）；agent 调起继承 run
  deadline（一份预算两层执法）。
- 会话内工具帽：bound_analyze 3 / caller_scan 3 / run_test 12（§3.1；11-07 已裁：run_test
  缺省翻 None，前两件不在候裁范围照旧）。
- 超时族（防挂死，非停止条件）：script 1800s / build 1800s / install 300s / align 900s /
  git 120s / 单任务派发 1800s / npu-smi 20s / HTTP 30s / 优雅停服 30s / 进程清理 60s /
  权限 TTL 1800s / 健康轮询 5s / 剖析解析 120s+2s/MB（地板 600s）。skill 线命令无界
  （LLM 挂起 5h35m 案即反例）。
- profiling 窗口界 30/120/300s＋至少 2 种负载＋ramp-up 20s＋压力余量 40s。
- 健康硬门：磁盘 <5GB 阻断（<20GB 告警）、NPU 温 >100°C 阻断（>85°C 告警）、RSS 涨
  >1.5× 告警。
- 中位数有效性地板：PERF_ROUNDS=3（BL-3，ft 同纪律）＋MIN_STABLE_SAMPLES=10
  （benchmark.py，**我线加**：稳态样本 <10 拒测）。
- 基线漂移 5% 三方对账（重测 vs 记录 vs 当前）→ 漂移即重置基线（**我线加**）。

## 9. 账目更正（4b 纪律认账）

746c713（budget 刀）与 cb67879（调起额度刀）两条 commit message 声称同步修改了
`docs/tuner/tuner_stop_conditions.md`——该文件在本树**从未存在**，两 commit 实际未触
任何 docs 文件。报数错位，认账。本档为 docs/tuner/ 首件。

## 10. 候裁汇总（决策请求，其余全族照录）

| # | 机制 | 位置 | 缺省 | 牙 | 建议 |
|---|---|---|---|---|---|
| 1 | run_test 测量预算 12 | tasks/run_test.py:60 | 12 | 会话内拒再测 | **已裁（11-07）**：None 对齐，显式给值才设帽 |
| 2 | MAX_EDIT_ROUNDS 8 | op_machine.py:106 | 8 | 超轮烧候选 | **已裁（11-07）**：None，设整数即恢复 |
| 3 | baseline_max_age_hours | resolve_e2e_config DEFAULT_TUNING | 48h | 强制重测基线 | **已裁（11-07）**：None，显式正数才开门 |
| 4 | no_gain 两层口径 | decision.py:55-56 | 3 轮/2% | 停跑判定线 | **已裁（11-07）**：分层保留（两层均 skill 自身口径，数值不动） |
| 5 | critic 超时 fail-closed | executors/operator.py:96 | 300s | 超时烧候选 | **已裁（11-07）**：None（显式 timeout_sec 仍生效） |

反向缺口四件（§7）如需补齐另立刀单，不在本候裁表内。
