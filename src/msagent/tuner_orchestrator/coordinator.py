"""协调器：驱动整个优化循环的 tick 循环。

每个 tick 依次做五件事：

1. **校准**——清理上次异常退出留下的残留（死任务、过期租约、孤儿服务）。
2. **规划**——问阶段处理器当前该派什么任务。
3. **执行**——派发并执行本 tick 的任务。
4. **冻结判定输入**——这是整个循环唯一的产物读取点。
5. **判定与迁移**——纯函数算出下一阶段，经迁移栅栏写入。

循环在三种情况下结束：进入终态、进入阻塞态等待人工处置、或到达交接点。

**交接点**是 P1 的分期接入方式：归因、算子调优与回灌仍由原 AI 会话承担，协调器
推进到这些阶段的入口即暂停并返回，由调用方转交 AI 会话；AI 完成后把产物落在同一
目录，再以 ``resume`` 续跑。这样确定性阶段先行接管，不必等全部阶段改造完成。

**一个 tick 只推进一步**。任务规划每次只返回一步，判定在任务执行后立即进行。如此
任一步失败都能被独立观察，中断后也只会重做最后一步。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator import ladder, process
from msagent.tuner_orchestrator.domains.result import (
    load_iteration_log,
    load_result_proposals,
)
from msagent.tuner_orchestrator.executors import distill
from msagent.tuner_orchestrator.executors import register_all
from msagent.tuner_orchestrator.executors import report as report_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import domain_machine as dm
from msagent.tuner_orchestrator.phases import handlers, handoff
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.machine import (
    IllegalTransition,
    PhaseMachine,
    hangs_pre_round_shift,
)
from msagent.tuner_orchestrator.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state import health
from msagent.tuner_orchestrator.state.artifacts import (
    MAX_BACKUP_BYTES,
    ArtifactStore,
    sha256_of,
)
from msagent.tuner_orchestrator.state.checks import run_world_checks
from msagent.tuner_orchestrator.state.reconcile import Reconciler
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry

__all__ = ["Coordinator", "TickOutcome", "RunOutcome"]

# 单个阶段内允许的连续空转 tick 数。既无任务可派、出口谓词也不放行时，继续转下去
# 不会有任何进展，到达上限即判阻塞，避免无声空转耗尽预算。
MAX_IDLE_TICKS = 3

# 同一动作在同一阶段同一轮内允许的失败次数。派发层已对基础设施类失败重试过，仍
# 反复失败说明问题不在偶发因素；规划器每 tick 会重派同一步，若不设限会一直空转。
# v7 S2b 起「失败次数」指 L4 熔断账：L1–L3 经 ladder.breaker_rows 摘出（L2 崩溃
# 残留连簇摘首笔、L3 停派窗族整族）——判据单源见 ladder.py。
MAX_KIND_FAILURES = 3

# 基准连败的窗与弃阈值移居子状态机（``om.BENCH_FAILURES_TO_WINDOW`` /
# ``BENCH_FAILURES_TO_REJECT``，#51）：窗开在量具身份键控上，弃候选
# （``build_failed``）键控在同一身份上——两处阈值必须同源，分裂会漂成
# "窗开了弃不掉"或"弃了却从没开过窗"

# 对踢熔断阈值（#32 兜底）：同一 ``(from, to, reason)`` 且轮号未动的迁移出现到
# 第 3 次即拦下交人工。真机 286 次来回里零任务执行、每 tick 一次迁移，phase_decision
# 算进展、idle 永不触发——本该 3 次就停。轮号未动这个条件（见
# ``PhaseMachine.pingpong_streak``）把合法的多次换候选（每次换轮=结构性进展）与
# 死旋分开，不误伤
PINGPONG_LIMIT = 3

# 同一动作允许的排队任务数。正常情况下规划器每次只排一条、当 tick 即执行，故排队
# 数应为 0；出现积压说明执行被反复挡回（资源长期不可得等），继续排只会无界增长。
MAX_QUEUED_PER_KIND = 2

# 【retest 作废集】重测可比性所依赖的测量与判定记录（kind 白名单，分两侧）。
# 语义原则是"两侧同窗"：只作废复测侧，新读数除以旧基线——分母还是污染时代的尺
# （27B 基线三轮 4.71/32.89/68.11 相差 14 倍的教训）；只作废基线侧，复测侧的
# 旧成功行顶住派发门，E2E 一步都不重跑。
# 基线侧取**全轮**而非当轮：它只服务于派发层幂等复用面——规划面的 done 键控带
# (阶段, 轮)，重走发生在停泊轮号上本就看不见别的轮的行；但 make_idempotency_key
# 只哈希 kind+params，三轮 perf/快照/汇总/摘要的参数与初测逐位相同，不翻态就会被
# 原样复用，重测等于没发生。service.start 不在其中：side_effects 任务派发层不复
# 用，启动额度按 count_since_code 记账本就该延续。bench.golden 原以「精度底座不
# 随宿主负载漂移」豁免（刀6），刀7 起基线侧判据件随作废集退役，该豁免的前提
# 「件在场」被抽掉——件与行必须同去：行幸存则顶住幂等复用、golden 永不真跑，
# 判据门（e2e/accuracy glob）永不开（同码 retest 死锁，17 裁定 A）。
RETEST_BASELINE_KINDS = frozenset(
    {
        "bench.perf",
        "bench.golden",
        "env.snapshot",
        "bench.aggregate",
        "report.baseline_summary",
        # 基线侧底座互比（golden×3，关联项 3）：件落 baseline/e2e/accuracy/
        # 随作废集 glob 退役——行不入集即刀7「件行同去」死锁形态复生：行幸存
        # 顶住幂等复用、互比永不重跑，BL-4 读到的还是退役前的旧下沿。
        "report.golden_compare",
    }
)
# 复测侧取**停泊轮**——规划面与复用面都要：旧成功行既顶住 E2E 的派发门（perf 计
# 数、快照 done、四件 done_by_current_code），也在参数相同时被幂等复用。
# REDEPLOY 的执行行同轮作废（配合产物文件退役，否则双产出方守卫直接拒执行）；
# DECIDE 的 evaluate 行作废即「reflux 无效证」的闭合：非交接阶段 tick 先规划派发
# 后判定，evaluate 重派覆写 verdict 之后，路由才读得到新结论。
RETEST_ROUND_KINDS = frozenset(
    {
        "bench.perf",
        "env.snapshot",
        "bench.aggregate",
        "report.golden_compare",
        "report.projection",
        "report.round_summary",
    }
)
# 作废标记态。不在 tasks/model.py 的 TASK_STATES 里——那是任务自身生命周期的
# 状态机（终态不可再变更），本标记是**外来失效事件**，与 op_caliber_reset 绕过
# 转移表同一性质；行翻此态即退出一切 state='succeeded' 的键控查询，审计账留在
# 原地（事件流 + 行本身），不靠删除。
RETEST_INVALIDATED_STATE = "invalidated"

# 子状态机事实里可并入阶段级冻结输入的键。**白名单而非黑名单**：新增一个子状态
# 事实时默认不外泄，要外泄得显式加进来——反过来会让某天新加的门禁字段悄悄覆盖掉
# 阶段级的同名值。
_OP_PLANNER_KEYS: frozenset[str] = frozenset(
    {
        "op_state",
        "op_selected",
        "op_edit_round",
        "op_profile_retries",
        "op_plan",
        "op_baseline_result",
        "op_after_result",
        "op_iteration_state",
        "op_baseline_stale",
        "op_refusal",
        # 基线锚点事实（①③两锚点同段）：``pending_proposal`` 的基线段/采集段
        # 守卫读这两键分流——基线已齐才有「在等 msopprof_args」可言。freeze
        # 侧（freeze_op_inputs）落了它们，不进白名单派发侧读到的就是 None：
        # 守卫恒 False＝「基线没建」假判，机器派 op.baseline 与真实现场互跳。
        # 投影侧（agents/projection）从同一取数口（om.baseline_anchor_facts）
        # 补传——三条消费路径同一份事实，各漏一条就漂
        "scope_present",
        "baseline_present",
        # 派发门的产物背书：``op_critic_present`` 是"记录 AND 产物"合取项的
        # 白名单别名（``_op_facts`` 落）——不进白名单门就只看得到任务表，记录与
        # 产物脱钩的死锁正是这么来的。原 op.accuracy/op.perf/op.stop_eval 三组
        # 背书随派发分支撤（①④）而退役：会话内测量经 run_test，其产物背书在
        # 提交门（proposal.py 的 edit() 直读盘）核，不走这层白名单
        "op_critic_present",
        # 审查门接线（第六案，11-02）：``critic_verdict`` 是 critic.json 键控版
        # （freeze_op_inputs 落、edit_round 对得上才写）——OT-8 判据只认它；
        # ``critic_latest_verdict`` 是非键控历史事实键（critic.json 现行版
        # verdict、始终落）——predicates 保底窗（D'-扩）吃它判「redirect 在案」。
        # 此前只有 present 别名在白名单、verdict 不在：独立审查从未接到阶段级
        # 门上，OT-8 自建成读的一直是申报面（P1 遗存），11-02 才把漏的线接上。
        # 两键与申报面（declared_critic_verdict）不同名、各有唯一写入方，
        # 不复发「同键名两事实源」
        "critic_verdict",
        "critic_latest_verdict",
        # 写通道守卫（A 案、serial 5 实锤、11-02 裁）：``op_tuning_result_registered``
        # 由 ``_op_facts`` 查事件流落（intent_product_submitted〔SUBMIT_RESULT
        # 申报〕∪ artifact_accepted〔人工接受〕），freeze_predicate_inputs 的
        # 文件面 ``tuning_result_present`` 读它合取——present＝「调优结论已提交」
        # ＝写盘＋登记。不进白名单派发侧照旧＝serial 5「直写盘当交卷」无门可拦
        "op_tuning_result_registered",
        # 采集交付件形态（115 刀）：``pending_proposal`` 的错通道分支据这两项
        # 停派重采并渲染修法——键不进白名单它读到的就是没人写的键。前缀纪律
        # 同上：不与阶段级同名事实撞车
        "op_msopprof_present",
        "op_profile_has_pipe_csv",
        # 量具自爆窗口（#51）：``op_bench_gauge`` 是派发时盖进 op.baseline
        # params 的身份章（失败行按它归账）；``op_bench_window``/``op_bench_tails``
        # 给 ``pending_proposal`` 的开窗分支停派并渲染尾行。不进白名单派发侧
        # 读到的就是 None——冻结侧算得出、派发侧用不上，正是 config 回退刀
        # （5ece635）踩过的"冻结侧通≠派发侧通"
        "op_bench_gauge",
        "op_bench_window",
        "op_bench_tails",
        # 采集通道自爆窗口（#53）：``op_prof_gauge`` 是派发时盖进 op.msopprof
        # params 的身份章（失败行按它归账）；``op_prof_window``/``op_prof_tails``
        # 给 ``pending_proposal`` 的开窗分支停派并渲染尾行。白名单纪律同上：
        # 不进白名单派发侧读到的就是 None
        "op_prof_gauge",
        "op_prof_window",
        "op_prof_tails",
        # 净树门拒收窗口（#57，11-08 115 run B 实锤）：environment 类前置门拒绝
        # 此前不进任何窗——三连拒直落熔断、--unblock 只清计数不清门条件，agent
        # 环结构性不可达。``op_gate_window`` 给 pending_proposal 的开窗分支停派
        # 并渲染修法；``op_gate_trees``/``op_gate_tails`` 是现场与失败尾行。白
        # 名单纪律同上：不进白名单派发侧读到的就是 None
        "op_gate_window",
        "op_gate_trees",
        "op_gate_tails",
        # 收口扣押面（11-04 批）：三键不进白名单＝扣押门只看得到 None——
        # B/C/A 全部假判、门体失效，且失效形态是「门恒放行」而非「门恒拦」
        # （与 :135 基线锚点键同一条死法：冻结侧算得出、派发侧用不上）。
        # ``op_unresolved_contracts`` 是 ``_op_facts`` 查事件流落的轮级欠账
        # 清单（``om.unresolved_contract_kinds``）；``perf_measured`` 与
        # ``op_negative_result`` 是 freeze 侧既有留档键（无前缀＝与
        # ``critic_verdict`` 同族：freeze 落、无阶段级同名撞车），本批起有
        # 消费方：predicates 判拒前核账、pending_proposal 扣压文案、
        # ``closure_withholds``（三处单源）
        "perf_measured",
        "op_negative_result",
        "op_unresolved_contracts",
    }
)

# 参数全部来自 op.plan 提案（基准/采集/精度直接取自 plan，性能取自 plan 冻结的
# scope）的任务类型。它们因**内容**被拒收（ERROR_CONTRACT）时，该改的是提案，
# 重派只会重复同一个失败——真机 op.perf 四连败熔断、每次 --unblock 再烧一次，
# 就是这个集合里的任务在没有反馈通道的情况下被硬派。
_PLAN_SOURCED_KINDS = ("op.baseline", "op.msopprof", "op.accuracy", "op.perf")

# 基线口径由这几项构成：用哪条基准命令测、从输出里怎么读数、读出来的数往哪个方向
# 算收益。换其中任何一项，已建基线对后续每一步都是错的量尺。timing_direction 两侧
# 都按缺省 lower 对齐再比：基线落盘时写过显式值，plan 没提等于提了 lower——不能
# 因为"一边显式一边缺省"就永远过期。
# align_command（刀8 Step 2）同属口径：kernel/C++ 轮的对齐结论按它给的两腿算，
# 换了它，旧 scope 冻的对齐门对后续每轮都是错的量尺——严格比对（无缺省值：
# plan 侧删掉它即视为换口径，拨回重测基线重冻）。
# compile_target/effectiveness（生效门批件）同属口径：前者定编译目标（产物名
# 随它走），后者定生效门的申报面（探针按它核加载账）——换任一个，旧 scope 冻
# 的重建/生效结论对后续每轮都是错量尺，同款严格比对（双方都没声明＝None 对
# None 不算换；一方声明而 scope 缺＝换，拨回重测基线重冻）。
_BASELINE_CALIBER_KEYS = (
    "benchmark_command",
    "timing_regex",
    "timing_json_field",
    "timing_direction",
    "align_command",
    "compile_target",
    "effectiveness",
)


def _baseline_caliber_stale(plan: dict[str, Any], scope: dict[str, Any]) -> bool:
    """plan 提的基准口径与 scope 冻下的是否不一致（``_op_facts`` 调用）。"""
    for key in _BASELINE_CALIBER_KEYS:
        default = "lower" if key == "timing_direction" else None
        if (plan.get(key) or default) != (scope.get(key) or default):
            return True
    return False

# 同一阶段同一轮内允许调起 agent 的次数上限，None＝不设上限（**默认**）。
# 这个数当年（10 月）防的是编排器 bug 期一个反复提案被拒的 agent 把预算耗光
# 而毫无进展（软拒绝不计入失败，失败计数护栏管不住它）。11-05 用户直令取消
# 额度——编排器 bug 已收敛，续跑不再靠「烧完转人工」兜底，一次跑到底。
# 机制保留：设为正整数即恢复上限（用例仍钉「阶段×轮、按代码版本分段」语义）。
MAX_AGENT_INVOCATIONS: int | None = None

# agent 结束语入账时保留的字符数。取尾部而非头部：收手的理由在最后一段，不在开头。
AGENT_MESSAGE_CHARS = 2000

# 阶段出口判定时逐个校验产物 hash 的体量上限。决策依据都是 JSON（很小），超限的是
# 采集件与日志；阶段判定每 tick 跑若干次，重算 GB 级文件的摘要代价不可接受。
# 取 state.artifacts 的 MAX_BACKUP_BYTES 为别名：校验跳过的与留副本的是同一批小件，
# 两处各写一个数会出现"校验得了的却恢复不了"（#31 的教训写成了单一事实源）。
MAX_VERIFY_BYTES = MAX_BACKUP_BYTES


@dataclass
class TickOutcome:
    """一个 tick 的结果。

    ``progressed`` 表示本 tick 是否有实际进展（派了任务或发生了迁移）；
    ``stop_reason`` 非空表示循环应结束，取值为 ``closed`` / ``blocked`` /
    ``handoff`` / ``stalled`` / ``budget_exhausted``（``paused`` 由循环边界的
    暂停检查产生，不出现在 tick 结果里）。
    """

    phase: str
    round_no: int
    tasks: list[str] = field(default_factory=list)
    transition: str | None = None
    progressed: bool = False
    stop_reason: str | None = None
    detail: str = ""


@dataclass
class RunOutcome:
    """一次 ``run`` 调用的结果。

    ``stop_reason`` 说明循环为何结束（``paused`` = 收到暂停请求在 tick 边界停泊，
    resume 即续跑）；``handoff_phase`` 在交接点停止时给出待接管的阶段，调用方
    据此转交 AI 会话。
    """

    phase: str
    round_no: int
    ticks: int
    stop_reason: str
    detail: str = ""
    handoff_phase: str | None = None
    # blocked 停泊时的阻塞码（其余停法为 None）：CLI 据此把处置指向正确的门——
    # BLOCKED_ENV 的出路是 retest（resume --unblock 只会回流一圈再停回来），
    # 产物类阻塞才是 --unblock 的领地
    blocked_reason: str | None = None


class Coordinator:
    """优化循环的驱动者。

    入参 ``run_dir`` 为产物根目录，``run_id`` 为 run 标识；``params`` 为 run 级参数
    （轮次上限、目标收益、数据集路径等），由阶段处理器按需取用；``deps`` 为执行器
    依赖，测试可注入假脚本与假服务。
    """

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        *,
        params: dict[str, Any] | None = None,
        deps: ExecutorDeps | None = None,
        store: StateStore | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.params = params or {}
        self.store = store or StateStore(self.run_dir, run_id)
        self.deps = deps or ExecutorDeps(run_dir=self.run_dir)
        # 独立审查者经 run 级参数注入（与 ``agent_runner`` 同一条路：它是可调用
        # 对象，进不了控制态，只能由命令行在本进程里给）。**不覆盖已有的**：
        # 显式传进来的 deps 优先，便于回放与合成测试各自接自己的审查者。
        if self.deps.critic is None and callable(self.params.get("critic")):
            self.deps.critic = self.params["critic"]
        self.resources = ResourceManager()
        self.artifacts = ArtifactStore(self.run_dir, self.store)
        self.registry = ExecutorRegistry()
        register_all(self.registry, self.deps)
        self.dispatcher = Dispatcher(
            self.run_dir,
            self.store,
            self.resources,
            self.registry,
            artifacts=self.artifacts,
        )
        self.reconciler = Reconciler(self.run_dir, self.store, resources=self.resources)
        self.machine = PhaseMachine(
            self._load_phase_state(),
            on_event=self._emit_phase_event,
            cancel_queued=self.dispatcher.cancel_queued,
            running_count=self.dispatcher.running_count,
        )
        self._idle_ticks = 0
        # 代码身份要**尽早**算：进程刚 import 完，磁盘上的文件还没机会被换掉。
        # 放到 tick 里算就会算成"当前磁盘"而不是"本进程跑的那份"。
        self._code = self._observe_code_identity()
        # 复用与失败计数同一条分界语义（见 _observe_code_identity）：旧代码判下
        # 的成功不算这份代码的账——装新代码后同参数须真执行，而不是把旧判据
        # 钦定的结论再复用一遍。观测在 machine 构造之后（code_change 事件要记
        # 当前阶段），赋值在任何派发之前（run 之前），无竞态
        self.dispatcher.code_boundary = str(self._code.get("since") or "")

    # ------------------------------------------------------------ 循环

    def run(
        self, *, max_ticks: int = 1000, deadline: float | None = None
    ) -> RunOutcome:
        """驱动循环直至结束。

        入：``max_ticks`` tick 数上限（防御性上限，正常结束由阶段决定）、
        ``deadline`` 截止时刻（``time.monotonic`` 基准），超过即按预算耗尽结束。
        出：:class:`RunOutcome`。
        """
        ticks = 0
        # 预算同时约束 agent 调起（见 _agent_deadline）。原先调起读的是一个没有
        # 产出方的 params["deadline"]，故从没被限制过
        self._run_deadline = deadline
        # 入口即一个 tick 边界：合法的暂停请求在此停泊（含 spawn 后立刻 pause 的
        # 竞态情形）；死进程遗留的请求（pid 对不上）在此收尸——resume 不被旧请求绊住
        paused = self._consume_pause_request(ticks)
        if paused is not None:
            return paused
        while ticks < max_ticks:
            if deadline is not None and time.monotonic() > deadline:
                self._record_stop("budget_exhausted")
                return RunOutcome(
                    self.machine.phase,
                    self.machine.round_no,
                    ticks,
                    "budget_exhausted",
                    "已达时间预算",
                )
            paused = self._consume_pause_request(ticks)
            if paused is not None:
                return paused
            ticks += 1
            outcome = self.tick()
            if outcome.stop_reason:
                return RunOutcome(
                    outcome.phase,
                    outcome.round_no,
                    ticks,
                    outcome.stop_reason,
                    outcome.detail,
                    handoff_phase=(
                        outcome.phase if outcome.stop_reason == "handoff" else None
                    ),
                    blocked_reason=(
                        self.machine.state.blocked_reason
                        if outcome.stop_reason == "blocked"
                        else None
                    ),
                )
        return RunOutcome(
            self.machine.phase,
            self.machine.round_no,
            ticks,
            "tick_limit",
            f"已达 tick 上限 {max_ticks}",
        )

    def _consume_pause_request(self, ticks: int) -> RunOutcome | None:
        """消费暂停请求：归属本进程就停泊，别人的（进程已死遗留）就收尸。

        入：``ticks`` 已完成的 tick 数。出：停泊时的 :class:`RunOutcome`；无请求
        或不归本进程时为 None（后者顺手删除请求文件）。

        暂停是协作式的：控制文件（``state/pause.request``，见 :mod:`..process`）
        平台中立、跨进程，tick 边界检查生效——tick 可为分钟到小时级（基线、采集、
        agent 调起都在 tick 内），等不及的人走 ``stop`` 硬停。停泊发生在边界上，
        **已完成的 tick 不重跑**：resume 从下一个 tick 继续，与中断恢复同一入口。
        """
        path = self.run_dir / process.PAUSE_REQUEST_NAME
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # 没有请求文件（或读不了）不拦循环
        if isinstance(data, dict) and data.get("pid") not in (None, os.getpid()):
            # 归属别的 pid：那是给一个已死进程的请求，本进程只是替它收尸
            path.unlink(missing_ok=True)
            return None
        path.unlink(missing_ok=True)
        detail = "收到暂停请求，在 tick 边界停泊（已完成的 tick 不重跑）"
        self._record_stop("paused", detail)
        return RunOutcome(
            self.machine.phase, self.machine.round_no, ticks, "paused", detail
        )

    def tick(self) -> TickOutcome:
        """执行一个 tick。

        入：无。出：:class:`TickOutcome`。
        本方法不抛异常——任务失败、判定阻塞都表现为结果中的状态，使循环本身不会
        因单步失败而中断。
        """
        phase = self.machine.phase
        round_no = self.machine.round_no
        outcome = TickOutcome(phase=phase, round_no=round_no)

        # 1. 校准：清理上次异常退出的残留
        report = self.reconciler.run()
        if report.acted:
            outcome.detail = f"校准处置 {report.summary()}"

        # 2. 五查（世界重推导，每 tick 一次）：服务进程／DB 在飞／卡与端口／
        #    树账／预算。结果落 state/world_checks.json（覆盖写），冻结面读它
        #    落 additive 键——采集一个 tick 一次、判定按需读产物，与 health.json
        #    同纪律。查3「端口被他人占」在 decide_next_phase 预相位门消费
        #    （BLOCKED_ENV，可解除停车）；查5 预算的停机语义留在 run() 顶既有
        #    budget_exhausted（行为等价门：不另开第二停机路径）。operator_only
        #    不起服，端口面整面不探；KERNEL leased 发车后同理不探——脊柱自己
        #    的 serve.pid 按设计已让渡停机，端口可能正被当前租借对象合法占用
        #    （真机实锤：两机各复现一次，agent 真在用 leased 权限自测，协调器
        #    却把「baseline serve 不活＋端口绑不上」误判成被外部占用，直接
        #    BLOCKED_ENV 停车——agent 子进程本身不受影响，继续在后台干活）。
        run_world_checks(
            self.run_dir,
            intent_mode=self.params.get("intent_mode", "full_loop"),
            reconcile_report=report,
            deadline=getattr(self, "_run_deadline", None),
            leased_handoff_active=self._kernel_leased_handoff_active(),
        )

        # 2½. objective 快速通道（v7 S2e）：user_goal 已声明的 run 每 tick 用
        #     纯函数判生效态累计达标（判据与 DECIDE 判卷同源，见
        #     decision.objective_attained 的纪律注）——达标即从任意中间相位
        #     直进收口：剩余优化段跳过（排队任务在收口栅栏里取消）、在飞
        #     任务跑完落账后才关账。未声明＝零行为差异（整个检查退化为一次
        #     baseline.json 读）。DECIDE 不走此门（轮边界判卷自有权，
        #     stop_goal_reached 词汇与判定面绑定）；BLOCKED 不走（停车态归
        #     resume 机制，解除回流程相位后本门自会接管）。
        # S4a-8 散读收口：CLOSE/BLOCKED 只作外层相位存在（outer_only）、
        # DECIDE 只作 KERNEL 内层存在（inner）——本判与旧三名词合取逐值
        # 等价，走存取器读，S4b 换词表只动 model.py 一处。
        if pm.outer_of(phase) not in (pm.CLOSE, pm.BLOCKED) and pm.inner_of(
            phase
        ) != pm.DECIDE:
            from msagent.tuner_orchestrator.state import decision as sd

            verdict = sd.objective_attained(self.run_dir)
            if verdict is not None:
                if self.dispatcher.running_count() > 0:
                    # 在飞未清：本 tick 只持有（不派新活、不迁移），等在飞
                    # 跑完落账——下一 tick 重判后进收口。栅栏语义与正常迁移
                    # 推迟同族，只是不叠 phase_barrier_hold 事件流
                    outcome.detail = (
                        "objective 快速通道：目标已达标，等在飞任务跑完落账后"
                        f"收口（{verdict.reason}）"
                    )
                    return outcome
                fast = pm.Decision(
                    target=pm.CLOSE,
                    reason=pm.ExitReason.TARGET_REACHED,
                    detail=verdict.reason,
                    predicate_inputs={
                        "fast_lane": "objective_attained",
                        "verdict_action": verdict.action,
                        "derived_state": verdict.derived_state,
                    },
                )
                return self._apply_decision(outcome, fast, phase)

        # 3. 交接阶段：先吸收回传产物，再按出口谓词判定。
        # AI 会话把产物落回同一目录后，出口谓词即可放行——无需额外的"我做完了"信号。
        # 开了自动调起时，这里会先起一次 agent；它仍经同一条 intent 通道写入，
        # 产物与判定路径与人工接管完全一致。
        # 批次 5 起 REDEPLOY 多了一条执行器通道：谓词给不出结论时先派自动回灌
        # （五类来源三类自动执行、两类 dry-run 后交人工），派无可派才起 agent/
        # 交接。F_DISTILL / G_PLAN 无执行器动作，纯交接路径。
        if phase in handlers.HANDOFF_PHASES:
            # F 蒸馏 tick 头：维持一次热点中性文件（共享先验）。指纹门幂等
            # （同指纹零重蒸）；轻量档解析不出算子级摘要时升全量档（analyst
            # 咨询）。fail-soft：先验不是判定的前置门，维持失败不拦相位。
            # 其余挂点见 _maintain_neutral_prior docstring。
            if phase == pm.F_DISTILL:
                self._maintain_neutral_prior(
                    outcome, round_no, site="profile_tail"
                )
            self._absorb_handoff(phase, round_no)
            inputs = self._freeze(phase, round_no)
            decision = decide_next_phase(inputs)
            if decision is None:
                context = self._plan_context(phase, round_no, inputs)
                status = self._dispatch_planned(outcome, context)
                if status == "yield":
                    return outcome
                if status == "ran":
                    # 执行器跑过，产物可能已变——与 agent 路径同一条纪律：
                    # 重新吸收再判，让 RD 门禁在本 tick 内见到新事实
                    self._absorb_handoff(phase, round_no)
                    inputs = self._freeze(phase, round_no)
                    decision = decide_next_phase(inputs)
                    if decision is not None:
                        return self._apply_decision(outcome, decision, phase)
                    # dry-run/manual 通道不落盘产物，下一 tick 起走交接路径
                    return outcome
                # "none"（无可派）或 "failed"（自动通道走不通）：AI 会话仍是合法
                # 兜底，与原先的纯交接行为一致
                invoked = self._invoke_agent(outcome, phase, round_no)
                if invoked:
                    # agent 跑过一轮，产物可能已变——重新冻结后再判
                    self._absorb_handoff(phase, round_no)
                    inputs = self._freeze(phase, round_no)
                    decision = decide_next_phase(inputs)
                if decision is None:
                    outcome.stop_reason = "handoff"
                    outcome.detail = (outcome.detail or "") + self._handoff_detail(
                        phase, inputs
                    )
                    return outcome
            # **自环重入防转。** decision 非 None 而目标是本阶段（禁令转
            # next_candidate 换候选、候选不可用转次）时直接 apply 会空转：
            # 自环不写任何盘面产物，下个 tick 冻结出同一份输入、再出同一条
            # 决策——连转零任务（pingpong 熔断对自环豁免、idle 视迁移为进展、
            # max-ticks 拦在很后面）。自环的语义是「换产物等会话」，与
            # decision-None 同族：起一次会话让它换；起不了（未开/已到上限）
            # 或起完仍自环，停交接点——决策明细（禁令名单）并入交接提示，
            # 下次 resume 再起。
            if (
                decision is not None
                and decision.target == phase
                and self.machine.self_loop_repeated(decision)
            ):
                invoked = self._invoke_agent(outcome, phase, round_no)
                if invoked:
                    self._absorb_handoff(phase, round_no)
                    inputs = self._freeze(phase, round_no)
                    decision = decide_next_phase(inputs)
                    if decision is not None and decision.target != phase:
                        return self._apply_decision(outcome, decision, phase)
                outcome.stop_reason = "handoff"
                detail = (
                    decision.detail + "\n"
                    if decision is not None and decision.detail
                    else ""
                )
                outcome.detail = (
                    (outcome.detail or "") + detail + self._handoff_detail(phase, inputs)
                )
                return outcome
            return self._apply_decision(outcome, decision, phase)

        # 4. 规划并执行。混合通道先推进子状态——"现在该派什么"取决于走到哪一步了，
        # 故顺序是：冻结 → 推进子状态 → 用新子状态重新冻结 → 规划。
        inputs = self._freeze(phase, round_no)
        if phase in handlers.MIXED_PHASES:
            self._advance_op_state(round_no, self._op_facts(round_no))
            inputs = self._freeze(phase, round_no)
        elif pm.is_domain_phase(phase):
            # 域相位同款两段式，外加一步「起笔」：freeze 的 domain_state 直读
            # state/domain-r{N}.json，文件缺席＝domain_state None＝decide 恒
            # 停留＝相位永远起不来——故每 tick 先幂等补写初始子状态，再推进
            # 一格、用新子状态重新冻结后规划
            self._ensure_domain_state(round_no, phase)
            self._advance_domain_state(round_no, phase)
            inputs = self._freeze(phase, round_no)
        context = self._plan_context(phase, round_no, inputs)
        if self._dispatch_planned(outcome, context) == "yield":
            return outcome

        # 4½. KEEP 后 hook（v7 S3e 挂点 lattice 第 2 处）：keep 物化把树转正——
        #     材料边界后置一次中性先验维持。挂点语义＝「keep 刚物化」而非「每个
        #     DECIDE tick」：本 tick 没派活（outcome.tasks 空＝纯判定 tick）或
        #     store 尚无本轮成功的 keep.execute 行时不蒸；升档权不在此处
        if (
            phase == pm.DECIDE
            and outcome.tasks
            and self._keep_materialized(round_no)
        ):
            self._maintain_neutral_prior(
                outcome,
                round_no,
                phase=pm.DECIDE,
                escalate=False,
                site="post_keep",
            )

        # 5. 任务执行后重新冻结：产物已变，判定须基于最新事实
        if outcome.tasks:
            inputs = self._freeze(phase, round_no)

        # 6. 判定与迁移
        decision = decide_next_phase(inputs)
        if decision is None:
            # 混合通道阶段派不出任务、门禁又不放行，意味着**它在等一个判断**——
            # 这与交接阶段是同一种等待，故走同一条路：开了自动调起就起会话，否则
            # 给出交接提示由人接管。不这么做它只会空转到停滞，而"停滞"会让人去查
            # 门禁输入缺失，方向完全指向别处。
            if phase in handlers.MIXED_PHASES and not outcome.tasks:
                if self._op_can_advance(round_no):
                    # 子状态机还能走：缺的不是判断，是步 1 的下一格推进——派
                    # 不出任务、phase 层不放行，都只因一次 tick 只迁一格。此刻
                    # 起会话是白烧（它答不了子机器的事），停泊更是把进展掐死
                    # （#49 同族：park 即进程退出，下一 tick 永远不来）。放行
                    # 继续循环，走到真需要判断的那格再回来调起或停泊
                    return outcome
                invoked = self._invoke_agent(outcome, phase, round_no)
                if invoked:
                    inputs = self._freeze(phase, round_no)
                    decision = decide_next_phase(inputs)
                    if decision is None and self._op_can_advance(round_no):
                        # 会话产物刚落盘时 phase 层照例 None——本来就该 None，
                        # 该动的是子机器（#49，真机 1.95 serial 21：bound_verdict/
                        # op.edit 落盘后 run 停在 tuning_result 契约的打印上，
                        # 测量零派发即此形；产物在会话内经通道同步写盘，重冻已
                        # 读到，缺的只是没人再问一句子机器）。停泊即进程退出，
                        # 下一 tick 永远不来，把「晚一步」变成「永远」——放行
                        # 继续循环：步 1 的推进每 tick 都做
                        return outcome
                if decision is None:
                    outcome.stop_reason = "handoff"
                    outcome.detail = (outcome.detail or "") + self._handoff_detail(
                        phase, inputs
                    )
                    return outcome
                return self._apply_decision(outcome, decision, phase)
            if (
                pm.is_domain_phase(phase)
                and not outcome.tasks
                and self._domain_can_advance(round_no, phase)
            ):
                # #49 同族（域对应物）：files 类跳支、判定记账类迁移规划器
                # 合法空手——子状态机还有格子可走，停泊即进程退出、下一 tick
                # 永远不来。放行续走；推不动又派不出才落到 idle 账（stalled）
                return outcome
            return self._handle_idle(outcome)
        return self._apply_decision(outcome, decision, phase)

    # ------------------------------------------------------------ 内部

    def _materialize_kernel_brief_at_entry(self, source: str) -> None:
        """KERNEL 槽位入口：物化 kernel brief（脊柱侧边界面的 entry 件）。

        入：``source`` 迁移源阶段（外层≠KERNEL——PRELUDE 首入或域链 reloop）。
        出：无。装配成功＝落盘＋``kernel_brief_materialized`` 事件；装配失败
        ＝迁 BLOCKED 具名停车（``BLOCKED_ROUND_ARTIFACT`` 族）——不带半份
        接口进槽；解除后再入槽时本钩自会重试装配（BLOCKED→KERNEL 也是跨
        外层入槽边）。

        进场即自报实现形态：internal（进程内实现）是冻结维护面——仅老 run
        resume 兼容与 A↔B 回退保留；新 run 未注册 ``kernel impl=agent``
        而走到这里，``kernel_impl_notice`` 事件当场可辨（静默走老路径比
        一次点名贵）。
        """
        from msagent.tuner_orchestrator.domains import kernel_slot

        if not self._kernel_impl_is_agent():
            self.store.append_event(
                "kernel_impl_notice",
                {
                    "impl": "internal",
                    "note": "内部 kernel 实现是冻结维护面（仅老 run resume 兼容"
                    "与 A↔B 回退保留）——新 run 请在 domain_plugins.json 登记"
                    " kernel impl=agent（接入指南 §1.3）",
                },
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
        entry = "first" if pm.outer_of(source) == pm.PRELUDE else "reloop"
        invocation_no = self._slot_invocation_count("kernel")
        try:
            path = kernel_slot.materialize_kernel_brief(
                run_dir=self.run_dir,
                resolved=self._load_resolved() or {},
                params=self.params,
                macro_cycle=self.machine.state.macro_cycle,
                invocation_no=invocation_no,
                entry=entry,
                code_id=str(self._code.get("code_id") or ""),
            )
        except (ValueError, OSError) as exc:
            self.machine.advance(
                pm.Decision(
                    target=pm.BLOCKED,
                    reason="kernel_brief_failed",
                    detail=f"KERNEL 槽位入口 brief 装配失败：{exc}",
                    blocked_reason="BLOCKED_ROUND_ARTIFACT",
                )
            )
            return
        self.store.append_event(
            "kernel_brief_materialized",
            {
                "path": path.relative_to(self.run_dir).as_posix(),
                "entry": entry,
                "macro_cycle": self.machine.state.macro_cycle,
                "invocation_no": invocation_no,
            },
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def _materialize_kernel_result_at_exit(self, decision: Any) -> None:
        """KERNEL 槽位出口：物化 kernel result（adapter——内部终态→契约 result）。

        入：``decision`` 出槽判定（reason 进 status 分流表；detail 进
        status_detail）。出：无。落盘＋``kernel_result_materialized`` 事件；
        物化失败＝事件里如实记（出口已定，不为接口件翻案——诊断面事件
        呈报，外层谓词的在场判据随后续件接读盘面事实）。

        **impl=agent 跳过**：kernel_result.json 已由外部 agent 自己交卷
        物化（本钩是 impl A 专属的 adapter——内部终态→契约 result；impl B
        没有「内部终态」可映射，代写即覆写外部agent 的真卷）。
        """
        if self._kernel_impl_is_agent():
            return
        from msagent.tuner_orchestrator.domains import kernel_slot

        try:
            path = kernel_slot.materialize_kernel_result(
                run_dir=self.run_dir,
                macro_cycle=self.machine.state.macro_cycle,
                invocation_no=self._slot_invocation_count("kernel"),
                exit_reason=decision.reason,
                exit_detail=str(decision.detail or ""),
                code_id=str(self._code.get("code_id") or ""),
            )
        except (ValueError, OSError) as exc:
            self.store.append_event(
                "kernel_result_failed",
                {"error": str(exc)},
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
            return
        self.store.append_event(
            "kernel_result_materialized",
            {
                "path": path.relative_to(self.run_dir).as_posix(),
                "status": kernel_slot._STATUS_OF_REASON.get(  # noqa: SLF001 - 同模块分流表
                    decision.reason, "failed"
                ),
                "exit_reason": decision.reason,
                "macro_cycle": self.machine.state.macro_cycle,
                "invocation_no": self._slot_invocation_count("kernel"),
            },
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def _apply_decision(
        self, outcome: TickOutcome, decision: Any, phase: str
    ) -> TickOutcome:
        """执行一次迁移并把结果写入 tick 结果。

        入：``outcome`` 本 tick 结果、``decision`` 出口判定、``phase`` 迁移前的阶段。
        出：补充了迁移与停止原因的同一对象。迁移前先过栅栏与对踢熔断；非法迁移按
        阻塞处理而非抛出，使循环不因单步错误中断。
        """
        self._idle_ticks = 0
        # 对踢熔断：同形态迁移在对踢串里已是第 PINGPONG_LIMIT 次，
        # 不再执行，改判 BLOCKED 交人工。对踢串里零任务执行、每 tick
        # 一次迁移即算进展——idle 拦不住它，只有这里拦得住
        if decision.target != pm.BLOCKED and self.machine.pingpong_streak(
            decision
        ) >= PINGPONG_LIMIT - 1:
            detail = (
                f"对踢熔断：{phase} → {decision.target}（{decision.reason}）已是"
                f"第 {PINGPONG_LIMIT} 次同形态迁移，且轮号未动、期间无结构性进展。"
                "两边的门禁各自成立却互相触发，机器无法自行脱身，转人工对账。"
            )
            blocked = pm.Decision(
                target=pm.BLOCKED,
                reason="pingpong_blocked",
                detail=detail,
                blocked_reason="BLOCKED_RECONCILE",
            )
            return self._apply_decision(outcome, blocked, phase)
        if not self.machine.barrier(decision.target):
            outcome.detail = "迁移栅栏推迟：仍有任务在执行"
            return outcome
        source_round = self.machine.round_no
        # 轮转移前 hook：DECIDE 判卷完成时（continue 与终局两态皆挂）与 OT
        # 拒绝回流边，推进前维持一次热点中性先验——挂点在 advance 之前＝
        # 材料基线取**旧轮**（「转移前」语义）。判据单源
        # machine.hangs_pre_round_shift（事件锚定、非 tick 槽位）；指纹门保
        # 幂等：材料/栈未变即 reuse 零开销零事件，终局边与后续边重复挂无害。
        # 升档权不在此处——analyst 会话归 F_DISTILL 座
        if hangs_pre_round_shift(phase, decision.target):
            self._maintain_neutral_prior(
                outcome,
                source_round,
                phase=phase,
                escalate=False,
                site="pre_round_shift",
            )
        try:
            self.machine.advance(decision)
        except IllegalTransition as exc:
            outcome.stop_reason = "blocked"
            outcome.detail = f"非法迁移：{exc}"
            self._record_stop("blocked", outcome.detail)
            return outcome

        # KERNEL 槽位入口（边界面）：跨外层进 KERNEL（PRELUDE 首入／域链
        # reloop 重入）时物化 kernel brief——brief 生成成功即入槽；装配
        # 失败＝具名停车（不带半份接口进槽，解除后再入槽自会重试装配）。
        # impl=agent 自环再调一次（reason=keep_continue）与跨外层首入/
        # reloop 同律——都是「新调起」（见 _entry_slot_name 注），brief 也
        # 要新物化（新 invocation_no、新工作区）；impl A 自己的同对相位
        # 自环（reason=recollect）不在此列——它没有外部进程，没有 brief
        # 要重新物化这件事
        if (
            pm.outer_of(phase) != pm.KERNEL
            and pm.outer_of(decision.target) == pm.KERNEL
        ) or (
            phase == pm.E_PRIME_REPROFILE
            and decision.target == pm.E_PRIME_REPROFILE
            and decision.reason == pm.ExitReason.KEEP_CONTINUE
        ):
            self._materialize_kernel_brief_at_entry(phase)

        # KERNEL 槽位出口（边界面）：跨外层出 KERNEL（收口／域接手）时物化
        # kernel result——adapter 把内部终态映射到契约 result（status 分流／
        # Best 的 config_snapshot／内部候选弧账本转 iteration_log）。
        # iteration_log/claimed_summary 是 claim 诊断线，永不进任何判定门。
        if (
            pm.outer_of(phase) == pm.KERNEL
            and pm.outer_of(decision.target) != pm.KERNEL
        ):
            self._materialize_kernel_result_at_exit(decision)

        # 换候选即换轮的伴生副作用：拒绝回流时结转候选账本——新轮读到
        # 自己的 hotspots（选中者已标 exhausted、pending 照搬、定位结论保留），
        # AT-1 真 / AT-3 假，起会话选次候选即可；候选全拒则 pending=0 直接走
        # CANDIDATES_EXHAUSTED，不起会话。不结转的话新轮没有候选池，agent 只能
        # 从头归因——而它读得到旧轮的池，重选刚被拒的候选也不无可能。
        # 五种拒因同烧一个候选：below_threshold / env_or_build / critic /
        # non_positive / declared_negative
        if (
            phase == pm.OPERATOR_TUNING
            and decision.target == pm.F_DISTILL
            and decision.reason
            in (
                pm.ExitReason.REJECT_BELOW_THRESHOLD,
                pm.ExitReason.REJECT_ENV_OR_BUILD,
                pm.ExitReason.REJECT_CRITIC,
                pm.ExitReason.REJECT_NON_POSITIVE,
                pm.ExitReason.REJECT_DECLARED_NEGATIVE,
            )
        ):
            self._carry_candidates_forward(
                source_round, self.machine.round_no, decision.reason
            )

        # ① 保底回桌（10-30 拍板）的伴生现场处置：redirect 链走到头而有实测达标
        # 记录的候选送 E2E 终审（ESCORT_FINAL_REVIEW）——迁移当刻三件事齐做：
        # 恢复达标版上树（REDEPLOY 的回灌语义是「改动已在树上」，executors/redeploy
        # 不 apply patch——链尾挂的是最后一轮形态，不恢复送审的就是错版本）＋
        # 候选标 qualified_pending_review ＋凭证快照落盘。判据材料从判定的冻结输入
        # 取（predicate_inputs），与谓词得出 ESCORT 结论用的是同一份事实
        if (
            phase == pm.OPERATOR_TUNING
            and decision.target == pm.REDEPLOY
            and decision.reason == pm.ExitReason.ESCORT_FINAL_REVIEW
        ):
            self._escort_qualified_candidate(source_round, decision)
        # 判伪终局：ESCORT 轮走到 DECIDE 而 verdict 指回退（含 rollback_then_stop
        # ——先走 ROLLBACK 再 CLOSE，同经这条迁移）——曾达标候选正式毙：标
        # exhausted ＋落 rejected_ops 档案（AT-4 据此禁复活，防下轮重提名重烧
        # 整条 redirect 链）。判真（continue/stop_keep）不动：候选自然入合入
        # 轨道。快照在场即判据：非 ESCORT 轮没有这份凭证
        if (
            phase == pm.DECIDE
            and decision.target == pm.ROLLBACK
            and decision.reason == pm.ExitReason.ROLLBACK_CONTINUE
            and (
                self.run_dir
                / f"round-{source_round}"
                / "tuning"
                / "qualified_snapshot.json"
            ).is_file()
        ):
            self._finalize_escort_rejection(source_round)

        self._persist_phase_state()
        outcome.transition = f"{phase} → {decision.target}"
        outcome.progressed = True

        if decision.target == pm.CLOSE:
            # 终报内联生成（0.5B 断链修复，用户拍板方案 A）：收口当刻由代码从
            # 盘上产物确定性拼装 final_report.md——零 LLM 零会话零提案。旧路
            # report.final 是活死条目：目录有条目、执行器有注册，但 CLOSE 不在
            # 任何角色的承接面里，无人能提案，0.5B 收口后终报从未生成。
            # fail-soft：终报缺失不该让 run 收不了口，失败只记入 detail 留痕
            ok, note = report_exec.write_final_report(
                self.run_dir,
                stop_reason=decision.reason,
                based_on_round=source_round,
            )
            outcome.stop_reason = "closed"
            outcome.detail = (
                decision.reason
                if ok
                else f"{decision.reason}；终报生成失败：{note}"
            )
            # 收口即停服（同批修）：此前本分支只置位即返回——run_stopped 事件、
            # run 行 stop_reason 与服务/租约回收全不发生，而 CLOSE tick 永远不
            # 来（run 循环见 stop_reason 即退出），0.5B 收口后服务占着共享集群
            # 的卡直到人工发现。语义红线不变：停服失败不影响收口结论——
            # _release_service 吞 OSError 不上抛
            self._record_stop("closed", decision.reason)
        elif decision.target == pm.BLOCKED:
            outcome.stop_reason = "blocked"
            outcome.detail = decision.detail or decision.reason
            self._record_stop("blocked", outcome.detail)
        return outcome

    def _carry_candidates_forward(
        self, from_round: int, to_round: int, reason: str
    ) -> None:
        """换轮时结转候选账本：旧轮 hotspots 抄到新轮，选中者标记为已拒。

        入：``from_round`` 拒绝迁移所在的轮、``to_round`` 新轮（迁移已递增）、
        ``reason`` 拒绝原因（随候选入档，agent 读池时看得见"它为什么躺这儿"）。
        出：无。新轮落 ``round-{to_round}/hotspots.json`` 并登记；旧轮原样留档。

        标记用词表内状态，附 ``rejected_in_round`` / ``reject_reason``：杠下
        （``REJECT_BELOW_THRESHOLD``）降级 ``under_threshold``——「测过、收益
        不达杠」非判死，读数与 patch 定位随条目留档（2a 杠下不丢档，
        ``reject_facts``）、AT-4 读面豁免可复活；其余拒因照旧 ``exhausted``
        （试过、不再入池）。其余候选原样照搬——locate 补过的 ``source_path`` /
        ``shapes_topn`` 一起带过去，次候选不必重新定位，直接 select。没有候选池
        可结转（异常盘面）时静默返回：新轮从干净起点重新归因，不比修前更糟。
        """
        import json

        src = self.run_dir / f"round-{from_round}" / "hotspots.json"
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        rejected: list[str] = []
        demoted: list[str] = []
        carried_facts: dict[str, dict[str, Any]] = {}
        pending = 0
        # 2a 杠下不丢档（10-30 拍板）：杠下拒的是「测过、收益不达杠」，与
        # critic 否决/负收益/环境失败的判死类不同——它可能是基线失真的误杀
        # （真机 1.95 serial 28：+10.318% 被漂移基线毙掉，净树真改善 ~22.4%
        # 过杠）。降级态用 under_threshold 而非 exhausted：读数与 patch 定位
        # 随条目留档（reject_facts），复活判据归下一轮归因（基线重建/占比
        # 变化/新 shape 都是新证据），机器面只保证不终身禁（AT-4 读面豁免）
        under_threshold = reason == pm.ExitReason.REJECT_BELOW_THRESHOLD
        for item in data.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            if item.get("status") == "selected":
                item["status"] = "under_threshold" if under_threshold else "exhausted"
                item["rejected_in_round"] = from_round
                item["reject_reason"] = reason
                # 失败尾行随候选入档（#51）：真机 AT round-3 实测——kDouble 的
                # 标签就躺在 AT 读过的池条目里、分析照套软闸收工、零语义追究
                # （证据不在渲染面＝不存在）。env_or_build 弃掉的候选，把
                # 基准跑不动的末行带给下一轮的归因会话，复活判断才有据可依。
                # 生效门批件：判负拒文优先于基准尾行——它带期望件与实际加载
                # 账摘录（env_or_build 复活材料全文），比基准侧末行更能回答
                # 「它为什么躺这儿」
                detail = self._effectiveness_reject_detail(
                    from_round, str(item.get("op") or "")
                ) or self._bench_reject_detail(from_round, str(item.get("op") or ""))
                if detail:
                    item["reject_detail"] = detail
                if under_threshold:
                    # 杠下的复活素材：杀它的那笔读数（OT-6 同款 speedup 口径）
                    # 与 patch 定位——下一轮归因会话不必翻轮目录做考古
                    facts = self._under_threshold_facts(
                        from_round, str(item.get("op") or "")
                    )
                    if facts:
                        item["reject_facts"] = facts
                        carried_facts[str(item.get("op") or "")] = facts
                    demoted.append(str(item.get("op") or ""))
                rejected.append(str(item.get("op") or ""))
            elif item.get("status") == "pending":
                pending += 1
        data["round"] = to_round
        rel = f"round-{to_round}/hotspots.json"
        self.artifacts.write_json(rel, data, type_="hotspots", round_no=to_round)
        # ③ 拒证持久档案（10-30 晚拍板）：池条目的拒因会被 agent 重新归因的整池
        # 重写覆盖、「旧轮原样留档」留的又是拒绝前的 selected 形态，跨轮禁令
        # （freeze 据此算 AT-4）拿不到拒证——落 run 级累积档案。写点两个：本函数
        # （换轮结转）与 ① 判伪终局（``_finalize_escort_rejection``，E2E 复测
        # 否决曾达标候选）；读点唯一（freeze）。后拒覆盖前拒（同一候选再拒即
        # 更新轮次与拒因）
        if rejected:
            archive_path = self.run_dir / "state" / "rejected_ops.json"
            try:
                archive = json.loads(archive_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                archive = {}
            if not isinstance(archive, dict):
                archive = {}
            for op in rejected:
                entry = {"round": from_round, "reason": reason}
                if op in carried_facts:
                    # 杠下拒证也带读数与 patch 定位：档案是跨轮拒证唯一存续面
                    # （池条目会被 agent 重新归因的整池重写覆盖），复活素材要能
                    # 在重写后幸存——读面（AT-4）只读 reason，多出的键不干扰
                    entry["reject_facts"] = carried_facts[op]
                archive[op] = entry
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_text(
                json.dumps(archive, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        self.store.append_event(
            "candidates_carried",
            {
                "from_round": from_round,
                "to_round": to_round,
                "rejected": rejected,
                # 2a 杠下不丢档：降级（under_threshold）名单与判死（exhausted）
                # 分开记——离线复算分得清「谁还留着复活面」
                "under_threshold": demoted,
                "pending": pending,
            },
            phase=pm.F_DISTILL,
            round_no=to_round,
        )

    def _escort_qualified_candidate(self, round_no: int, decision: Any) -> None:
        """① 保底回桌的现场处置（ESCORT 迁移当刻调用）。

        入：``round_no`` 调优轮号、``decision`` 谓词判定（``predicate_inputs`` 是
        得出 ESCORT 结论的那份冻结事实）。出：无。

        三件事：恢复达标版上树、候选标 ``qualified_pending_review``、凭证快照
        落盘。**全部如实记进事件，失败不拦迁移**：恢复未成时 REDEPLOY 的树门
        （executors/redeploy「工作树没有任何改动」失败行）与三层生效验证自然拦
        下，挡住迁移只会把「送审版本错」升级成「阶段卡死」——与劣化轮回退同条
        纪律。

        判据材料从 ``decision.predicate_inputs`` 取，与谓词判 ESCORT 用的是同一
        份事实（``op_selected``/``op_iteration_state``/``op_edit_round`` 都在
        ``_OP_PLANNER_KEYS`` 白名单里、都随判定落盘）——处置侧另读一遍盘会出现
        「判定时的达标轮」与「恢复时的达标轮」两个事实源，而两者不一致时不报错。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        inputs = decision.predicate_inputs or {}
        selected = inputs.get("op_selected") or {}
        op = str(selected.get("op") or "")
        qualified = om.qualified_round(inputs.get("op_iteration_state"))
        payload: dict[str, Any] = {
            "op": op,
            "reason": decision.reason,
        }
        if not op or qualified is None:
            # 谓词判 ESCORT 时材料在场、处置时不在＝盘面在判定与迁移之间被外力
            # 动过。如实记、不补造：树恢复不了，REDEPLOY 侧自然拦
            payload["restored"] = False
            payload["detail"] = "判定材料在处置时缺失（op 或达标轮不在）"
            self.store.append_event(
                "qualified_escort", payload, phase=pm.OPERATOR_TUNING, round_no=round_no
            )
            return
        tuning_dir = self.run_dir / f"round-{round_no}" / "tuning" / op
        restored, restore_detail, missing = self._restore_qualified_tree(
            tuning_dir,
            qualified_round=int(qualified["round"]),
            edit_round=int(inputs.get("op_edit_round") or 1),
        )
        # 候选标「曾达标待裁」：同轮改写 hotspots 走登记面（write_json 更新
        # 完整性账并留前版备份），下轮 agent 与判定库读到的池才与迁移一致——
        # 不改的话池里还是 selected，G_PLAN 侧会当成活候选再调一轮
        rel = f"round-{round_no}/hotspots.json"
        hotspots = self._json_or_none(self.run_dir / rel) or {}
        for item in hotspots.get("candidates") or []:
            if isinstance(item, dict) and item.get("status") == "selected":
                item["status"] = "qualified_pending_review"
                item["qualified_round"] = qualified["round"]
                item["qualified_speedup_pct"] = qualified["speedup_pct"]
        self.artifacts.write_json(rel, hotspots, type_="hotspots", round_no=round_no)
        # 凭证快照：E2E 终审判伪时据此定位毙谁（_finalize_escort_rejection 的
        # 判据），审计时据此对账「判据材料当时长什么样」——与 predicate_inputs
        # 落盘同一条留档先例
        snapshot = {
            "op": op,
            "qualified_round": qualified["round"],
            "mechanism": qualified["mechanism"],
            "delta_pct": qualified["delta_pct"],
            "speedup_pct": qualified["speedup_pct"],
            "precision": qualified["precision"],
            "restored": restored,
            "restore_detail": restore_detail,
            "restored_missing": missing,
            "patch": f"round-{round_no}/tuning/{op}/rounds/{qualified['round']}/patch.diff",
        }
        self.artifacts.write_json(
            f"round-{round_no}/tuning/qualified_snapshot.json",
            snapshot,
            type_="qualified_snapshot",
            round_no=round_no,
        )
        payload.update(
            {
                "qualified_round": qualified["round"],
                "mechanism": qualified["mechanism"],
                "speedup_pct": qualified["speedup_pct"],
                "restored": restored,
                "restore_detail": restore_detail,
                "restored_missing": missing,
            }
        )
        self.store.append_event(
            "qualified_escort", payload, phase=pm.OPERATOR_TUNING, round_no=round_no
        )

    def _restore_qualified_tree(
        self, tuning_dir: Any, *, qualified_round: int, edit_round: int
    ) -> tuple[bool, str, list[str]]:
        """把工作树恢复成达标轮 q 实测时的形态。

        入：``tuning_dir`` 算子产物目录、``qualified_round`` 达标轮次、
        ``edit_round`` 链尾轮次。出：``(是否成功, 说明, 恢复后仍缺的新建文件)``。

        恢复 = 抢救新建文件 → 回退整链 → 应用 q 轮 patch → 写回抢救件。
        ``rounds/<q>/patch.diff`` 是**全树累计差**（proposal.py 的 edit() 从工作树
        ``git diff`` 生成——run_test 实测的就是这棵树），所以回退到 baseline 再
        应用单份 patch 即精确到 q 轮形态，无需按轮重放。新建文件不在 diff 里
        （主树不动索引、名单入 edit.json），回退按名单删，内容无处可寻——先
        抢救进内存，应用后写回。抢不到的（链尾轮已删/改名）如实报缺：E2E 复测
        兜底（形态不对自然判伪），不静默放过。
        """
        from pathlib import Path as _P

        from msagent.tuner_orchestrator.executors import patch as pt

        q_dir = _P(tuning_dir) / "rounds" / str(qualified_round)
        q_edit = self._json_or_none(q_dir / "edit.json") or {}
        tree = str(q_edit.get("tree") or "")
        patch_file = q_dir / "patch.diff"
        if not tree or not patch_file.is_file():
            return False, f"达标轮 {qualified_round} 的树记录或补丁不在", []
        salvage: dict[str, bytes] = {}
        for name in q_edit.get("untracked_not_in_diff") or []:
            source = _P(tree) / str(name)
            if source.is_file():
                try:
                    salvage[str(name)] = source.read_bytes()
                except OSError:
                    pass
        revert_note = self._revert_round_edit(tuning_dir, edit_round)
        if revert_note and not revert_note.startswith("已按记录回退"):
            return False, f"回退未成，未应用补丁：{revert_note}", []
        ok, _created, apply_detail = pt.apply_patch(
            self.deps, tree, patch_file.read_text(encoding="utf-8"), run_dir=self.run_dir
        )
        if not ok:
            return False, f"补丁应用失败：{apply_detail}", []
        missing: list[str] = []
        for name, content in salvage.items():
            target = _P(tree) / name
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        for name in q_edit.get("untracked_not_in_diff") or []:
            if not (_P(tree) / str(name)).is_file():
                missing.append(str(name))
        return True, (
            f"已恢复轮 {qualified_round} 达标形态（回退：{revert_note or '无可回退'}；"
            f"补丁：{apply_detail}）"
        ), missing

    def _finalize_escort_rejection(self, round_no: int) -> None:
        """① 保底回桌的判伪终局（ESCORT 轮的 DECIDE→ROLLBACK 迁移当刻调用）。

        入：``round_no`` 调优轮号。出：无。

        E2E 复测否决了曾达标候选——正式毙：候选标 ``exhausted``（带拒因）、
        落 rejected_ops 档案。档案是 AT-4 准入禁令的判据面：不落的话下轮 agent
        重新归因时重提名同算子，redirect 整条链重烧一遍，而它上轮已被终审证伪。
        判拒不用等回退完成：复测否决在 DECIDE 路由回退那一刻已定，rollback
        执行失败不翻案（BLOCKED_ROLLBACK_FAILED 拦的是现场，不是结论）。
        """
        import json as _json

        rel = f"round-{round_no}/hotspots.json"
        hotspots = self._json_or_none(self.run_dir / rel) or {}
        rejected: list[str] = []
        for item in hotspots.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            if item.get("status") == "qualified_pending_review":
                item["status"] = "exhausted"
                item["rejected_in_round"] = round_no
                item["reject_reason"] = pm.ExitReason.REJECT_E2E_FINAL
                rejected.append(str(item.get("op") or ""))
        if hotspots.get("candidates") is not None:
            self.artifacts.write_json(rel, hotspots, type_="hotspots", round_no=round_no)
        if not rejected:
            return
        archive_path = self.run_dir / "state" / "rejected_ops.json"
        try:
            archive = _json.loads(archive_path.read_text(encoding="utf-8"))
        except (OSError, _json.JSONDecodeError):
            archive = {}
        if not isinstance(archive, dict):
            archive = {}
        for op in rejected:
            archive[op] = {"round": round_no, "reason": pm.ExitReason.REJECT_E2E_FINAL}
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_text(
            _json.dumps(archive, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.store.append_event(
            "qualified_rejected",
            {"round": round_no, "rejected": rejected, "reason": pm.ExitReason.REJECT_E2E_FINAL},
            phase=pm.DECIDE,
            round_no=round_no,
        )

    def _observe_code_identity(self) -> dict[str, Any]:
        """登记本进程执行的那份代码，并在代码变化时落下失败计数的分界点。

        入：无。出：:func:`codeid.observe` 的结果。

        换了代码之后旧的失败不该再算在新代码头上——``MAX_KIND_FAILURES`` 要拦的是
        "再试多少次结果都一样"，而这句话只在代码没变时为真。真机上一次完整白跑就
        栽在这儿：四个任务由旧代码派出、必然失败，修好之后那 4 次仍压在计数里。

        身份算不出来时不设分界点（``since`` 为空 → 全部历史照算）。宁可多算：少算
        的后果是一个必然失败的任务无限重试，而那道护栏失效时不报错。
        """
        from datetime import datetime, timezone

        from msagent.tuner_orchestrator.state import codeid

        info = codeid.observe(
            self.run_dir, now=datetime.now(timezone.utc).isoformat()
        )
        if info.get("changed"):
            self.store.append_event(
                "code_change",
                {
                    "code_id": info.get("code_id"),
                    "previous": info.get("previous") or "",
                    "package": info.get("package"),
                    "failures_counted_since": info.get("since"),
                },
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
        return info

    def _repeated_failures(self, phase: str, round_no: int, kind: str) -> int:
        """入：``phase`` 阶段、``round_no`` 轮号、``kind`` 动作类型。
        出：该动作在此阶段此轮内的失败次数。

        用于区分偶发失败与确定性失败：前者下个 tick 重试即可，后者再试多少次结果
        都一样，应转阻塞交人工处置。

        **只数当前这份代码产生的失败**：代码换过时分界点之前的失败不计入（见
        :meth:`_observe_code_identity`）。没有分界点时数全部——这是降级方向。

        **只数最近一次解除阻塞之后的失败**（11-08 件1）：``--unblock`` 是人工
        断言「阻塞条件已变」，与代码分界同一条纪律——旧失败不该压在重试头上。
        真机 r11 实锤：计数跨 unblock 累计 3→4，解除后第一次重试当场再熔断、
        零 agent 会话，量具修复环（#51/#53 窗）结构性轮不到开。两条分界取
        较晚者（``_failure_account_since``）。

        **点名快照优先于时刻**（件1 时钟粒度补刀）：``run_unblocked`` 事件随带
        解除时刻已在账的失败行 id 快照（见 :meth:`unblock`），此处按行身份排除
        ——确定的旧账排确定的名。时刻判法（``>=`` 严侧）在时钟粒度内会 tie，
        本机实测 ``datetime.now`` 量化步长毫秒级，tie 时把确定的旧账数进新账、
        修复窗被同一毫秒内的旧账吃掉；按行身份判不受时钟粒度影响。事件无
        快照键（b592e2e 时代老事件）或格式坏时 ``_unblock_stale_ids`` 返 None，
        回退纯时刻判法——宁多算不赦免的严侧兜底不翻版。

        **熔断只对 L4 累计**（v7 S2b 异常梯）：账面边界过滤后幸存的行再过
        :func:`ladder.breaker_rows`——L2（``dead_holder`` 崩溃残留）连簇摘首笔
        （清理重建的重试凭据）、L3（停派窗族）整族摘出。梯级判据与账面规则
        单源在 :mod:`msagent.tuner_orchestrator.ladder`。返回值因此是 **L4
        熔断账**，不是该键失败行的原始条数——离线对账时以事件计数为准、
        DB 行数对梯面解释。
        """
        from msagent.tuner_orchestrator.state import codeid

        rows = [
            row
            for row in self.store.tasks_by_state("failed")
            if row.get("phase") == phase
            and int(row.get("round_no") or 0) == round_no
            and row.get("kind") == kind
        ]
        stale = self._unblock_stale_ids()
        if stale:
            rows = [row for row in rows if row.get("task_id") not in stale]
        survived = codeid.rows_since(rows, self._failure_account_since())
        return len(ladder.breaker_rows(survived))

    def _unblock_stale_ids(self) -> set[str] | None:
        """出：最近一次 ``run_unblocked`` 点名的旧失败行 id 集；无键/格式坏＝None。

        解除分界的第一判据：按行身份判「解除前已在账」——确定事实，不受
        时钟粒度影响（时刻判法退居兜底与老事件回退面，见
        :meth:`_failure_account_since`）。最近一次事件的键说了算：失败行是
        终态行，最近快照仍含全部历史残留，更早的解除被更近的盖住；键不在
        （b592e2e 时代老事件）或格式坏＝None，消费方回退时刻判法＝严侧
        兜底，不翻版不炸老 run。
        """
        stale: Any = None
        for row in self.store.events(event_type="run_unblocked"):
            payload = row.get("payload") or {}
            stale = payload.get("stale_task_ids")
        if not isinstance(stale, list):
            return None
        return {str(item) for item in stale}

    def _failure_account_since(self) -> str:
        """出：失败计数起算时刻——代码分界与最近一次 ``run_unblocked`` 的较晚者。

        解除断点读事件 ts。它与任务行 ``finished_at`` 出自同一进程 lineage 的
        UTC ISO 时钟，没有 codeid 注释里那种跨进程对时问题；解析不了的断点
        不认——宁多算不赦免，与 ``codeid.rows_since`` 的严侧同向。

        【件1 时钟粒度补刀后定位】本时刻判法对 unblock 分界退居兜底与老事件
        回退面：新面 ``run_unblocked`` 事件的**点名快照**（``stale_task_ids``）
        才是解除分界的第一判据——时刻在时钟粒度内会 tie（本机量化步长毫秒级），
        tie 时严侧 ``>=`` 把确定在解除前的旧账数进新账；快照键缺（老事件）时
        本判法即全权接管，行为与 b592e2e 原面零回退。代码分界不涉 unblock，
        仍由本判法独立承担。
        """
        from datetime import datetime

        boundary = str(self._code.get("since") or "")
        for row in self.store.events(event_type="run_unblocked"):
            ts = str(row.get("ts") or "")
            if not ts:
                continue
            try:
                later = datetime.fromisoformat(ts)
            except ValueError:
                continue
            if not boundary:
                boundary = ts
                continue
            try:
                current = datetime.fromisoformat(boundary)
            except ValueError:
                boundary = ts
                continue
            if later > current:
                boundary = ts
        return boundary

    def _op_can_advance(self, round_no: int) -> bool:
        """入：``round_no`` 轮号。出：算子子状态机此刻还能不能迁移。

        与 ``_advance_op_state`` 同一条判定（``decide_next_op_state`` 对现冻结
        事实），只问不动手——迁移留给下一 tick 的步 1，与常规路径同一节奏。
        MIXED 停泊门拿它当放行条件（#49）：会话产物刚落盘的那 tick，phase 层
        判定照例 None（子机器在迭代期它就该 None），若无此问，「子机器还能
        走」会被误判成「等人工」——而停泊即进程退出，下一 tick 永远不来。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        return om.decide_next_op_state(self._op_facts(round_no)) is not None

    def _advance_op_state(self, round_no: int, inputs: dict[str, Any]) -> None:
        """推进算子调优的子状态机。

        入：``round_no`` 轮号、``inputs`` 已含子状态事实的冻结输入。出：无。

        **子状态由协调器单写**，与阶段游标同一纪律：``state/`` 下的文件只有控制面写，
        这样"现在走到哪一步"只有一个事实源。子状态存在 ``state/op-r{N}.json``——
        一轮只调一个算子，故按轮号索引足够。

        与顶层迁移一样经事件落盘（``op_decision``），故任何一次子状态迁移都能离线
        复算"当时为什么走了这条边"。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        decision = om.decide_next_op_state(inputs)
        if decision is None:
            return
        current = str(inputs.get("op_state") or om.OP_BASELINE)
        if not om.is_legal_op_transition(current, decision.target):
            self.store.append_event(
                "op_illegal_transition",
                {"from": current, "to": decision.target, "reason": decision.reason},
                phase=pm.OPERATOR_TUNING,
                round_no=round_no,
            )
            return
        state = self._read_op_state(round_no)
        state["op_state"] = decision.target
        # 审查拨回改码（redirect）即开新一轮迭代；重采自环则累计次数。四段收敛后
        # →CANDIDATE_EDIT 只剩两条入边：OP_BASELINE（BASELINE_READY，首轮进会话，
        # 不翻轮）与 CRITIC_GATE（redirect，开新一轮）——计数器只认后者，而
        # profile_retries 不需要「回到采集清零」的分支：新候选从 OP_BASELINE
        # 起步且新 plan 即新身份，``_sync_collect_signature`` 落新签名自然清账
        measured_round = int(state.get("edit_round") or 1)
        degraded_revert = ""
        if decision.target == om.CANDIDATE_EDIT and current == om.CRITIC_GATE:
            state["edit_round"] = measured_round + 1
            # 留在身后的这一轮若是劣化，进下一轮前先撤掉它——单轮回退，早前轮次
            # 的有意叠加不动（判定与分工见 ``_revert_degraded_round``）
            degraded_revert = self._revert_degraded_round(round_no, inputs, measured_round)
        if decision.reason == om.OpReason.RECOLLECT:
            state["profile_retries"] = int(state.get("profile_retries") or 0) + 1
        payload = decision.as_event_payload(current)
        if degraded_revert:
            # 与 REJECT 的 ``edit_reverted`` 分键：弃候选洗整棵树与继续迭代撤单轮
            # 是两种处置，审计要能分开看
            payload["degraded_revert"] = degraded_revert
        if decision.target == om.REJECT and current != om.REJECT:
            # 弃候选即收拾编辑现场（真机 #28d 同源）：stop verdict 的
            # rollback_and_stop 只改了走向，树还挂着本候选的改动——下一个候选
            # 的基线量的是脏树，会被"基线必须量干净实现"的脏树门拦死在原地。
            # 回退整棵树（多轮累积一并洗掉，见 ``_revert_round_edit``）；rounds/
            # 不归档——下一个候选是新的轮号与新的产物目录，旧轮次是要留档的证据
            selected = inputs.get("op_selected") or {}
            op = str((selected or {}).get("op") or "")
            round_dir = self.run_dir / f"round-{round_no}"
            tuning_dir = round_dir / "tuning" / op if op else round_dir / "tuning"
            revert_note = self._revert_round_edit(
                tuning_dir, int(state.get("edit_round") or 1)
            )
            if revert_note:
                payload["edit_reverted"] = revert_note
        self._write_op_state(round_no, state)
        self.store.append_event(
            "op_decision",
            payload,
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )

    def _read_op_state(self, round_no: int) -> dict[str, Any]:
        """入：``round_no`` 轮号。出：该轮的子状态；尚无时为初始状态。"""
        import json

        from msagent.tuner_orchestrator.phases import op_machine as om

        path = self.run_dir / "state" / f"op-r{round_no}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("op_state", om.OP_BASELINE)
        data.setdefault("edit_round", 1)
        data.setdefault("profile_retries", 0)
        return data

    def _write_op_state(self, round_no: int, state: dict[str, Any]) -> None:
        """入：``round_no`` 轮号、``state`` 子状态。出：无（原子写）。"""
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        try:
            atomic_write_json(self.run_dir / "state" / f"op-r{round_no}.json", state)
        except OSError:
            pass  # 落盘失败不中断循环；恢复时回落到初始子状态

    # ------------------------------------------- 域子状态机（SB2 ⑧：op 版镜像）

    def _domain_registry(self) -> tuple[Any, list[Any]]:
        """出：``(登记表面, 错误清单)``——代码内置登记表直读（错误恒空）。

        跳过名单＝run 的 intent.skip_domains（launch 时 --skip-domains 核验后
        入库、resume 自动沿用）。键缺席（老 run）＝None＝全跳过——改造前启动
        的 run 本来就没有外部 agent 阶段，行为不变。
        """
        from msagent.tuner_orchestrator.domains import registry as dreg

        skip = self._skip_domains()
        if skip is None:
            return dreg.DomainRegistry(entries={}), []
        return dreg.builtin_registry(skip=skip), []

    def _skip_domains(self) -> frozenset[str] | None:
        """出：本 run 的域 agent 跳过名单；**键缺席（老 run）＝None＝全跳过**
        ——改造前启动的 run 本来就没有外部 agent 阶段，升级后续跑行为不变；
        在场（新 run，launch 时经 _expand_intent 恒注入）＝名单集（空集＝全跑）。"""
        raw = self.params.get("skip_domains")
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            return frozenset(str(name) for name in raw)
        return frozenset()

    def _kernel_brief_missing(self) -> bool:
        """出：本次 KERNEL 调用（macro_cycle×invocation_no 键控）的
        kernel_brief.json 是否缺席——unblock 补 fire 入口钩的幂等条件。"""
        if not self._kernel_impl_is_agent():
            return False
        from msagent.tuner_orchestrator.domains import brief as dbrief

        invocation_no = self._slot_invocation_count(pm.KERNEL_SLOT_KEY)
        workspace = dbrief.kernel_round_dir(
            self.run_dir, self.machine.state.macro_cycle, invocation_no
        )
        return not (workspace / "kernel_brief.json").is_file()

    def _emit_domain_skip_event(self) -> None:
        """跳过有据可查：新 run 发车时刻逐名落 ``domain_agent_skipped`` 事件
        （名单非空才有事件；reason 恒＝用户指定）。老 run（键缺席）零事件。"""
        skip = self._skip_domains()
        if skip is None:
            return  # 老 run：名单键不在＝无事件（本来就没有外部 agent 阶段）
        for name in sorted(skip):
            self.store.append_event(
                "domain_agent_skipped",
                {"slot": name, "reason": "user_specified"},
                phase=pm.INIT,
                round_no=1,
            )

    def _kernel_impl_is_agent(self) -> bool:
        """出：KERNEL 槧位注册件是否选了 impl=agent（缺注册件/不合法/缺省
        internal 皆为 False——impl A 的 tick 循环零触碰是缺省态）。"""
        registry, errors = self._domain_registry()
        if registry is None or errors:
            return False
        entry = registry.entry_for(pm.KERNEL_SLOT_KEY)
        return entry is not None and entry.impl == "agent"

    def _kernel_leased_handoff_active(self) -> bool:
        """出：当前是否处在 KERNEL leased 让渡窗——外层相位为 KERNEL 且登记表
        选了 impl=agent＋form=leased（不额外核子状态细分：KERNEL 自身没有
        域链的 APPLY/MEASURE 步会重新起服，整段 E_PRIME_REPROFILE 期间脊柱
        都不该有自己的 serve.pid，端口面整段不探才对；impl=internal/
        propositional 零资源授权，本就不会撞这个坑，判 False 零行为差异）。
        """
        if pm.outer_of(self.machine.phase) != pm.KERNEL:
            return False
        registry, errors = self._domain_registry()
        if registry is None or errors:
            return False
        entry = registry.entry_for(pm.KERNEL_SLOT_KEY)
        return entry is not None and entry.impl == "agent" and entry.form == "leased"

    def _domain_routing_keys(self) -> dict[str, Any] | None:
        """出：G_PLAN/DECIDE 的域接手路由三键；登记表空（全跳过/老 run）＝
        None（不注入）。登记表是代码内置面，「不合法」形态在开发期断言已灭，
        errors 恒空——谓词侧 BLOCKED_DOMAIN_REGISTRY 分支随之退役。
        """
        registry, errors = self._domain_registry()
        if registry is None and not errors:
            return None
        if not registry.is_active:
            return None
        return {
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": self._domain_next_phase(registry),
        }

    def _domain_next_phase(self, registry: Any) -> str | None:
        """出：本宏周期链序内第一个未访域的相位名；全访毕/无注册＝None。"""
        if registry is None or not registry.is_active:
            return None
        visited = self._domain_visited_slots()
        for slot in registry.slots_in_order():
            if slot not in visited:
                return pm.domain_phase_name(slot)
        return None

    def _domain_visited_slots(self) -> set[str]:
        """出：本宏周期内已访域槽位（迁移历史倒查）。

        反向走 history：遇「域相位 → E_PRIME_REPROFILE」即宏周期边界（reloop
        边），更早的访位属上一周期；其余「X → 域相位」的边收集其槽位。BLOCKED
        回流不改写访位（unblock 回来还是本周期）。history 随 state/phase.json
        全量落盘，resume 后照常成立。
        """
        visited: set[str] = set()
        for entry in reversed(self.machine.state.history):
            source = str(entry.get("from") or "")
            target = entry.get("to")
            if pm.is_domain_phase(source) and target == pm.E_PRIME_REPROFILE:
                break
            if isinstance(target, str) and pm.is_domain_phase(target):
                slot = pm.domain_slot_of(target)
                if slot:
                    visited.add(slot)
        return visited

    def _entry_slot_name(self, entry: dict[str, Any]) -> str | None:
        """入：一条迁移历史条目。出：若该条目是「跨外层进某槧位」事件，
        出其槧位名（域注册键或 ``"kernel"``）；KERNEL 内部边/非进槧位边
        （如进 CLOSE/BLOCKED）＝None。

        KERNEL 内部边（E′→F→G→OT→……）的 ``to`` 的外层也是 KERNEL，但
        ``from`` 的外层同样是 KERNEL——只有「from 的外层≠KERNEL 且 to 的
        外层＝KERNEL」才是真正的一次 KERNEL 调起，不能只看 ``to``。

        **例外**：E_PRIME_REPROFILE→E_PRIME_REPROFILE 自环，reason＝
        ``keep_continue``——impl=agent 的决策节点（_kernel_agent_decide）
        让外部 kernel agent 再独立调一次，这**是**一次新调起（新 brief／
        新工作区）；impl A 自己的同一对相位自环（reason＝``recollect``，
        画像不完整重采）不是——两者同一对 (from, to) 只靠 reason 分野。
        """
        target = entry.get("to")
        if not isinstance(target, str):
            return None
        source = str(entry.get("from") or "")
        if source == pm.BLOCKED:
            # 解除（unblock）恒回到 blocked_from 记的那个相位（machine.unblock
            # 的 target 单源），从未代表「跨外层进某槧位」的新调起——它是
            # 恢复进 BLOCKED 前正在进行的那次调用，不是第二次。不排除会把
            # BLOCKED→域相位／BLOCKED→KERNEL 内层都误计成新调起（005059
            # 真机实锤：needs_input 停车解除后 invocation_no 被多算一次，
            # brief 写进了错的工作区）。
            return None
        if pm.is_domain_phase(target):
            return pm.domain_slot_of(target)
        if (
            target == pm.E_PRIME_REPROFILE
            and source == pm.E_PRIME_REPROFILE
            and entry.get("reason") == pm.ExitReason.KEEP_CONTINUE
        ):
            return "kernel"
        if pm.outer_of(target) == pm.KERNEL and pm.outer_of(source) != pm.KERNEL:
            return "kernel"
        return None

    def _slot_invocation_count(self, slot: str) -> int:
        """出：``slot``（域注册键或 ``"kernel"``）迄今被跨外层调起的次数——
        history 全量扫、每条「跨外层进该槧位」的边计一次。**各槧位名各自
        独立计数**（quant 的第 3 次与 serving 的第 3 次互不相关）——brief
        的 ``cycle.round`` 与工作区命名（``domain_round_dir``/
        ``kernel_round_dir``）的轮号分量单源于此。
        """
        return sum(
            1
            for entry in self.machine.state.history
            if self._entry_slot_name(entry) == slot
        )

    def _prior_slot_artifacts(
        self, current_slot: str
    ) -> tuple[tuple[str, ...], str | None]:
        """出：续链上一槧位（KERNEL 或某域）的 ``(proposals 在场件, result
        路径)``——跨槧位类型统一续链（替代按轮号跨树比较，轮号在槧位独立
        计数后不再跨树可比）。

        迁移历史倒查（不止本宏周期——重入形态下 shared_evidence 本就要带
        上遍前序槧位产物，见契约 §3.1/§4）：跳过本条目自身（history 末条
        ＝本次刚发生的进槧位边）与同槧位名的历史条目（找的是「上一个
        **不同**槧位」），命中后用该条目记的 ``macro_cycle`` 与该槧位名
        在该条目位置为止的累计调起次数，重建其工作区路径读 result。
        """
        history = self.machine.state.history
        for index in range(len(history) - 2, -1, -1):
            slot_name = self._entry_slot_name(history[index])
            if slot_name is None or slot_name == current_slot:
                continue
            macro_cycle = int(history[index].get("macro_cycle") or 0)
            invocation_no = sum(
                1
                for earlier in history[: index + 1]
                if self._entry_slot_name(earlier) == slot_name
            )
            return self._slot_result_artifacts(slot_name, macro_cycle, invocation_no)
        return (), None

    def _slot_result_artifacts(
        self, slot_name: str, macro_cycle: int, invocation_no: int
    ) -> tuple[tuple[str, ...], str | None]:
        """出：某槧位某次调起的 ``(proposals 在场件, result 路径)``；result
        不在盘＝``((), None)``（半途/未竟调起，合法形态）。"""
        from msagent.tuner_orchestrator.domains import brief as dbrief
        from msagent.tuner_orchestrator.domains import kernel_slot

        if slot_name == "kernel":
            workspace = dbrief.kernel_round_dir(
                self.run_dir, macro_cycle, invocation_no
            )
            result_path = workspace / kernel_slot.KERNEL_RESULT_NAME
        else:
            workspace = dbrief.domain_round_dir(
                self.run_dir, slot_name, macro_cycle, invocation_no
            )
            result_path = workspace / "result.json"
        if not result_path.is_file():
            return (), None
        result = self._json_or_none(result_path)
        artifacts: list[str] = []
        if isinstance(result, dict) and isinstance(result.get("proposals"), list):
            for rel in result["proposals"]:
                if not isinstance(rel, str) or not rel.strip():
                    continue
                path = Path(rel)
                if not path.is_absolute():
                    path = workspace / path
                if path.is_file():
                    artifacts.append(str(path))
        return tuple(artifacts), str(result_path)

    def _own_prior_result(self, slot: str) -> tuple[str, dict[str, Any]] | None:
        """出：``slot``（域注册键或 ``"kernel"``）**自己**上一次调用（同槧位
        名、更早的历史条目）的 ``(工作区路径, result 内容)``——reloop 重入
        形态的私载续跑读源（契约 §2 段语义 4：同域单消费者）。更早调用
        不存在／result 不在盘＝None（首入合法形态）。
        """
        history = self.machine.state.history
        for index in range(len(history) - 2, -1, -1):
            if self._entry_slot_name(history[index]) != slot:
                continue
            macro_cycle = int(history[index].get("macro_cycle") or 0)
            invocation_no = sum(
                1
                for earlier in history[: index + 1]
                if self._entry_slot_name(earlier) == slot
            )
            _, result_path = self._slot_result_artifacts(
                slot, macro_cycle, invocation_no
            )
            if result_path is None:
                return None
            result = self._json_or_none(Path(result_path))
            if not isinstance(result, dict):
                return None
            return str(Path(result_path).parent), result
        return None

    def _domain_task_rows(self, round_no: int) -> list[dict[str, Any]]:
        """出：本轮任务行归一化（dm.freeze_domain_inputs 的行契约：
        kind/state/params/metrics——tasks 表的 params_json/metrics_json
        解析成 dict 后传入，非裸 SQL 行）。"""
        from msagent.tuner_orchestrator.tasks.model import Task

        rows: list[dict[str, Any]] = []
        for row in self.store.tasks_by_round(round_no):
            try:
                params = Task.from_row(row).params
            except (KeyError, ValueError):
                # 坏行按空参处理：equals 行键过滤不认它＝「未做」侧，重派
                params = {}
            rows.append(
                {
                    "kind": row.get("kind"),
                    "state": row.get("state"),
                    "params": params,
                    "metrics": self.store.task_metrics(row["task_id"]),
                }
            )
        return rows

    def _remaining_budget_s(self) -> float | None:
        """出：预算墙剩余秒；本 run 不设预算＝None。"""
        deadline = getattr(self, "_run_deadline", None)
        if deadline is None:
            return None
        return max(0.0, deadline - time.monotonic())

    def _domain_disposable_budget_s(self) -> float | None:
        """出：可支配余量（墙钟剩余−收尾窗−终审测量价）；无预算＝None。

        域面全部闸门（发车闸/reloop 预算门/轮租约上帽）吃这个口径；保留项
        常量单源在 dm（CLOSING_RESERVE_SEC/MEASUREMENT_ROUND_SEC）。
        """
        remaining = self._remaining_budget_s()
        if remaining is None:
            return None
        return remaining - (dm.CLOSING_RESERVE_SEC + dm.MEASUREMENT_ROUND_SEC)

    def _goal_reached(self) -> bool:
        """出：user_goal 生效态累计是否已达标（objective 快通道同源判据——
        tick 头 2½ 的域内对应面，CONTROL 判序第一位）。"""
        from msagent.tuner_orchestrator.state import decision as sd

        return sd.objective_attained(self.run_dir) is not None

    def _world_checks_snapshot(self) -> dict[str, Any] | None:
        """出：tick 头落盘的五查快照（读产物——采集一个 tick 一次的纪律）。"""
        try:
            data = json.loads(
                (self.run_dir / "state" / "world_checks.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _macro_cycle_gain_pct(self) -> float | None:
        """出：本宏周期内已 KEEP 提案的最大实测增量（%）；无 keep＝None。

        周期号取机器态（domain→PROFILE reloop 时 +1，域轮进行中＝当前周期）；
        逐域轮读 domains/<slot>/c{M}-r*/domain_verdict.json 的 verdict_rows。
        reloop 衰减门消费——增益 None＝整周期零测量＝关门（无证据不续走）。
        """
        domains_dir = self.run_dir / "domains"
        if not domains_dir.is_dir():
            return None
        cycle = int(getattr(self.machine.state, "macro_cycle", 0) or 0)
        best: float | None = None
        for verdict_path in domains_dir.glob(f"*/c{cycle}-r*/domain_verdict.json"):
            try:
                data = json.loads(verdict_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            for row in data.get("verdict_rows") or []:
                if not isinstance(row, dict) or row.get("outcome") != "keep":
                    continue
                gain = row.get("measured_delta_pct")
                if isinstance(gain, (int, float)) and (
                    best is None or float(gain) > best
                ):
                    best = float(gain)
        return best

    def _domain_workspace(
        self, state: dict[str, Any], round_no: int
    ) -> Path | None:
        """出：该域轮的工作区；slot 缺席＝None（路径单源＝brief.domain_round_dir）。"""
        slot = str(state.get("slot") or "")
        if not slot:
            return None
        from msagent.tuner_orchestrator.domains import brief as dbrief

        return dbrief.domain_round_dir(
            self.run_dir, slot, int(state.get("macro_cycle") or 0), round_no
        )

    def _read_domain_result(
        self, state: dict[str, Any], round_no: int
    ) -> dict[str, Any] | None:
        """出：工作区 result.json（隔离/缺件/坏件＝None——收账与提案体共用读点）。"""
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return None
        try:
            data = json.loads((workspace / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _domain_proposal_by_id(
        self, proposal_id: str, state: dict[str, Any], round_no: int
    ) -> dict[str, Any] | None:
        """出：**路径制装载**出的该 id 提案体（缺席＝None）。

        v1.2 路径制（五裁②）：提案体在产物件里、result.json 只带路径；
        装载/校验/跨件唯一性与 :func:`...domains.result.load_result_proposals`
        单源（坏支拒收在此同样生效——拒收支不该被 apply）。
        """
        result = self._read_domain_result(state, round_no)
        if not isinstance(result, dict):
            return None
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return None
        good, _rejected = load_result_proposals(workspace, result)
        for proposal in good:
            if str(proposal.get("id") or "") == proposal_id:
                return proposal
        return None

    def _domain_apply_unsupported(
        self, state: dict[str, Any], round_no: int
    ) -> bool:
        """出：APPLY 态当前支是否落不了派生 resolved（判据面）。

        与派发面共 dm.apply_proposal_to_resolved 纯函数单源——「一个字段两套
        契约」的第四案教训在此同样适用；提案体缺（result 隔离）＝落不了面。
        """
        proposal_ids = list(state.get("proposal_ids") or [])
        cursor = int(state.get("proposal_cursor") or 0)
        if cursor >= len(proposal_ids):
            return False
        proposal = self._domain_proposal_by_id(
            str(proposal_ids[cursor]), state, round_no
        )
        if proposal is None:
            return True
        return dm.apply_proposal_to_resolved(self._load_resolved(), proposal) is None

    def _domain_runtime_extras(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域 freeze 的运行期注入项（产物推导不出的面——_freeze 域对应物）。"""
        registry, errors = self._domain_registry()
        state = self._read_domain_state(round_no)
        slot = str(state.get("slot") or "")
        entry = registry.entry_for(slot) if registry is not None and slot else None
        if entry is not None:
            min_window = int(entry.min_run_window_s)
        else:
            from msagent.tuner_orchestrator.domains.registry import (
                DEFAULT_MIN_RUN_WINDOW_S,
            )

            min_window = DEFAULT_MIN_RUN_WINDOW_S
        # 通用预门四键（decide_next_phase 头部门对域相位同样生效）
        tampered, unverified = self._verify_round_artifacts(round_no)
        world = self._world_checks_snapshot()
        extras: dict[str, Any] = {
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            "port_held_by_other": bool(((world or {}).get("port") or {}).get(
                "held_by_other"
            )),
            # 注册面（域相位内复验：进域后注册件被移走/损坏＝结构性异常停车）
            "domain_registry_active": registry is not None and registry.is_active,
            "domain_registry_errors": [str(e) for e in errors],
            "next_domain_phase": self._domain_next_phase(registry),
            # 预算账本（remaining_budget_s＝可支配口径，域面闸门全吃它）
            "remaining_budget_s": self._domain_disposable_budget_s(),
            "min_run_window_s": min_window,
            "goal_reached": self._goal_reached(),
            "cycle_gain_pct": self._macro_cycle_gain_pct(),
            "max_rounds": self.params.get("max_rounds"),
            # v1 恒开：收口由衰减门/预算门/轮帽承载（result 的待扫面申报已
            # 随五裁① 出 v1，status_detail 自由文本不进判据——SB2 边界记档）
            "search_space_remaining": True,
            # golden_required 的 dataset 半边（协议半边在 brief；freeze 合取）
            "custom_dataset_path": self.params.get("custom_dataset_path"),
        }
        if slot:
            # 槧位名独立计数（brief.cycle.round／工作区命名单源）与跨槧位
            # 续链（替代按轮号跨树比较——轮号独立计数后不再跨树可比）；
            # 两者单源于迁移历史，brief 装配面（handlers._domain_brief）
            # 读这里，不再自行按 round_no 推算
            extras["slot_invocation_no"] = self._slot_invocation_count(slot)
            prior_artifacts, prior_result_path = self._prior_slot_artifacts(slot)
            extras["prior_slot_artifacts"] = list(prior_artifacts)
            extras["prior_slot_result_path"] = prior_result_path
            own_prior = self._own_prior_result(slot)
            extras["prior_own_workspace"] = own_prior[0] if own_prior else None
            extras["prior_own_result"] = own_prior[1] if own_prior else None
        domain_state = str(state.get("domain_state") or "")
        if domain_state == dm.DOMAIN_APPLY:
            extras["apply_unsupported"] = self._domain_apply_unsupported(
                state, round_no
            )
        elif domain_state == dm.DOMAIN_ADJUDICATE:
            # 复原门只在全支毕有语义（中途支 best_keeper 与 last_started 错位
            # 是常态——decide 侧同样只在收口分支消费此键）
            proposal_ids = list(state.get("proposal_ids") or [])
            cursor = int(state.get("proposal_cursor") or 0)
            last_started = state.get("last_started_proposal_id")
            extras["restore_needed"] = bool(
                last_started
                and cursor + 1 >= len(proposal_ids)
                and dm.best_keeper_id(list(state.get("verdict_rows") or []))
                != last_started
            )
        return extras

    def _domain_freeze(self, phase: str, round_no: int) -> dict[str, Any]:
        """出：域相位的判定输入（dm.freeze_domain_inputs 的协调器组装面）。"""
        return dm.freeze_domain_inputs(
            self.run_dir,
            phase=phase,
            round_no=round_no,
            task_rows=self._domain_task_rows(round_no),
            extra=self._domain_runtime_extras(phase, round_no),
        )

    def _read_domain_state(self, round_no: int) -> dict[str, Any]:
        """入：轮号。出：该轮域子状态；无文件/坏件＝{}（freeze 走「未起笔」分支，
        _ensure_domain_state 负责起笔）。"""
        try:
            data = json.loads(
                dm.domain_state_path(self.run_dir, round_no).read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            data = {}
        return data if isinstance(data, dict) else {}

    def _write_domain_state(self, round_no: int, state: dict[str, Any]) -> None:
        """入：轮号、域子状态。出：无（原子写；失败不中断循环——恢复时按盘上
        旧态重走，未完成分支由 decide 的「停留」兜住，不双写不跳格）。"""
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        try:
            atomic_write_json(dm.domain_state_path(self.run_dir, round_no), state)
        except OSError:
            pass

    def _ensure_domain_state(self, round_no: int, phase: str) -> None:
        """落域轮初始子状态（幂等——文件在场即跳过）。

        初值面：注册条目形态决定起点（leased→YIELD 让渡起步、propositional→
        SPAWN 直接发车）、spawn_attempts=1。注册面失活/条目缺场不落笔——
        谓词侧 BLOCKED_DOMAIN_REGISTRY 停车接管（起笔不该抢停车的戏）。
        """
        if dm.domain_state_path(self.run_dir, round_no).is_file():
            return
        registry, errors = self._domain_registry()
        if errors or registry is None or not registry.is_active:
            return
        slot = pm.domain_slot_of(phase)
        entry = registry.entry_for(slot) if slot else None
        if entry is None:
            return
        self._write_domain_state(
            round_no,
            {
                "domain_state": dm.initial_domain_state(entry.form),
                "slot": slot,
                "macro_cycle": int(
                    getattr(self.machine.state, "macro_cycle", 0) or 0
                ),
                "form": entry.form,
                "spawn_attempts": 1,
                "proposal_ids": [],
                "proposal_kinds": {},
                "proposal_cursor": 0,
                "verdict_rows": [],
            },
        )

    def _advance_domain_state(self, round_no: int, phase: str) -> None:
        """推进域轮子状态机（op 版镜像：decide → 合法性 → 变更 → 落盘 → 事件）。

        每次迁移落 ``domain_decision`` 事件（payload 含冻结输入与判定产物
        detail）——与 op_decision 同纪律，任何一格可离线复算「为什么走了
        这条边」。一次 tick 只迁一格（#49 同款节奏：派发面见新子状态后
        重新规划）。
        """
        inputs = self._freeze(phase, round_no)
        decision = dm.decide_next_domain_state(inputs)
        if decision is None:
            return
        current = str(inputs.get("domain_state") or "")
        if not dm.is_legal_domain_transition(current, decision.target):
            self.store.append_event(
                "domain_illegal_transition",
                {"from": current, "to": decision.target, "reason": decision.reason},
                phase=phase,
                round_no=round_no,
            )
            return
        state = self._read_domain_state(round_no)
        payload = decision.as_event_payload(current)
        self._mutate_domain_state(state, decision, round_no, inputs, payload)
        self._write_domain_state(round_no, state)
        self.store.append_event(
            "domain_decision", payload, phase=phase, round_no=round_no
        )

    def _mutate_domain_state(
        self,
        state: dict[str, Any],
        decision: Any,
        round_no: int,
        inputs: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        """按迁移原因改子状态（与 dm.DomainReason 词表一一对应）。

        迁移本体落 ``domain_state``＝目标格（缺了它＝事件说走了、盘上原地
        踏步，每 tick 重判同一格）。交账类（RESULT_*／ROUND_FAILED）收账
        result.json；重试类翻尝试号（freeze 的行键面随之切档——旧尝试的
        spawn/collect 行整体不可见）；跳支/判定类动游标与判定账（**跳支也要
        记账**：ADJUDICATE 的 ``rows_done >= cursor+1`` 不变式靠 skip 行撑住，
        不记会死锁在「判定行未落」）；→CONTROL 落域轮判定件。
        终局类原因（RESULT_*／ROUND_FAILED／YIELD_FAILED／SPAWN_BUSY_REFUSED）
        落 ``round_outcome``——五裁①：脊柱自有账户，由迁移原因单源映射
        （:data:`dm.ROUND_OUTCOME_BY_REASON`），不来自插件申报。
        BUDGET_GATE_REFUSED 不落 round_outcome：预算门在 CONTROL 出口自有
        裁席，outcome 无消费者。
        """
        reason = decision.reason
        state["domain_state"] = decision.target
        outcome = dm.ROUND_OUTCOME_BY_REASON.get(reason)
        if outcome is not None:
            state["round_outcome"] = outcome
        if reason in (
            dm.DomainReason.RESULT_DELIVERED,
            dm.DomainReason.RESULT_NO_PROPOSALS,
            dm.DomainReason.RESULT_EXHAUSTED,
            dm.DomainReason.RESULT_NEEDS_INPUT,
            dm.DomainReason.ROUND_FAILED,
        ):
            absorbed = self._absorb_domain_result(state, round_no, inputs)
            if absorbed:
                payload["result_absorbed"] = absorbed
        elif reason == dm.DomainReason.RESULT_REJECTED_RETRY:
            state["spawn_attempts"] = max(1, int(state.get("spawn_attempts") or 1)) + 1
        elif reason == dm.DomainReason.PROPOSAL_APPLIED:
            state["last_started_proposal_id"] = decision.detail.get("proposal_id")
        elif reason == dm.DomainReason.PROPOSAL_SKIPPED:
            state["proposal_cursor"] = int(state.get("proposal_cursor") or 0) + 1
            kind = str(decision.detail.get("kind") or "")
            state.setdefault("verdict_rows", []).append(
                {
                    "proposal_id": decision.detail.get("proposal_id"),
                    "outcome": "skip",
                    "reason": (
                        "files_kind_unsupported_v1"
                        if kind == "files"
                        else "apply_unsupported_v1"
                    ),
                }
            )
        elif reason == dm.DomainReason.MEASUREMENT_DONE:
            row = decision.detail.get("verdict_row")
            if isinstance(row, dict):
                state.setdefault("verdict_rows", []).append(row)
        elif reason == dm.DomainReason.VERDICT_RECORDED:
            state["proposal_cursor"] = int(state.get("proposal_cursor") or 0) + 1
        if decision.target == dm.DOMAIN_CONTROL:
            self._write_domain_verdict(state, decision, round_no)

    def _absorb_domain_result(
        self, state: dict[str, Any], round_no: int, inputs: dict[str, Any]
    ) -> list[str]:
        """交账面收账：result.json 的申报面抄进子状态文件（freeze 的单源）。

        v1.2 抄写面（五裁①③）：status→result_status、status_detail（在场才
        抄）、proposals **路径制装载**→proposal_ids/proposal_kinds（priority
        稳定序）＋proposals_rejected（坏一支拒一支不拦整轮——五裁②，拒收
        逐支记路径与错误）。result.json 隔离/缺件＝按冻结输入的 collect 指标
        兜底（best-effort，只兜 result_status——路径制下提案体在产物件里，
        隔离件兜不了内容，两源都无只留 round_outcome）。
        出＝抄了哪些面（审计进事件 payload）。
        """
        absorbed: list[str] = []
        result = self._read_domain_result(state, round_no)
        good: list[dict[str, Any]] = []
        if result is not None:
            state["result_status"] = result.get("status")
            detail = result.get("status_detail")
            if detail is not None:
                state["status_detail"] = detail
            workspace = self._domain_workspace(state, round_no)
            if workspace is not None:
                good, rejected = load_result_proposals(workspace, result)
                if rejected:
                    state["proposals_rejected"] = rejected
                    absorbed.append("proposals_rejected")
            absorbed.append("result_json")
        else:
            # 兜底：collect 指标带回的申报面（冻结输入已合并 metrics 补位）
            state["result_status"] = inputs.get("result_status")
            absorbed.append("collect_metrics_fallback")
        if good:
            # priority 稳定序（契约 §3 ⑤）：装载层按 result 原序归还，次序
            # 单源在 dm.ordered_proposals——吸收面在这里排掉（A8 对齐刀
            # 抓出的缺口：此前原序入账、下游按账面序 apply）
            ranked = dm.ordered_proposals(good)
            state["proposal_ids"] = [str(p.get("id") or "") for p in ranked]
            state["proposal_kinds"] = {
                str(p.get("id") or ""): p.get("kind") for p in ranked
            }
            absorbed.append("proposals")
        return absorbed

    def _write_domain_verdict(
        self, state: dict[str, Any], decision: Any, round_no: int
    ) -> None:
        """落域轮判定件 domains/<slot>/c{M}-r{N}/domain_verdict.json（v1.2 双锚）。

        双锚两列（v1.2③——**两列都只由脊柱 pair 实测更新**）：

        * ``round_delta_pct`` — 本轮水位 vs 上一域轮水位（无上一域轮＝对
          session 基线——首轮即对基线）；
        * ``cumulative_vs_session_baseline_pct`` — 本轮水位 vs session 基线。

        水位＝采纳 keeper 的 ``measured_median``（无采纳＝沿用上一水位——
        拒收不洗账；连上一水位也无＝session 基线）；``watermark_median``
        落件供下一域轮续锚。三列对照（诊断面）：``iteration_claims``（Σ迭代
        自报，容错解析——坏件记 error 不拦终审）×``claimed_summary``（result
        回账自报）×实测 round_delta——对账漂移点名。
        消费方：_macro_cycle_gain_pct（衰减门输入——keep 行 ``measured_delta_pct``
        旧形保留）、终报、人工复盘。采纳面优先取判定产物（ADJUDICATE 收口
        分支带 adopted_proposal_id），其余 CONTROL 入口按判定账现算
        （best_keeper_id 单源）。
        """
        workspace = self._domain_workspace(state, round_no)
        if workspace is None:
            return
        adopted = decision.detail.get("adopted_proposal_id")
        if not adopted:
            adopted = dm.best_keeper_id(list(state.get("verdict_rows") or []))
        session_baseline = self._domain_session_baseline()
        prev_watermark = self._domain_prior_watermark(round_no)
        watermark = self._domain_round_watermark(round_no, adopted)
        if watermark is None:
            watermark = prev_watermark
        if watermark is None:
            watermark = session_baseline
        round_delta = dm.delta_pct(
            watermark, prev_watermark if prev_watermark is not None else session_baseline
        )
        cumulative = dm.delta_pct(watermark, session_baseline)
        claims: dict[str, Any] = {}
        result = self._read_domain_result(state, round_no)
        if isinstance(result, dict):
            log = load_iteration_log(workspace, result)
            if log.get("rounds") or log.get("error"):
                claims["iteration_claims"] = log
            summary = result.get("claimed_summary")
            if isinstance(summary, dict):
                claims["claimed_summary"] = {
                    "best_proposal_id": summary.get("best_proposal_id"),
                    "claimed_e2e_delta_pct": summary.get("claimed_e2e_delta_pct"),
                    "claimed_vs": summary.get("claimed_vs"),
                    "best_round": summary.get("best_round"),
                }
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        try:
            atomic_write_json(
                workspace / "domain_verdict.json",
                {
                    "slot": state.get("slot"),
                    "macro_cycle": int(state.get("macro_cycle") or 0),
                    "round_no": int(round_no),
                    "round_outcome": state.get("round_outcome"),
                    "adopted_proposal_id": adopted,
                    "verdict_rows": list(state.get("verdict_rows") or []),
                    "result_status": state.get("result_status"),
                    "status_detail": state.get("status_detail"),
                    "proposals_rejected": list(
                        state.get("proposals_rejected") or []
                    ),
                    # v1.2 双锚（水位＋两列——脊柱 pair 实测单源）
                    "watermark_median": watermark,
                    "session_baseline_median": session_baseline,
                    "round_delta_pct": round_delta,
                    "cumulative_vs_session_baseline_pct": cumulative,
                    # 三列对照的 claimed 半边（诊断面——缺席＝记档不炸判定件）
                    **claims,
                },
            )
        except OSError:
            pass  # 判定账本体在 state 文件与事件流，此件缺不拦迁移

    def _domain_session_baseline(self) -> float | None:
        """session 基线＝baseline/e2e/perf_summary.json 的 throughput_median
        （读不到＝None——双锚 cumulative 列与首轮锚缺席，量不出不冒充）。"""
        try:
            data = json.loads(
                (self.run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        value = data.get("throughput_median")
        return float(value) if isinstance(value, (int, float)) else None

    def _domain_prior_watermark(self, round_no: int) -> float | None:
        """上一域轮水位：domains/*/c*-r*/domain_verdict.json 里 round_no 小于
        本轮的最大轮的 ``watermark_median``（跨域续水位——域间进步可累计；
        域轮占独立顶层轮号，轮号全局单调可作序）。读不到＝None（首域轮）。"""
        domains_dir = self.run_dir / "domains"
        if not domains_dir.is_dir():
            return None
        best: tuple[int, float] | None = None
        for verdict_path in domains_dir.glob("*/c*-r*/domain_verdict.json"):
            match = re.search(r"-r(\d+)$", verdict_path.parent.name)
            if match is None:
                continue
            prior_round = int(match.group(1))
            if prior_round >= int(round_no):
                continue
            try:
                data = json.loads(verdict_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            value = data.get("watermark_median")
            if not isinstance(value, (int, float)):
                continue
            if best is None or prior_round > best[0]:
                best = (prior_round, float(value))
        return best[1] if best is not None else None

    def _domain_round_watermark(
        self, round_no: int, adopted: str | None
    ) -> float | None:
        """本轮水位＝采纳 keeper 的 measured_median（round-N/<tag>/e2e/
        perf_summary.json，tag＝提案 id——与 freeze 测量件同路径单源）。
        无采纳/读不到＝None（调用方沿用上一水位——拒收不洗账）。"""
        if not adopted:
            return None
        try:
            data = json.loads(
                (
                    self.run_dir
                    / f"round-{int(round_no)}"
                    / str(adopted)
                    / "e2e"
                    / "perf_summary.json"
                ).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        value = data.get("throughput_median")
        return float(value) if isinstance(value, (int, float)) else None

    def _domain_can_advance(self, round_no: int, phase: str) -> bool:
        """出：域子状态机是否还有格子可走（#49 的域对应物——files 跳支链、
        判定记账类迁移的 tick 规划器合法空手，停泊即进程退出）。"""
        return (
            dm.decide_next_domain_state(self._freeze(phase, round_no)) is not None
        )

    def _invoke_agent(
        self,
        outcome: TickOutcome,
        phase: str,
        round_no: int,
        segment: str = "plan",
    ) -> bool:
        """在交接阶段起一次 agent。

        入：``outcome`` 本 tick 结果、``phase`` 交接阶段、``round_no`` 轮号、
        ``segment`` 调起段（``"plan"``＝G 段、``"eprime"``＝E′ 蒸馏段，v7 S3d——
        同相位同角色、段不同任务句：E′ 段蒸共享先验、G 段产判断）。
        出：是否真的调起过（False 表示未开启、无 runner、已达上限或起不来）。

        **默认不开。** 需同时给出 ``auto_agent=True`` 与 ``agent_runner``——两个条件
        而非一个，是为了让"忘了关开关"和"忘了注入 runner"都不会意外起会话。

        agent 的全部写入仍经同一条 intent 通道：门禁校验、路由成任务、派发层执行。
        也就是说**自动调起只替代了"人去起会话"这一步**，产物与判定路径与人工接管
        完全一致——这样两种模式的行为差异不会藏在判定里。

        调起失败不抛、不重试、不判阻塞：退回交接提示，由人接管。网关抖动与预算耗尽
        都属常态，而把它判成阻塞会让一次抖动需要人工解除。

        **一次 run 最多调起一次。** agent 跑完若仍不放行，本 tick 即停在交接点，下次
        ``resume`` 才会再起——而不是在一次 run 里连起到上限。理由是这是唯一会烧 token
        的动作：连起三次最坏情况是无人看着烧掉三轮，而每次 resume 之间有人看一眼交接
        提示（里面带着上一轮的被拒理由）。:data:`MAX_AGENT_INVOCATIONS` 因此是**跨
        resume 的累计上限**，防的是反复 resume 而每次都产不出合规产物——默认 None
        （11-05 用户直令不设上限，编排器一次跑到底），设正整数即恢复此护栏。两段共用
        这个额度与序号（都烧 token、都要唯一会话标识），事件里带段键可对账。

        **会话本体经契约调起**（v7 S2d）：装配在
        :class:`~msagent.tuner_orchestrator.agents.proposer.SessionProposer`
        （``propose(projection, spec) → Proposal``，两角色同一契约），本方法保留
        门禁与记账——开关、额度、事件、越轨恢复与派发。调起点升正式相位位留
        S4b-7。
        """
        if not self.params.get("auto_agent"):
            return False
        runner = self.params.get("agent_runner")
        if runner is None:
            # **说出来而不是静默跳过。** 这条路径此前一个字都不写，于是"传了
            # --auto-agent 而没起 agent"在命令行上与"根本没开自动调起"长得一样，
            # 而排查它要去读代码。静默忽略一个显式传入的开关是最难发现的那一类缺陷
            outcome.detail = (outcome.detail or "") + (
                "已开自动调起但没有注入 agent_runner，故本次不起会话——"
                "这通常是命令行没带 --auto-agent 或注入路径有问题。\n"
            )
            return False

        used = self._agent_invocations(phase, round_no)
        # None＝不设上限（11-05 用户直令：编排器一次跑到底，不再「烧完转人工」）。
        if MAX_AGENT_INVOCATIONS is not None and used >= MAX_AGENT_INVOCATIONS:
            # 追加而非赋值：本 tick 开头的校准处置也写在 detail 里，赋值会把它静默
            # 丢掉——"算出了诊断又扔掉"正是交接边界丢弃 27 条校验错误的同一类错误
            outcome.detail = (outcome.detail or "") + (
                f"{phase} 第 {round_no} 轮已调起 agent {used} 次仍未产出合规产物，"
                "不再自动调起——退回人工接管。\n"
                "  这个计数按代码版本分段：换过代码（重装）之后会重新起算，"
                "故修了缺陷再 resume 不会被旧账挡住。\n"
                f"  想自己驱动这一步：msagent tuner handoff-prompt {self.run_dir}"
                "——它打的是提案式提示词（下面那份字段契约是人工写产物的路径）。\n"
            )
            return False

        # REDEPLOY manual 闸（115 [805] 实锤）：回灌执行器已判 dry-run/manual
        # （cann_builtin 等两类来源不自动执行，只拼命令写日志）时，本阶段的活是
        # 六步人工回灌（ascend-op-rebuild 流程：编译、装包、重启服务、三验——
        # 全是 shell 物理活）。AI 会话的工具面没有一条能干六步的路（文件读写
        # 不是 shell，产物三验 binary_mtime_ok、maps_path_ok、no_jit_fallback
        # 全真才 effective_verified=true——超出口头推理可得），调起只会空转到
        # 步限（真机 serial 1：200 步零 intent 爆 GraphRecursionError，8 分钟
        # 白烧）。manual 语义里的「人工」指真人——这里直接退人工接管，不烧这一发
        if phase == pm.REDEPLOY and self._redeploy_dry_run_recorded(round_no):
            outcome.detail = (outcome.detail or "") + (
                "回灌执行器已判 dry-run/manual（manual_required 或显式 dry-run）——"
                "本候选的回灌是六步人工活（ascend-op-rebuild 流程），AI 会话的工具面"
                "没有 shell/装包/服务通道，调起只会空转到步限（115 serial 1 实锤："
                "200 步零 intent）。不自动调起，退回人工接管：按流程人工回灌后把 "
                f"round-{round_no}/redeploy_result.json 回传（resume）。\n"
            )
            return False

        from msagent.tuner_orchestrator.agents import proposer as pr
        from msagent.tuner_orchestrator.agents import registry as reg
        from msagent.tuner_orchestrator.agents.projection import project

        role = reg.role_for_phase(phase)
        if role is None:
            # 同样说出来：阶段没有对应角色是配置问题，不该表现为"什么都没发生"
            outcome.detail = (outcome.detail or "") + (
                f"{phase} 没有登记承接角色，故不自动调起——退回人工接管。\n"
            )
            return False

        projection = project(
            self.run_dir, phase=phase, round_no=round_no, store=self.store
        )
        # 调起边界（v7 S2d 契约的脊柱侧半张）：墙钟、步预算、审批策略与会话
        # 序号——这些由控制面单方决定，不由代理自定（见 InvocationSpec）。
        # **会话序号与额度序号是两个数**：额度按代码版本分段（重装后重新起算），
        # 会话标识则必须永不回头——用分段的那个数会让新版的第一调起撞上旧版
        # attempt:1 的线程，恢复出一段跨版本的历史。真机验出：换了代码后的
        # 调起带着前一天的脚本知识开场，而按设计每次调起都该是新会话
        spec = pr.InvocationSpec(
            attempt=self._invocation_serial(phase, round_no),
            deadline=self._agent_deadline(),
            # 步数上限按角色取（见 RoleSpec.max_turns），可由 --agent-max-turns 覆盖。
            # 真机验出 40 对归因不够：节奏正常但耗尽时还没走到写产物那一步。
            max_turns=self._agent_max_turns(role),
            # 非交互审批策略由命令行传入（--agent-approval），缺省 approve：
            # auto-agent 无人值守，默认等不来人（见 AgentRequest.approval_policy）
            approval_policy=str(self.params.get("agent_approval") or "approve"),
        )
        self.store.append_event(
            "agent_invoked",
            {
                "role": role,
                # 调起段（S3d）：E′ 蒸馏段与 G 段同角色同相位，账面靠段键分家
                "segment": segment,
                # 事件里两个数都记：额度序号给提示词渲染（"第 N 次"），会话序号
                # 给排查（对得上 checkpointer 里的线程名）
                "attempt": used + 1,
                "invocation_serial": spec.attempt,
            },
            phase=phase,
            round_no=round_no,
        )

        # 会话窗口快照（#31）：agent 的文件工具不经 intent 通道，改写已登记产物
        # 不会在写入时被拦。起会话前记下"已经脏了的"，会后取差集——新出现的脏
        # 就是本会话窗口内的越轨写入，恢复它；窗口外本来就脏的归门禁与人工。
        # 扫全轮不限当前轮：会话里改**旧轮**登记产物同样是越轨，而 emit 守卫与
        # 冻结门都按当前轮圈定——跨轮的那份只有这里查（每会话两次，撑得起全量）
        dirty_before = self._dirty_registered_artifacts()

        # 会话本体经契约调起（v7 S2d）：通道、工具面与 AgentRequest 的装配在
        # SessionProposer（两角色硬编码改契约实现），门与账留在这里。每次调起
        # 一个新实例——触发器与沙箱的预算随实例走（与原实现同纪律）
        proposer = pr.SessionProposer(
            role=role,
            phase=phase,
            round_no=round_no,
            run_dir=self.run_dir,
            store=self.store,
            deps=self.deps,
            dispatcher=self.dispatcher,
            artifacts=self.artifacts,
            runner=runner,
            run_test_budget=self._agent_run_test_budget(),
            task_segment=("eprime" if segment == "eprime" else None),
        )
        proposal = proposer.propose(projection, spec)
        result = proposal.outcome
        channel = proposal.channel

        # 会话结束清点：隔离改动版、恢复登记版。放在派发之前——通道接纳的任务
        # 若要合法重写某产物，执行器会走 register 重登记，锚与副本一起刷新，
        # 不与这里的恢复打架
        recovered = self._recover_out_of_channel_writes(
            dirty_before, phase=phase, round_no=round_no
        )
        if recovered:
            outcome.detail = (outcome.detail or "") + recovered

        # 通道接纳的任务由派发层执行——通道自己不派发，否则"AI 想做什么"与"系统
        # 实际做了什么"会糊成一条记录
        dispatched = self._dispatch_agent_tasks(channel, outcome)

        from msagent.tuner_orchestrator.phases import op_machine as om

        self.store.append_event(
            "agent_finished",
            {
                "role": role,
                # 调起段（S3d）：与 agent_invoked 同键——对账时「哪段烧的、哪段
                # 产的」一眼可分
                "segment": segment,
                "ok": result.ok,
                "turns": result.turns,
                "intents": result.intents,
                "accepted": result.accepted,
                "denied": result.denied,
                "dispatched": dispatched,
                "error": result.error,
                # 结束语截断后入账。**截断而非不记**：提示词与工具回执可能很长，
                # 而早停诊断只需要最后那段自述。不记的代价真机付过——11 步收手，
                # 账上只有"ok: true, intents: 1"，看不出它在想什么
                "last_message": (result.last_message or "")[-AGENT_MESSAGE_CHARS:],
                # 控制面放行过的命令逐条截断入账：无人值守时"谁批准了这条 execute"
                # 的答案在事件流里，而不在没人看的对话记录里。claude 底座下审批
                # 应答面退役（SB1-2），本键恒为空列表——键保留为 seam 契约稳定
                "auto_approved": [item[:120] for item in result.auto_approved],
                # 收尾结构化回账（SB1-2 接线 S1-4）：会话收尾给的
                # ``{"handoff_memory": ...}`` 五字段（不合 schema 时为 null）。
                # 值经 json.loads 得来，天然可序列化
                "closing_note": result.closing_note,
                # 收口扣押面·清点维度（11-04 批）：会话收工时的契约欠账入账——
                # agent_finished 照实记 ok，但「带着未清 contract_violation 收工」
                # 这个形态本身要可审计：run #1 的 ok:true turns:262 在事件流上与
                # 干净收工长得一样（op.edit 先测后提拒、未走 in-error 恢复即收工，
                # 四机器事实零核对直进 reject_critic）。按 (phase, round) 判定域
                # 取数，非 OPERATOR_TUNING 会话欠账照样记（欠账是通用形态）；
                # 解除语义＝同 kind 后续成功（``om.unresolved_contract_kinds`` 单点）
                "unresolved_contracts": om.unresolved_contract_kinds(
                    self.store, phase, round_no
                ),
            },
            phase=phase,
            round_no=round_no,
        )
        if not result.ok:
            outcome.detail = (outcome.detail or "") + (
                f"{role} 调起失败（{result.error or '未说明'}）——"
                "本次退回人工接管，不判阻塞。\n"
            )
        if dispatched:
            outcome.progressed = True
        return True

    def _dispatch_agent_tasks(self, channel: Any, outcome: TickOutcome) -> int:
        """入：``channel`` 写入通道、``outcome`` 本 tick 结果。出：实际派发的任务数。

        提案转成的任务与协调器直派的任务走**同一条派发路径**：同样申请租约、同样受
        幂等与超时约束、同样记事件。提案方唯一的特权是"能决定做什么"，而不是"能绕过
        派发层"。
        """
        count = 0
        for task in channel.take_pending():
            if not self.dispatcher.submit(task):
                # 同 id 重放被 append-only 拒收（11-08 件2）：不执行、不入
                # outcome.tasks——重放的处置已在 task_submit_refused 事件里留痕
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 任务 {task.task_id} 与已有任务行撞号，未重放执行"
                    "（审计见 task_submit_refused 事件）。\n"
                )
                continue
            result = self.dispatcher.execute(task)
            outcome.tasks.append(task.task_id)
            count += 1
            if result.status == "blocked":
                # 资源被占用：留到下一 tick 重试，不在此处等
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 所需资源被占用，下一 tick 重试。\n"
                )
                break
        return count

    def _invocation_serial(self, phase: str, round_no: int) -> int:
        """入：``phase`` 阶段、``round_no`` 轮号。出：本位置的第几次调起（**不重置**）。

        这个数只用于会话标识。与 :meth:`_agent_invocations` 的区别正在于**不按代码
        版本分段**：分段的目的是让换了代码后的额度重新起算，而会话标识要的是永不
        撞车——撞车的后果真机验过：新版的第一调起恢复了旧版 attempt:1 的线程，带着
        前一天的历史开场，而按设计每次调起都该是新会话。
        """
        return 1 + sum(
            1
            for row in self.store.events(event_type="agent_invoked")
            if row.get("phase") == phase and int(row.get("round_no") or 0) == round_no
        )

    def _agent_deadline(self) -> float | None:
        """出：agent 调起的时间上限；没设预算时为 None。

        原先这里读 ``self.params.get("deadline")``，而那个键**全仓没有产出方**——
        调起从没受过时间限制，只有 max_turns 一层。真机的表现就是 budget 早过了、
        调起照样跑九十步。现在接 ``run(deadline=...)``：循环预算同时约束调起，
        一份预算两层执行。
        """
        return getattr(self, "_run_deadline", None)

    def _agent_invocations(self, phase: str, round_no: int) -> int:
        """入：``phase`` 阶段、``round_no`` 轮号。出：本阶段本轮已调起 agent 的次数。

        **只数当前这份代码下的调起**，与失败计数同一条分界语义（见
        :meth:`_observe_code_identity`）。真机验出不分段的后果：三次调起分别撞在
        "工具不可达"、"不知道怎么调"、"不知道控制面在等什么"三个已修掉的缺陷上，而
        修完之后上限已满——**那道闸恰好挡住了唯一能证明修对了的那次运行**，且挡的时候
        不说是因为上限。

        上限本身仍然需要：这是控制面唯一会烧 token 的动作。要防的是"同一份代码反复
        调起而毫无进展"，而不是"代码改过之后仍按旧账计数"。
        """
        from msagent.tuner_orchestrator.state import codeid

        rows = [
            row
            for row in self.store.events(event_type="agent_invoked")
            if row.get("phase") == phase and int(row.get("round_no") or 0) == round_no
        ]
        return len(
            codeid.rows_since(rows, str(self._code.get("since") or ""), keys=("ts",))
        )

    def _redeploy_dry_run_recorded(self, round_no: int) -> bool:
        """出：本轮自动回灌是否已记为 dry-run/manual（无记录时 False）。

        执行器的 dry-run/manual 分支不写 redeploy_result.json，只在任务成功行的
        metrics 里记 ``dry_run``（manual_required 与显式 dry-run 两种形态都带该
        键）——manual 闸（:meth:`_invoke_agent`）据此判「产物只可能由真人回传」。
        行过滤与 handlers._collected_raw_dirs 同一先例：kind 键控、轮号过滤。
        """
        for row in self.store.tasks_by_state("succeeded"):
            if row.get("kind") != "redeploy.execute":
                continue
            if int(row.get("round_no") or 0) != round_no:
                continue
            if row.get("phase") != pm.REDEPLOY:
                continue
            if self.store.task_metric(row["task_id"], "dry_run"):
                return True
        return False

    def _plan_context(
        self, phase: str, round_no: int, inputs: dict[str, Any]
    ) -> handlers.PlanContext:
        """出：当前 tick 的规划上下文（常规路径与交接分支共用同一构造）。

        两处各写一份就会漂：交接分支少带一个 ``code_since``，重试门在那条路径上
        就悄悄按"无分界全算"记账——同一条门、两套口径。
        """
        return handlers.PlanContext(
            self.store,
            phase=phase,
            round_no=round_no,
            inputs=inputs,
            resolved=self._load_resolved(),
            params=self.params,
            # 重试门与次数上限只数这份代码判定的成功（见 PlanContext.count_since_code）
            code_since=str(self._code.get("since") or ""),
        )

    def _dispatch_planned(
        self, outcome: TickOutcome, context: handlers.PlanContext
    ) -> str:
        """派发规划出的任务（原 tick 第 3 步的派发循环，交接阶段共用）。

        入：``outcome`` 本 tick 的结果（任务、状态都记在它身上）、``context``
        规划上下文。出："none"（规划为空，无事可派）、"ran"（循环走完且至少
        一个任务成功）、"failed"（派了但全部失败，交接分支据此滑落到 agent/
        人工路径——自动通道走不通时，AI 会话仍是合法兜底）、"yield"（outcome
        已盖章，调用方须立即返回）。

        "yield" 覆盖四种情形：同类任务排队让路、队容上限、资源挡回、熔断——
        它们的共同点是本 tick 不能再往下走，但差异只在文案，故共用一个返回值。
        常规路径对 "ran" 与 "failed" 同处置（往下走第 4/5 步，失败已按序入账）。
        """
        ran_any = False
        any_ok = False
        for task in handlers.plan_tasks(context):
            ran_any = True
            # 在途去重：同类任务已有排队中的实例时不再新排。规划器只回答"下一步
            # 该做什么"，不知道上一个 tick 排的那个还没执行——若不去重，执行被挡回
            # 的每个 tick 都会新排一条，排队行无界增长，迁移栅栏也因"仍有在途任务"
            # 而永远过不去（真机实测累计 998 条排队的 service.start）。
            pending = self._queued_count(task.kind)
            if pending >= MAX_QUEUED_PER_KIND:
                outcome.stop_reason = "blocked"
                outcome.detail = (
                    f"{task.kind} 已有 {pending} 条排队任务未执行，规划停止——"
                    "通常因所需资源长期不可得或执行被反复挡回，须查该动作的资源声明"
                    "与租约持有情况"
                )
                self._record_stop("blocked", outcome.detail)
                return "yield"
            if pending > 0:
                outcome.detail = f"{task.kind} 已在排队中，本 tick 不重复规划"
                return "yield"

            if not self.dispatcher.submit(task):
                # 机器规划走预留计数器取号，撞号＝控制面内部异常而非业务形态；
                # 跳过执行并把异常说出来，不让它在静默里变成「规划了但没派」
                outcome.detail = (outcome.detail or "") + (
                    f"{task.kind} 任务 {task.task_id} 撞已存在任务行，本 tick 跳过"
                    "（审计见 task_submit_refused 事件）。\n"
                )
                continue
            result = self.dispatcher.execute(task, extra={"inputs": context.inputs})
            outcome.tasks.append(task.task_id)
            outcome.progressed = True
            if result.status == "blocked":
                # 资源被占用：本 tick 跳过，下一 tick 重试
                outcome.detail = result.error or "资源占用，推迟执行"
                return "yield"
            if result.ok:
                any_ok = True
            else:
                # 拒收先入账再谈熔断：熔断那一次失败同样是"内容被拒"的证据，
                # 事件带上 plan 内容摘要，停派与提示词都靠它比对（见
                # ``_record_plan_refusal``）
                self._record_plan_refusal(context.round_no, task, result)
                repeated = self._repeated_failures(
                    context.phase, context.round_no, task.kind
                )
                if repeated >= MAX_KIND_FAILURES:
                    outcome.stop_reason = "blocked"
                    outcome.detail = (
                        f"{task.kind} 在 {context.phase} 第 {context.round_no} 轮"
                        f"已失败 {repeated} 次（L4 熔断账，崩溃残留与停派窗族"
                        f"已摘出）：{result.error}。人工排除原因后"
                        " resume --unblock 续跑——失败计数自解除时刻重起，同量具"
                        "再两连败会先停派并把修法递给 agent 会话，不再当场再熔断"
                    )
                    self._record_stop("blocked", outcome.detail)
                    return "yield"
        if not ran_any:
            return "none"
        return "ran" if any_ok else "failed"

    def _maintain_neutral_prior(
        self,
        outcome: TickOutcome,
        round_no: int,
        *,
        phase: str = pm.F_DISTILL,
        escalate: bool = True,
        site: str = "profile_tail",
    ) -> None:
        """热点中性先验的维持动作（轻量档程序蒸馏＋升全量档咨询）。

        入：``outcome`` 本 tick 结果（全量档调起失败要写 detail）、``round_no``
        轮号、``phase`` 挂点相位（进事件账——维持发生在哪个相位是审计事实）、
        ``escalate`` 是否保留升档权、``site`` 挂点名（进事件 payload——
        post_keep 与 pre_round_shift 两处在 DECIDE 相位重合，单靠相位分不开
        哪处刷的，判读面按 site 对账）。出：无。

        挂点四处，共用本方法：

        1. F_DISTILL tick 头（``site="profile_tail"``、``escalate=True``）——
           蒸馏先于 G 派生消费；
        2. KEEP 后（``site="post_keep"``；keep 物化把树转正＝材料边界，本
           tick 派过活且 store 已有本轮成功的 keep.execute 行才蒸）；
        3. 轮转移前（``site="pre_round_shift"``；:meth:`_apply_decision`
           推进前维持、材料基线取**旧轮**；判据单源
           :func:`machine.hangs_pre_round_shift`＝DECIDE 判卷完成时 continue
           与终局两态皆挂＋OT 拒绝回流边）；
        4. 周期起步（``site="cycle_start"``）＝预留（宏周期落地时接线）。

        2/3 处 ``escalate=False``：无 analyst 座的相位起蒸馏会话只会吃「没有
        登记承接角色」的拒——升档权只在 F_DISTILL 站点行使，流程回到
        F_DISTILL tick 头时自然补升。

        半替换原则：轻量档只读上游采集件、永不采集（测量主权在采集面）；
        材料在场而程序档解析不出算子级摘要才升全量档（LLM 咨询）。

        轻量档先行：:func:`distill.refresh_neutral_detailed`
        走指纹门三态——同指纹零开销重用、栈变／换采集重蒸重写、材料不在场
        不写不删。**只在重蒸时记账**（``hotspots_neutral_distilled`` 事件带
        rel/mode/top_n 数）：幂等 tick 不刷事件流。

        升档判据：在场先验仍是轻量档零摘要（mode=lightweight 且 top_n 空）
        → 尚无全量档意见，升全量档。判据只认 mode 不认 reuse/distilled：
        全量档已给过意见（mode=full、同指纹）就不再重咨询——「同指纹不重跑」
        对两档一体成立；全量档失败（没写出来）则轻量空摘要仍在，下次 resume
        再试。

        fail-soft：先验不是判定的前置门——轻量档抛异常（如词表门拒了蒸馏
        产物）只落 ``hotspots_neutral_failed`` 事件交人工；全量档调起失败由
        调起层退回 detail。两者都不拦判定——G 派生照走原料。
        """
        try:
            _, action, payload = distill.refresh_neutral_detailed(
                self.run_dir, round_no
            )
        except Exception as exc:  # noqa: BLE001
            self.store.append_event(
                "hotspots_neutral_failed",
                {"round_no": round_no, "site": site, "error": str(exc)},
                phase=phase,
                round_no=round_no,
            )
            return
        if action == "distilled" and payload is not None:
            self.store.append_event(
                "hotspots_neutral_distilled",
                {
                    "rel": distill.neutral_rel(),
                    "mode": payload.get("mode"),
                    "top_n": len(payload.get("top_n") or []),
                    "site": site,
                },
                phase=phase,
                round_no=round_no,
            )
        if payload is None:
            # "absent"＝材料不在场：没有可判读的原料，全量档也无从咨询（LLM
            # 读不到不存在的件），维持缺席即降级——G 步照走原料
            return
        # 入场谓词（S3d）：在场先验仍是轻量档零摘要（mode=lightweight 且
        # top_n 空）→ 尚无全量档意见，升全量档（analyst 咨询）。产物与轻量
        # 档同 schema 同落点，写出来即本 tick 的共享先验。escalate=False 的
        # 挂点（KEEP 后/轮转移前）不走此门——升档权只在 analyst 座所在相位
        if (
            escalate
            and payload.get("mode") == "lightweight"
            and not (payload.get("top_n") or [])
        ):
            self._invoke_agent(outcome, pm.F_DISTILL, round_no, segment="eprime")

    def _keep_materialized(self, round_no: int) -> bool:
        """入：``round_no`` 轮号。出：本轮 keep.execute 是否已有成功行。

        「树已转正」的 store 事实（KEEP 后 hook 的挂点判据）——不问哪个代码
        面干的（``done_by_current_code`` 的换码重派纪律是**判定/规划**侧的；
        树转正是客观现场，旧代码物化的 keep 同样是物化）。与 handlers._decide
        的 keep 派发条件同键（kind/phase/round_no），两侧键面分家：那边管
        「要不要派」，这边管「派完了吗」。
        """
        for row in self.store.tasks_by_state("succeeded"):
            if (
                row.get("kind") == "keep.execute"
                and row.get("phase") == pm.DECIDE
                and int(row.get("round_no") or 0) == round_no
            ):
                return True
        return False

    def _absorb_handoff(self, phase: str, round_no: int) -> None:
        """把交接阶段回传的产物吸收为控制面状态。

        入：``phase`` 交接阶段、``round_no`` 轮号。出：无。

        目前只有 REDEPLOY 需要：生效态记录（``state/effective_state.json``）是
        **控制面自己的账**，不该让 AI 会话直接写——``state/`` 下的文件由控制面单写
        才能保证对账的可信度。故 AI 只回传 ``redeploy_result.json`` 这份可校验的
        事实，由本方法转录成生效态记录。

        幂等：同一轮同一 action 的 ``state_id`` 固定，重复吸收只是覆盖同一份内容，
        故每 tick 调用无副作用。校验不通过时**不吸收**——把不合规产物转录进控制面
        的账，等于让后续对账建立在未经校验的代码态上。
        """
        if phase != pm.REDEPLOY:
            return
        import json

        path = self.run_dir / f"round-{round_no}" / "redeploy_result.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return

        from msagent.tuner_orchestrator.state import schema

        errors, _ = schema.validate_redeploy_result(
            data, path=f"round-{round_no}/redeploy_result.json", round_no=round_no
        )
        if errors or not data.get("applied") or not data.get("effective_verified"):
            return

        from msagent.tuner_orchestrator.state.effective import EffectiveState

        baseline = self._load_baseline()
        state = EffectiveState.build(
            round_no,
            action="keep",
            repo=str(data.get("repo") or ""),
            commit=str(data.get("commit") or ""),
            diff_sha256=str(data.get("diff_sha256") or ""),
            service_pid=data.get("service_pid"),
            # 字段名与交接契约同源（见 handoff.TRANSCRIBED_FIELDS）。此处原先读
            # ``port``，而契约从未要求过这个名字——回放时那一格恒为 null，而空值
            # 不报错，只是让"按账本回退"少一个落点。
            port=data.get("service_port"),
            binaries=list(data.get("binaries") or []),
            bench_lock=baseline.get("bench_lock") or {},
            evidence=[
                f"round-{round_no}/redeploy_result.json",
                f"round-{round_no}/redeploy.log",
            ],
        )
        existing = EffectiveState.read(self.run_dir)
        if existing is not None and existing.state_id == state.state_id:
            return  # 已吸收过同一轮的同一结论，不重复写盘与发事件
        state.write(self.run_dir)
        self.store.record_effective_state(state.to_dict())
        self.store.append_event(
            "effective_state_recorded",
            {"state_id": state.state_id, "commit": state.source.get("commit")},
            phase=phase,
            round_no=round_no,
        )

    def _load_baseline(self) -> dict[str, Any]:
        """出：``baseline/baseline.json`` 的内容；不可读时为空字典。"""
        import json

        try:
            data = json.loads(
                (self.run_dir / "baseline" / "baseline.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _handoff_detail(self, phase: str, inputs: dict[str, Any]) -> str:
        """入：``phase`` 交接阶段、``inputs`` 冻结输入。出：交接提示文案。

        区分两种情形：产物尚未落回（照常等待），与**产物已落回但不合规**。后者
        必须把校验错误吐出去——交接以"产物即信号"驱动，而信号只有通过与不通过
        两态时，AI 会话写了一份差几个字段的产物只会看到"仍在等你"，无从知道差在
        哪。真机实测即如此：27 条校验错误算出来后被丢弃，事件流与命令行输出里一
        个字都没有。

        **产物尚未落回时一并给出字段契约**。真机首轮的 27 条错误全是字段名不对
        （写 ``name`` 而非 ``op``、``round_no`` 而非 ``round``、漏 ``score_pct``），
        而契约当时只写在 skill 文档里、要经两跳指引才找得到。靠错误清单纠正等于
        每个新 run 都先撞一次墙；把必填字段摆在交接那一刻的输出里，才是让契约出现
        在真正需要它的位置。
        """
        product = handoff.product_path(phase, self.machine.round_no)
        error_key = handoff.error_key(phase)
        base = f"{phase} 阶段由 AI 会话接管；产物落回 {self.run_dir} 后执行 resume"

        errors = list(inputs.get(error_key) or []) if error_key else []

        # 混合通道阶段的等待物由子状态机说了算（真机 1.95 serial 21 停泊记
        # #48）：下面的 phase 层契约（tuning_result 十字段）只在子机器走到
        # ACCEPT/REJECT 时才是真实等待；中途停泊（如提交门缺半边读数卡在
        # CANDIDATE_EDIT）时它把现场指向一个要靠测量才能填的产物，而测量恰被
        # 这次停泊拦住。``om.pending_proposal`` 是规划器与提示词的共同事实源
        # （停派与文案同键），此处消费同一份——终态停泊时它渲染的 SUBMIT_RESULT
        # 契约同样从 handoff.required_fields 单源渲染，内容与 phase 层契约一致。
        # **排在被拒产物反馈之后**：产物已落回而不合规时，真实等待是「修这份
        # 产物」，此时渲染子机器的下一提案等于把视线从错误清单上引开——真机
        # 1.95 三连拒烧的就是这条反馈环（收工了才知道错在哪）
        if phase in handlers.MIXED_PHASES and not errors:
            pending = self._operator_pending(phase, inputs)
            if pending is not None:
                missing = "、".join(pending.missing)
                return (
                    f"{base}。此刻在等：{pending.action}（缺：{missing}）\n"
                    f"{pending.why}\n"
                    f"  落盘后执行：msagent tuner resume {self.run_dir}"
                )

        if not errors:
            if not product:
                return base
            lines = [base, f"  期望产物：{product}"]
            contract = handoff.required_fields(phase)
            if contract:
                lines.append("  必填字段：")
                lines.extend(f"    {item}" for item in contract)
            lines.append(f"  落盘后执行：msagent tuner resume {self.run_dir}")
            return "\n".join(lines)

        # 产物在但不合规：把错误清单一并写入事件流，使它可被外部观测而非只在
        # 本次命令行输出里一闪而过
        self.store.append_event(
            "handoff_product_rejected",
            {"phase": phase, "product": product, "errors": errors},
            phase=phase,
            round_no=self.machine.round_no,
        )
        shown = errors[:12]
        omitted = len(errors) - len(shown)
        lines = [
            f"{phase} 的产物 {product} 已落回，但校验未通过（{len(errors)} 项），"
            "故未放行：",
            *(f"  - {item}" for item in shown),
        ]
        if omitted > 0:
            lines.append(f"  …另有 {omitted} 项同类错误，详见 events.jsonl")
        lines.append(f"  修正后重新执行：msagent tuner resume {self.run_dir}")
        return "\n".join(lines)

    def _operator_pending(
        self, phase: str, inputs: dict[str, Any]
    ) -> Any:
        """出：混合通道阶段此刻在等的提案（停泊文案用，#48）。

        与规划器停派（handlers 各子状态的 ``pending_proposal`` 前置）同键
        同源——两处各写一份会漂成「文案说在等 A、规划器停在等 B」，不报错，
        只会让两边互相等。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        return om.pending_proposal(
            inputs,
            # op.edit 拒收感知（#56）：停泊文案与提示词同一事实源——上一笔提交被
            # 拒收时，停泊面也要说「先重测再提」，不能只说「在等 op.edit」让下段
            # 会话原样重提（serial 26 实锤的环点）
            edit_refusal=om.last_edit_refusal(
                self.store, phase=phase, round_no=self.machine.round_no
            ),
        )

    def _handle_idle(self, outcome: TickOutcome) -> TickOutcome:
        """处理空转 tick。

        入：``outcome`` 本 tick 结果。出：补充了停止原因的同一对象。
        既无任务可派、出口谓词也不放行时继续转下去不会有进展，连续若干次后判阻塞。
        """
        if outcome.progressed:
            self._idle_ticks = 0
            return outcome
        self._idle_ticks += 1
        if self._idle_ticks >= MAX_IDLE_TICKS:
            outcome.stop_reason = "stalled"
            outcome.detail = (
                f"{outcome.phase} 阶段连续 {self._idle_ticks} 个 tick 无任务可派且"
                "出口条件未满足，疑有门禁输入缺失"
            )
            self._record_stop("stalled", outcome.detail)
        return outcome

    def _freeze(self, phase: str, round_no: int) -> dict[str, Any]:
        """入：``phase`` 当前阶段、``round_no`` 轮号。
        出：冻结后的判定输入。运行期事实（服务健康、重试次数、审批状态）无法从产物
        推导，在此一并注入。

        其中 ``completed_kinds`` 是本阶段本轮已成功的任务类型集合。谓词据它区分
        "该步尚未执行"与"执行过但产物缺失"——前者应停留等下一 tick，后者才是故障。
        缺这项区分会造成死锁：产物由某任务写出，而缺该产物的门禁在该任务被调度前
        就判了终态阻塞。
        """
        if pm.is_domain_phase(phase):
            # 域相位不走通用键湖：判定输入是域子状态机自己的扁平事实
            # （dm.freeze_domain_inputs——单 IO 点）。通用预门四键（篡改/环境/
            # 端口/生效不可判）由 _domain_runtime_extras 并入，门照常在场。
            return self._domain_freeze(phase, round_no)
        manager = self.deps.service_manager()
        tampered, unverified = self._verify_round_artifacts(round_no)
        extra: dict[str, Any] = {
            "service_healthy": manager.is_running(),
            "intent_mode": self.params.get("intent_mode", "full_loop"),
            "approval_satisfied": not self.store.pending_approvals(),
            "candidates_remaining": self.params.get("candidates_remaining"),
            "completed_kinds": self._completed_kinds(phase, round_no),
            "artifact_tamper": tampered,
            "artifacts_unverified": unverified,
            "env_blocking": self._env_blocking(),
            "effective_undecidable": self._effective_undecidable(),
            # EV-4 两态判据的在场事实（115修 A → 结构口刀，11-02 拍板 A）：
            # 显式段在场＝用显式段；缺席时从盘上事实推算兜底（选中算子、freeze
            # 两键、两侧 E2E 中位轮件）。「折算参数是 run 级配置，产物侧无从
            # 推导」是 115修 A 当时的口径——run 级段没有产出方不假，但五参
            # 本身全是盘上事实，本刀勘误之（同族先例 EV-2 golden_index）。与
            # 派发面（handlers._e2e_validate）共 effective_projection_params
            # 单源——「一个字段两套契约」第四案教训，两处各写推算会漂成
            # 「判据说参数在、派发面派不出」。推算任一必需五参缺＝present
            # 判假，谓词转 BLOCKED 报人（双缺席才停，27B round-3 尾站实锤）
            "projection_params_present": handlers.effective_projection_params(
                self.params, self.run_dir, round_no
            )
            is not None,
        }
        if phase == pm.DECIDE:
            # 池耗尽入口事实（10-30 拍板「候选池耗尽＝整体停」）：判定库靠它区分
            # 「弃选链干涸」与「产物缺失」。弃选轮不落 round-N.json，产物侧无从
            # 推导——只能从机器迁移历史倒查注入
            extra["exhausted_entry"] = self.machine.decide_entry_exhausted()
        if phase in (pm.G_PLAN, pm.DECIDE):
            # 域接手路由三键：注册件**在场**（合法或不合法）才注入——缺席＝
            # 三键全缺＝老 run 退化形（_domain_handoff 按无域不接手）。在场
            # 不合法＝errors 非空＝fail-closed 停车（接入意图在场而接入不了，
            # 静默忽略比停车贵）
            routing = self._domain_routing_keys()
            if routing is not None:
                extra.update(routing)
        if phase == pm.E_PRIME_REPROFILE:
            # KERNEL impl=agent 占位本相位全程驻留（entry/drive/exit 三件
            # 边界面）——外部 kernel agent 的 result 驱动判定，而非画像
            # 交付件；impl A（缺省）零额外注入，_e_prime_reprofile 走原判定。
            is_agent = self._kernel_impl_is_agent()
            extra["kernel_impl_agent"] = is_agent
            if is_agent:
                from msagent.tuner_orchestrator.domains import brief as dbrief
                from msagent.tuner_orchestrator.domains import kernel_slot

                invocation_no = self._slot_invocation_count(pm.KERNEL_SLOT_KEY)
                workspace = dbrief.kernel_round_dir(
                    self.run_dir, self.machine.state.macro_cycle, invocation_no
                )
                extra["kernel_agent_macro_cycle"] = self.machine.state.macro_cycle
                extra["kernel_agent_invocation_no"] = invocation_no
                extra["kernel_agent_brief"] = self._json_or_none(
                    workspace / "kernel_brief.json"
                )
                extra["kernel_agent_result"] = self._json_or_none(
                    workspace / kernel_slot.KERNEL_RESULT_NAME
                )
                # 发车尝试号＝1＋本次调用（macro_cycle＋invocation_no 键控）内
                # 失败的 collect 行数——每次收账失败烧掉当前发车（进程已死没
                # 交卷、或验账拒），下一拍以新尝试号重发；旧成功行不再顶门。
                # 与域子状态机 RESULT_REJECTED_RETRY 同语义，KERNEL 无子状态
                # 机，故在冻结面就地推导（needs_input 停车补料后的恢复路径
                # 依赖此机制——否则 collect 对死进程三连败直接熔断）
                failed_collects = sum(
                    1
                    for row in self._domain_task_rows(self.machine.round_no)
                    if row.get("kind") == "domain.collect"
                    and row.get("state") == "failed"
                    and (row.get("params") or {}).get("slot") == pm.KERNEL_SLOT_KEY
                    and int((row.get("params") or {}).get("macro_cycle") or 0)
                    == self.machine.state.macro_cycle
                    and int((row.get("params") or {}).get("round_no") or 0)
                    == invocation_no
                )
                extra["kernel_spawn_attempts"] = 1 + failed_collects
                # 槧位级外闸（P1·1112 档 §7）：墙钟预算门＋衰减门槛的输入面，
                # reloop 决策节点（_kernel_agent_decide）复用 dm.reloop_gates
                # 同款三闸。注册件缺席/entry 缺失＝min_run_window_s 缺席
                # （reloop_gates 对缺省 None 按「门开」降级，与域面同律）。
                extra["remaining_budget_s"] = self._domain_disposable_budget_s()
                extra["kernel_max_rounds"] = self.params.get("max_rounds")
                registry, errors = self._domain_registry()
                if registry is not None and not errors:
                    entry = registry.entry_for(pm.KERNEL_SLOT_KEY)
                    if entry is not None:
                        extra["kernel_min_run_window_s"] = entry.min_run_window_s
                routing = self._domain_routing_keys()
                if routing is not None:
                    extra.update(routing)
        if phase in handlers.MIXED_PHASES:
            # **只并入规划器要用的那几项，不并子状态机的门禁字段。**
            # 两者对同一个判断（如 comparison_present）各有一份来源：阶段级 OT 门禁
            # 读 tuning_result.json 推出的值，子状态机读自己产物目录里的文件。把后者
            # 并进来会覆盖前者——那正是"同一判断两个事实源"，而不一致时不会报错。
            # 例外＝判据面本身在子状态机侧的键（critic_verdict/critic_latest_
            # verdict，第六案 11-02 接线）：OT-8 的判据源是 critic.json 审查器，
            # 阶段级文件面同名键曾是 P1 申报门遗存（predicates 读 tuning_result
            # 申报值）——申报值已改落 declared_critic_verdict 与审查键不同名，
            # 白名单并入不再构成同键覆盖，覆盖论按「哪面是判据面」逐键看，
            # 不能反过来当普遍禁则
            facts = self._op_facts(round_no)
            extra.update({k: facts[k] for k in _OP_PLANNER_KEYS if k in facts})
        extra.update(self.params.get("predicate_overrides") or {})
        return freeze_predicate_inputs(self.run_dir, phase, round_no, extra=extra)

    def _agent_max_turns(self, role: str) -> int:
        """入：``role`` 角色名。出：本次调起的图执行步数上限。

        缺省取角色自己声明的值（一次调起要做的事量按角色差一个量级），run 级参数
        ``agent_max_turns`` 可一次性覆盖。整体超支由调起次数上限那层兜，不靠把这个
        数压小——真机验出 40 对归因不够，而压小的代价是"节奏正常却没跑完"。
        """
        override = self.params.get("agent_max_turns")
        if override:
            return int(override)
        # 与 _invoke_agent 同样延迟导入：agents 包会拉起提示词与投影，而控制面在
        # 不开自动调起时不该为它付导入代价
        from msagent.tuner_orchestrator.agents import registry as reg

        spec = reg.role_spec(role)
        return int(getattr(spec, "max_turns", 120) or 120)

    def _agent_run_test_budget(self) -> int | None:
        """出：单会话 run_test 次数上限（P2.7）；``None``＝不设。

        与 max_turns 同层的护栏：那层防"步数失控"，这层防"测量烧卡"。缺省取
        ``tasks/run_test.py`` 的 DEFAULT_RUN_TEST_BUDGET——11-07 起缺省 None＝
        不设（候裁①「和skill保持一致」：skill 线无此帽），run 级参数
        ``agent_run_test_budget``（``--agent-run-test-budget``）显式给值才设上限。
        预算随 RunTestTrigger 实例走——每次调起一个新实例，跨调起不累计。
        """
        override = self.params.get("agent_run_test_budget")
        if override:
            return int(override)
        from msagent.tuner_orchestrator.tasks.run_test import DEFAULT_RUN_TEST_BUDGET

        return DEFAULT_RUN_TEST_BUDGET

    def _effective_undecidable(self) -> str:
        """出：生效态无法判定时的说明；可判定时为空串。

        读校准落下的对账结论，不在此处重新对账——对账要跑 git 与算摘要，而冻结在
        一个 tick 里会被调用若干次。与健康快照同一条分工：**采集一个 tick 一次，
        判定按需读产物**，两者经 ``state/effective_reconcile.json`` 相接。

        只取"无法判定"这一档。"可重建"（服务重启过、二进制被覆盖）是能自动恢复的
        情形，不该阻塞整个流程；**"无法判定"才必须停**——patch 半应用时代码态是未知
        的，此刻测出来的数字会被当成结论记进账本。
        """
        from msagent.tuner_orchestrator.state.reconcile import (
            EFFECTIVE_RECONCILE_REL_PATH,
        )

        data = self._json_or_none(self.run_dir / EFFECTIVE_RECONCILE_REL_PATH)
        if not isinstance(data, dict) or data.get("status") != "undecidable":
            return ""
        return str(data.get("detail") or "生效态无法判定")

    def _env_blocking(self) -> tuple[str, ...]:
        """出：本次采样判定为硬阻塞的环境条件（无则空元组）。

        **读 Reconciler 落下的快照，不在此处采样。** 采样要起子进程（``npu-smi``），
        而冻结在一个 tick 里会被调用若干次；采样一个 tick 一次、判定按需读快照，两者
        经 ``state/health.json`` 相接。落盘也让这条判定可离线复算——冻结输入里的值
        随判定一起存档，而它的来源是一份同样留在 run 目录里的产物。

        只取硬档。软档（温度进降频区、服务内存增长）是批次 2 的输入，**此处不消费
        是声明过的**：那条路要先有环境快照可比，才能说"这次不可比"。
        """
        data = self._json_or_none(self.run_dir / health.HEALTH_REL_PATH)
        latest = (data or {}).get("latest") if isinstance(data, dict) else None
        if not isinstance(latest, dict):
            return ()
        hard = latest.get("hard")
        return tuple(str(item) for item in hard or [])

    def _verify_round_artifacts(self, round_no: int) -> tuple[tuple[str, ...], int]:
        """校验本轮登记产物与登记的 sha256 是否一致（PolicyGate 第三层）。

        入：``round_no`` 轮号。出：``(被改动的路径, 未校验的份数)``。

        **补的是"算了存了但从不比对"**：登记时就算了 sha256，而此前没有任何地方比对
        它——于是产物的"存在性"受保护、"同一性"不受保护。被改过的基线不会报错，它只会
        让后面每一轮的收益都算在一个错的基准上。

        **超过 ``MAX_VERIFY_BYTES`` 的产物不校验，但计数并上报。** 阶段出口判定每 tick
        要跑若干次，重算 GB 级采集件的 sha256 代价不可接受。这个阈值天然把决策依据
        （JSON 产物，都很小）全覆盖，跳过的是体量大而不被直接读数的采集件。
        **"没校验"与"校验通过"不是一回事**，故如实计数——否则"查过了"这句话会在
        最需要它可靠的地方失效。
        """
        if self.artifacts is None:
            return (), 0
        tampered: list[str] = []
        unverified = 0
        for record in self.store.artifacts_by_round(round_no):
            path = str(record.get("path") or "")
            if not path or not record.get("sha256"):
                continue
            if int(record.get("size_bytes") or 0) > MAX_VERIFY_BYTES:
                unverified += 1
                continue
            ok, note = self.artifacts.verify(path)
            if not ok and "缺失" not in note:
                # 缺失由各阶段门禁按自己的语义处置（"尚未产出"与"产出后被删"在不同
                # 阶段含义不同）；此处只管"在、但不是原来那份"
                tampered.append(note)
        return tuple(tampered), unverified

    def _dirty_registered_artifacts(self) -> dict[str, str]:
        """出：``{相对路径: 当前摘要}``——全部登记产物（不限轮）中
        "在、但不是登记那份"者。

        与 :meth:`_verify_round_artifacts` 同一把尺（体量上限、缺失不算改动），
        差别在轮次范围：冻结门只查当前轮（每 tick 要跑若干次，圈定是成本纪律），
        本方法查全部——会话窗口的越轨扫描每会话只跑两次，撑得起全量，而**跨轮
        改写**（本会话改旧轮产物）只有这里能拦。输出按路径带实际摘要：会话恢复
        要按路径隔离与恢复，说明文案里没有这两个字段。无产物库接入时返回空
        （与 ``_verify_round_artifacts`` 的降级一致——没有登记就没有"同一性"
        可言）。
        """
        dirty: dict[str, str] = {}
        if self.artifacts is None:
            return dirty
        for record in self.store.all_artifacts():
            path = str(record.get("path") or "")
            if not path or not record.get("sha256"):
                continue
            if int(record.get("size_bytes") or 0) > MAX_VERIFY_BYTES:
                continue
            target = self.run_dir / path
            if not target.is_file():
                continue  # 缺失不算改动，口径与 _verify_round_artifacts 一致
            actual = sha256_of(target)
            if actual != record["sha256"]:
                dirty[path] = actual
        return dirty

    def _recover_out_of_channel_writes(
        self, before: dict[str, str], *, phase: str, round_no: int
    ) -> str:
        """会话结束清点：本会话窗口内出现的越轨写入，隔离改动版并恢复登记版。

        入：``before`` 会话开始时的脏产物集合（见 :meth:`_dirty_registered_artifacts`）、
        ``phase``/``round_no`` 位置。出：给人看的处置摘要（无新脏为空串）。

        **差集即归因**：起会话前后各扫一次，"会后新出现的脏"就是本会话窗口内的
        越轨写入——tick 内单写者，会话期间没有任务在跑。窗口外本来就脏的不动：
        那不是本次会话干的，归门禁与人工（``--accept-artifact`` 或人工恢复），
        控制面替人猜等于删掉门禁。

        处置是**隔离 + 恢复**而不是阻塞：改动版抄进 ``state/artifact-quarantine/``
        留证（越轨不等于无价值——#31 的扩写里就有对 stop_state 的正当勘误），再从
        登记副本恢复原内容，记 ``artifact_restored`` 事件、投影告知下一会话。判定
        依据因此回到登记内容，run 不必停——#31 正是反例：op_converged=true 被自己
        的证据文件卡死在出口前。无副本（存量 run、留底失败、超限大件）时恢复不了：
        记 ``artifact_out_of_channel`` 事件，判定留给门禁，与既有行为一致，不更糟。
        """
        after = self._dirty_registered_artifacts()
        fresh = sorted(set(after) - set(before))
        if not fresh:
            return ""
        restored: list[str] = []
        unresolved: list[str] = []
        for path in fresh:
            observed = after[path]
            record = self.store.get_artifact(path) or {}
            payload = {
                "path": path,
                "registered_sha256": str(record.get("sha256") or ""),
                "observed_sha256": observed,
                "quarantined_rel": self.artifacts.quarantine(
                    path, tag=observed[:12]
                ),
                "restored": False,
            }
            error = self.artifacts.restore(path)
            payload["restored"] = not error
            if error:
                payload["error"] = error
                unresolved.append(path)
            else:
                restored.append(path)
            self.store.append_event(
                "artifact_restored" if not error else "artifact_out_of_channel",
                payload,
                phase=phase,
                round_no=round_no,
            )
        lines = [
            f"本会话对 {len(fresh)} 份已登记产物有越轨写入：{'、'.join(fresh)}。"
            "改动版已存档至 state/artifact-quarantine/，"
        ]
        if restored:
            lines.append(
                f"其中 {len(restored)} 份已从登记副本恢复（{ '、'.join(restored) }），"
                "判定不受影响；"
            )
        if unresolved:
            lines.append(
                f"{len(unresolved)} 份无副本恢复不了（{ '、'.join(unresolved) }），"
                "将按门禁走人工。"
            )
        return "".join(lines) + "\n"

    def unblock(self, *, detail: str = "") -> None:
        """解除 BLOCKED 并立即落盘——还原不落盘即是粘性地雷。

        入：``detail`` 解除说明（记入迁移历史）。出：无；当前非 BLOCKED 时
        机器层空操作，但落盘照做（幂等地对齐两条持久化通道也无害）。

        真机 27B 实证（BLOCKED 粘性）：``machine.unblock`` 只还原内存态，而
        阶段落盘（``_persist_phase_state``）只挂在 ``_apply_decision`` 的
        advance 之后——unblock 是 advance 直调，不经过它。顶层停在
        OPERATOR_TUNING 的 run 可以整天没有新的顶层迁移，两条持久化通道
        （``state/phase.json`` 与 runs 表的 current_phase）便双双冻结在进
        BLOCKED 的那一刻：每次 resume 读到的都是那个 BLOCKED，都得再
        --unblock；哪次忘了带就停摆。此处还原后立即落盘，block 的 entry
        留在 history 里作审计尾迹。

        【失败账分界点（11-08 件1）】真解除同时落 ``run_unblocked`` 事件，
        其 ts 是 ``_repeated_failures`` 的第二条起算线（与 codeid 分界同一条
        纪律：人工断言阻塞条件已变，旧失败不压新条件头上）。真机 r11 实锤：
        熔断计数跨 unblock 累计 3→4，解除后的第一次重试当场再熔断、零 agent
        会话——量具修复环（#51/#53 窗的停派递修法）被旧计数结构性挡在门外。
        解除后计数重起：同量具两连败先开窗交 agent 修，修不好烧满新账再熔断，
        兜底不丢。「真解除」认两层：机器层 BLOCKED（迁移类阻塞），或 run 级
        ``stop_reason=="blocked"``（熔断类停止——kind 失败上限不进机器
        BLOCKED，只记 run 停止原因，``_dispatch_planned`` 的熔断路径即此形）。
        两层都没有时是幂等空操作，不落分界点——否则一次顺手调用就能清空失败账。

        【点名快照（件1 时钟粒度补刀）】时刻判法在时钟粒度内会 tie——本机
        Windows 实测 ``datetime.now`` 量化步长毫秒级（300000 次紧循环读只有
        ~300 个不同值），解除前最后一笔失败的 ``finished_at`` 与本事件 ts 落进
        同一时钟步时等值，``rows_since`` 的严侧 ``>=`` 把确定在解除前的旧账
        数进新账，修复窗被同一毫秒内的旧账吃掉（test_unblocked_retry 闪败
        两枪同根）。故真解除同时在事件里落**点名快照** ``stale_task_ids``
        ＝解除时刻已在账的失败行 id 全集，``_repeated_failures`` 按行身份
        排除——确定事实不受时钟粒度影响；老事件无键回退时刻判法零回退。
        """
        was_blocked = self.machine.is_blocked
        run_was_stopped = (self.store.get_run() or {}).get("stop_reason") == "blocked"
        self.machine.unblock(detail=detail)
        self.store.update_run(stop_reason=None)
        if was_blocked or run_was_stopped:
            self.store.append_event(
                "run_unblocked",
                {
                    "detail": detail,
                    "phase": self.machine.phase,
                    "round_no": self.machine.round_no,
                    "stale_task_ids": [
                        row.get("task_id") or ""
                        for row in self.store.tasks_by_state("failed")
                    ],
                },
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
        # 解除后回到 KERNEL 内层相位（如 BLOCKED→E′ 的 needs_input 恢复）＝
        # 该次 KERNEL 调用的接口件必须在场——入口钩在此补 fire：unblock 是
        # advance 直调（11-08 粘性地雷修复只补了持久化面），不经过
        # _apply_decision 的钩段。**停车路径的 from 本身就是 KERNEL 内层**
        # （needs_input 从 E′ 进 BLOCKED），_apply_decision 的「from outer≠
        # KERNEL」条件在解除边上语义不适用，这里的判据＝目标在 KERNEL 外层
        # ＋本次调用的 brief 缺席（在场＝装配已成功过，不覆盖写保 entry
        # 形态不被 BLOCKED 来源改判 reloop）。
        if (
            pm.outer_of(self.machine.phase) == pm.KERNEL
            and self._kernel_brief_missing()
        ):
            self._materialize_kernel_brief_at_entry(pm.BLOCKED)
        self._persist_phase_state()  # noqa: SLF001 - 本方法就是它的公开薄壳

    def retest(self, *, authority: str = "user") -> dict[str, Any]:
        """BLOCKED_ENV 停泊后的两侧同窗重测（``tuner retest`` 的执行面）。

        入：``authority`` 发起者标识（记入事件账）。出：结果字典——拒绝时
        ``{"ok": False, "reason", "hint"}``；执行时 ``{"ok": True, "round_no",
        "invalidated", "baseline_count", "round_count", "retired",
        "baseline_retired", "routed_to"}``。

        【病根】判定层的处方承诺「理好现场后重测同一改动」，但测量层纯任务史
        键控：bench.perf 按 (阶段, 轮, repeat) 计数、汇总与摘要按 done_by_current_code
        认账、派发层幂等复用按参数哈希**不分轮**——resume 对这些记录一律视而不
        见地复用，重测永不发生；evaluate 同被键控跳过，旧 verdict 原样顶门，
        BLOCKED_ENV 停泊没有机器原生的出路。此前的解法是人工手术（0.5B seq 4448
        / 27B seq 1101 两例 manual_surgery 落账）。本方法把那套手术代码化：作废
        两侧的测量与判定记录，路由回 BASELINE 让机器重走同一改动。

        【刀7·判据件层】任务史作废只打 DB 层，BASELINE 判据面三件族纯盘上
        glob（baseline.json 在场 / e2e/perf 计数 / e2e/accuracy any）不消费
        invalidated 态——旧件直接放行，BASELINE 零测量连穿四站（刀6 真机首跑
        实证，「重测」一个语义三层记账的第二层）。基线侧判据件随作废集一并退
        役（``_retire_baseline_artifacts``），三门全关，重走才真测量；bench.golden
        行随之入作废集——件退役抽掉刀6 豁免的前提，件与行必须同去。

        【ops 前置·声明不执行】回退补丁不在本方法内，且是**两段时序**：retest
        前物理树须已回退本轮改动（否则 BASELINE 量的是补丁态代码）；基线测毕、
        重走到达 REDEPLOY 前须把补丁重贴回树（redeploy.execute 只重编＋重启，
        要求改动已在树上，它不回退也不贴补丁）。物理树与安装包的核对是 ops
        领地，控制面替它动手＝越权。

        幂等性是天然的：执行后阶段已是 BASELINE，再调即被合法性门拒；后续再
        次合法停泊时允许一次新的 retest（那时的作废集按新停泊轮重算）。
        """
        state = self.machine.state
        # S4a-8 散读收口：BLOCKED 只作外层相位存在（outer_only），外层判与
        # 全名判逐值等价——走存取器读，S4b 换词表只动 model.py 一处。
        if state.outer != pm.BLOCKED:
            return {
                "ok": False,
                "reason": f"retest 只在 BLOCKED 停泊态可用，当前阶段是 {state.phase}",
                "hint": "环境不可比的停泊由判定层给出；运行中的 run 等它停泊，其他诉求走 resume",
            }
        if state.blocked_reason != "BLOCKED_ENV":
            return {
                "ok": False,
                "reason": (
                    "retest 只处理 BLOCKED_ENV（环境不可比）停泊，"
                    f"本次停泊原因是 {state.blocked_reason or '未记录'}"
                ),
                "hint": (
                    "产物类阻塞走 msagent tuner resume --unblock"
                    "（门禁报改动时配合 --accept-artifact）"
                ),
            }
        if process.run_process_alive(self.run_dir):
            return {
                "ok": False,
                "reason": "run 进程仍在运行，retest 不得与它并发改控制态",
                "hint": "先 msagent tuner stop 停掉，停泊窗内再做 retest",
            }
        round_no = state.round_no
        invalidated_rows = self._retest_invalidation_set(round_no)
        retired = self._retire_redeploy_result(round_no)
        baseline_retired = self._retire_baseline_artifacts()
        for row in invalidated_rows:
            self.store.update_task(row["task_id"], state=RETEST_INVALIDATED_STATE)
        # 事件账与 manual_surgery 的人工落账同位：谁在何时作废了什么、退役了
        # 什么、凭什么——事后对账查得到，不靠对照任务表的时间线倒推
        self.store.append_event(
            "run_retest",
            {
                "authority": authority,
                "blocked_reason": state.blocked_reason,
                "round_no": round_no,
                "invalidated": [
                    {
                        "task_id": row["task_id"],
                        "kind": row["kind"],
                        "phase": row["phase"],
                        "round_no": int(row.get("round_no") or 0),
                    }
                    for row in invalidated_rows
                ],
                "retired": retired,
                "baseline_retired": baseline_retired,
                "ops_precondition": (
                    "回退补丁属 ops 前置，控制面只声明不执行：retest 前物理树须已"
                    "回退本轮改动（否则 BASELINE 量的是补丁态代码）；基线测毕、"
                    "重走到达 REDEPLOY 前须把补丁重贴回树——执行器只重编＋重启"
                    "（要求改动已在树上），它不回退也不贴补丁"
                ),
            },
            phase=pm.BLOCKED,
            round_no=round_no,
        )
        # 路由走 advance 而非 unblock：unblock 回到 blocked_from（E2E_VALIDATE），
        # 旧 verdict 还在门上，回流一圈照样停回 BLOCKED_ENV；重测要的是回
        # BASELINE 从头量。BLOCKED→BASELINE 合法迁移，advance 清掉 blocked_*
        # 三键；落盘三通道与 unblock 同款（BLOCKED 粘性地雷的教训：还原不落
        # 盘即是每次 resume 都读到 BLOCKED）
        self.machine.advance(
            pm.Decision(
                target=pm.BASELINE,
                reason="retest",
                detail=f"BLOCKED_ENV 两侧同窗重测（round-{round_no}）",
            )
        )
        self.store.update_run(stop_reason=None)
        self._persist_phase_state()
        baseline_rows = [r for r in invalidated_rows if r.get("phase") == pm.BASELINE]
        return {
            "ok": True,
            "round_no": round_no,
            "invalidated": [row["task_id"] for row in invalidated_rows],
            "baseline_count": len(baseline_rows),
            "round_count": len(invalidated_rows) - len(baseline_rows),
            "retired": retired,
            "baseline_retired": baseline_retired,
            "routed_to": pm.BASELINE,
        }

    def _retest_invalidation_set(self, round_no: int) -> list[dict[str, Any]]:
        """入：``round_no`` 停泊轮号。出：须作废的任务行（succeeded 态）。

        白名单而非「两侧全作废」：op.* 行不在内——算子级基线与 run 级基线是
        两把尺，OT 前推过门靠的就是这些行还在（op_machine 的 OT-1 读的就是它
        们的产物）；profile.* 行不在内（清理/计划/采集按轮键控，重走时旧轮记
        录放行）；历史轮的 E2E 行不在内（轮号不同即不同参数域，既不顶停泊轮
        的门也不参与复用，evaluate 收全轮账还要读它们）；service.start 的豁免
        与基线侧 bench.golden 入集的理由见常量处；round 侧 bench.golden 不在
        六 kind 内——其盘上件不退役（round 侧件面新鲜度由 producer 门管），
        行在即键控跳过，件行同在自洽。
        """
        rows: list[dict[str, Any]] = []
        for row in self.store.tasks_by_state("succeeded"):
            phase = row.get("phase")
            kind = row.get("kind")
            if phase == pm.BASELINE and kind in RETEST_BASELINE_KINDS:
                rows.append(row)  # 全轮：复用面不分轮
                continue
            if int(row.get("round_no") or 0) != round_no:
                continue
            if phase == pm.E2E_VALIDATE and kind in RETEST_ROUND_KINDS:
                rows.append(row)
            elif phase == pm.REDEPLOY and kind == "redeploy.execute":
                rows.append(row)
            elif phase == pm.DECIDE and kind == "decide.evaluate":
                rows.append(row)
        return rows

    def _retire_redeploy_result(self, round_no: int) -> list[str]:
        """入：``round_no`` 停泊轮号。出：退役文件的相对路径列表。

        双产出方守卫（执行器拒写已存在的 redeploy_result.json）与回传门
        （redeploy_result_present 文件门先于 done 检查）都盯着这份文件——不退
        役它，REDEPLOY 重走时执行器直接拒执行，重贴永远不会发生，E2E 量到的
        还是旧二进制（假回退事故）。退役到 state/retest-retired/ 留证而非删
        除；登记库里的旧行随之悬空（缺失不算改动），重跑重登记新摘要。
        """
        rel = f"round-{round_no}/redeploy_result.json"
        src = self.run_dir / rel
        if not src.exists():
            return []
        dest_dir = self.run_dir / "state" / "retest-retired"
        dest_dir.mkdir(parents=True, exist_ok=True)
        seq = 1
        dest = dest_dir / f"round-{round_no:03d}-redeploy_result.{seq}.json"
        while dest.exists():
            seq += 1
            dest = dest_dir / f"round-{round_no:03d}-redeploy_result.{seq}.json"
        src.replace(dest)
        return [rel]

    def _retire_baseline_artifacts(self) -> list[str]:
        """入：无（基线侧全 run 单份、不分轮）。出：退役文件的相对路径列表。

        判据面三件族纯盘上 glob、不消费任务行的 invalidated 态（刀6 真机首跑
        实证：只作废行，10-31 旧件直接放行，BASELINE 零测量连穿四站）——基线侧
        判据件须随作废集一并退役：baseline.json 本体、e2e/perf/*.json（三轮压测）、
        e2e/accuracy/*.json（golden 件——golden×3 的 r{N} 多份清单与底座互比件
        golden_base_compare.json 同在 glob 内，件行同去由 RETEST_BASELINE_KINDS
        的 report.golden_compare 承载）。退役白名单恰取三个门面：服面件
        （serve.pid / service_lease.json）与 preflight_report.json 非测量件不动
        （服在跑非测量，生命周期走既有 service.start/释放面）；perf_summary.json
        是组装产物非门面，行作废重派后自覆写；raw/ 子目录同非门面留原位（glob
        只取顶层 *.json）。退役到 state/retest-retired/baseline/ 保相对结构，
        同名冲突走 first-free-seq（刀6 先例），留证不销毁。
        """
        baseline_dir = self.run_dir / "baseline"
        if not baseline_dir.is_dir():
            return []
        sources: list[Path] = []
        baseline_json = baseline_dir / "baseline.json"
        if baseline_json.exists():
            sources.append(baseline_json)
        for gate_dir in (
            baseline_dir / "e2e" / "perf",
            baseline_dir / "e2e" / "accuracy",
        ):
            if gate_dir.is_dir():
                sources.extend(sorted(gate_dir.glob("*.json")))
        retired_dir = self.run_dir / "state" / "retest-retired" / "baseline"
        retired: list[str] = []
        for src in sources:
            dest = retired_dir / src.relative_to(baseline_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            seq = 0
            candidate = dest
            while candidate.exists():
                seq += 1
                candidate = dest.with_name(f"{dest.stem}.{seq}{dest.suffix}")
            src.replace(candidate)
            retired.append(src.relative_to(self.run_dir).as_posix())
        return retired

    def accept_artifacts(self, rel_paths: list[str]) -> list[dict[str, Any]]:
        """人工复核后接受产物的当前内容：按现状重登记摘要并记事件。

        入：``rel_paths`` run 目录内的相对路径列表。出：逐项结果
        ``{path, old, new, error?}``——``old`` 为空串表示此前未登记过，
        ``error`` 非空表示该项未被接受。

        门禁报"产物已被改动"有两种可能：真篡改，或授权修正没走声明——op.plan 的
        shape 修正通道真机上就漏过声明（已修），但存量 run 里的陈旧摘要不会自愈。
        区分两者需要人看，控制面替人猜等于删掉门禁。本方法只做机械动作：摘要刷新
        为当前内容，旧→新对照记进事件流，事后对账查得到是谁在何时接受的。type 与
        round 沿用最近一次登记——产物属于哪一轮、是什么类型是登记时的事实，接受
        动作不改写它们。
        """
        if self.artifacts is None:
            return [
                {"path": rel, "old": "", "new": "", "error": "未接入产物库"}
                for rel in rel_paths
            ]
        accepted: list[dict[str, Any]] = []
        for rel in rel_paths:
            record = self.store.get_artifact(rel)
            old = str((record or {}).get("sha256") or "")
            try:
                fresh = self.artifacts.register(
                    rel,
                    type_=str((record or {}).get("type") or "accepted"),
                    produced_by_task="cli:accept_artifact",
                    round_no=(record or {}).get("round_no") or self.machine.round_no,
                )
            except FileNotFoundError:
                accepted.append(
                    {"path": rel, "old": old, "new": "", "error": "产物不存在"}
                )
                continue
            self.store.append_event(
                "artifact_accepted",
                {"path": rel, "old_sha256": old, "new_sha256": fresh["sha256"]},
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )
            accepted.append({"path": rel, "old": old, "new": fresh["sha256"]})
        return accepted

    def _op_facts(self, round_no: int) -> dict[str, Any]:
        """入：``round_no`` 轮号。出：算子调优子状态机所需的事实。

        把子状态、迭代轮次、选中候选与提案落盘的计划一并取出——**规划器据它派任务，
        子状态机据它判迁移，两者同一份输入**。分成两份会让"该派什么"与"走到哪了"
        依据不同的事实，而那种不一致不会报错。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        state = self._read_op_state(round_no)
        round_dir = self.run_dir / f"round-{round_no}"
        hotspots = self._json_or_none(round_dir / "hotspots.json") or {}
        selected = next(
            (
                c
                for c in (hotspots.get("candidates") or [])
                if isinstance(c, dict) and c.get("status") == "selected"
            ),
            None,
        )
        op = str((selected or {}).get("op") or "")
        tuning_dir = round_dir / "tuning" / op if op else round_dir / "tuning"
        # 新一份采集参数落地即重置重采计数。须在冻结前调：本 tick 的子状态判定
        # 与规划用的就得是新预算
        state = self._sync_collect_signature(round_no, state, tuning_dir)
        # 提案换了基准口径即拨回 OP_BASELINE。同样在冻结前调，理由同上
        plan = self._json_or_none(tuning_dir / "plan.json")
        scope = self._json_or_none(tuning_dir / "scope.json")
        # 有提案口径而无 scope，同样判过期：scope 连着基线读数成对落盘
        # （``operator.baseline`` 读数成功才写 scope），它不在就说明这份提案
        # 从未有过一次成功的基线。此前的 ``scope is not None`` 守卫把这种状态
        # 当"无从比较"放过——真机半写清障后（scope 归档、旧读数还在）stale 不
        # 置位：拨回门不开、重派门不开，机器带着旧量尺继续走。
        baseline_stale = plan is not None and (
            scope is None or _baseline_caliber_stale(plan, scope)
        )
        state = self._reset_on_caliber_change(round_no, state, baseline_stale, tuning_dir)
        # 基线读数丢失（崩溃残留/半写清障的另一半，与口径脱节分属两条拨回）与
        # CRITIC_GATE 的当轮读数丢失（rounds/ 整棵没了）——都是残局枚举矩阵
        # 扫出的死端：派发门与转移门各等一个没有产出方的东西，机器空转烧调起
        # 预算。两个拨回都只改子状态、不动现场，理由见各自身
        state = self._reset_on_baseline_loss(round_no, state, plan, scope, tuning_dir)
        state = self._reset_on_edit_loss(round_no, state, tuning_dir)
        # 基线漂移三方对账（2b，10-30 晚拍板）：同口径重采落了新读数、而既有轮次
        # 消费过的分母对不上 ±5%——旧轮的 delta 换了分母，速度读数是运气不是事实。
        # 触发点在 op.baseline 采集侧、不在 critic_gate（漂移是量尺的事，等收益
        # 判定再看已经晚了）。详见 _reset_on_baseline_drift 自身
        state = self._reset_on_baseline_drift(round_no, state, tuning_dir)

        # 量具身份与连败账（#51）：纯内容键——plan 全文摘要＋benchmark_files
        # 文件指纹（``om.bench_failure_state``，与投影 ``_pending`` 同一取数口）。
        # 两连败开窗停派等修量具，四连败 REJECT_ENV_OR_BUILD。装刀前的旧行
        # 无身份章不匹配任何身份——装机后干净起账
        bench = (
            om.bench_failure_state(
                self.store.tasks_by_state("failed"),
                tuning_dir / "plan.json",
                op,
                round_no=round_no,
            )
            if op
            else None
        )
        if bench is not None and bench["strikes"] >= om.BENCH_FAILURES_TO_WINDOW:
            # 审计留名（按身份×败次去重，``_record_plan_refusal`` 的事件去重
            # 同款）：离线复算 op_decision 时分得清"窗开过、量具自爆"与
            # "候选从未被基线测过"
            bench_key = (
                f"{round_no}:{op}:{bench['gauge']['plan']}:"
                f"{bench['gauge']['tool']}:{bench['strikes']}"
            )
            logged = {
                str((row.get("payload") or {}).get("key") or "")
                for row in self.store.events(event_type="op_bench_broken")
            }
            if bench_key not in logged:
                self.store.append_event(
                    "op_bench_broken",
                    {
                        "key": bench_key,
                        "op": op,
                        "gauge": bench["gauge"],
                        "strikes": bench["strikes"],
                        "tails": list(bench["tails"]),
                    },
                    phase=pm.OPERATOR_TUNING,
                    round_no=round_no,
                )

        # 采集身份与连败账（#53，r003/r004 实锤）：msopprof 空交付件两连败开窗
        # 停派（``om.prof_failure_state``，与投影 ``_pending`` 同一取数口）——
        # r004 证伪的原路径盲走 RECOLLECT 自环重采，三笔烧完 kind 熔断、零
        # agent 事件。plan 全文摘要单键即身（msopprof_args 全在 plan 里，无
        # 独立量具文件），装刀前的旧行无章不入账
        prof = (
            om.prof_failure_state(
                self.store.tasks_by_state("failed"),
                tuning_dir / "plan.json",
                op,
                round_no=round_no,
            )
            if op
            else None
        )
        if prof is not None and prof["strikes"] >= om.PROF_FAILURES_TO_WINDOW:
            # 审计留名（按身份×败次去重，与 op_bench_broken 同款）：离线复算
            # op_decision 时分得清「窗开过、采集通道自爆」与「候选从未被采到过
            # 指标」
            prof_key = (
                f"{round_no}:{op}:{prof['gauge']['plan']}:{prof['strikes']}"
            )
            prof_logged = {
                str((row.get("payload") or {}).get("key") or "")
                for row in self.store.events(event_type="op_prof_broken")
            }
            if prof_key not in prof_logged:
                self.store.append_event(
                    "op_prof_broken",
                    {
                        "key": prof_key,
                        "op": op,
                        "gauge": prof["gauge"],
                        "strikes": prof["strikes"],
                        "tails": list(prof["tails"]),
                    },
                    phase=pm.OPERATOR_TUNING,
                    round_no=round_no,
                )

        # 净树门拒收的现场章（#57，11-08 115 run B 实锤）：environment 类门拒绝
        # 此前不进任何窗（bench 窗只数 build 类）——三连拒直落熔断，agent 环
        # 结构性不可达（病灶与实锤详见 ``om.gate_failure_state``）。一败即具备
        # 停派条件（确定性失败无偶发成分，与 bench/prof 的两败开窗语义差在此），
        # 但窗开还要实盘复核：章里的清单与当前树一字未变才继续停派；树净或另有
        # 其变即窗关，下一 tick 自动重派基线复测自证，再拒落新章、窗按新章重开，
        # 自洽无死锁
        gate = om.gate_failure_state(
            self.store.tasks_by_state("failed"), round_no=round_no
        )
        if gate is not None and not self._gate_still_refusing(gate):
            gate = None
        if gate is not None:
            # 审计留名（``op_bench_broken`` 同款、键控去重）：离线复算 op_decision
            # 时分得清「窗开着停派等回退」与「候选从未被派发过」——实盘复核的
            # 结论（树此刻仍与章一致）是当场事实，任务行留不下它，只有事件留得下
            gate_key = (
                f"{round_no}:{gate['tree']}:{len(gate['modified'])}:{gate['strikes']}"
            )
            gate_logged = {
                str((row.get("payload") or {}).get("key") or "")
                for row in self.store.events(event_type="op_gate_refused")
            }
            if gate_key not in gate_logged:
                self.store.append_event(
                    "op_gate_refused",
                    {
                        "key": gate_key,
                        "op": op,
                        "tree": gate["tree"],
                        "modified": list(gate["modified"]),
                        "strikes": gate["strikes"],
                        "tails": list(gate["tails"]),
                    },
                    phase=pm.OPERATOR_TUNING,
                    round_no=round_no,
                )

        facts: dict[str, Any] = om.freeze_op_inputs(
            tuning_dir,
            op_state=str(state.get("op_state")),
            edit_round=int(state.get("edit_round") or 1),
            extra={
                "profile_retries": int(state.get("profile_retries") or 0),
                "completed_kinds": self._completed_kinds(pm.OPERATOR_TUNING, round_no),
                # 基线早停依据：当前候选的基准命令在**同一量具身份**下连败满
                # ``om.BENCH_FAILURES_TO_REJECT`` 才换次候选——两连败先开窗
                # 停派（``op_bench_window``，``pending_proposal`` 同源渲染修法），
                # 烧候选之前给满修量具机会。只数当前候选当前身份的：换候选或
                # 换量具后旧失败不顶新账
                "build_failed": bool(bench and bench["reject"]),
                # 身份章与开窗事实：派发层盖章、pending_proposal 开窗都从冻结
                # 输入取——两个消费方与 ``_freeze`` 的白名单同一出处
                "op_bench_gauge": bench["gauge"] if bench else None,
                "op_bench_window": bool(bench and bench["window"]),
                "op_bench_tails": tuple(bench["tails"]) if bench else (),
                # 采集窗的章与开窗事实（#53）：派发层盖章、pending_proposal
                # 开窗渲染都从冻结输入取——两个消费方与 _freeze 的白名单同一出处
                "op_prof_gauge": prof["gauge"] if prof else None,
                "op_prof_window": bool(prof and prof["window"]),
                "op_prof_tails": tuple(prof["tails"]) if prof else (),
                # 净树门拒收窗（#57）：实盘复核后的 ``gate`` 决定窗开与否，
                # ``pending_proposal`` 开窗渲染从冻结输入取——与 bench/prof 两个
                # 窗同一条纪律：派发层盖章、开窗渲染、白名单三处同一出处。
                # ``op_gate_trees`` 是渲染好的现场行（树＋改动数＋前 5 个文件名），
                # ``op_gate_tails`` 是最近失败的末行
                "op_gate_window": bool(gate),
                "op_gate_trees": gate["site"] if gate else "",
                "op_gate_tails": tuple(gate["tails"]) if gate else (),
                # 用户显式收益目标（--goal → intent.goal.target_gain_pct → run 级
                # 参数，run/resume 两条构造路径都带）：停止准则的达标线随它走，
                # 不再恒按噪声带（真机账 #4）。非正数在 iteration_state 里按
                # 未配置处理——0 透传会让 goal_reached 一轮微量改善即停。与已
                # 裁撤的回灌门槛（OT-7，resolved.json tuning 节的
                # op_gain_threshold_pct——现无判定方，档案留档）是两个量，键名
                # 故取 stop_goal 以示区分
                "op_stop_goal_pct": self.params.get("target_gain_pct"),
            },
        )
        facts["op_state"] = str(state.get("op_state"))
        facts["op_selected"] = selected
        facts["op_edit_round"] = int(state.get("edit_round") or 1)
        facts["op_profile_retries"] = int(state.get("profile_retries") or 0)
        facts["op_plan"] = plan or {}
        # 派发门的产物背书，转成带前缀的别名进白名单（freeze 词汇表归转移门，
        # 阶段级输入归派发门——两个消费方，两套名字，同一份事实）。op.accuracy/
        # op.perf/op.stop_eval 的派发分支撤后（①④），它们的背书别名随之退役：
        # freeze 侧的 accuracy_pass/perf_measured 仍落（指纹绑定的读数视图随
        # op_decision 事件快照留档，复算历史时看得到当时机器视角的读数——与
        # op_stop_goal_pct 同一条留档先例），但派发门不再有消费方
        facts["op_critic_present"] = facts.get("critic_present")
        # 采集交付件形态（115 刀）：错通道产物在而契约输入缺时，
        # ``pending_proposal`` 据这两个键停派重采并把修法渲染给 agent 与停泊
        # 文案。取数口是 ``om.profile_form_facts``（采集纪元键控，``plan_epoch``
        # 单点：程序性重提不推进）
        facts["op_msopprof_present"] = facts.get("msopprof_present")
        facts["op_profile_has_pipe_csv"] = facts.get("profile_has_pipe_csv")
        # 基线口径是否与提案脱节：OP_BASELINE 的规划分支据它越过 done("op.baseline")
        # 重派基线（口径记录在 scope.json，done() 只知道"成功过"，不知道量的是什么）
        facts["op_baseline_stale"] = baseline_stale
        # 当前 plan 是否仍被执行器拒收着。与 op_baseline_stale 同一条通道：
        # 事实算一次，规划器据它停派、提示词据它说"在等什么"（键控与解除条件
        # 见 ``om.active_plan_refusal``——解除只认"提案换了内容"）
        facts["op_refusal"] = om.active_plan_refusal(
            self.store.events(event_type="op_plan_refused"),
            tuning_dir / "plan.json",
            round_no=round_no,
        )
        # OT-7 净收益门已裁撤（10-29 用户：值不值得保留由 agent 在停止准则里
        # 自判——它看得见自己的 run_test 读数、目标与噪声带，机器不复核收益值）。
        # resolved.json tuning 节的 op_gain_threshold_pct 不再有判定方（resolver
        # 照旧透传落盘、档案留档；bank→0 是裁撤前两台落地的过渡值，自此成死
        # 配置）。这根杠的账：20＝装配遗留值毙掉 serial 28 的 +10.318%、bank=0
        # 后 serial 3 的 +21.555% 险过——两种命运全看读数够不够高。撤门后收益
        # 的诚实性归 OT-8 对账（critic 对账申报与机器记录），确定性归指纹门/
        # OT-6/机制清单
        # 写通道守卫的登记维度（A 案、serial 5 实锤、17 裁）：present＝已交卷，
        # 交卷＝写盘＋登记。登记只查事件流——_register_product 只落事件流不写
        # 摘要表（摘要表是「已登记不可改」守卫面、非登记事实源），两面认读见
        # _tuning_result_registered 自身
        facts["op_tuning_result_registered"] = self._tuning_result_registered(round_no)
        # 收口扣押面（11-04 批）：本轮契约欠账清单（``om.unresolved_contract_kinds``
        # 单点：``closure_withholds`` 判拒核账、pending_proposal 渲染、此处落
        # 键）。轮级事实经白名单进谓词输入（不进＝门只看得到 None＝恒放行）
        facts["op_unresolved_contracts"] = tuple(
            om.unresolved_contract_kinds(self.store, pm.OPERATOR_TUNING, round_no)
        )
        # 生效门批件（11-04 批）：本候选本轮最新未清的生效门判负
        # （``om.effectiveness_failure`` 取数，判据与清账规则见其自身）。
        # 消费方＝子状态机 ``_candidate_edit``（判负在案直出 REJECT_ENV_OR_
        # BUILD，防旧栈读数进审查）——不经白名单：``_advance_op_state`` 吃的
        # 是本函数原样输出，白名单只闸谓词侧的阶段冻结。只在判负在案时落键，
        # 没病不占冻结面
        eff_detail = (
            om.effectiveness_failure(
                self.store.tasks_by_state("failed"),
                self.store.tasks_by_state("succeeded"),
                op,
                round_no=round_no,
            )
            if op
            else None
        )
        if eff_detail:
            facts["effectiveness_failed"] = True
            facts["effectiveness_detail"] = eff_detail
        # 审计留痕（``op_prof_broken`` 同款）：收口判卷带着欠账/无章读数/未受审
        # 的任何一条＝轮次将被扣押面拦下——离线复算分得清「轮次没走完」与
        # 「收口被扣」。触发面＝谓词扣压的真实发生面：子状态机终态**或**收口
        # 产物已在盘（declared-only 形 op_state 尚在 OP_BASELINE 而谓词已拦，
        # 只认终态会漏记）。键控签名去重（``_record_plan_refusal`` 同款
        # reversed scan），签名按三条布尔事实拼——同一轮同一形态只记一次
        tuning_result_present = isinstance(
            self._json_or_none(
                self.run_dir / f"round-{round_no}" / "tuning" / "tuning_result.json"
            ),
            dict,
        )
        if (
            str(state.get("op_state")) in (om.ACCEPT, om.REJECT)
            or tuning_result_present
        ):
            withheld = om.closure_withholds(facts)
            # ⑥e 豁免：declared_negative=true 的判弃申报照走 :968 出口，不落扣押痕
            if withheld and not facts.get("op_negative_result"):
                signature = (
                    f"contracts={len(facts['op_unresolved_contracts'])}"
                    f":perf={bool(facts.get('perf_measured'))}"
                    f":critic={bool(str(facts.get('critic_verdict') or ''))}"
                )
                key = f"{round_no}:{signature}"
                for row in reversed(self.store.events(event_type="closure_withheld")):
                    if str((row.get("payload") or {}).get("key") or "") == key:
                        break
                else:
                    self.store.append_event(
                        "closure_withheld",
                        {
                            "key": key,
                            "reasons": [f"{path}: {reason}" for path, reason in withheld],
                        },
                        phase=pm.OPERATOR_TUNING,
                        round_no=round_no,
                    )
        return facts

    def _gate_still_refusing(self, gate: dict[str, Any]) -> bool:
        """净树门拒收章的实盘复核（``_op_facts`` 调；章来自 ``om.gate_failure_state``）。

        章记的是拒收**发生时**的现场；窗开与否按**此刻**的树说——章里的清单与
        实盘 ``tree_status`` 一字未变才认定「同一份失败必然复现」，继续停派。
        树已净、清单有变、章中的树不在可编辑清单里、状态探不出，都返回
        False＝窗关：下一 tick 自动重派基线复测自证，再拒落新章、窗按新章
        重开，自洽无死锁。复核失败一律不抛——探不出时窗关（派回去复测）与
        净树门执行器「探不出不拦」是同一条降级纪律：量不出的东西既不派任务
        也不拦任务，永远留给复测去说话。
        """
        from msagent.tuner_orchestrator.executors import patch as pt

        tree = str(gate.get("tree") or "")
        if not tree:
            return False
        try:
            trees = {str(item) for item in pt.editable_trees(self.deps)}
        except Exception:
            return False
        if tree not in trees:
            return False
        try:
            status = pt.tree_status(self.deps, tree)
        except Exception:
            return False
        if not status.is_git:
            return False
        return tuple(status.modified) == tuple(gate.get("modified") or ())

    def _tuning_result_registered(self, round_no: int) -> bool:
        """出：该轮 tuning_result.json 是否经登记（事件流查询、A 案）。

        两面认读：``intent_product_submitted``（SUBMIT_RESULT 申报面，router
        的 ``_register_product`` 落）∪ ``artifact_accepted``（人工接受面，cli
        ``accept_artifacts`` 落）——保人工路径：人工登记过的照过门。路径匹配
        ＝以标准相对路径 ``round-<轮号>/tuning/tuning_result.json`` 结尾——轮
        号在标准尾里带着，跨轮误认不可能；尾部对齐容 agent 申报的绝对路径/
        带前缀形态（分隔符按 posix 归一后比对，Windows 盘上开发的用例与跨
        平台的绝对路径申报都不过判），不容「别的文件」。机器写方排查
        （11-02）：控制面/执行器对 tuning_result.json 零写盘路径、唯一写方
        ＝agent 会话——本维度无机器方误拦面
        """
        rel = f"round-{round_no}/tuning/tuning_result.json"
        for event_type in ("intent_product_submitted", "artifact_accepted"):
            for row in self.store.events(event_type=event_type, limit=100000):
                path = str((row.get("payload") or {}).get("path") or "").replace(
                    "\\", "/"
                )
                if path.endswith(rel):
                    return True
        return False

    def _reset_on_caliber_change(
        self,
        round_no: int,
        state: dict[str, Any],
        stale: bool,
        tuning_dir: Any,
    ) -> dict[str, Any]:
        """基线口径与提案脱节即拨回 OP_BASELINE（``_op_facts`` 冻结前调用）。

        scope.json 是"基线量了什么口径"的记录。提案换了口径后，旧基线对后续每一步
        都是错的量尺——拿吞吐当耗时判收益，符号整个颠倒，而每一步都不报错（真机
        即如此翻车：kernel_avg_us=257.39 实为 E2E 吞吐，+8.1% 的噪声带被当成了
        收益空间）。``done("op.baseline")`` 挡得住"没建过基线"，挡不住"建过的那份
        口径已不对"，故显式拨回重测：轮次与重采预算一并归零，旧产物留在盘上
        （result 文件带时间戳，取最新即新口径的）。

        拨回同时处置**编辑现场**（2026-10 真机链路推演补的两颗雷）：

        1. 挂在本轮的编辑先回退——新口径的基线量的是未改动的实现，留着旧编辑
           量出来的是 edited vs edited，delta≈0 的假 no-gain 会把真能收的优化
           判死（真机 a15 即如此，当时靠人工手术回退）。
        2. 旧编辑轮次整体归档——重拨后 edit_round 从 1 起，而 rounds/1 里若还
           躺着旧 patch，CANDIDATE_EDIT 会不等新提案直接消费它；树已回退时
           patch 实际未应用，走完精度/性能得出的还是假 no-gain。

        REJECT 与 ACCEPT 不翻案：REJECT 的"调不动"与口径无关；ACCEPT 的轮已收
        （回灌都做完了），重开一轮是人的决定。另：这不是迁移表里的边——口径作废是
        外来的失效事件，与人工手术同性质，由协调器直接改状态文件。
        """
        if not stale:
            return state
        from msagent.tuner_orchestrator.phases import op_machine as om

        if state.get("op_state") in (om.OP_BASELINE, om.ACCEPT, om.REJECT):
            return state
        previous = state.get("op_state")
        edit_round = int(state.get("edit_round") or 1)
        revert_note = self._revert_round_edit(tuning_dir, edit_round)
        archive_note = self._archive_rounds(tuning_dir)
        state["op_state"] = om.OP_BASELINE
        state["edit_round"] = 1
        state["profile_retries"] = 0
        self._write_op_state(round_no, state)
        # 与其他迁移一样经事件落盘：迁移表里的边有 op_decision 可复算，这条外来
        # 失效边也该有名字。此前只改状态文件——真机 f3ed33d 恢复时 OP_PROFILE→
        # OP_BASELINE 静默发生，审计只能靠对照 op-r1.json 的写入时间线倒推。
        # 现场的回退与归档也一并记进去：它们是同一记拨回的外延，"树到底动没动"
        # 不该靠现场对账才能知道
        payload: dict[str, Any] = {
            "from": previous,
            "to": om.OP_BASELINE,
            "edit_round": 1,
        }
        if revert_note:
            payload["edit_reverted"] = revert_note
        if archive_note:
            payload["rounds_archived"] = archive_note
        self.store.append_event(
            "op_caliber_reset",
            payload,
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )
        return state

    def _reset_on_baseline_loss(
        self,
        round_no: int,
        state: dict[str, Any],
        plan: dict[str, Any] | None,
        scope: dict[str, Any] | None,
        tuning_dir: Any,
    ) -> dict[str, Any]:
        """基线读数丢失即拨回 OP_BASELINE 重测（``_op_facts`` 冻结前调用）。

        口径记录在（plan 与 scope 都在）而 ``baseline/`` 读数没了——崩溃残留，
        或半写清障的另一半（scope 归档那一半由 ``_reset_on_caliber_change``
        处置）。与口径脱节不同：量尺没换，本轮编辑量的仍是这把尺，故**只拨回
        重测**——不回退编辑、不归档轮次、轮次计数不动。重测落新读数文件后机器
        沿既有任务记录重走（机器段的基线/采集门禁按记录+产物放行），delta 因
        基线换了新文件自然重算。若在这里沿用口径拨回的破坏性处置，会把一份
        完好、只是没被消费的编辑也退掉，重走反而从 CANDIDATE_EDIT 白等一轮
        提案。

        死端的形状（残局枚举矩阵扫出）：CRITIC_GATE 上读数丢失，转移门等
        verdict、派发门等两份 result——都在等没有产出方的东西（那条死端由
        ``_reset_on_edit_loss`` 处置，本方法管的是基线这半边）。

        REJECT 与 ACCEPT 不翻案（理由同口径拨回）；OP_BASELINE 不拨——它的
        派发门自己会重派。判定口径与 freeze 共用
        ``om.baseline_reading_present``，不另写。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        if plan is None or scope is None:
            return state  # 无口径记录可依（scope 缺失走口径拨回的破坏性处置）
        if state.get("op_state") in (om.OP_BASELINE, om.ACCEPT, om.REJECT):
            return state
        if om.baseline_reading_present(tuning_dir):
            return state
        previous = state.get("op_state")
        state["op_state"] = om.OP_BASELINE
        self._write_op_state(round_no, state)
        # 事件命名与 op_caliber_reset 并列：外来失效边要留下名字，审计不该靠
        # 对照 op-r{N}.json 的写入时间线倒推（口径拨回归档过的教训）
        self.store.append_event(
            "op_baseline_loss_reset",
            {"from": previous, "to": om.OP_BASELINE},
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )
        return state

    def _reset_on_baseline_drift(
        self, round_no: int, state: dict[str, Any], tuning_dir: Any
    ) -> dict[str, Any]:
        """基线读数漂移即拨回重验（``_op_facts`` 冻结前调用；2b 基线漂移防御）。

        三方对账（``om.baseline_drift_state``：当前读数 vs 次新读数 vs 各轮
        perf.json 消费过的分母，±5% 任一面超线）＝同口径重采出的却是另一把尺。
        ``_reset_on_baseline_loss`` 的处置是「只拨回重测、轮次计数不动，delta
        因基线换了新文件自然重算」——重算出的正是拍板明令禁止的**跨态除法**：
        旧轮的 after_us 出自旧尺的时代，除以新基线后速度读数是分母的运气而不是
        改动的事实（1.95 r004：重采 729.288 vs 消费过的 630.674，+15.6% 分母
        虚高，+21.555% 的账因此悬空）。故沿用口径拨回的破坏性处置＝**重验制**：
        回退本轮编辑、旧轮整体归档、``edit_round`` 归 1——旧读数不对新尺入账，
        agent 在新尺下重走编辑轮；跨态除法结构上无从发生（归档后旧 after_us
        不在场）。**判定与拨回都在采集侧、不在 critic_gate**：漂移是量尺的事，
        等收益判定再看已经晚了。

        已对过账的读数（``op_baseline_drift_reset`` 事件里的 ``new_us``）不再拿
        它的「次新文件」面反复触发——拨回不删旧读数文件，没有这层对账，新轮在
        新尺下落账的每个 tick 都会再拨一次，候选永远走不进编辑态。

        REJECT/ACCEPT 不翻案（理由同口径拨回）；OP_BASELINE 不拨——消费侧的
        轮账归档只有在建好基线之后的态里才有意义。
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        if state.get("op_state") in (om.OP_BASELINE, om.ACCEPT, om.REJECT):
            return state
        reconciled = [
            ((row.get("payload") or {}).get("readings") or {}).get("new_us")
            for row in self.store.events(event_type="op_baseline_drift_reset")
        ]
        drift = om.baseline_drift_state(tuning_dir, reconciled)
        if drift is None or not drift["drift"]:
            return state
        previous = state.get("op_state")
        edit_round = int(state.get("edit_round") or 1)
        revert_note = self._revert_round_edit(tuning_dir, edit_round)
        archive_note = self._archive_rounds(tuning_dir)
        state["op_state"] = om.OP_BASELINE
        state["edit_round"] = 1
        state["profile_retries"] = 0
        self._write_op_state(round_no, state)
        # 事件命名与 op_caliber_reset / op_baseline_loss_reset 并列；三方读数与
        # 最大偏差一并入 payload——漂移拨回的「为什么」不该靠现场对账才能知道
        payload: dict[str, Any] = {
            "from": previous,
            "to": om.OP_BASELINE,
            "edit_round": 1,
            "readings": {
                "new_us": drift["new_us"],
                "previous_us": drift["previous_us"],
                "consumed_us": drift["consumed_us"],
            },
            "deviation_pct": drift["deviation_pct"],
        }
        if revert_note:
            payload["edit_reverted"] = revert_note
        if archive_note:
            payload["rounds_archived"] = archive_note
        self.store.append_event(
            "op_baseline_drift_reset",
            payload,
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )
        return state

    def _reset_on_edit_loss(
        self, round_no: int, state: dict[str, Any], tuning_dir: Any
    ) -> dict[str, Any]:
        """CRITIC_GATE 的当轮读数丢失即拨回 CANDIDATE_EDIT（``_op_facts`` 冻结前调用）。

        正常流进 CRITIC_GATE 必带着当轮读数——提交门四检查以"精度 pass 记录
        与 perf 读数与工作树同指纹"为接纳前提（proposal.py 直读 ``rounds/``），
        读数文件由测量（run_test）一并落盘。读数不在即残局（``rounds/`` 整棵
        被归档或误删）：CRITIC_GATE 的 delta 段"两份 result 不齐：等，不造"
        等的是此时没有产出方的东西（run_test 的状态门只放 CANDIDATE_EDIT），
        转移门又因 critic 产物键控失配而停留——三面皆空。拨回 CANDIDATE_EDIT
        重新走：agent 在会话里补测量、重新提交，提交门的指纹绑定拦得住空心
        提交。``edit_round`` 计数不动（已完成的轮次不抹账），同轮重落——最后
        落盘者赢，指纹对账核同轮覆盖。

        只动 CRITIC_GATE：OP_BASELINE 的基线/采集派发门有各自的产物背书、
        自己会重派；CANDIDATE_EDIT 无机器任务。编辑现场不回退——rounds/ 没了，
        回退所依的记录也一并没了，树上的改动由下一份提交的执行去对账。
        （四段收敛前此拨回挂在 OP_REVIEW，随①④换态到 CRITIC_GATE——
        死端的形状变了，防御不变。）
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        if state.get("op_state") != om.CRITIC_GATE:
            return state
        edit_round = int(state.get("edit_round") or 1)
        if om.round_result_present(tuning_dir, edit_round):
            return state
        state["op_state"] = om.CANDIDATE_EDIT
        self._write_op_state(round_no, state)
        self.store.append_event(
            "op_edit_loss_reset",
            {"from": om.CRITIC_GATE, "to": om.CANDIDATE_EDIT, "edit_round": edit_round},
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )
        return state

    def _revert_round_edit(self, tuning_dir: Any, edit_round: int) -> str:
        """把挂在本候选各编辑轮次上的工作树改动回退。

        入：``tuning_dir`` 该算子的产物目录、``edit_round`` 最后一个编辑轮次。
        出：回退说明；无挂起编辑时为空串。**失败不抛也不拦调用方**：基线执行器
        另有脏树门兜底，这里做不成的会以更准确的措辞在那里拦下。调用方两处——
        口径拨回（``_reset_on_caliber_change``）与 REJECT 弃候选
        （``_advance_op_state``）——要的都是"整棵树回干净"，故**聚合 1..edit_round
        各轮的记录**：``revert_tree`` 撤的是全部已跟踪改动（多轮累积一并洗掉），
        而新建文件的删除按名单走，只拿最后一轮的名单会漏掉早前轮次建的新文件。

        回退按 op.edit 落盘的记录来（``patch.py`` 的既有原语，此前一直没有调用
        方）：patch.diff 对应已跟踪改动，edit.json 的 ``untracked_not_in_diff``
        对应新建文件。机器只撤销自己记过账的改动——新建文件按名单逐个删、
        不属于这些轮次的未跟踪文件不碰，与 ``revert_tree`` 对主工作树的纪律一致。
        """
        from msagent.tuner_orchestrator.executors import patch as pt

        rounds = Path(tuning_dir) / "rounds"
        created: list[str] = []
        tree = ""
        found_patch = False
        for index in range(1, max(int(edit_round), 1) + 1):
            record = self._json_or_none(rounds / str(index) / "edit.json") or {}
            if (rounds / str(index) / "patch.diff").is_file():
                found_patch = True
            tree = tree or str(record.get("tree") or "")
            created += [str(name) for name in (record.get("untracked_not_in_diff") or [])]
        if not found_patch:
            return ""
        if not tree:
            tree, _mismatch = pt.resolve_tree(self.deps)
        if not tree:
            return "有 patch 而定位不到工程仓根，未回退"
        ok, detail = pt.revert_tree(
            self.deps,
            tree,
            scope=pt.SCOPE_DECLARED_MAIN,
            declared_root=tree,
            created=created,
        )
        return f"{'已按记录回退' if ok else '回退未成'}：{detail}"

    def _revert_degraded_round(
        self, round_no: int, inputs: dict[str, Any], measured_round: int
    ) -> str:
        """继续迭代前撤掉刚测完的劣化轮（0e56bd9 记账②的"轮间自动回退"）。

        入：``round_no`` 轮号、``inputs`` 已含子状态事实的冻结输入、
        ``measured_round`` 留在身后的编辑轮次。出：回退说明；不该撤或无可撤时为
        空串。**失败不抛也不拦迁移**：回退未成如实记进 ``op_decision`` 事件的
        ``degraded_revert`` 键，基线脏树门兜底——挡住迁移只会把"一轮劣化"升级
        成"一轮卡死"。

        判定取 ``op_iteration_state`` 该轮记录：``speedup_pct`` 为负且不在噪声带
        （带内的微小变化无可归因效应，撤了也测不出差别，白扰一次树）。注意这是
        **vs 冻结基线的累计口径**，不是该轮的边际贡献——本特性开启后留在树上
        的早前轮全是有意保留的，"累计为负"在正常路径上恰等于"最新轮把树拖过
        线"；即便历史上有回退未成的残轮，累计为负仍是保守合法的触发（撤掉最新
        轮不比留着差，且事件里点名了撤的是谁）。

        撤的是**这一轮**：反向应用 ``rounds/<N>/patch.diff`` 并按名单删该轮新建
        文件，早前轮次的有意叠加不动——整树洗（``_revert_round_edit``）会替提案
        方做掉"正收益轮要不要留着继续叠"的决策。与 REJECT 挂钩的分工：那边弃
        候选、现场全部作废；这边迭代还在继续，只拿走拖后腿的那一份。
        """
        from msagent.tuner_orchestrator.executors import patch as pt

        records = (inputs.get("op_iteration_state") or {}).get("rounds") or []
        record = next(
            (
                row
                for row in records
                if isinstance(row, dict)
                and int(row.get("round") or 0) == measured_round
            ),
            None,
        )
        if record is None:
            return ""
        speedup = record.get("speedup_pct")
        if not (isinstance(speedup, (int, float)) and speedup < 0):
            return ""
        if record.get("in_noise") is True:
            return ""

        selected = inputs.get("op_selected") or {}
        op = str((selected or {}).get("op") or "")
        round_dir = self.run_dir / f"round-{round_no}"
        tuning_dir = round_dir / "tuning" / op if op else round_dir / "tuning"
        rounds_dir = Path(tuning_dir) / "rounds" / str(measured_round)
        patch_path = rounds_dir / "patch.diff"
        if not patch_path.is_file():
            # 无挂起编辑可撤（残局路径 _reset_on_edit_loss 另行处置）——与 REJECT
            # 挂键的先例一致：无 patch 即无现场键
            return ""
        try:
            diff_text = patch_path.read_text(encoding="utf-8")
        except OSError as exc:
            return (
                f"第 {measured_round} 轮实测劣化（speedup {speedup}%），"
                f"读取该轮 patch 失败：{exc}"
            )
        edit_record = self._json_or_none(rounds_dir / "edit.json") or {}
        tree = str(edit_record.get("tree") or "")
        if not tree:
            tree, _mismatch = pt.resolve_tree(self.deps)
        if not tree:
            return (
                f"第 {measured_round} 轮实测劣化（speedup {speedup}%），"
                "定位不到工程仓根，未回退"
            )
        ok, detail = pt.revert_round(
            self.deps,
            tree,
            diff_text,
            run_dir=self.run_dir,
            created=[
                str(name) for name in (edit_record.get("untracked_not_in_diff") or [])
            ],
            scope=pt.SCOPE_DECLARED_MAIN,
            declared_root=tree,
        )
        word = "已回退该轮改动" if ok else "回退未成"
        return f"第 {measured_round} 轮实测劣化（speedup {speedup}%），{word}：{detail}"

    def _archive_rounds(self, tuning_dir: Any) -> str:
        """把旧编辑轮次整体挪走（``_reset_on_caliber_change`` 调）。

        出：归档目录名；本就没有 rounds/ 时为空串。挪走而非删除——旧 patch 是
        "上一口径纪元试过什么"的证据，判定复盘时还要看。
        """
        import shutil
        from datetime import datetime, timezone

        rounds = Path(tuning_dir) / "rounds"
        if not rounds.is_dir():
            return ""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = Path(tuning_dir) / f"rounds-{stamp}"
        shutil.move(str(rounds), str(target))
        return target.name

    def _record_plan_refusal(self, round_no: int, task: Any, result: Any) -> None:
        """plan 源任务因内容被拒收时落一条 ``op_plan_refused`` 事件（tick 调）。

        这是反馈回路的入口。执行器拒收走任务失败行，而 agent 侧唯一的失败通道
        （投影的 failed_proposals）只收提案路由出来的任务——协调器直派的
        op.perf/op.baseline 们不在其中，于是"提案被接纳"是 agent 收到的全部反馈
        （真机：卡钉门拦下 op.perf，四连败熔断，agent 侧 denied: 0）。
        事件经 ``om.active_plan_refusal`` 变成停派事实与提示词里的"在等什么"；
        解除条件是提案换内容（摘要比对），不靠任何清除动作。
        """
        import hashlib

        from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

        if task.kind not in _PLAN_SOURCED_KINDS:
            return
        if result.error_class != ERROR_CONTRACT:
            return
        op = str(task.params.get("op") or "")
        plan_path = self.run_dir / f"round-{round_no}" / "tuning" / op / "plan.json"
        try:
            digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        except OSError:
            # plan 不在，拒收无从键控；失败统计照走，熔断门不受影响
            return
        for row in reversed(self.store.events(event_type="op_plan_refused")):
            payload = row.get("payload") or {}
            if (
                int(row.get("round_no") or 0) == round_no
                and payload.get("kind") == task.kind
                and payload.get("plan_sha256") == digest
            ):
                return  # 同一份 plan 的同一类拒收已记过，不重复记
        self.store.append_event(
            "op_plan_refused",
            {
                "kind": task.kind,
                "error": str(result.error or "")[:800],
                "plan_sha256": digest,
            },
            phase=pm.OPERATOR_TUNING,
            round_no=round_no,
        )

    def _sync_collect_signature(
        self, round_no: int, state: dict[str, Any], tuning_dir: Any
    ) -> dict[str, Any]:
        """采集参数换了就重置重采计数（``_op_facts`` 在冻结前调用）。

        换一组参数重采是**新一轮尝试**，旧参数烧掉的重采预算不该顶死新参数的。
        真机正是这么死的：拒收字典形态的那版代码使 agent 重提期间重采计数照样
        自增，新计划到手时预算已烧光，采集一次都没派出去整候选就被拒了。
        签名只取 ``msopprof_args``——重试门针对的对象；同一份参数反复落盘不
        触发重置（同参数失败过两次，第三次也不会变好）。身份取数口归
        ``om.collect_args_signature`` 单点（刀三起与 bound 纪元推进判定同一
        身份函数——此处不带 ``work_dir``，重试门只看参数本身）
        """
        from msagent.tuner_orchestrator.phases import op_machine as om

        plan = self._json_or_none(tuning_dir / "plan.json") or {}
        signature = om.collect_args_signature(plan.get("msopprof_args"))
        if signature == state.get("collect_args_signature"):
            return state
        state["collect_args_signature"] = signature
        state["profile_retries"] = 0
        self._write_op_state(round_no, state)
        return state

    @staticmethod
    def _json_or_none(path: Any) -> dict[str, Any] | None:
        """入：``path`` 文件路径。出：解析后的 JSON 对象；不可读时为 None。"""
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _queued_count(self, kind: str) -> int:
        """入：``kind`` 动作类型。出：该类型处于排队状态的任务数。

        用于在途去重：规划器不知道上一个 tick 排的任务是否已执行，由调用方据此
        避免重复入队。
        """
        return sum(
            1 for row in self.store.tasks_by_state("queued") if row.get("kind") == kind
        )

    def _completed_kinds(self, phase: str, round_no: int) -> list[str]:
        """入：``phase`` 阶段、``round_no`` 轮号。
        出：该阶段该轮内已成功的任务类型列表（去重排序）。
        """
        kinds = {
            row["kind"]
            for row in self.store.tasks_by_state("succeeded")
            if row.get("phase") == phase and int(row.get("round_no") or 0) == round_no
        }
        return sorted(kinds)

    def _bench_reject_detail(self, round_no: int, op: str) -> str:
        """入：``round_no`` 拒绝迁移所在的轮、``op`` 被弃候选算子名。
        出：该轮该候选 ``op.baseline`` 基准失败的尾行合串（最近三笔，空串＝无）。

        结转注记用（``_carry_candidates_forward``），与连败账（``om.bench_failure_state``）
        分工不同：这里**不看身份章**——装刀前派发的旧行、换过 plan 的行同样
        要捞，AT 下一轮看到的"它为什么躺这儿"以事实末行为准，不以键控口径为
        准。按候选过滤是对 ``done_with`` 同一条纪律的镜像：只认"量的是当前
        这一份"。
        """
        from msagent.tuner_orchestrator.executors.base import ERROR_BUILD
        from msagent.tuner_orchestrator.phases import op_machine as om
        from msagent.tuner_orchestrator.tasks.model import Task

        rows = []
        for row in self.store.tasks_by_state("failed"):
            if row.get("phase") != pm.OPERATOR_TUNING:
                continue
            if int(row.get("round_no") or 0) != round_no:
                continue
            if row.get("kind") != "op.baseline":
                continue
            if row.get("error_class") != ERROR_BUILD:
                continue
            if str(Task.from_row(row).params.get("op") or "") != op:
                continue
            rows.append(row)
        if not rows:
            return ""
        rows.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
        return " / ".join(om.error_tail(r.get("error")) for r in rows[-3:])

    def _effectiveness_reject_detail(self, round_no: int, op: str) -> str:
        """入：``round_no`` 拒绝迁移所在的轮、``op`` 被弃候选算子名。
        出：该轮该候选最新一笔生效门判负的拒文（截 400 字；空串＝无）。

        生效门批件（结转注记用，``_carry_candidates_forward`` 调）：rebuild
        生效探针判负的拒文带期望件、实际加载账摘录与三条核对出路——env_or_
        build 复活材料随候选全文入档，下一轮归因会话不必考古任务表。取最新
        一笔（行序按完成时间，与 ``_bench_reject_detail`` 同一条「以盘面末笔
        为准」纪律：不看身份章、不重算指纹）：判负后修环境重测成功即账清，
        候选不会以 env_or_build 拒因躺进池子，本取数笔自然用不上。截 400 字
        与 ``_origin_failures`` 的失败提案节同长——可执行指引段必须完整在内。
        """
        import json

        from msagent.tuner_orchestrator.phases import op_machine as om
        from msagent.tuner_orchestrator.tasks.model import Task

        rows = []
        for row in self.store.tasks_by_state("failed"):
            if row.get("phase") != pm.OPERATOR_TUNING:
                continue
            if int(row.get("round_no") or 0) != round_no:
                continue
            if row.get("kind") not in ("op.accuracy", "op.perf"):
                continue
            if str(Task.from_row(row).params.get("op") or "") != op:
                continue
            try:
                metrics = json.loads(row.get("metrics_json") or "{}")
            except ValueError:
                metrics = {}
            if not isinstance(metrics, dict):
                metrics = {}
            if metrics.get("failure_stage") != om.EFFECTIVENESS_STAGE:
                continue
            rows.append(row)
        if not rows:
            return ""
        rows.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
        return str(rows[-1].get("error") or "")[:400]

    def _under_threshold_facts(self, round_no: int, op: str) -> dict[str, Any]:
        """入：``round_no`` 拒绝迁移所在的轮、``op`` 被弃候选算子名。
        出：杠下读数与 patch 定位（``speedup_pct`` / ``baseline_us`` /
        ``after_us`` / ``edit_round`` / ``patch``，读不到读数为空字典）。

        2a 杠下不丢档的取数笔（``_carry_candidates_forward`` 结转注记用）：
        杀候选的那笔读数取 ``rounds/<i>/perf.json`` 的末笔（OT-6 同款
        ``speedup_pct`` 口径，读数件随轮留档不删），patch 定位指到同一子轮。
        与 ``_bench_reject_detail`` 同一条「以盘面末笔为准」纪律：不重算指纹
        ——结转注记是给下一轮归因的复活素材，不是门禁判据；对账需求由
        ``edit_round`` 兜底，按它可复核到原始件。
        """
        import json

        rounds_dir = self.run_dir / f"round-{round_no}" / "tuning" / op / "rounds"
        facts: dict[str, Any] = {}
        if not rounds_dir.is_dir():
            return facts
        latest: tuple[int, dict[str, Any]] | None = None
        # 数值序扫子轮（字典序会把 rounds/10 排到 rounds/2 前，末笔取错）
        for child in sorted(
            (c for c in rounds_dir.iterdir() if c.name.isdigit() and c.is_dir()),
            key=lambda c: int(c.name),
        ):
            try:
                record = json.loads(
                    (child / "perf.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(record, dict):
                continue
            speedup = record.get("speedup_pct")
            if isinstance(speedup, bool) or not isinstance(speedup, (int, float)):
                continue
            latest = (int(child.name), record)
        if latest is None:
            return facts
        index, record = latest
        facts["speedup_pct"] = record["speedup_pct"]
        for key in ("baseline_us", "after_us"):
            value = record.get(key)
            if not isinstance(value, bool) and isinstance(value, (int, float)):
                facts[key] = value
        facts["edit_round"] = index
        if (rounds_dir / str(index) / "patch.diff").is_file():
            facts["patch"] = (
                f"round-{round_no}/tuning/{op}/rounds/{index}/patch.diff"
            )
        return facts

    def _load_resolved(self) -> dict[str, Any]:
        """出：``baseline/resolved.json`` 的内容；尚未解析时为空字典。"""
        import json

        path = self.run_dir / "baseline" / "resolved.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _load_phase_state(self) -> pm.PhaseState:
        """出：从控制态恢复的阶段状态；新 run 则为初始状态。

        恢复而非重置，是断点续跑的基础。优先读 ``state/phase.json``——它含阻塞来源
        与迁移历史，而控制态只有阶段与轮号。缺了阻塞来源，``--unblock`` 会回落到
        INIT 而非被阻塞的那个阶段，已完成的工作全部重来。
        """
        run = self.store.get_run()
        if not run:
            self.store.create_run(
                model=str(self.params.get("model", "")),
                intent=self.params.get("intent"),
                budget_minutes=self.params.get("budget_minutes"),
            )
            self._write_intent()
            self._emit_domain_skip_event()
            return pm.PhaseState(phase=pm.INIT, round_no=1)

        snapshot = self._read_phase_snapshot()
        if snapshot is not None:
            # 以控制态的阶段与轮号为准（它是单写者 advance 的落点），其余字段取快照
            snapshot.phase = run.get("current_phase") or snapshot.phase
            snapshot.round_no = int(run.get("round_no") or snapshot.round_no)
            return snapshot
        return pm.PhaseState(
            phase=run.get("current_phase") or pm.INIT,
            round_no=int(run.get("round_no") or 1),
            stop_reason=run.get("stop_reason"),
        )

    def _read_phase_snapshot(self) -> pm.PhaseState | None:
        """出：``state/phase.json`` 还原的阶段状态；不可读时为 None。"""
        import json

        path = self.run_dir / "state" / "phase.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            return pm.PhaseState.from_dict(data)
        except (TypeError, KeyError):
            return None

    def _write_intent(self) -> None:
        """出：无（把意图写入 ``state/intent.json``）。

        意图是 INIT 门禁的输入，须以磁盘产物形式存在：控制态记录只在库内，而判定
        输入的冻结一律从产物读取，这样离线重放不依赖数据库。
        """
        intent = self.params.get("intent")
        if not isinstance(intent, dict):
            return
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        atomic_write_json(self.run_dir / "state" / "intent.json", intent)

    def _persist_phase_state(self) -> None:
        """出：无（把阶段游标与轮号写回控制态，并把完整阶段状态落盘）。

        控制态只存当前阶段与轮号；而阻塞来源、阻塞原因与迁移历史同样要跨进程保留
        ——``--unblock`` 要回到被阻塞的那个阶段，缺了来源就只能回落到 INIT，已完成
        的工作全部重来（真机实测即如此）。
        """
        self.store.enter_phase(self.machine.phase, self.machine.round_no)
        fields: dict[str, Any] = {
            "current_phase": self.machine.phase,
            "round_no": self.machine.round_no,
        }
        if self.machine.state.stop_reason:
            fields["stop_reason"] = self.machine.state.stop_reason
        self.store.update_run(**fields)
        self._write_phase_snapshot()

    def _write_phase_snapshot(self) -> None:
        """出：无（把阶段状态写入 ``state/phase.json``）。"""
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        try:
            atomic_write_json(
                self.run_dir / "state" / "phase.json", self.machine.state.to_dict()
            )
        except OSError:
            pass  # 落盘失败不应中断循环；恢复时会回落到控制态里的阶段与轮号

    def _record_stop(self, reason: str, detail: str = "") -> None:
        """入：``reason`` 停止原因、``detail`` 说明。出：无（写入事件与 run 状态，
        并按需回收服务；``closed`` 终态再自动退役清理）。"""
        self.store.append_event(
            "run_stopped",
            {"reason": reason, "detail": detail},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )
        self.store.update_run(stop_reason=reason)
        self._release_service(reason)
        if reason == "closed":
            self._auto_retire_on_close()

    def _auto_retire_on_close(self) -> None:
        """收口终态自动收走自己的东西（retire 自动化面、170606 事故根治步）。

        退役 run 的账内改动跨 run 遗留共享树，此前的闭环依赖人记得跑
        ``retire``——人工兜底里的「残余＝run 产物」误判曾 rm -rf 整目录
        删掉出厂标配（115 run B 三连崩的根因）。账本完整性刀让机器清得
        干净，本钩子让「清」这个动作不再等人：``closed`` 当刻自动按账
        回退树面＋盘点产物（**不带 purge**：产物删除留显式——mtime 严侧
        分界防得住「被后续构建覆盖」、防不住「被别的 run 复用」，那层
        留人裁）。``blocked``/``budget_exhausted``/``paused``/``stalled``
        停泊不触发（resume 还要续跑，清了就把停泊 run 的工作毁了）。
        fail-soft：清理异常不拦收口——收口是判定结论，清理是善后；失败
        落 ``auto_retire_failed`` 事件留痕，人工补跑 ``retire`` 即可。
        """
        try:
            from msagent.tuner_orchestrator import retire as retire_mod

            retire_mod.retire_run(
                self.store,
                self.run_dir,
                purge=False,
                deps=ExecutorDeps(run_dir=self.run_dir),
            )
        except Exception as exc:  # noqa: BLE001
            self.store.append_event(
                "auto_retire_failed",
                {"error": str(exc)},
                phase=self.machine.phase,
                round_no=self.machine.round_no,
            )

    def _release_service(self, reason: str) -> None:
        """入：``reason`` 停止原因。出：无（停止服务并释放租约）。

        非正常结束时（阻塞、停滞、预算耗尽）与收口（closed）都经此回收——服务
        占着共享集群的计算卡与端口，不释放会使下一个 run 在预检阶段被端口占用
        拦住，而排查方向完全指向别处。收口路径原以为「CLOSE 阶段本就会派停服
        任务」，实际 CLOSE tick 永远不来（run 循环见 stop_reason 即退出），
        0.5B 收口后服务一直占着——故收口当刻在 ``_apply_decision`` 内同步调用
        本方法；``_close`` 规划器的 service.stop 派发只作 resume 兜底路径。

        以 ``keep_service_on_stop`` 关闭该行为：阻塞后若要连上服务排查现场，
        保留它比产物更直接。默认回收，因为"下一个 run 被莫名拦住"的代价高于
        "少一次现场排查"，且日志与产物都已落盘。
        """
        if self.params.get("keep_service_on_stop"):
            return
        manager = self.deps.services
        if manager is None or not manager.is_running():
            return
        stopped = manager.stop()
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.append_event(
            "service_released",
            {"reason": reason, "stopped": stopped},
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def _emit_phase_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """入：``event_type`` 事件类型、``payload`` 事件内容。出：无（写入事件流）。

        阶段机经本回调发事件，故判定输入随事件落盘，离线重放据此重算迁移。
        """
        self.store.append_event(
            event_type,
            payload,
            phase=self.machine.phase,
            round_no=self.machine.round_no,
        )

    def close(self) -> None:
        """出：无（释放租约与数据库连接）。"""
        for lease in self.resources.active_leases():
            self.resources.release(lease)
        self.store.close()
