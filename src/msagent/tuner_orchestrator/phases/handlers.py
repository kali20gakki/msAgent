"""确定性阶段的任务规划。

协调器每个 tick 问本模块一次："当前阶段、当前进度下，接下来该派什么任务"。本模块
返回待派发的任务列表，返回空列表表示本阶段已无可派之事——此时由出口谓词判断是
停留还是迁移。

**进度从已完成的任务推断**，不另设进度字段：已成功任务的类型集合即进度。这使得
中断恢复后无需额外状态即可接续——重新规划时已完成的步骤自然不再出现。

**每个 tick 只推进一步**。基准测试要跑三轮，便是连续三个 tick 各派一轮，而非一次
派三个；这样任一轮失败都能被独立观察与重试，且阶段迁移的栅栏始终有机会介入。

**不做阶段判定**。本模块只回答"派什么"，不回答"能不能走"——后者属出口谓词。
两者分开后，任务规划可以单测，而迁移判定保持可重放。

P1 范围内只规划八个确定性阶段。归因与算子调优中的判断类动作仍由 AI 会话承担，
协调器在这些阶段的入口交接并暂停；回灌（REDEPLOY）自批次 5 起有了执行器通道
（五类来源中三类自动执行、两类 dry-run 后交人工），人工回传产物的路径保留。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import domain_machine as dm
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state import envsnap
from msagent.tuner_orchestrator.tasks.model import Task, make_task_id

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = [
    "HANDOFF_PHASES",
    "MIXED_PHASES",
    "PlanContext",
    "effective_projection_params",
    "plan_tasks",
]

# 由 AI 会话承担判断、协调器不为其规划确定性任务的阶段。
#
# **OPERATOR_TUNING 不在此列**：它是混合通道——确定性动作（采集、精度、性能、
# 停止准则、审查）由协调器按子状态机直派，判断类动作（机制选择、Bound 判定、
# 写 patch）由 AI 提案。两者在同一阶段内交替，故它既要规划任务、也要调起会话。
HANDOFF_PHASES: frozenset[str] = frozenset(
    {pm.F_DISTILL, pm.G_PLAN, pm.REDEPLOY}
)

# 混合通道阶段：既规划确定性任务，也在判断类子状态调起会话。
MIXED_PHASES: frozenset[str] = frozenset({pm.OPERATOR_TUNING})

# 性能测试的轮数：5 轮——首轮弃为 warmup、4 轮入统计。
# 中位数与 IQR/MAD 带都至少要三个样本，极小 N 下 MAD 会退化（多数轮同值时为 0）、
# IQR 被单个离群轮抬宽；5 轮是「5-7 轮取中位」的下沿（轮件不足 4 只时汇总面
# 不弃首轮、全量入统计，旧 run 续走不受影响）。golden 仍 3 轮——精度底座与
# 吞吐统计是两把尺，轮数不同型（底座法两两互比 3 份即饱和）。
PERF_ROUNDS = 5

# golden（精度底座）的采样轮数。判读端的底座法要 >=2 份基线 golden 两两互比建
# 底座分布（下沿取逐对最低一致率），三份与 skill 线同型。此前基线侧只单发一份、
# 产物又落固定路径 golden.json——判读端的多基线分支成死代码，底座一致率只能拿
# 无任何轮数支撑的缺省 1.0 充数。
GOLDEN_ROUNDS = 3

# 单阶段单轮内允许的服务启动次数。服务被外部停掉或异常退出时需重启，但反复
# 重启仍不存活说明环境有问题，应交由 BL-1 门禁判阻塞而非无限重启。
MAX_SERVICE_STARTS = 3


class PlanContext:
    """规划所需的上下文。

    入参 ``store`` 用于查询已完成任务（即进度），``inputs`` 为本 tick 冻结的谓词
    输入（产物存在性等事实），``resolved`` 为已解析配置，``params`` 为 run 级参数
    （轮次上限、目标收益、数据集路径等）。
    """

    def __init__(
        self,
        store: StateStore,
        *,
        phase: str,
        round_no: int,
        inputs: dict[str, Any],
        resolved: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        code_since: str = "",
    ) -> None:
        self.store = store
        self.phase = phase
        self.round_no = round_no
        self.inputs = inputs
        self.resolved = resolved or {}
        self.params = params or {}
        # 代码分界点（``Coordinator._observe_code_identity`` 落的）：重试门与
        # 次数上限据它只数**这份代码判定的成功**。缺省空串=无分界，全算——
        # 与失败计数同一降级方向
        self.code_since = code_since
        self._done: dict[str, int] | None = None

    def store_skip_domains(self) -> frozenset[str] | None:
        """出：本 run 的域 agent 跳过名单；键缺席（老 run）＝None＝全跳过
        （行为与改造前一致）；在场＝名单集（空集＝全跑）。"""
        raw = self.params.get("skip_domains")
        if raw is None:
            return None
        if isinstance(raw, (list, tuple)):
            return frozenset(str(name) for name in raw)
        return frozenset()

    def done_counts(self) -> dict[str, int]:
        """出：本阶段本轮内各类型已成功的任务数。

        进度即由此推断，故只统计成功者——失败与取消的任务不算进度，会被重新规划。
        """
        if self._done is None:
            counts: dict[str, int] = {}
            for row in self.store.tasks_by_state("succeeded"):
                if row.get("phase") != self.phase:
                    continue
                if int(row.get("round_no") or 0) != self.round_no:
                    continue
                kind = row["kind"]
                counts[kind] = counts.get(kind, 0) + 1
            self._done = counts
        return self._done

    def done(self, kind: str) -> bool:
        """入：``kind`` 任务类型。出：该类型在本阶段本轮是否已成功过。"""
        return self.done_counts().get(kind, 0) > 0

    def count(self, kind: str) -> int:
        """入：``kind`` 任务类型。出：该类型在本阶段本轮已成功的次数。"""
        return self.done_counts().get(kind, 0)

    def count_since_code(self, kind: str) -> int:
        """入：``kind`` 任务类型。出：代码分界点之后该类型已成功的次数。

        与 :meth:`count` 的差别在**谁的账**：``count`` 数本阶段本轮的成功总数，
        服务幂等停派（复用也算数——那件工作确实做过了，重做只是浪费）；本方法
        只数**这份代码判定的成功**，服务重试门与次数上限。混用的后果：
        旧代码把"msprof 退 0 无 CSV"记成功又被幂等复用三次，四条成功行顶住
        重试门（上限 2）——门永远关死，重采预算再怎么加都轮不到派发。旧代码
        判下的成功对新代码不是事实，正如旧代码的失败不压新代码的计数
        （见 ``Coordinator._observe_code_identity``）。无分界点时全算。
        """
        from msagent.tuner_orchestrator.state import codeid

        rows = [
            row
            for row in self.store.tasks_by_state("succeeded")
            if row.get("phase") == self.phase
            and int(row.get("round_no") or 0) == self.round_no
            and row.get("kind") == kind
        ]
        return len(codeid.rows_since(rows, self.code_since))

    def done_by_current_code(self, kind: str) -> bool:
        """入：``kind`` 任务类型。出：**这份代码**是否已成功过该类型。

        ``done`` 的账本语义是"这件事做过了"，本方法是"当前代码
        认可这件事做过"。控制面代码升级后，旧代码的成功行不再顶住派发门——
        判据换了语义（如 ④ 的可比性、⑥ 的收敛批）或修了把"空转"记成功的缺陷
        时，重派让新代码把那件事按新语义再做/再判一遍（机器已过该阶段的
        罕见形态无法靠重派自愈，须人工作废旧成功记录）。与派发层幂等复用面
        （dispatcher 的 code-aware 复用）互补：那边
        管"同一份代码不重复做"，这边管"换了代码的旧成功不顶门"。无分界点时
        全算——降级方向与 :meth:`count_since_code` 一致。
        """
        return self.count_since_code(kind) > 0

    def done_with(self, kind: str, matches: dict[str, Any]) -> bool:
        """入：``kind`` 任务类型、``matches`` 须逐项相等的派发参数。出：是否存在
        参数匹配的成功记录。

        ``done`` 只知道"成功过"，不知道成功时量的是哪一份产物。口径拨回归档了
        旧 rounds/、编辑翻了轮、同轮重测换了结果文件——旧成功记录就成了顶住
        派发门的空账（曾如此卡死：op.accuracy 的成功记录还在，产物已随
        rounds/ 挪进归档目录，机器停在 OP_ACCURACY 空转）。此方法按派发时落库
        的参数比对，与 ``op_baseline_stale``、拒收的 plan_sha256 同一键控思想：
        **解除只认"量的是当前这一份"**。
        """
        from msagent.tuner_orchestrator.tasks.model import Task

        for row in self.store.tasks_by_state("succeeded"):
            if row.get("phase") != self.phase:
                continue
            if int(row.get("round_no") or 0) != self.round_no:
                continue
            if row.get("kind") != kind:
                continue
            params = Task.from_row(row).params
            if all(params.get(key) == value for key, value in matches.items()):
                return True
        return False

    def gateway_backoff_remaining_s(self, kind: str) -> float:
        """入：``kind`` 任务类型。出：还需等待的秒数（0＝可以立即派发）。

        按本阶段本轮该 kind 最近一次失败起、往回数**连续** ``error_class==
        ERROR_GATEWAY_TRANSIENT`` 的失败簇长度，算递增退避（1→2→4→8 分钟，
        封顶 8 分钟）——借鉴网络客户端的退避重试，给共享网关自愈窗口
        （~5 分钟）留够时间，不是放宽真错误的判定：簇被任何非瞬时网关失败
        打断即清零（真错误仍按原节奏快速触发 L4 熔断，不受本退避影响）。
        """
        from msagent.tuner_orchestrator.executors.base import ERROR_GATEWAY_TRANSIENT

        rows = [
            row
            for row in self.store.tasks_by_state("failed")
            if row.get("phase") == self.phase
            and int(row.get("round_no") or 0) == self.round_no
            and row.get("kind") == kind
        ]
        if not rows:
            return 0.0
        rows.sort(key=lambda r: str(r.get("finished_at") or r.get("created_at") or ""))
        streak = 0
        for row in reversed(rows):
            if row.get("error_class") != ERROR_GATEWAY_TRANSIENT:
                break
            streak += 1
        if streak == 0:
            return 0.0
        last_finished = rows[-1].get("finished_at") or rows[-1].get("created_at")
        if not last_finished:
            return 0.0
        try:
            finished_at = datetime.fromisoformat(str(last_finished))
        except ValueError:
            return 0.0
        schedule_s = (60.0, 120.0, 240.0, 480.0)
        delay_s = schedule_s[min(streak - 1, len(schedule_s) - 1)]
        elapsed_s = (datetime.now(timezone.utc) - finished_at).total_seconds()
        return max(0.0, delay_s - elapsed_s)

    def next_seq(self) -> int:
        """出：本轮内下一个任务的序号（用于生成任务标识）。

        走预留计数器（``store.next_task_seq``）而非按 ``tasks_by_round`` 行数
        推算：通道 pending 缓冲里的任务行还没落库，按行数算会撞号。
        """
        return self.store.next_task_seq(self.round_no)

    def metrics_all(self, kind: str) -> list[dict[str, Any]]:
        """入：``kind`` 任务类型。出：本阶段本轮内该类型各次成功执行的指标列表。

        **前序任务的结论要从这里取，不要从 run 级参数取。** run 级参数由命令行给出，
        没有哪一步会往里回写；而执行器的结论（精度是否通过、哪轮有失败请求）记在
        任务行的指标里。曾因混淆这两者使 ``precision_pass`` 恒为假——它由
        ``report.golden_compare`` 算出，却从 run 级参数读，于是每轮都被记成精度回归。
        """
        result: list[dict[str, Any]] = []
        for row in self.store.tasks_by_state("succeeded"):
            if row.get("phase") != self.phase:
                continue
            if int(row.get("round_no") or 0) != self.round_no:
                continue
            if row.get("kind") != kind:
                continue
            metrics = self.store.task_metrics(row["task_id"])
            if metrics:
                result.append(metrics)
        return result

    def metric(self, kind: str, key: str, default: Any = None) -> Any:
        """入：``kind`` 任务类型、``key`` 指标名、``default`` 缺省值。
        出：该类型最后一次成功执行的该项指标。
        """
        records = self.metrics_all(kind)
        for metrics in reversed(records):
            if key in metrics:
                return metrics[key]
        return default

    def task(
        self,
        kind: str,
        params: dict[str, Any] | None = None,
        *,
        resources: list[str] | None = None,
        side_effects: list[str] | None = None,
        timeout_sec: int = 0,
    ) -> Task:
        """构造一个任务。

        入：``kind`` 动作类型、``params`` 动作参数、``resources`` 需占用的资源名、
        ``side_effects`` 副作用类别、``timeout_sec`` 超时秒数。
        出：:class:`Task`，阶段与轮号取自本上下文，来源标记为协调器。
        """
        return Task(
            task_id=make_task_id(self.round_no, kind, self.next_seq()),
            kind=kind,
            phase=self.phase,
            round_no=self.round_no,
            params=params or {},
            requires_resources=resources or [],
            side_effects=side_effects or [],
            timeout_sec=timeout_sec,
            origin="coordinator",
        )


def plan_tasks(context: PlanContext) -> list[Task]:
    """规划当前阶段的下一步任务。

    入：``context`` 规划上下文。
    出：待派发的任务列表；空列表表示本阶段无可派之事，交由出口谓词判断去留。
    """
    if context.phase == pm.E_PRIME_REPROFILE and context.inputs.get(
        "kernel_impl_agent"
    ):
        return _kernel_agent_plan(context)
    handler = _HANDLERS.get(context.phase)
    if handler is None:
        return []
    return handler(context)


# ---------------------------------------------------------------- 各阶段


def _init(context: PlanContext) -> list[Task]:
    """INIT 阶段无可派任务。

    意图与目标来自用户输入，不是可执行动作；本阶段只等输入齐备后由出口谓词放行。
    """
    return []


def _preflight(context: PlanContext) -> list[Task]:
    """PREFLIGHT：解析配置 → 核对环境事实 → 检查 AISBench 环境 → 落版本快照。

    解析须先完成——后续两个阶段的全部参数都来自它，环境核对也要用其中的模型路径
    与端口。版本快照排最后：复用前两步已探到的 torch_npu 解释器，不重新探测。
    """
    if not context.done("env.resolve"):
        return [
            context.task(
                "env.resolve",
                {
                    "config": context.params.get("config", "e2e_config.yaml"),
                    "npu_devices": context.params.get("npu_devices"),
                    "port": context.params.get("port"),
                    "cwd": context.params.get("cwd"),
                },
            )
        ]
    if not context.done("env.preflight_check"):
        return [
            context.task(
                "env.preflight_check",
                {
                    "resolved": context.resolved,
                    "tools": context.params.get("tools"),
                    "dataset": context.params.get("custom_dataset_path"),
                },
            )
        ]
    if not context.done("env.check_aisbench"):
        return [
            context.task(
                "env.check_aisbench",
                # 环境激活命令与解释器取自已解析配置的 aisbench 段，由执行器就地
                # 探测与取用。此前这两项只从 run 级参数读，而参数没有产出方——
                # 用户在 e2e_config.yaml 里配的 env_cmd 从未生效过。
                {"resolved": context.resolved},
            )
        ]
    if not context.done("env.versions"):
        return [context.task("env.versions", {"resolved": context.resolved})]
    return []


def _baseline(context: PlanContext) -> list[Task]:
    """BASELINE：起服务 → golden → 三轮 perf → 汇总 → 基线摘要。

    服务启动后不再停止：采集阶段复用同一实例，重启会使采集与基线不同口径。
    三轮 perf 逐 tick 各派一轮，任一轮失败可独立重试。
    """
    resolved = context.resolved
    # 服务须按**当前是否存活**规划，不能只看任务史：恢复时服务可能已被外部停掉
    # （或被 Reconciler 当孤儿清理），此时 service.start 虽在史中为成功，服务却
    # 不在——若不重启，后续度量会打到一个没在监听的端口，表现为"产物缺失"而非
    # "服务未运行"，真因被掩盖。
    service_alive = bool(context.inputs.get("service_healthy")) and bool(
        context.inputs.get("serve_pid_present")
    )
    if not context.done("service.start") or not service_alive:
        # 反复重启仍不存活时不再规划，交由 BL-1 门禁判阻塞——那才是正确结局。
        # 上限只数这份代码下的启动：换了代码重装后旧的启动次数不该压死重启额度
        if context.count_since_code("service.start") < MAX_SERVICE_STARTS:
            return [
                context.task(
                    "service.start",
                    {
                        "resolved": resolved,
                        "health_timeout_sec": _health_timeout(context),
                        # 已有存活实例时复用；此处是"不存活"路径，故需真正启动
                        "reuse_running": True,
                    },
                    resources=["service", "port"],
                    side_effects=["service_lifecycle"],
                )
            ]
        return []

    bench_params = {"resolved": resolved, "scope": "baseline"}
    dataset = context.params.get("custom_dataset_path")
    if dataset:
        # golden 逐 tick 各派一轮（关联项 3）：三份基线采样是判读端底座法的输入，
        # 少于两份时「两两互比建底座」无从谈起。序号接着已完成的轮次，产物互不
        # 覆盖——单发时代的固定路径覆盖写正是底座法静默死的病灶。
        golden_done = context.count("bench.golden")
        if golden_done < GOLDEN_ROUNDS:
            return [
                context.task(
                    "bench.golden",
                    {
                        **bench_params,
                        "custom_dataset_path": dataset,
                        "repeat": golden_done + 1,
                    },
                    resources=["service"],
                )
            ]
    # 未提供问答数据集。正常流程不会出现——PF-8 在预检阶段即已拦住，故此处不
    # 派 golden 而继续推进 perf；若最终仍缺精度底座，BL-2 会在基线摘要组装完成
    # 后指出。

    # 环境快照紧贴第一轮 perf 之前，与复测侧同一位置——**两份快照必须是同一种
    # 测量**：若基线侧采在起服务之前，服务常驻内存那一项基线侧恒为"未采到"而复测侧
    # 有值，该项就永远无从比较。采在度量之后则失去"复测前环境如何"这个口径。
    if not context.done("env.snapshot"):
        return [context.task("env.snapshot", {"scope": "baseline", "phase": "before"})]

    perf_done = context.count("bench.perf")
    if perf_done < PERF_ROUNDS:
        return [
            context.task(
                "bench.perf",
                {**bench_params, "repeat": perf_done + 1},
                resources=["service"],
            )
        ]
    # 汇总与摘要按 done_by_current_code 判：它们是判据的组装面，
    # 换代码＝换判据语义（perf 的执行面则照旧 done——测量的"做过"不随控制面
    # 代码变）
    if not context.done_by_current_code("bench.aggregate"):
        return [context.task("bench.aggregate", {"scope": "baseline"})]
    # 底座互比：>=2 份基线 golden 交判读端两两互比，下沿（逐对最低
    # 一致率）作为 golden_baseline_consistency 的实测值——BL-4 门要的非空值
    # 自此有产出方，不再是无轮数支撑的缺省 1.0。不带 optimized（基线侧没有可
    # 比的候选），判读端自动走「仅建底座」分支；单份或无 golden 时不派——一份
    # 无从互比，摘要面走退化值。
    baseline_goldens = _golden_indexes(context.store.run_dir, "baseline")
    if (
        len(baseline_goldens) >= 2
        and not context.done_by_current_code("report.golden_compare")
    ):
        return [
            context.task(
                "report.golden_compare",
                {
                    "scope": "baseline",
                    "baseline": [
                        str(context.store.run_dir / rel) for rel in baseline_goldens
                    ],
                },
            )
        ]
    if not context.done_by_current_code("report.baseline_summary"):
        # 底座一致率取自底座互比任务的指标（判定字段须有产出方，不从 run 级参数
        # 兜底）；互比不在场（单份 golden／无 golden）时按 1.0 记——单份无从
        # 不自洽，BL-4 门要的是非空值，此处给的是退化而非实测。
        # 指标是判读端百分比口径（98.5 类），字段是 skill 线分数口径（0.97/1.0、
        # yk 面满分＝1.0）——读处边界换算 /100；退化值 1.0 分数标本就对。
        golden_floor = context.metric("report.golden_compare", "baseline_floor")
        golden_consistency = 1.0 if golden_floor is None else float(golden_floor) / 100.0
        return [
            context.task(
                "report.baseline_summary",
                {
                    "resolved": resolved,
                    "golden_consistency": golden_consistency,
                },
            )
        ]
    return []


def _profile(context: PlanContext) -> list[Task]:
    """PROFILE / E_PRIME_REPROFILE：清理旧数据 → 计划 → 逐负载采集与解析 →
    校验（首采与 KERNEL 内重测共用同一执行链；重测由该相位谓词按新鲜度
    决定是否真的重采）。

    采集与解析按负载逐个推进：两者都是长耗时动作，且解析须在采集之后，合在一个
    tick 内会使失败难以定位。

    **清理排在最前而非最后**：它删的是若干轮之前的原始数据，放在队首或队尾语义
    相同；但放队尾永远等不到自己的 tick——校验执行完的那个 tick 门禁即全通、阶段
    当即迁走。且单卡原始数据可达数 GB，十轮就会占满磁盘。放在采集前还有个附带
    好处：腾出空间再采，而不是采完才发现没地方放。
    """
    if not context.done("profile.cleanup"):
        return [
            context.task(
                "profile.cleanup",
                {
                    "round_no": context.round_no,
                    "keep_rounds": context.params.get("keep_raw_rounds", 2),
                },
            )
        ]
    if not context.done("profile.plan"):
        return [
            context.task(
                "profile.plan",
                {
                    "resolved": context.resolved,
                    "round_no": context.round_no,
                    "baseline_throughput": context.params.get("baseline_throughput"),
                },
            )
        ]

    loads = _planned_loads(context)
    collected = context.count("profile.collect")
    if collected < len(loads):
        # 采集打在推理服务上：服务不在时 collect 不会报"服务未运行"，只会以
        # 「服务返回 0」连败熔断收场（[1407] 实锤——rollback 收口释放了服务
        # [1387]、[1382] continue 又直送 PROFILE 重采集，而本派发链原本零
        # service 前置；服务存活事实的消费面此前只有 BASELINE 与 E2E 两处）。
        # 先确保存活再派采集，与 OT 侧 op.baseline/op.msopprof 同款：restart
        # 单独成 tick，成功后下 tick 重派 collect；额度耗尽不新造门禁——
        # collect 照旧派、由 3-strike 熔断收口（本坑实弹已验熔断面正常）。
        # cleanup/plan 在本块之前，不受服务前置影响（纯本地操作不打服务）
        restart = _ensure_service(context)
        if restart is not None:
            return [restart]
        load = loads[collected]
        return [
            context.task(
                "profile.collect",
                {
                    "resolved": context.resolved,
                    "round_no": context.round_no,
                    "port": context.resolved.get("port"),
                    "load": load,
                    "ramp_up_sec": context.params.get("ramp_up_sec", 20),
                },
                resources=["service", "npu"],
                side_effects=["profiling"],
            )
        ]

    parsed = context.count("profile.parse")
    if parsed < collected:
        raw_dirs = _collected_raw_dirs(context)
        if parsed < len(raw_dirs):
            return [
                context.task(
                    "profile.parse",
                    {
                        "raw_dir": raw_dirs[parsed],
                        "python": context.params.get("torch_npu_python"),
                    },
                    timeout_sec=int(context.params.get("parse_timeout_sec", 3600)),
                )
            ]

    if not context.done("profile.validate"):
        return [context.task("profile.validate", {"round_no": context.round_no})]
    return []


def _ensure_service(context: PlanContext) -> Task | None:
    """出：服务不活时的重启任务；已活或重启额度耗尽时为 None。

    OT 的基准、采集与性能任务全打在推理服务上：服务死了它们不会报"服务未运行"，
    只会以命令失败或产物缺失收场，真因被掩盖（BASELINE 里的注释说的正是这件事）。
    服务启停本就是控制面专属动作（见 service.py 模块头），死掉的服务由控制面自己
    拉起。重启有界：本阶段至多 ``MAX_SERVICE_STARTS`` 次，耗尽后不再规划、交门禁
    判阻塞——反复起不活说明环境已不适合继续，无限重试只是换个姿势重复失败。

    配方参数经 :func:`executors.service.ensure_start_request` 与 run_test 触发器
    的 perf 代起共用：reuse 语义、就绪等待、解析来源这条「怎么起」只写
    一份，两处同源。资源与副作用照旧以字面量声明——目录才是它们的事实源，
    一致性由目录契约测试静态钉住（``handler_declarations`` 抓的就是这里的
    字面量），不塞进共享函数里躲开钉子。
    """
    service_alive = bool(context.inputs.get("service_healthy")) and bool(
        context.inputs.get("serve_pid_present")
    )
    if service_alive:
        return None
    # 上限只数这份代码下的启动（与 BASELINE 那处同一条分界语义）
    if context.count_since_code("service.start") >= MAX_SERVICE_STARTS:
        return None
    from msagent.tuner_orchestrator.executors import service as svc

    request = svc.ensure_start_request(
        context.resolved,
        health_timeout_sec=_health_timeout(context),
    )
    return context.task(
        "service.start",
        request["params"],
        resources=["service", "port"],
        side_effects=["service_lifecycle"],
    )


def _health_timeout(context: PlanContext) -> float:
    """出：服务就绪等待窗口（秒）。窗口按体量可配＋自校准。

    优先级：run 级参数 ``health_timeout_sec``（既有路径，保留）> 配置
    ``resolved["tuning"]["health_timeout_sec"]``（数即返回；``None``/缺省走
    自校准）> 自校准 > 缺省 900。

    自校准＝成功的 ``service.start`` 行里最长一次的执行耗时（任务内含
    ``wait_healthy``，执行时长≈就绪等待）×2——×2 是给重启后的首请求与冷缓存
    留量；下限 900（缺省不因一次快启动而缩水）、上限 3600（护栏：观测异常如
    时钟漂移不该把窗口推到小时级）。27B 级冷加载实测 931s，超缺省
    900s——大模型起不活不是环境坏了，是窗口没按体量给。

    读**任务史**而非本 tick 现测：窗口要在起服**之前**就知道，唯一可用的先验
    就是上一次起服实测。无任何成功起服记录时回落缺省（首轮/全新 run）。
    """
    override = context.params.get("health_timeout_sec")
    if isinstance(override, (int, float)) and not isinstance(override, bool) and override > 0:
        return float(override)
    tuning = ((context.resolved or {}).get("tuning") or {}).get("health_timeout_sec")
    if (
        isinstance(tuning, (int, float))
        and not isinstance(tuning, bool)
        and tuning > 0
    ):
        return float(tuning)
    observed = 0.0
    for row in context.store.tasks_by_state("succeeded"):
        if row.get("kind") != "service.start":
            continue
        started = row.get("started_at")
        finished = row.get("finished_at")
        if not started or not finished:
            continue
        try:
            elapsed = (
                datetime.fromisoformat(str(finished))
                - datetime.fromisoformat(str(started))
            ).total_seconds()
        except ValueError:
            continue
        observed = max(observed, elapsed)
    if observed <= 0:
        return 900.0
    return max(900.0, min(3600.0, 2.0 * observed))


def _operator_tuning(context: PlanContext) -> list[Task]:
    """OPERATOR_TUNING：按子状态派确定性任务；判断类子状态不派，交提案。

    **混合通道的分界就在这个函数里**：能派出任务的子状态是确定性的（采集、精度、
    性能、停止准则、审查），派不出的是判断类的（Bound 判定、机制选择与写 patch）——
    后者返回空列表，由协调器调起会话去提案。

    派不出任务**不等于本阶段无事可做**，故不能让空转计数把它判成停滞；协调器据
    ``MIXED_PHASES`` 区分这两种空。

    所有任务的参数都取自产物：选中候选来自 ``hotspots.json``，采集参数与精度命令来自
    ``plan.json``（由 ``op.plan`` 提案落盘）。**不从 run 级参数取**——那一层没有产出方，
    E2E_VALIDATE 的五个判定字段就是栽在这上面。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    # 回传产物在盘：三态分派。终稿（schema 过且 converged=true）→ 零派发，OT
    # 门禁据此判定收口——这条让混合通道与人工交接向下兼容：停在本阶段等人工
    # 接管的既有 run，拉到新代码后行为不变。schema 拒收 → 同样零派发：agent
    # 产物错误的正确出口是 handoff 反馈环自纠，不掺新任务进来混跑。
    # **converged=false 的中间态结论 → 照常按子状态派发**（合格交卷反成
    # 死锁源的形态）——此前 present 即零派发，与出口谓词
    # （converged=false 判"仍在迭代"不放行）两头夹死：零任务+不迁移，每 tick
    # 只能空调起 agent，口径重置后的流水（基线→采集→……）永远走不动。
    # 据实写 converged=false 是正确交卷，堵死它的不是它自己，是这里
    if context.inputs.get("tuning_result_present") and (
        context.inputs.get("tuning_result_schema_ok") is False
        or context.inputs.get("op_converged") is True
    ):
        return []

    selected = context.inputs.get("op_selected") or {}
    op = str(selected.get("op") or "")
    if not op:
        return []  # 没有选中候选：由 OT 门禁判，不在此处造任务

    state = str(context.inputs.get("op_state") or om.OP_BASELINE)
    edit_round = int(context.inputs.get("op_edit_round") or 1)
    plan = context.inputs.get("op_plan") or {}
    base = {"op": op, "round_no": context.round_no}

    if state == om.OP_BASELINE:
        # 机器段两锚点同段（①③收敛）：基线（op.baseline）与采集（op.msopprof）
        # 都在本分支派。判定节（``om._op_baseline``）四门全过才放行进会话段，
        # 派发面按「哪个锚点缺派哪个」分岔——完成判据与判定同一组键（freeze
        # 落、白名单放行），不在此另立一套
        # ``done("op.baseline")`` 之外还有第二道门：**基线口径与当前提案脱节时重测**。
        # 提案换了基准命令、读数字段或收益方向后，旧基线对后续每一步都是错的量尺
        # ——拿吞吐当耗时判收益，符号整个颠倒，而每一步都不报错。``done()`` 只记
        # "派过且成功过"，不知道那份成功量的是什么口径；口径记录在 scope.json，
        # ``op_baseline_stale`` 由协调器逐 tick 比对 plan 与 scope 得出。
        #
        # 第三道门：**盘上没有基线读数时也重派**。``op_baseline_result`` 是
        # ``baseline/`` 里最新一份结果文件的路径（无则键缺席）；stale 只比 plan
        # 与 scope 的口径四件套，看不见"读数文件还在不在"。旧口径的量尺被下架
        # （归档或误删）而 scope 还在且口径一致时，前两道门都放行——机器停在
        # OP_BASELINE 空等一个永远不会来的迁移，而谁都不报错。
        # **基准命令未提案时不派基线**，与采集同一条规则：参数由提案给的动作，
        # 参数没到就不该派——派了也只是把同一个必然失败重复到失败上限：
        # 进 OPERATOR_TUNING 后 op.baseline 连失败 4 次然后阻塞，而那 4 次全都
        # 不可能成功——agent 根本还没被调起提 op.plan。
        #
        # 判断本身在 ``om.pending_proposal``：**提示词渲染"你现在该提什么"读的是
        # 同一个函数**。此前这里拦住了而提示词没说在等什么，于是 agent 取了一遍
        # state 就收手——两边各自等对方，而谁都不报错。edit_refusal 是门判断用不
        # 上的事实（有拒收也照样要调 agent），但必填键保证没人能漏传——漏传＝
        # 提示词侧退回无条件「等 op.edit」（死环点）
        if (
            om.pending_proposal(
                context.inputs,
                edit_refusal=om.last_edit_refusal(
                    context.store,
                    phase=context.phase,
                    round_no=context.round_no,
                ),
            )
            is not None
        ):
            return []  # 规划不出 → 混合通道据此调起 agent 提 op.plan
        if (
            context.done("op.baseline")
            and not context.inputs.get("op_baseline_stale")
            and context.inputs.get("op_baseline_result")
        ):
            # —— 采集锚点（原 OP_PROFILE 派发并入）。重试门只数这份代码判定的
            # 成功：旧代码把"退 0 无 CSV"记成功又被复用三次，四行存量永远顶死
            # 上限为 2 的门——修复装上后一次都派不出去
            attempts = context.count_since_code("op.msopprof")
            if attempts > int(context.inputs.get("op_profile_retries") or 0):
                return []
            # msopprof 采的是服务进程的算子数据，服务不在就没有可采的对象
            restart = _ensure_service(context)
            if restart is not None:
                return [restart]
            return [
                context.task(
                    "op.msopprof",
                    {
                        **base,
                        "args": plan["msopprof_args"],
                        "mode": plan.get("mode"),
                        # 采集身份章：冻结侧同一份（``om.prof_failure_state``
                        # 算出、经 ``_OP_PLANNER_KEYS`` 白名单到派发层）——失败行按
                        # 它归连败账，改 msopprof_args 重提即换章清账。执行器不消费
                        # 它，纯审计键
                        "prof_gauge": context.inputs.get("op_prof_gauge"),
                        # 基线与采集共用同一组执行约束：工作目录与可见卡不能只在
                        # 一条路径上设——漏的那条正是不会被注意到的那条
                        "cwd": plan.get("work_dir") or _repo_root(context),
                        "npu_devices": _npu_devices(context),
                    },
                    resources=["npu"],
                )
            ]
        # 基准命令打在推理服务上，服务不在时它只会以"命令失败"收场——先确保存活
        restart = _ensure_service(context)
        if restart is not None:
            return [restart]
        return [
            context.task(
                "op.baseline",
                {
                    **base,
                    "shapes_topn": selected.get("shapes_topn"),
                    "dsl": selected.get("dsl"),
                    "source_path": selected.get("source_path"),
                    # 芯片代际：配置解析出的优先，没配时用提案给的。**型号串推不出
                    # 代际**，故两边都没有时由执行器拦住，不猜一个填进档案
                    "soc": (context.resolved or {}).get("soc") or plan.get("soc"),
                    # 基准命令与耗时读法由提案给（harness 是项目特有的），执行权在
                    # 控制面。result_saver 只记录不测量，故这几项缺了就建不了基线
                    "benchmark_command": plan.get("benchmark_command"),
                    # 对齐命令：随基准口径一并派给基线任务、冻进
                    # scope——kernel/C++ 轮的对齐门从 scope 读回这一份（换它＝
                    # 换口径，协调器的基线口径过期检查含此键）
                    "align_command": plan.get("align_command"),
                    # 生效门两键：生效判据与编译目标，随口径冻进
                    # scope——探针与重建环从 scope 读回（换它们＝换口径，过期
                    # 检查含两键）
                    "compile_target": plan.get("compile_target"),
                    "effectiveness": plan.get("effectiveness"),
                    # 量具身份章：冻结侧同一份（``om.bench_failure_state``
                    # 算出、经 ``_OP_PLANNER_KEYS`` 白名单到派发层）——失败行按
                    # 它归连败账，修量具文件或换 plan 即换章清账。执行器不消费
                    # 它，纯审计键
                    "bench_gauge": context.inputs.get("op_bench_gauge"),
                    "timing_regex": plan.get("timing_regex"),
                    "timing_json_field": plan.get("timing_json_field"),
                    # 收益方向随口径一起派：耗时类（lower）是缺省，吞吐/带宽类必须
                    # higher——执行器词表外拒收，落进 scope 后整场收益按它定符号
                    "timing_direction": plan.get("timing_direction"),
                    "timing_method": plan.get("timing_method"),
                    "mode": plan.get("mode"),
                    # 工程命令要在工程目录里跑：相对路径的测试与 harness 在控制面的
                    # 工作目录里找不到文件，而那表现为"命令失败"而非"目录不对"。
                    # 缺省取解析出的工程仓根——**那是产出方给的事实，比让提案复述可靠**
                    "cwd": plan.get("work_dir") or _repo_root(context),
                    # 本 run 分到哪几张卡由配置解析给出。共享机上不传它等于让命令
                    # 自己挑卡，而挑到的可能是别人正在用的那张
                    "npu_devices": _npu_devices(context),
                },
                resources=["npu", "worktree"],
            )
        ]

    if state == om.CANDIDATE_EDIT:
        # 会话主循环段（③）：改-测循环一场内完成（改工程树 → run_test 测 → 自判
        # → op.edit 提交），机器在此无确定性任务可派——测量经会话的 run_test 工具
        # 触发（thin-trigger），Bound 判读经 ⑥a 会话工具，机器只等提交物
        return []

    if state == om.CRITIC_GATE:
        # 对比报告先于审查（原 OP_REVIEW 的 delta 段随④并入，stop_eval 机器复跑
        # 退役——停止判定归 agent 自判）：critic 审的是 diff 与读数的对账
        # （OT-8），comparison.md 是它的契约输入。对比键控在它量的那两份
        # result 上：``after_result`` 路径内嵌编辑轮次与时间戳，翻轮或同轮重测
        # 都会换文件，旧记录对不上即重出。多轮编辑是 MAX_EDIT_ROUNDS 的
        # 主路径（帽缺省不设、设整数才兜）——不键控的话第二轮起机器会拿着
        # 第一轮的 comparison 直接判。
        # 迁移口径下 ``after_result`` 可指向 redirect 前
        # 轮的路径：路径内嵌的是**迁移轮**号与时间戳，键控跟着实测文件走——
        # 同一轮重测落新文件即换路径改键，该论证在迁移下仍真
        baseline_result = context.inputs.get("op_baseline_result")
        after_result = context.inputs.get("op_after_result")
        delta_done = context.done_with(
            "op.delta_report",
            {"baseline_result": baseline_result, "after_result": after_result},
        )
        if not delta_done:
            if baseline_result and after_result:
                return [
                    context.task(
                        "op.delta_report",
                        {
                            **base,
                            "baseline_result": baseline_result,
                            "after_result": after_result,
                        },
                    )
                ]
            return []  # 两份 result 还没齐：等，不造（读数由会话 run_test 落）
        if not (
            context.done_with(
                # critic 的结论属于某一轮的 comparison——翻轮后旧 verdict 不顶门，重审
                "op.critic", {"edit_round": edit_round}
            )
            # 记录之外还要产物在：critic.json 损坏时记录对不上账，只认记录会让
            # 转移门（critic_present 键控）等重审、这里不派——两头互等死锁
            and context.inputs.get("op_critic_present")
        ):
            return [context.task("op.critic", {**base, "edit_round": edit_round})]
        return []

    return []


def _golden_round_no(name: str) -> int:
    """入：``golden.r{N}.json`` 形态的清单文件名。出：序号 N（解析失败垫大值排尾）。"""
    try:
        return int(name.removeprefix("golden.r").removesuffix(".json"))
    except ValueError:
        return 1 << 30


def _golden_indexes(run_dir: Path, scope: str) -> list[str]:
    """入：``run_dir`` run 根目录、``scope`` 范围目录名（``baseline`` 或 ``round-N``）。
    出：该范围下全部 golden 清单的相对路径，按采样序排列；无清单时为空列表。

    清单由 ``bench.golden`` 落在 ``<范围>/e2e/accuracy/golden.r{序号}.json``
    （repeat 化，关联项 3）；单发时代的固定名 ``golden.json`` 仍在兼容位——
    repeat 化之前的旧 run 目录靠它可续走（排在采样序最前：它本来就是第 1 轮）。
    比对与门禁一律从盘上清单推算：run 级参数 ``golden_baseline_index`` 无产出方，
    曾使整个精度比对分支永不被规划（EV-2 恒假）。
    """
    acc = run_dir / scope / "e2e" / "accuracy"
    if not acc.is_dir():
        return []
    names: list[str] = []
    if (acc / "golden.json").is_file():
        names.append("golden.json")
    names.extend(
        sorted(
            (item.name for item in acc.glob("golden.r*.json") if item.is_file()),
            key=_golden_round_no,
        )
    )
    return [f"{scope}/e2e/accuracy/{name}" for name in names]


# 折算报告 E2E 侧的吞吐键族：与消费脚本 e2e_projection_report.py 的 safe_get
# 回退序列同一份（规范键在前、旧 vllm bench 键与裸 throughput 兜后）。两处各写
# 一份会漂成「推算验过的键、脚本不认」
_E2E_THROUGHPUT_KEYS = (
    "output_throughput",
    "total_token_throughput",
    "request_throughput",
    "throughput",
)


def _e2e_perf_value(data: dict | None) -> float | None:
    """入：``data`` 一份 E2E 归一化件的内容。出：吞吐键族命中的数值；无则 None。"""
    if not isinstance(data, dict):
        return None
    for key in _E2E_THROUGHPUT_KEYS:
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _e2e_perf_median_file(scope_dir: Any) -> Path | None:
    """入：``scope_dir`` 范围目录（``baseline`` 或 ``round-N``）。
    出：该范围 E2E 压测归一化件中的**中位轮**那一份；无可选中位的吞吐件时
    为 None。

    选件原则（判读注记一）：与判定库同口径的中位面、**机器不裁量哪轮干净**。
    判定库的中位数（perf_summary → baseline.json / round-N.json 的
    throughput_median）由本目录全部 r{N}.json 的吞吐取 ``median`` 算出——折算
    报告引用的必须是那个数的**源件**，否则报告与判定各报一个数（27B 实测：
    基线三轮 4.71/32.89/68.11 离散 192.78%，选 r3「干净水位」＝替 comparable
    门与 needs_review 路由做了基线重建的越权裁量）。文件集与 ``bench.aggregate``
    同一 glob、按值排序取下中位（奇数轮恰＝统计中位；偶数轮取确定性的下中位），
    并列时保持文件名序——确定性规则，不构成对量具质量的判断。

    不选 ``perf_summary.json``：它只有中位数没有逐轮延迟键，TTFT 硬门整面永远
    报「未知」——「键缺不判推算失败」（判读注记二）的前提是件里通常有那些键。
    ``bench.perf`` 落的 r{N}.json 才是键全的归一化件。
    """
    perf_dir = Path(scope_dir) / "e2e" / "perf"
    try:
        files = [p for p in sorted(perf_dir.glob("*.json")) if p.stat().st_size > 0]
    except OSError:
        return None
    valued: list[tuple[float, Path]] = []
    for path in files:
        value = _e2e_perf_value(_json_or_none(path))
        if value is not None:
            valued.append((value, path))
    if not valued:
        return None
    valued.sort(key=lambda item: item[0])
    return valued[(len(valued) - 1) // 2][1]


def _result_has_timing(path: Any) -> bool:
    """入：``path`` 算子级 result 件路径。出：脚本消费键 ``kernel_avg_us``
    是否真在件内。

    键面校验的必需/可选分界（判读注记二修正后）：E2E 侧吞吐键＝必需（折算
    报告存在的理由），TTFT/TPOT＝可选（缺了脚本如实报「性能判定：未知」，
    不拦链路——盘上件不会改，判失败就成永远出不去的 BLOCKED）；算子侧
    ``kernel_avg_us`` 沿移交单原口径＝必需（speedup 一栏的唯一数据源，件在
    而键不在＝无效计时件）。校验不过按该参推算失败计，不带残缺半套派报告。
    """
    data = _json_or_none(Path(path))
    return isinstance(data, dict) and data.get("kernel_avg_us") is not None


def _selected_op(run_dir: Any, round_no: int) -> str:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：本轮 hotspots.json 的
    selected 候选算子名；selected 缺席而保底回桌已把候选改写成护送态
    （qualified_pending_review）时跟到护送候选；两者皆无时为空串。

    折算参数推算与算子级 MFU 链派发（缺口 C）共用同一取数——两处各读一份
    会在候选口径上漂移（推算说算子是 A、MFU 过滤按 B，报告里两行数字说的
    就不是同一个算子）。

    护送态跟随：保底回桌把 selected 改写成 qualified_pending_review（防
    归因把送审候选当活候选再调一轮），但「本轮调优的算子」这一口径要跟着
    候选走完 E2E 终审——只认 selected 的读取面凑不齐护送流的折算五参。
    两态并存取 selected（活选先于送审的确定性次序，不按池内先后）。
    协调器 ``_op_facts`` 仍只认 selected 是**有意的口径分野**：那侧喂
    子状态机迭代控制（护送后本轮已无活选，空串才是对的），本侧喂终审
    报告取数（候选是谁就报谁）；G_PLAN 重选池的非活判定（predicates
    侧把护送态计入不可选）是第三套读取面，各守各的口径。
    """
    hotspots = (
        _json_or_none(Path(run_dir) / f"round-{round_no}" / "hotspots.json") or {}
    )
    for status in ("selected", "qualified_pending_review"):
        selected = next(
            (
                c
                for c in (hotspots.get("candidates") or [])
                if isinstance(c, dict) and c.get("status") == status
            ),
            None,
        )
        if selected is not None:
            return str(selected.get("op") or "")
    return ""


def _derive_projection_params(run_dir: Any, round_no: int) -> dict[str, Any] | None:
    """入：``run_dir`` run 根目录、``round_no`` 轮号。出：推算兜底的折算五参＋
    可选 MFU 两参；必需五参任一不齐＝None——不带残缺半套出去，半套参数派出的
    报告比没有报告更误导。

    五参全是盘上事实：

    - ``op``＝本轮 hotspots.json 的 selected 候选，selected 缺席时跟到
      护送态候选（``_selected_op`` 共享取数；保底回桌改写状态后终审报告
      仍须认得本轮算子）；
    - 算子级两件＝freeze 键 ``op_baseline_result`` / ``op_after_result`` 现值
      ——经 ``om.freeze_op_inputs`` 现算（OT 冻结的同一取数口，含 redirect
      迁移轮路径；勿重读 events.jsonl，判读注记四）。``edit_round`` 取
      state/op-r{N}.json（协调器 ``_read_op_state`` 同一文件、同一缺省）；
    - E2E 两件＝两侧范围的中位轮归一化件（``_e2e_perf_median_file``）。

    可选两件＝round-N/e2e/ 下的算子级 MFU 聚合产物（``profile.op_mfu``
    两侧落账）：在场才带上——不在场走脚本自己的缺行降级（报告模板里 MFU 行
    判 dict 非空），不带占位值把「没量」伪装成「量了没值」。缺席属常态而非
    错误：``e2e_mfu`` 被关、零样本（采集侧未开 FLOPs 打点）、无 selected 候选
    都会走到这里。

    run_dir 先 resolve：freeze 存的是 run 相对路径（以 CWD 相对路径起 run
    的形态），推算产出须是绝对路径——消费脚本按编排
    进程 CWD 解析，相对路径在哪个目录起就解析到哪。
    """
    from msagent.tuner_orchestrator.phases import op_machine as om

    base = Path(run_dir).resolve()
    round_dir = base / f"round-{round_no}"
    op = _selected_op(base, round_no)
    if not op:
        return None
    state = _json_or_none(base / "state" / f"op-r{round_no}.json") or {}
    edit_round = state.get("edit_round")
    if not isinstance(edit_round, int) or isinstance(edit_round, bool):
        edit_round = 1
    facts = om.freeze_op_inputs(
        round_dir / "tuning" / op,
        op_state=str(state.get("op_state") or om.OP_BASELINE),
        edit_round=edit_round,
    )
    operator_baseline = facts.get("op_baseline_result")
    operator_optimized = facts.get("op_after_result")
    e2e_baseline = _e2e_perf_median_file(base / "baseline")
    e2e_optimized = _e2e_perf_median_file(round_dir)
    if not (
        operator_baseline
        and _result_has_timing(operator_baseline)
        and operator_optimized
        and _result_has_timing(operator_optimized)
        and e2e_baseline is not None
        and e2e_optimized is not None
    ):
        return None
    derived: dict[str, Any] = {
        "op": op,
        "operator_baseline": str(Path(operator_baseline).resolve()),
        "operator_optimized": str(Path(operator_optimized).resolve()),
        "e2e_perf_baseline": str(e2e_baseline.resolve()),
        "e2e_perf_optimized": str(e2e_optimized.resolve()),
    }
    for key in ("op_mfu_baseline", "op_mfu_optimized"):
        mfu_path = round_dir / "e2e" / f"{key}.json"
        if mfu_path.is_file():
            derived[key] = str(mfu_path.resolve())
    return derived


def effective_projection_params(
    params: dict[str, Any], run_dir: Any, round_no: int
) -> dict[str, Any] | None:
    """入：``params`` run 级参数、``run_dir`` run 根目录、``round_no`` 轮号。
    出：折算报告的有效参数——run 级 ``projection`` 显式段**原样优先**（人工
    口径压过机器推算；其中的相对路径也是人自己签的字，不代改），缺席时从
    盘上事实推算兜底（``_derive_projection_params``）；两者皆无＝None。

    判据面（``projection_params_present``）与派发面（report.projection 的
    任务参数）共本函数单源——一个字段两套契约即两处各写一份推算，会漂成
    「判据说参数在、派发面派不出」而不一致不报错。显式段不做
    键校验：缺键走执行器契约门（ERROR_CONTRACT 失败环），那是「参数在场而
    报告不在」的既有两态语义，不得并进「参数缺失」态。
    """
    explicit = params.get("projection")
    if isinstance(explicit, dict) and explicit:
        return dict(explicit)
    return _derive_projection_params(run_dir, round_no)


def _e2e_validate(context: PlanContext) -> list[Task]:
    """E2E_VALIDATE：同口径复测 → 汇总 → 精度比对 → 算子级 MFU 链 → 折算报告 → 轮次摘要。

    轮次摘要必须最后组装：它要汇总前面全部结果，且它就是判定阶段的唯一输入。

    **各项结论一律取自前序任务的指标或冻结输入，不从 run 级参数取。** 判定字段
    （精度是否通过、服务是否稳定、口径是否可比）都有确定的产出方：精度来自
    ``report.golden_compare``、服务稳定性来自各轮 ``bench.perf``、口径一致性来自
    冻结输入的逐字段比对。从 run 级参数读等于让它们恒为缺省值，而缺省值会静默
    决定裁决。
    """
    resolved = context.resolved
    bench_params = {"resolved": resolved, "scope": context.round_no}
    run_dir = context.store.run_dir

    # 环境快照先于复测，与基线侧同期同口径——它是"这一轮的数字能不能与基线比"的
    # 唯一依据。顺序错了（采在复测之后）会把复测本身造成的升温算进差异里。
    if not context.done("env.snapshot"):
        return [
            context.task(
                "env.snapshot",
                {"scope": f"round-{context.round_no}", "phase": "before"},
            )
        ]

    perf_done = context.count("bench.perf")
    if perf_done < PERF_ROUNDS:
        return [
            context.task(
                "bench.perf",
                {**bench_params, "repeat": perf_done + 1},
                resources=["service"],
            )
        ]
    if not context.done_by_current_code("bench.aggregate"):
        return [context.task("bench.aggregate", {"scope": context.round_no})]

    # 精度比对：基线侧有 golden 清单才做（无 golden 数据集时基线侧也没跑，
    # 两侧对称）。本轮侧的清单由 bench.golden 落在同构位置。
    # **已知边界（盘点缺口 D，降级标注非实现）**：无 golden 时精度比对整体跳过
    # ——skill 的 loss 级退路（loss diff≤1%＋温度 0 稳定性）未机器化，本段没有
    # 任何兜底实现，无 golden 的 run 在此精度面整体裸奔。这是已知边界而非静默
    # 缺陷；loss 级范式若要机器化是将来独立的活（skill 文本对应段有同款标注）。
    baseline_goldens = _golden_indexes(run_dir, "baseline")
    if baseline_goldens:
        baseline_abs = [str(run_dir / rel) for rel in baseline_goldens]
        floor_mode = len(baseline_goldens) >= 2
        dataset = context.params.get("custom_dataset_path")
        round_scope = f"round-{context.round_no}"
        golden_done = context.count("bench.golden")
        if dataset and golden_done < 1:
            return [
                context.task(
                    "bench.golden",
                    {
                        **bench_params,
                        "custom_dataset_path": dataset,
                        "repeat": golden_done + 1,
                    },
                    resources=["service"],
                )
            ]
        # 低于底座的自动复测（关联项 3 处置 (a)，已呈用户可否决）：底座模式下判负
        # 且本轮只有一份采样时，再采一份——两份 optimized 在判读端配对全集取
        # 中位数，仍低于底座才判否。单基线（单配对模式）不触发：没有底座可低于，
        # 判定语义照旧。恰复测一次：golden_done==1 把门焊死。
        round_goldens = _golden_indexes(run_dir, round_scope)
        if (
            dataset
            and floor_mode
            and golden_done == 1
            and round_goldens
            and context.done_with(
                "report.golden_compare",
                {
                    "baseline": baseline_abs,
                    "optimized": [str(run_dir / rel) for rel in round_goldens],
                },
            )
            and context.metric("report.golden_compare", "precision_pass") is False
        ):
            return [
                context.task(
                    "bench.golden",
                    {
                        **bench_params,
                        "custom_dataset_path": dataset,
                        "repeat": 2,
                    },
                    resources=["service"],
                )
            ]
        # 成功记录按当前比对集键控（done_with）：复测后采样集从一份变两份，旧比对
        # 行顶不住新集的派发门——精度结论必须属于当前这份产物集。
        optimized = [str(run_dir / rel) for rel in round_goldens] or None
        if not (
            context.done_by_current_code("report.golden_compare")
            and context.done_with(
                "report.golden_compare",
                {"baseline": baseline_abs, "optimized": optimized},
            )
        ):
            return [
                context.task(
                    "report.golden_compare",
                    {
                        "round_no": context.round_no,
                        "baseline": baseline_abs,
                        "optimized": optimized,
                    },
                )
            ]

    # 算子级 MFU 链：候选态复采→逐 rank 解析→两侧聚合，产物喂
    # report.projection 的 --op-mfu 两参——须在折算报告之前走完。空列表＝
    # 链走完或被关（缺行是 skill 模板自己的可选行形态，不挡其余链）
    mfu_tasks = _e2e_mfu_tasks(context)
    if mfu_tasks:
        return mfu_tasks

    if not context.done_by_current_code("report.projection"):
        # 显式段优先、盘上推算兜底：两消费面共 effective_
        # projection_params 单源，判据面的 projection_params_present 与此处
        # 派出的任务参数不可能各说各话
        projection_params = effective_projection_params(
            context.params, run_dir, context.round_no
        )
        if projection_params is not None:
            return [
                context.task(
                    "report.projection",
                    {"round_no": context.round_no, **projection_params},
                )
            ]
        # 双缺席：显式段不在、盘上推算也不齐（必需五参
        # 任一缺）——本步无从派发，EV-4 谓词据 projection_params_present 转
        # BLOCKED_PROJECTION_PARAMS_MISSING 报人而非静默空转到停泊

    if not context.done_by_current_code("report.round_summary"):
        comparability = _comparability(context)
        return [
            context.task(
                "report.round_summary",
                {
                    "round_no": context.round_no,
                    "resolved": resolved,
                    # 剩余候选数来自本轮候选池（冻结输入按 hotspots.json 算出），
                    # 不从 run 级参数取——取不到时写 0 会立刻触发"候选耗尽"停止
                    "candidates_remaining": _candidates_remaining(context),
                    # 精度结论由精度比对任务算出
                    "precision_pass": context.metric(
                        "report.golden_compare", "precision_pass"
                    ),
                    "service_stable": _service_stable(context),
                    # 口径一致性 = 压测参数逐字段一致（EV-1 同源）**且**环境未显著漂移
                    "comparable": comparability.comparable,
                    "comparable_reasons": comparability.reasons,
                    "comparable_unknown": comparability.unknown,
                },
            )
        ]
    return []


def _comparability(context: PlanContext) -> envsnap.EnvComparison:
    """入：``context`` 规划上下文。出：本轮的可比性结论。

    三项合一：压测参数逐字段一致（``bench_lock_match``，EV-1 同源）、环境未显著
    漂移（基线/本轮两份快照逐项比，容差可配 ④）、基线够新（年龄门 ④，缺省
    48h）。任一不满足即不可比。

    **分开记原因**：读的人要知道"为什么不可比"才能处置——参数不符是配置问题（改
    回去重测），环境漂移是现场问题（等环境恢复或换时段重测），基线太老是时效问题
    （重测基线），只给一个 false 谁都没法处理。基线新鲜度排 reasons 首位：它是
    另两项的前提——快照比对说"环境没怎么变"的前提是"比的是不久前的基线"。

    ``unknown`` 一并带出：缺快照时本函数不判不可比（老 run 没有快照），但"这次
    没真查"必须出现在产物里，否则"可比"这个结论会在从未校验的情况下被当成已
    校验。年龄门同款纪律：量不到基线的测量时间就不拦——不用猜的时间拦人。
    """
    run_dir = context.store.run_dir
    result = envsnap.compare(
        _json_or_none(envsnap.snapshot_path(run_dir, "baseline")),
        _json_or_none(envsnap.snapshot_path(run_dir, f"round-{context.round_no}")),
        tolerance_overrides=((context.resolved or {}).get("tuning") or {}).get(
            "env_tolerances"
        ),
    )
    match = context.inputs.get("bench_lock_match")
    if match is False:
        # 真比过且不一致：判不可比并指明是配置问题（改回去重测）。
        result.comparable = False
        result.reasons.insert(0, "压测参数与基线锁定值不一致（EV-1）")
    elif match is None:
        # None＝尚不可判，不是比输了：freeze 侧在轮文件与 resolved 双缺席
        # 时才留 None。此前 not bool(None) 把"还没法判"塌成"判了不可比"，EV-1
        # 幽灵由此而来——每个新轮的 round-N.json 都可能带着这条假 EV-1。
        # 不判不可比，但按"未校验必须可见"的纪律记进 unknown：不让"可比"看起来
        # 像校验过的结论，也不给口径漂移留静默通道。
        result.unknown.append("压测参数口径未比对（基线锁或本轮锁不可得）")
    max_age_hours = _baseline_max_age_hours(context)
    if max_age_hours is not None:
        measured = _baseline_measured_at(run_dir)
        if measured:
            try:
                age_hours = (
                    datetime.now(timezone.utc) - datetime.fromisoformat(measured)
                ).total_seconds() / 3600
            except (ValueError, TypeError):
                age_hours = None
            if age_hours is not None and age_hours > max_age_hours:
                result.comparable = False
                result.reasons.insert(
                    0,
                    f"基线测于 {measured}（距今 {age_hours:.0f}h > "
                    f"{max_age_hours:g}h 上限）——现场早已不是基线时的现场，"
                    "重测基线后再比",
                )
    # 重启污染检测：任一侧 perf 汇总记 restart_detected=true（各轮
    # 服务会话戳不一致＝测量中途换过服务）＝中位数混了两次启动的读数，会话态
    # 方差口径整体失效——判不可比并指明须重测。None（轮件无戳的旧产物）不拦：
    # 量不到不判。
    for label, summary_path in (
        ("基线", run_dir / "baseline" / "e2e" / "perf_summary.json"),
        (
            "本轮",
            run_dir / f"round-{context.round_no}" / "e2e" / "perf_summary.json",
        ),
    ):
        if (_json_or_none(summary_path) or {}).get("restart_detected") is True:
            result.comparable = False
            result.reasons.append(
                f"{label}侧测量中途服务重启（各轮会话戳不一致，中位数混了"
                "两次启动的读数）——读数被会话混杂污染，重测后再比"
            )
    return result


def _baseline_max_age_hours(context: PlanContext) -> float | None:
    """出：基线新鲜度门的小时上限；``None``＝关（④）。

    取值自 ``resolved["tuning"]["baseline_max_age_hours"]``。缺省不设（与 skill
    线一致——一个 run 一个基线到底，对账件
    docs/tuner/orchestrator_vs_skill_audit.md §3.3）；开门须显式正数（量级——长于
    共享集群的一个稳定窗——由配置方自定）。配置笔误（非正数/非数值）同判关门：
    开门必须显式，笔误不配上"悄悄开门"；笔误在 resolver 源头已被 exit 1 拦下，
    此处兜底与缺省同值。
    """
    raw = ((context.resolved or {}).get("tuning") or {}).get("baseline_max_age_hours")
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return None


def _baseline_measured_at(run_dir: Path) -> str | None:
    """出：基线测于何时；量不到为 ``None``。

    先读 ``baseline/baseline.json`` 的 ``measured_at``（report.baseline_summary
    从基线环境快照的 captured_at 落的，与本轮判定同源）；旧 run 的 baseline.json
    无此键时直接读快照的 captured_at 兜底。都读不到不猜。
    """
    baseline = _json_or_none(run_dir / "baseline" / "baseline.json")
    measured = (baseline or {}).get("measured_at")
    if not measured:
        measured = (_json_or_none(envsnap.snapshot_path(run_dir, "baseline")) or {}).get(
            "captured_at"
        )
    return str(measured) if measured else None


def _json_or_none(path: Path) -> dict | None:
    """入：``path`` 文件路径。出：解析后的字典；不可读或非字典时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _npu_devices(context: PlanContext) -> str | None:
    """入：``context`` 规划上下文。出：本 run 的可见卡号串；解析不出为 None。

    取自配置解析的 ``npu_devices``。**这条关系到同机其他用户**：不传它，执行的命令
    会自己挑卡，而挑到的可能是别人正在用的那张——后果不是"命令失败"，是别人的任务
    被挤掉。与 cwd 同理，取产出方给的事实而非让提案复述。
    """
    value = (context.resolved or {}).get("npu_devices")
    return str(value) if value else None


def _repo_root(context: PlanContext) -> str | None:
    """入：``context`` 规划上下文。出：工程仓根目录；解析不出时为 None。

    工程自带的精度测试与基准 harness 用的是相对仓根的路径，故要在那里跑。取自
    ``resolved`` 的 ``vllm_ascend_root``——**那是配置解析的产出，比让提案复述一遍
    可靠**（复述会错，而错了的表现是"命令失败"而不是"目录不对"）。
    """
    value = (context.resolved or {}).get("vllm_ascend_root")
    return str(value) if value else None


def _candidates_remaining(context: PlanContext) -> int:
    """入：``context`` 规划上下文。出：本轮剩余可落地候选数。

    取自冻结输入里按 ``hotspots.json`` 算出的待处理候选数。漏填会使"候选耗尽"的
    停止条件在第一轮就触发，整个 run 当即收尾。
    """
    value = context.inputs.get("candidates_pending")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    override = context.params.get("candidates_remaining")
    return override if isinstance(override, int) else 0


def _service_stable(context: PlanContext) -> bool:
    """入：``context`` 规划上下文。出：本轮复测期间服务是否稳定。

    判据是各轮 perf 都没有失败请求。**缺指标时判不稳定而非稳定**——"没测到失败"
    与"测到没有失败"是两件事，而把前者当后者会让服务抖动的那轮照样进入判定。
    """
    records = context.metrics_all("bench.perf")
    if not records:
        return False
    for metrics in records:
        failed = metrics.get("failed_requests")
        if failed is None or (isinstance(failed, (int, float)) and failed > 0):
            return False
    return True


def _decide(context: PlanContext) -> list[Task]:
    """DECIDE：执行判定。

    同一份代码下一轮只需一次；**换了控制面代码则重派**（done_by_current_code）
    ——判据随代码变（④ 的可比性路由、⑥ 的收敛批），旧代码判下的结论对新代码
    不是事实：装机后 resume，新判定代码重判 round-N.json 走新路由；机器已过
    DECIDE 的罕见形态无法靠重派自愈，须人工作废旧成功记录。

    **声明 ``state_write`` 副作用，使其不参与幂等复用。** 判定虽是对产物的纯计算，
    但幂等键只覆盖动作参数，不覆盖它读的那些磁盘产物——而 ``ROLLBACK → DECIDE``
    是合法迁移，同一轮里第二次判定的参数与第一次完全相同。若允许复用，第二次会
    拿回上一次那条"回退"结论，再次路由到 ROLLBACK，在两阶段间来回弹。这与
    "复用了一个并不存在的运行中服务"是同一类：**幂等的前提是输入全在键
    里，读磁盘的动作不满足这个前提**。
    """
    if not context.done_by_current_code("decide.evaluate"):
        return [
            context.task(
                "decide.evaluate",
                {
                    "round_no": context.round_no,
                    "max_rounds": context.params.get("max_rounds"),
                    "target_gain_pct": context.params.get("target_gain_pct"),
                    # 池耗尽入口事实（候选池耗尽＝整体停）：freeze
                    # 从机器迁移历史注入、执行器透传判定库；不落产物、不进口径
                    # 参数——人工补跑路径不经过这里＝缺省 False＝差分回归不动
                    "exhausted_entry": bool(context.inputs.get("exhausted_entry")),
                },
                side_effects=["state_write"],
            )
        ]
    # keep 物化（迁移门的前置任务）：判定裁 keep 时把树转正。上界＝下一轮
    # freeze / op.baseline 脏树前置之前——终局裁 keep 的 run（stop_* 类 verdict）
    # 同样先钉树再落 CLOSE，否则就是「账面已 CLOSE 而树还挂着未提交改动」跨
    # run 残留（27B 首个 op.baseline 撞停的实害形态）。非 keep 判定不派。
    # 幂等不复用与 decide.evaluate 同一理由：读磁盘产物（verdict-N.json），
    # 幂等键只覆盖动作参数不覆盖读的产物
    if (
        context.inputs.get("verdict_directive") == "keep"
        and not context.done_by_current_code("keep.execute")
    ):
        return [
            context.task(
                "keep.execute",
                {
                    "round_no": context.round_no,
                    # 与回退的恢复面同一口径：编辑可落上游 vllm 仓，只转正主树
                    # 会留着另一棵上的改动以未提交形态跨 run 残留
                    "repo_dir": _editable_roots(context),
                },
                resources=["worktree"],
                side_effects=["state_write", "workspace_write"],
            )
        ]
    return []


def _rollback(context: PlanContext) -> list[Task]:
    """ROLLBACK：执行回退序列。

    回退会改动代码与服务，故声明相应资源与副作用，确保执行期间不与度量并发。
    """
    # 已执行且**复验通过**才不派（① 的收口语义）：复验不可得（unavailable）时
    # 执行器以 succeeded 收口、复验门转 BLOCKED——阻塞解除（--unblock）后由
    # 这里重派一次复验，是受控动作而非自动重试（自动重试会按确定性失败烧重启，
    # 每次都白白重启一回服务）。历史成功但无 state/rollback-N.json 的旧 run
    # （早期版本落盘的）同样重派：复验门的输入由此补上
    if context.done("rollback.execute") and context.inputs.get("rollback_verified"):
        return []
    return [
        context.task(
            "rollback.execute",
            {
                # **取自配置解析，不取 run 级参数。** 这一行此前是
                # `context.params.get("repo_dir")`，而那个键全仓没有任何产出方
                # ——恒为 None，于是执行器里"恢复代码"那一步被静默跳过，指标里
                # 写一句"跳过（未指定代码仓目录）"，而回退仍然往下走。同一行里
                # 其余三项都取自 resolved，只有它例外。现按编辑落点的同一口径
                # 给**列表**：编辑可落在上游 vllm 仓（kernel 真身在上游而
                # vllm-ascend 只是接线层），回退只清主树会留着负收益那轮的实现
                "repo_dir": _editable_roots(context),
                "serve_command": context.resolved.get("serve_command"),
                "port": context.resolved.get("port"),
                "env": context.resolved.get("env"),
                "model_name": context.resolved.get("model_name"),
                # ② 就绪等待窗口（自校准含在 _health_timeout 里）：27B 冷加载
                # 实测 931s，缺省 900s 会把"起得慢"误判成"起不来"
                "health_timeout_sec": _health_timeout(context),
            },
            resources=["service", "worktree"],
            side_effects=["service_lifecycle", "workspace_write"],
        )
    ]


def _editable_roots(context: PlanContext) -> list[str]:
    """入：``context`` 规划上下文。出：回退要恢复的树根列表（主树在前）。

    与 op.edit 的选树同一口径（``editable_trees``）：配了上游 vllm 仓根就一起
    给——回退的恢复面必须覆盖编辑的落点面，只回主树会把落上游的改动留在树上。
    """
    resolved = context.resolved or {}
    return [
        str(value)
        for value in (resolved.get("vllm_ascend_root"), resolved.get("vllm_root"))
        if value
    ]


def _redeploy(context: PlanContext) -> list[Task]:
    """REDEPLOY：派自动回灌执行器（五类来源中的三类自动、两类 dry-run）。

    REDEPLOY 仍在 ``HANDOFF_PHASES``（人工回传产物的路径保留），本规划器只在
    出口谓词给不出结论时被协调器调用——产物已在（人工先回灌或执行器已写）就不
    派，交 RD 门禁判定；执行器成功过而产物仍不在，说明走了 dry-run/manual 通道，
    重复派只会反复 dry-run，此时停留等人工按交接路径回灌。
    """
    if context.inputs.get("redeploy_result_present"):
        return []
    if context.done("redeploy.execute"):
        return []
    return [
        context.task(
            "redeploy.execute",
            {
                "round_no": context.round_no,
                # 与 _rollback 同一先例：repo 取配置解析的产出，其余运行期事实
                # 亦取 resolved——让提案复述会错，而错了的表现是命令失败
                "repo_dir": _repo_root(context),
                "serve_command": context.resolved.get("serve_command"),
                "port": context.resolved.get("port"),
                "env": context.resolved.get("env"),
                "model_name": context.resolved.get("model_name"),
                "soc": context.resolved.get("soc"),
                # ② 与 _rollback 同一先例：回灌后起服的等待窗口按体量给
                "health_timeout_sec": _health_timeout(context),
            },
            resources=["service", "worktree"],
            side_effects=["service_lifecycle", "workspace_write"],
        )
    ]


def _close(context: PlanContext) -> list[Task]:
    """CLOSE：停止服务，释放卡与端口。

    run 已结束，继续占用共享集群资源没有意义。本阶段为终态，停服失败不影响结论。
    """
    if not context.done("service.stop"):
        return [
            context.task(
                "service.stop",
                {"timeout_sec": context.params.get("stop_timeout_sec", 30)},
                side_effects=["service_lifecycle"],
            )
        ]
    return []


# ---------------------------------------------------------------- 内部


def _planned_loads(context: PlanContext) -> list[dict[str, Any]]:
    """入：``context`` 规划上下文。出：采集计划中的负载列表；计划不可读时为空列表。

    读计划文件而非重算：计划一旦落盘即为本轮采集的依据，重算可能因配置变动而与
    已采集的部分不一致。
    """
    import json

    path = (
        context.store.run_dir / f"round-{context.round_no}" / "profiling" / "plan.json"
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    loads = data.get("loads") if isinstance(data, dict) else None
    return [item for item in loads if isinstance(item, dict)] if loads else []


def _collected_raw_dirs(context: PlanContext) -> list[str]:
    """入：``context`` 规划上下文。出：本阶段本轮已完成采集的原始数据目录列表。

    目录名由服务侧落盘时生成，无法预先推算，故从采集任务的结果指标中取回。
    **按阶段过滤**：profile.collect 自 Q 轮接线（缺口 C）起在 PROFILE 与
    E2E_VALIDATE 两阶段都会派——G 侧归因采集与 Q 轮复验采集同轮同 kind，
    不过滤阶段会把两侧的归档目录混进同一份列表。
    """
    dirs: list[str] = []
    for row in context.store.tasks_by_state("succeeded"):
        if row.get("kind") != "profile.collect":
            continue
        if row.get("phase") != context.phase:
            continue
        if int(row.get("round_no") or 0) != context.round_no:
            continue
        raw_dir = context.store.task_metric(row["task_id"], "raw_dir")
        if raw_dir:
            dirs.append(str(raw_dir))
    return dirs


def _e2e_mfu_tasks(context: PlanContext) -> list[Task]:
    """入：``context`` 规划上下文。出：算子级 MFU 链（缺口 C——
    vllm-operator-e2e-test Step 4.3 接线）的下一件任务；链走完或被关时为空。

    skill Step 4 的序列本含「采集 profiling」与「算子级 MFU 解析」，机器接管
    后这段整链缺席——e2e_projection_report.py 的 --op-mfu 两参从不被喂，终报
    静默缺 MFU 行（27B 终报实锤）。本链按 Step 4.3 原文补齐派发：

    - **前侧**＝G 侧归因采集的原始数据（轮首、优化前服务态——REDEPLOY 之前
      采的那份，round-N/profiling/ 下现成，按盘上目录取）；
    - **后侧**＝候选态复采（REDEPLOY 之后、本链新采，归档 round-N/e2e/
      profiling/——collect 的 ``archive_scope`` 参化正是为不覆盖 G 侧目录）；
    - 两侧同计划：e2e-perf-benchmark §3——同一闭环两侧窗口时长/pressure-time/
      负载形状/warmup 必须完全一致，复用本轮 plan.json 即同源；
    - 聚合产物 round-N/e2e/op_mfu_{baseline,optimized}.json，经
      ``_derive_projection_params`` 喂给报告的 --op-mfu 两参。

    ``e2e_mfu`` 缺省开、可关（skill 红线「成本控制」：Q 轮复采＋逐 rank 解析
    每轮多几十分钟）。关、无 selected 候选、或采集计划不可读＝本链直接空——
    MFU 行在 skill 模板里本就是可选行，缺行降级不挡其余链；零样本（采集侧
    未开 FLOPs 打点）由执行器走成功零产物，同样不挡报告。
    """
    if not context.params.get("e2e_mfu", True):
        return []
    run_dir = context.store.run_dir
    op = _selected_op(run_dir, context.round_no)
    if not op:
        return []

    loads = _planned_loads(context)
    collected = context.count("profile.collect")
    if collected < len(loads):
        # 采集打在推理服务上：与 G 侧同款服务前置（[1407] 的坑在 Q 轮同样
        # 成立——服务不在时直派采集不会报「服务未运行」，只会连败熔断收场）。
        # 重启单独成 tick；额度耗尽不新造门禁，照旧派采集交熔断收口
        restart = _ensure_service(context)
        if restart is not None:
            return [restart]
        return [
            context.task(
                "profile.collect",
                {
                    "resolved": context.resolved,
                    "round_no": context.round_no,
                    "port": context.resolved.get("port"),
                    "load": loads[collected],
                    "ramp_up_sec": context.params.get("ramp_up_sec", 20),
                    "archive_scope": "e2e",
                },
                resources=["service", "npu"],
                side_effects=["profiling"],
            )
        ]

    parsed = context.count("profile.parse")
    raw_dirs = _collected_raw_dirs(context)
    if parsed < len(raw_dirs):
        return [
            context.task(
                "profile.parse",
                {
                    "raw_dir": raw_dirs[parsed],
                    "python": context.params.get("torch_npu_python"),
                },
                timeout_sec=int(context.params.get("parse_timeout_sec", 3600)),
            )
        ]

    e2e_dir = run_dir / f"round-{context.round_no}" / "e2e"
    # 前侧目录按盘上事实取而非按 plan 取名：计划缺席或负载名与目录名有出入时，
    # 以盘上原文为准。本轮的 raw 不会被 cleanup 删——它只删 keep 轮数之前的旧轮
    baseline_dirs = sorted(
        str(p)
        for p in (run_dir / f"round-{context.round_no}" / "profiling").glob("*/raw")
        if p.is_dir()
    )
    if baseline_dirs and not context.done_with("profile.op_mfu", {"side": "baseline"}):
        return [
            context.task(
                "profile.op_mfu",
                {
                    "side": "baseline",
                    "op": op,
                    "round_no": context.round_no,
                    "raw_dirs": baseline_dirs,
                    "output": str(e2e_dir / "op_mfu_baseline.json"),
                    "python": context.params.get("torch_npu_python"),
                },
                timeout_sec=int(context.params.get("mfu_timeout_sec", 1800)),
            )
        ]
    if raw_dirs and not context.done_with("profile.op_mfu", {"side": "optimized"}):
        return [
            context.task(
                "profile.op_mfu",
                {
                    "side": "optimized",
                    "op": op,
                    "round_no": context.round_no,
                    "raw_dirs": raw_dirs,
                    "output": str(e2e_dir / "op_mfu_optimized.json"),
                    "python": context.params.get("torch_npu_python"),
                },
                timeout_sec=int(context.params.get("mfu_timeout_sec", 1800)),
            )
        ]
    return []


# ---------------------------------------------------------------- KERNEL impl=agent


def _kernel_agent_plan(context: PlanContext) -> list[Task]:
    """KERNEL impl=agent：E_PRIME_REPROFILE 驻留态下派 ``domain.spawn``／
    ``domain.collect``（``slot=kernel``，复用域执行器——两者域无关）。

    恰一发车一收账，无提案迭代（``domain_machine`` 的多提案测量/判定循环对
    KERNEL 不适用：agent 自带真实资源〔leased〕自行测量/自行 keep-rollback，
    脊柱不 redeploy/复测，只凭恰一支 result 在 close／域接手／reloop 三者间
    路由——1112 设计档 §3.2「候选级 keep/rollback 全在单元内」）。资源生命
    周期层（让渡/发车，leased 形态下 ``entry.form == "leased"`` 分支）与域链
    共用 :func:`_yield_service_task`，不是独立复刻一份——这层和域插件的
    形态完全一样，只是契约单元的内容不一样。
    """
    inputs = context.inputs
    if inputs.get("kernel_agent_result") is not None:
        return []  # 交卷毕——出口判定节点消化，规划器无可派
    from msagent.tuner_orchestrator.domains import registry as dreg

    skip = context.store_skip_domains()
    registry = dreg.builtin_registry(skip=skip) if skip is not None else None
    entry = registry.entry_for(pm.KERNEL_SLOT_KEY) if registry else None
    if entry is None:
        return []
    # 尝试号单源＝冻结面推导（1＋失败收账数，Coordinator._freeze 的
    # kernel_spawn_attempts）：每次 collect 失败烧掉当前发车，下一拍换新
    # 尝试号重发——旧 spawn 成功行不再顶门（否则死进程反复收账直到熔断）
    attempt = int(inputs.get("kernel_spawn_attempts") or 1)
    if context.done_with("domain.spawn", {"spawn_attempt": attempt}):
        return [
            context.task(
                "domain.collect",
                {
                    "slot": pm.KERNEL_SLOT_KEY,
                    "macro_cycle": int(inputs.get("kernel_agent_macro_cycle") or 0),
                    "round_no": int(inputs.get("kernel_agent_invocation_no") or 0),
                    "registry_form": entry.form,
                    "spawn_attempt": attempt,
                },
                side_effects=["domain_lease"],
            )
        ]
    # 网关瞬时抖动退避（B24）：上一次 collect 判定为共享网关自愈窗口内的
    # 瞬时信号（见 executors/domain.py::_classify_exit_without_result）时，
    # 新发车按递增退避等够时间——真错误（非此 error_class）不受影响，仍
    # 原速进入下面的发车/熔断
    backoff_s = context.gateway_backoff_remaining_s("domain.collect")
    if backoff_s > 0:
        return []
    brief = inputs.get("kernel_agent_brief")
    if not isinstance(brief, dict):
        return []
    # 租约单源＝brief 的 deadline_wall_clock_s（agent 侧自停预算也吃它），
    # 外加 flush 让位——避免 brief 与注册件缺省两源错位（agent 按前者自停、
    # collect 按后者收队）；run 级可支配余量在场时按余量收帽
    from msagent.tuner_orchestrator.executors.domain import FLUSH_GRACE_S

    deadline_s = (brief.get("process") or {}).get("deadline_wall_clock_s")
    remaining = inputs.get("remaining_budget_s")
    if (
        isinstance(deadline_s, int)
        and not isinstance(deadline_s, bool)
        and deadline_s > 0
    ):
        cap = (
            min(deadline_s, int(remaining))
            if isinstance(remaining, (int, float))
            and not isinstance(remaining, bool)
            else deadline_s
        )
        lease_window_s = int(cap) + FLUSH_GRACE_S
    else:
        lease_window_s = dm.lease_window_for(
            remaining, entry.lease_window_s_default
        )
    params: dict[str, Any] = {
        "slot": pm.KERNEL_SLOT_KEY,
        "macro_cycle": int(inputs.get("kernel_agent_macro_cycle") or 0),
        "round_no": int(inputs.get("kernel_agent_invocation_no") or 0),
        "form": entry.form,
        "invocation": list(entry.invocation),
        "lease_window_s": lease_window_s,
        "min_run_window_s": int(entry.min_run_window_s),
        "spawn_attempt": attempt,
        "brief": brief,
    }
    if entry.form == "leased":
        # 让渡（leased 序列第一步）：与域链（_domain_phase）共用同一个检查
        # 函数，不是独立复刻的一份——两边分叉过一次就真的漏过这一步
        # （leased 切换后真机会撞服务/卡冲突）
        yield_task = _yield_service_task(context)
        if yield_task is not None:
            return [yield_task]
        grant = brief.get("resource_grant") or {}
        nodes = grant.get("nodes") or []
        params["grant_cards"] = list(nodes[0]["cards"]) if nodes else []
    return [
        context.task(
            "domain.spawn",
            params,
            resources=["npu", "port"],
            side_effects=["domain_lease"],
        )
    ]


# ---------------------------------------------------------------- 域相位


def _yield_service_task(context: PlanContext) -> Task | None:
    """让渡（leased 序列第一步，§3.2 发车序列）：自家服务可能还占着卡/
    端口，发车前先确认停毕——出：``service.stop`` 未完成时的任务，已完成
    则 None（调用方据此判断可以继续往下发车）。

    域链（``_domain_phase``）与 KERNEL（``_kernel_agent_plan``）共用同一个
    让渡检查——leased 形态下"先停自家服务再发车"是资源生命周期层的通用
    纪律，不分槽位；此前 KERNEL 走的是另一套简化规划器、独立复刻了一份
    不带这步的 spawn 逻辑，两份实现分叉出真 bug（leased 切换后真机会撞
    服务/卡冲突）。
    """
    if context.done("service.stop"):
        return None
    return context.task(
        "service.stop",
        {"timeout_sec": context.params.get("stop_timeout_sec", 30)},
        side_effects=["service_lifecycle"],
    )


def _domain_phase(context: PlanContext) -> list[Task]:
    """域相位族（DOMAIN_SERVING / DOMAIN_QUANT / DOMAIN_HYPERPARAM）：按域子
    状态派确定性任务。

    分工与 op 线同构：本函数只回答「派什么」，子状态走到哪由
    ``domain_machine`` 判定（协调器每 tick 先推一格再重新冻结——见
    ``Coordinator._advance_domain_state``）。CONTROL 不派（相位出口谓词的
    戏）；判定停摆的格子（files 跳支、apply_unsupported）也不派——跳支迁移
    是判定层的账，派发面不抢戏。

    v1 边界：files 类提案不落实现（重建环接线前逐支记账
    跳过）；域测量链无 env.snapshot 配对面（域弧口径锁在 brief 的
    measurement_protocol——复测与基线同协议即同口径）。
    """
    inputs = context.inputs
    state = str(inputs.get("domain_state") or "")
    if state == dm.DOMAIN_YIELD:
        # 让渡（leased 序列第一步）：确认停毕才发车——service_stopped 由
        # 判定层读 stop 行迁移 SPAWN，这里只管把停服任务派出去
        task = _yield_service_task(context)
        return [task] if task is not None else []
    if state == dm.DOMAIN_SPAWN:
        return _domain_spawn(context)
    if state == dm.DOMAIN_COLLECT:
        attempt = int(inputs.get("spawn_attempts") or 1)
        # 收账毕的迁移在判定层；still_running＝有界轮询到点交还、下 tick 再
        # 派一次（done_with 只认成功行——still_running 也是成功行，故须以
        # collect_outcome 区分「收完了」与「还在跑」）
        if (
            context.done_with("domain.collect", {"spawn_attempt": attempt})
            and inputs.get("collect_outcome") != "still_running"
        ):
            return []
        return [
            context.task(
                "domain.collect",
                {
                    "slot": inputs.get("slot"),
                    "macro_cycle": int(inputs.get("macro_cycle") or 0),
                    "round_no": context.round_no,
                    "registry_form": inputs.get("form"),
                    "spawn_attempt": attempt,
                },
                side_effects=["domain_lease"],
            )
        ]
    if state == dm.DOMAIN_APPLY:
        return _domain_apply(context)
    if state == dm.DOMAIN_MEASURE:
        return _domain_measure(context)
    if state == dm.DOMAIN_ADJUDICATE:
        return _domain_restore(context)
    return []


def _domain_spawn(context: PlanContext) -> list[Task]:
    """SPAWN：装配 handoff_brief＋租约窗，派 domain.spawn（尝试号键控）。

    本尝试号已有成功行即不派（收账归 COLLECT）；失败行不挡重派——熔断器
    （同动作同轮三败）是失败的重出口。装配 fail-closed：单源缺关键面时
    **派一个必被验账器拒的任务**而非抛异常——planner 异常会炸 tick
    （``plan_tasks`` 裸调无兜底），装配错误随任务行落账、熔断三轮带因
    停车，比进程崩溃与静默 stalled 都诚实。
    """
    inputs = context.inputs
    attempt = int(inputs.get("spawn_attempts") or 1)
    if context.done_with("domain.spawn", {"spawn_attempt": attempt}):
        return []
    from msagent.tuner_orchestrator.domains import registry as dreg

    slot = str(inputs.get("slot") or "")
    skip = context.store_skip_domains()
    registry = dreg.builtin_registry(skip=skip) if skip is not None else None
    if registry is None or not registry.is_active:
        return []  # 老 run（键缺席）或登记表空（全跳过）＝域相位不存在
    entry = registry.entry_for(slot) if slot else None
    if entry is None:
        return []
    lease_window_s = dm.lease_window_for(
        inputs.get("remaining_budget_s"), entry.lease_window_s_default
    )
    params: dict[str, Any] = {
        "slot": slot,
        "macro_cycle": int(inputs.get("macro_cycle") or 0),
        "round_no": context.round_no,
        "form": entry.form,
        "invocation": list(entry.invocation),
        "lease_window_s": lease_window_s,
        "min_run_window_s": int(entry.min_run_window_s),
        "spawn_attempt": attempt,
    }
    try:
        brief = _domain_brief(context, entry, lease_window_s)
        params["brief"] = brief
        if entry.form == "leased":
            # grant_cards 是执行器租借闸/设备注入面的参数侧；卡号坐标从装配
            # 好的 brief 取（v1.2 翻 nodes[]：resource_grant.nodes[0].cards
            # 与 hardware.nodes[0].cards 同源——生成器内部单源解析，派发面
            # 不第二次解析）
            grant = brief.get("resource_grant") or {}
            nodes = grant.get("nodes") or []
            params["grant_cards"] = list(nodes[0]["cards"]) if nodes else []
    except ValueError as exc:
        params["brief"] = {"assembly_error": str(exc)}
    return [
        context.task(
            "domain.spawn",
            params,
            resources=["npu", "port"],
            side_effects=["domain_lease"],
        )
    ]


def _anchor_prior_private_state(
    prior_own: Any, prior_own_workspace: Any
) -> str | None:
    """入：``prior_own_result``（本槧位上一次调用的 result 内容或 None）、
    ``prior_own_workspace``（该次调用的工作区路径字符串或 None）。出：
    anchored private_state 指针——相对路径锚该工作区、绝对路径原样直通；
    无私载/非串指针/无上一次调用＝None（契约 §2 段语义 4：盲转不校验
    载荷在不在场，只钉指针形）。
    """
    if not isinstance(prior_own, dict) or not isinstance(prior_own_workspace, str):
        return None
    pointer = prior_own.get("private_state")
    if not isinstance(pointer, str) or not pointer.strip():
        return None
    candidate = Path(pointer)
    if not candidate.is_absolute():
        candidate = Path(prior_own_workspace) / candidate
    return str(candidate)


def _domain_brief(
    context: PlanContext, entry: Any, lease_window_s: int
) -> dict[str, Any]:
    """装配 handoff_brief（brief 生成器的调起面——单源抄送，装配期 fail-closed）。

    基线读数/噪声带缺＝ValueError（判定参照系不能装糊涂）；env_versions 缺
    键、npu_devices 解析不出由生成器同款炸（校验器会拒的件，生成器不吐）。

    源面（契约 v1.2）：prior_artifacts＝上一域轮 result.json 的
    proposals 产物路径（跨域续链——链上一域的输出物即「上一轮 subagent
    输出」，首轮为空）；脊柱自家热点件走 read_only_extras（读侧白名单，
    不进 shared_evidence）；prior_state＝上一域轮 result.json 指针；
    dataset_ref＝负载数据集指针（custom_dataset_path 有则透传）。
    """
    from msagent.tuner_orchestrator.domains import brief as dbrief
    from msagent.tuner_orchestrator.state.decision import declared_goal_pct

    inputs = context.inputs
    run_dir = context.store.run_dir
    resolved = context.resolved
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    baseline_median = perf.get("throughput_median")
    noise_band = perf.get("noise_band_pct")
    if not isinstance(baseline_median, (int, float)) or isinstance(
        baseline_median, bool
    ):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 throughput_median——基线读数"
            "不齐，brief 的判定参照系不能装糊涂"
        )
    if not isinstance(noise_band, (int, float)) or isinstance(noise_band, bool):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 noise_band_pct——噪声带不齐，"
            "brief 的判定门槛不能装糊涂"
        )
    # 卡型：健康快照最新值（采集一个 tick 一次的纪律——读产物不现采）
    devices: list[Any] = []
    health = _json_or_none(run_dir / "state" / "health.json") or {}
    latest = health.get("latest")
    if isinstance(latest, dict):
        values = latest.get("values")
        if isinstance(values, dict) and isinstance(values.get("npu_devices"), list):
            devices = values["npu_devices"]
    npu_type = "unknown"
    if devices and isinstance(devices[0], dict) and devices[0].get("name"):
        npu_type = str(devices[0]["name"])
    # run 级增量目标折算成轴判式（生成器不猜——折算面在调起方，此即调起方；
    # 未声明＝None＝brief 判式回落「打过基线读数」）
    goal_pct = declared_goal_pct(
        _json_or_none(run_dir / "baseline" / "baseline.json")
    )
    user_goal = None
    if goal_pct is not None:
        user_goal = (
            dbrief.DEFAULT_MAXIMIZE_AXIS,
            ">",
            float(baseline_median) * (1.0 + goal_pct / 100.0),
        )
    # 上一槧位产物面（跨槧位续链——prior_artifacts 进 shared_evidence、
    # prior_state 进 process 段；首个槧位调起为空/None）：history 回溯单源
    # 于 coordinator（Coordinator._prior_slot_artifacts），不再按轮号跨树
    # 比较——各槧位名独立计数后轮号已不跨树可比
    prior_artifacts = tuple(inputs.get("prior_slot_artifacts") or ())
    prior_state = inputs.get("prior_slot_result_path")
    # 契约 §2 段语义 4：同域上轮 private_state 盲转（同域单消费者——
    # 跨域私载不经此递入）；上一次本槧位调用的 result 内容单源于
    # coordinator（Coordinator._own_prior_result）；非空字符串才转发，
    # 相对路径锚该次调用的工作区（锚定责任在脊柱侧），绝对路径原样直通
    prior_private_state = _anchor_prior_private_state(
        inputs.get("prior_own_result"), inputs.get("prior_own_workspace")
    )
    # 脊柱自家热点件（attribution.distill 的域中立产物）进读侧白名单——
    # 无则不臆造（E′ 未跑过的 run 里没有它，是合法形态）
    read_only_extras: list[str] = []
    neutral = _latest_round_file(run_dir, "hotspots_neutral.json")
    if neutral is not None:
        read_only_extras.append(str(neutral))
    dataset_ref = context.params.get("custom_dataset_path")
    if not isinstance(dataset_ref, str) or not dataset_ref.strip():
        dataset_ref = None
    grant = None
    if entry.form == "leased":
        port = resolved.get("port")
        try:
            service_ports = (int(port),) if port else ()
        except (TypeError, ValueError):
            service_ports = ()
        # 卡号解析单源：生成器内部的解析器直用（再写一份必然漂移——
        # 「一个字段两套契约」的老病）
        grant = dbrief.LeaseGrant(
            cards=dbrief._cards_from_resolved(resolved),
            service_ports=service_ports,
            lease_window_s=int(lease_window_s),
        )
    return dbrief.build_domain_brief(
        dbrief.DomainBriefSources(
            run_dir=run_dir,
            slot=str(inputs.get("slot") or ""),
            macro_cycle=int(inputs.get("macro_cycle") or 0),
            # 这个槧位名自己被调起的第几次（独立计数，单源于 coordinator）
            # ——不是盘面候选弧轮；与工作区命名/brief.cycle.round 同一个数
            round_no=int(inputs.get("slot_invocation_no") or 1),
            resolved=resolved,
            env_versions=(
                _json_or_none(run_dir / "baseline" / "env_versions.json") or {}
            ),
            npu_type=npu_type,
            baseline_metrics={
                dbrief.DEFAULT_MAXIMIZE_AXIS: float(baseline_median)
            },
            noise_band_pct=float(noise_band),
            deadline_wall_clock_s=int(lease_window_s),
            max_turns=int(context.params.get("agent_max_turns") or 120),
            code_id=str(
                (
                    _json_or_none(run_dir / "state" / "code_id.json") or {}
                ).get("code_id")
                or ""
            ),
            user_goal=user_goal,
            prior_artifacts=prior_artifacts,
            read_only_extras=tuple(read_only_extras),
            prior_state=prior_state,
            prior_private_state=prior_private_state,
            dataset_ref=dataset_ref,
            grant=grant,
        )
    )


def _domain_prior_round_artifacts(
    run_dir: Path, round_no: int
) -> tuple[tuple[str, ...], str | None]:
    """上一域轮的产物面（shared_evidence 的装配源）。

    出：(prior_artifacts, prior_state)。prior_artifacts＝上一域轮
    result.json ``proposals`` 路径里**盘上在场**的产物件（路径制同容器
    坐标系解析——相对路径锚该轮工作区）；prior_state＝该 result.json 的
    路径（指针非内容）。上一域轮＝domains/*/c*-r*/ 里轮号小于本轮、带
    result.json 的最大轮（跨域续链：链上一域即「上一轮」）。无更早域轮
    ＝((), None)（首轮合法形态）。

    **已退役**（S4b-11）：轮号独立按槧位名计数后不再跨树可比，续链单源
    改走 ``Coordinator._prior_slot_artifacts``（history 回溯）；本函数不
    再有调用方，留作旧实现参照——下批清理时随之删除。
    """
    domains_dir = run_dir / "domains"
    if not domains_dir.is_dir():
        return (), None
    best_dir: Path | None = None
    best_round = -1
    for workspace in domains_dir.glob("*/c*-r*"):
        match = re.search(r"-r(\d+)$", workspace.name)
        if match is None or not workspace.is_dir():
            continue
        prior_round = int(match.group(1))
        if prior_round >= int(round_no) or prior_round <= best_round:
            continue
        if not (workspace / "result.json").is_file():
            continue
        best_dir, best_round = workspace, prior_round
    if best_dir is None:
        return (), None
    result = _json_or_none(best_dir / "result.json")
    artifacts: list[str] = []
    if isinstance(result, dict) and isinstance(result.get("proposals"), list):
        for entry in result["proposals"]:
            if not isinstance(entry, str) or not entry.strip():
                continue
            path = Path(entry)
            if not path.is_absolute():
                path = best_dir / path
            if path.is_file():
                artifacts.append(str(path))
    return tuple(artifacts), str(best_dir / "result.json")


def _latest_round_file(run_dir: Path, name: str) -> Path | None:
    """run 目录里轮键控产物的最新一份（round-N/<name> 取 N 最大者在场者；
    无＝None——读产物不现采，缺席是合法形态不臆造）。"""
    best: Path | None = None
    best_round = -1
    for candidate in run_dir.glob(f"round-*/{name}"):
        match = re.fullmatch(r"round-(\d+)", candidate.parent.name)
        if match is None or not candidate.is_file():
            continue
        round_no = int(match.group(1))
        if round_no > best_round:
            best, best_round = candidate, round_no
    return best


def _domain_proposal(
    context: PlanContext, proposal_id: str
) -> dict[str, Any] | None:
    """出：本域轮 result.json **路径制装载**出的该 id 提案体。

    v1.2 路径制：提案体在产物件里、result.json 只带路径；装载/
    校验/跨件唯一性与 :func:`...domains.result.load_result_proposals` 单源
    （坏支拒收在此同样生效——拒收支不该被 apply）。缺席/坏件/拒收支＝None。
    """
    from msagent.tuner_orchestrator.domains import brief as dbrief
    from msagent.tuner_orchestrator.domains.result import load_result_proposals

    inputs = context.inputs
    slot = str(inputs.get("slot") or "")
    if not slot:
        return None
    workspace = dbrief.domain_round_dir(
        context.store.run_dir,
        slot,
        int(inputs.get("macro_cycle") or 0),
        context.round_no,
    )
    result = _json_or_none(workspace / "result.json")
    if not isinstance(result, dict):
        return None
    good, _rejected = load_result_proposals(workspace, result)
    for proposal in good:
        if str(proposal.get("id") or "") == str(proposal_id):
            return proposal
    return None


def _domain_apply(context: PlanContext) -> list[Task]:
    """APPLY：当前支提案落进派生 resolved、真起服。

    ``reuse_running=False``——在跑的服带的是上一支/基线的配置，查活复用
    会把旧配置测成本支读数（service 执行器 False 分支＝先停后起）。
    """
    inputs = context.inputs
    tag = str(inputs.get("current_proposal_id") or "")
    kind = str((inputs.get("proposal_kinds") or {}).get(tag) or "")
    if not tag or kind == "files" or inputs.get("apply_unsupported"):
        return []
    if context.done_with(
        "service.start", {dm.APPLY_MARKER: True, "domain_proposal_id": tag}
    ):
        return []  # 本支起服在途/已确认——迁移归判定层
    proposal = _domain_proposal(context, tag)
    if proposal is None:
        return []
    derived = dm.apply_proposal_to_resolved(context.resolved, proposal)
    if derived is None:
        return []
    return [
        context.task(
            "service.start",
            {
                "resolved": derived,
                "reuse_running": False,
                "health_timeout_sec": _health_timeout(context),
                dm.APPLY_MARKER: True,
                "domain_proposal_id": tag,
            },
            resources=["service", "port"],
            side_effects=["service_lifecycle"],
        )
    ]


def _domain_measure(context: PlanContext) -> list[Task]:
    """MEASURE：当前支的同口径测量链（perf×N → aggregate → golden → compare）。

    与 :func:`_e2e_validate` 同链同纪律，两处分野：**计数键＝当前支 tag 的
    盘面件**（一轮多支共享轮号，``context.count`` 会串支——判齐面 freeze
    已按 ``round-N/<tag>/e2e/`` 数好，此处照读）；无 env.snapshot／MFU／
    折算／轮摘要（域弧口径锁在 brief 协议、判定归 domain_machine 自己的
    判定账）。
    """
    inputs = context.inputs
    tag = str(inputs.get("current_proposal_id") or "")
    if not tag:
        return []
    run_dir = context.store.run_dir
    bench_params = {
        "resolved": context.resolved,
        "scope": context.round_no,
        "measure_tag": tag,
    }
    target = int(inputs.get("measure_rounds_target") or 0)
    perf_done = int(inputs.get("perf_rounds_done") or 0)
    if perf_done < target:
        return [
            context.task(
                "bench.perf",
                {**bench_params, "repeat": perf_done + 1},
                resources=["service"],
            )
        ]
    if not context.done_with(
        "bench.aggregate", {"scope": context.round_no, "measure_tag": tag}
    ):
        return [
            context.task(
                "bench.aggregate",
                {"scope": context.round_no, "measure_tag": tag},
            )
        ]
    if inputs.get("golden_required"):
        dataset = context.params.get("custom_dataset_path")
        golden_done = int(inputs.get("golden_rounds_done") or 0)
        if dataset and golden_done < dm.DOMAIN_GOLDEN_ROUNDS:
            return [
                context.task(
                    "bench.golden",
                    {
                        **bench_params,
                        "custom_dataset_path": dataset,
                        "repeat": golden_done + 1,
                    },
                    resources=["service"],
                )
            ]
        # 比对无条件派（基线侧 golden 缺席时由执行器响亮报「缺少基线预测
        # 文件」走熔断——比静默卡在 golden 门上诚实）
        round_scope = f"round-{context.round_no}/{tag}"
        if not context.done_with("report.golden_compare", {"scope": round_scope}):
            return [
                context.task(
                    "report.golden_compare",
                    {
                        "round_no": context.round_no,
                        "scope": round_scope,
                        "baseline": [
                            str(run_dir / rel)
                            for rel in _golden_indexes(run_dir, "baseline")
                        ],
                        "optimized": [
                            str(run_dir / rel)
                            for rel in _golden_indexes(run_dir, round_scope)
                        ]
                        or None,
                    },
                )
            ]
    return []


def _domain_restore(context: PlanContext) -> list[Task]:
    """ADJUDICATE：全支毕而 serve 停在非采纳面时，复原到采纳面（无采纳＝基线）。

    复原是相位出口的前置（restore_needed 由判定层在收口分支算好）——
    不复原就收口，下一个相位/宏周期起跑量的是上一支的配置。
    """
    inputs = context.inputs
    if not inputs.get("restore_needed"):
        return []
    if context.done_with("service.start", {dm.RESTORE_MARKER: True}):
        return []
    resolved = context.resolved
    adopted = dm.best_keeper_id(list(inputs.get("verdict_rows") or []))
    if adopted:
        proposal = _domain_proposal(context, adopted)
        if proposal is not None:
            derived = dm.apply_proposal_to_resolved(resolved, proposal)
            if derived is not None:
                resolved = derived
        # 采纳支落不了派生面（理论不可达——测过的支都起过服）：回落基线，
        # 判定件里的 adopted 面仍在，人工可核对
    return [
        context.task(
            "service.start",
            {
                "resolved": resolved,
                "reuse_running": False,
                "health_timeout_sec": _health_timeout(context),
                dm.RESTORE_MARKER: True,
            },
            resources=["service", "port"],
            side_effects=["service_lifecycle"],
        )
    ]


_HANDLERS = {
    pm.INIT: _init,
    pm.PREFLIGHT: _preflight,
    pm.BASELINE: _baseline,
    pm.PROFILE: _profile,
    pm.E_PRIME_REPROFILE: _profile,
    pm.OPERATOR_TUNING: _operator_tuning,
    pm.E2E_VALIDATE: _e2e_validate,
    pm.DECIDE: _decide,
    pm.ROLLBACK: _rollback,
    pm.REDEPLOY: _redeploy,
    pm.CLOSE: _close,
    pm.DOMAIN_SERVING: _domain_phase,
    pm.DOMAIN_QUANT: _domain_phase,
    pm.DOMAIN_HYPERPARAM: _domain_phase,
}
