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
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tuner.phases import domain_machine as dm
from tuner.phases import model as pm
from tuner.tasks.model import Task, make_task_id

if TYPE_CHECKING:
    from tuner.state.store import StateStore

__all__ = [
    "PlanContext",
    "plan_tasks",
]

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

    def store_skip_domains(self) -> frozenset[str]:
        """返回本 run 跳过的域名，缺省空集。"""
        raw = self.params.get("skip_domains")
        if isinstance(raw, (list, tuple, set, frozenset)):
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
        from tuner.state import codeid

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
        from tuner.tasks.model import Task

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
        from tuner.executors.base import ERROR_GATEWAY_TRANSIENT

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
    if context.phase == pm.E_PRIME_REPROFILE:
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
                    # run 级目标声明随摘要落盘（user_goal 段）：它是声明不是
                    # 实测，但必须与基线读数同件——brief 装配、收口判定与
                    # objective 快通道都只认 baseline.json 这一个源。此前
                    # 本段无生产者，--goal／延迟 SLO 全程落空
                    "user_goal": _declared_user_goal(context.params),
                },
            )
        ]
    return []


def _declared_user_goal(params: dict[str, Any]) -> dict[str, Any]:
    """入：run 级参数。出：``baseline.json`` 的 ``user_goal`` 段（只含已声明键）。

    键名对齐 :func:`...state.decision._resolve_loop_params` 的第二层读法
    （``goal_throughput_pct`` 与延迟两键），未声明的键不写——「段在场但键
     缺席」与「没声明」在读侧同义，不塞 null 污染声明面。
    """
    declared: dict[str, Any] = {}
    for key, source in (
        ("goal_throughput_pct", "target_gain_pct"),
        ("ttft_limit_ms", "ttft_limit_ms"),
        ("tpot_limit_ms", "tpot_limit_ms"),
    ):
        value = params.get(source)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            declared[key] = float(value)
    return declared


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
    from tuner.executors import service as svc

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
    **按阶段过滤**：采集任务只使用本阶段本轮的数据，避免跨阶段的同名任务混入。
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


# ---------------------------------------------------------------- KERNEL 外部 agent


def _json_or_none(path: Path) -> dict | None:
    """入：``path`` 文件路径。出：解析后的字典；不可读或非字典时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None




def _kernel_agent_plan(context: PlanContext) -> list[Task]:
    """KERNEL 在 E_PRIME_REPROFILE 中派发 ``domain.spawn``／``domain.collect``。

    恰一发车一收账，无提案迭代（``domain_machine`` 的多提案测量/判定循环对
    KERNEL 不适用：agent 自带租借资源自行测量/自行 keep-rollback，
    脊柱不 redeploy/复测，只凭恰一支 result 在 close／域接手／reloop 三者间
    路由——1112 设计档 §3.2「候选级 keep/rollback 全在单元内」）。资源生命
    周期层（让渡/发车）与域链共用 :func:`_yield_service_task`，不是独立复刻
    一份——这层和域插件的形态完全一样，只是契约单元的内容不一样。
    """
    inputs = context.inputs
    if inputs.get("kernel_agent_result") is not None:
        return []  # 交卷毕——出口判定节点消化，规划器无可派
    from tuner.domains import registry as dreg

    registry = dreg.builtin_registry(skip=context.store_skip_domains())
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
    from tuner.executors.domain import FLUSH_GRACE_S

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
        "invocation": list(entry.invocation),
        "lease_window_s": lease_window_s,
        "min_run_window_s": int(entry.min_run_window_s),
        "spawn_attempt": attempt,
        "brief": brief,
    }
    # 让渡（租借发车序列第一步）：与域链（_domain_phase）共用同一个检查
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
                    "round_no": int(inputs.get("slot_invocation_no") or context.round_no),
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
    from tuner.domains import registry as dreg

    slot = str(inputs.get("slot") or "")
    registry = dreg.builtin_registry(skip=context.store_skip_domains())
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
        "round_no": int(inputs.get("slot_invocation_no") or context.round_no),
        "invocation": list(entry.invocation),
        "lease_window_s": lease_window_s,
        "min_run_window_s": int(entry.min_run_window_s),
        "spawn_attempt": attempt,
    }
    try:
        brief = _domain_brief(context, entry, lease_window_s)
        params["brief"] = brief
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
    from tuner.domains import brief as dbrief
    from tuner.state.decision import declared_goal_pct, declared_latency_slo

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
    baseline_decl = _json_or_none(run_dir / "baseline" / "baseline.json")
    goal_pct = declared_goal_pct(baseline_decl)
    user_goal = None
    if goal_pct is not None:
        user_goal = (
            dbrief.DEFAULT_MAXIMIZE_AXIS,
            ">",
            float(baseline_median) * (1.0 + goal_pct / 100.0),
        )
    latency_slo = declared_latency_slo(baseline_decl)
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
    dataset_ref = context.params.get("custom_dataset_path")
    if not isinstance(dataset_ref, str) or not dataset_ref.strip():
        dataset_ref = None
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
            baseline_metrics=dbrief.baseline_axes(
                baseline_median, perf.get("latency")
            ),
            noise_band_pct=float(noise_band),
            deadline_wall_clock_s=int(lease_window_s),
            max_turns=int(context.params.get("agent_max_turns") or 250),
            code_id=str(
                (
                    _json_or_none(run_dir / "state" / "code_id.json") or {}
                ).get("code_id")
                or ""
            ),
            user_goal=user_goal,
            # 延迟 SLO（绝对上限）＋声明轴同作无回退轴（相对回归）：单源
            # 同一段 run 级声明，两道门在判卷侧各判各的
            latency_slo=latency_slo,
            no_regression_axes=tuple(sorted(latency_slo)),
            # run 级时间账（None＝不设预算墙）：本轮租约是从可支配余量里
            # 切的一片，账目同源于 coordinator
            time_budget=inputs.get("time_budget"),
            prior_artifacts=prior_artifacts,
            prior_state=prior_state,
            prior_private_state=prior_private_state,
            dataset_ref=dataset_ref,
            grant=grant,
        )
    )


def _domain_proposal(
    context: PlanContext, proposal_id: str
) -> dict[str, Any] | None:
    """出：本域轮 result.json **路径制装载**出的该 id 提案体。

    v1.2 路径制：提案体在产物件里、result.json 只带路径；装载/
    校验/跨件唯一性与 :func:`...domains.result.load_result_proposals` 单源
    （坏支拒收在此同样生效——拒收支不该被 apply）。缺席/坏件/拒收支＝None。
    """
    from tuner.domains import brief as dbrief
    from tuner.domains.result import load_result_proposals

    inputs = context.inputs
    slot = str(inputs.get("slot") or "")
    if not slot:
        return None
    workspace = dbrief.domain_round_dir(
        context.store.run_dir,
        slot,
        int(inputs.get("macro_cycle") or 0),
        int(inputs.get("slot_invocation_no") or context.round_no),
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
    pm.CLOSE: _close,
    pm.DOMAIN_SERVING: _domain_phase,
    pm.DOMAIN_QUANT: _domain_phase,
    pm.DOMAIN_HYPERPARAM: _domain_phase,
}
