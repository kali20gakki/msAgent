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

from typing import TYPE_CHECKING, Any

import json
from pathlib import Path

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state import envsnap
from msagent.tuner_orchestrator.tasks.model import Task, make_task_id

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["HANDOFF_PHASES", "MIXED_PHASES", "PlanContext", "plan_tasks"]

# 由 AI 会话承担判断、协调器不为其规划确定性任务的阶段。
#
# **OPERATOR_TUNING 不在此列**：它是混合通道——确定性动作（采集、精度、性能、
# 停止准则、审查）由协调器按子状态机直派，判断类动作（机制选择、Bound 判定、
# 写 patch）由 AI 提案。两者在同一阶段内交替，故它既要规划任务、也要调起会话。
HANDOFF_PHASES: frozenset[str] = frozenset({pm.ATTRIBUTION, pm.REDEPLOY})

# 混合通道阶段：既规划确定性任务，也在判断类子状态调起会话。
MIXED_PHASES: frozenset[str] = frozenset({pm.OPERATOR_TUNING})

# 性能测试的轮数。中位数需要至少三个样本，少于此判定不可信
PERF_ROUNDS = 3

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
        只数**这份代码判定的成功**，服务重试门与次数上限。真机验出混用的后果：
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

    def done_with(self, kind: str, matches: dict[str, Any]) -> bool:
        """入：``kind`` 任务类型、``matches`` 须逐项相等的派发参数。出：是否存在
        参数匹配的成功记录。

        ``done`` 只知道"成功过"，不知道成功时量的是哪一份产物。口径拨回归档了
        旧 rounds/、编辑翻了轮、同轮重测换了结果文件——旧成功记录就成了顶住
        派发门的空账（真机即如此卡死：op.accuracy 的成功记录还在，产物已随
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

    def next_seq(self) -> int:
        """出：本轮内下一个任务的序号（用于生成任务标识）。"""
        return len(self.store.tasks_by_round(self.round_no)) + 1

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
    """PREFLIGHT：解析配置 → 核对环境事实 → 检查 AISBench 环境。

    解析须先完成——后续两个阶段的全部参数都来自它，环境核对也要用其中的模型路径
    与端口。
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
                        "health_timeout_sec": context.params.get(
                            "health_timeout_sec", 900
                        ),
                        # 已有存活实例时复用；此处是"不存活"路径，故需真正启动
                        "reuse_running": True,
                    },
                    resources=["service", "port"],
                    side_effects=["service_lifecycle"],
                )
            ]
        return []

    bench_params = {"resolved": resolved, "scope": "baseline"}
    if not context.done("bench.golden"):
        dataset = context.params.get("custom_dataset_path")
        if dataset:
            return [
                context.task(
                    "bench.golden",
                    {**bench_params, "custom_dataset_path": dataset},
                    resources=["service"],
                )
            ]
        # 走到此处说明未提供问答数据集。正常流程不会出现——PF-8 在预检阶段即已
        # 拦住，故此处不再派 golden 而继续推进 perf；若最终仍缺精度底座，BL-2 会在
        # 基线摘要组装完成后指出。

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
    if not context.done("bench.aggregate"):
        return [context.task("bench.aggregate", {"scope": "baseline"})]
    if not context.done("report.baseline_summary"):
        return [
            context.task(
                "report.baseline_summary",
                {
                    "resolved": resolved,
                    "golden_consistency": context.params.get("golden_consistency", 1.0),
                },
            )
        ]
    return []


def _profile(context: PlanContext) -> list[Task]:
    """PROFILE：清理旧数据 → 计划 → 逐负载采集与解析 → 校验。

    采集与解析按负载逐个推进：两者都是长耗时动作，且解析须在采集之后，合在一个
    tick 内会使失败难以定位。

    **清理排在最前而非最后**：它删的是若干轮之前的原始数据，放在队首或队尾语义
    相同；但放队尾永远等不到自己的 tick——校验执行完的那个 tick 门禁即全通、阶段
    当即迁走。真机实测清理从未执行过，而单卡原始数据可达数 GB，十轮就会占满磁盘。
    放在采集前还有个附带好处：腾出空间再采，而不是采完才发现没地方放。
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
    的 perf 代起共用（#55）：reuse 语义、就绪等待、解析来源这条「怎么起」只写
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
        health_timeout_sec=context.params.get("health_timeout_sec", 900),
    )
    return context.task(
        "service.start",
        request["params"],
        resources=["service", "port"],
        side_effects=["service_lifecycle"],
    )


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
    # **converged=false 的中间态结论 → 照常按子状态派发**：真机 1.95 实测
    # （serial 19 合格交卷反成死锁源）——此前 present 即零派发，与出口谓词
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

    if state == om.OP_BASELINE and (
        not context.done("op.baseline")
        or context.inputs.get("op_baseline_stale")
        or not context.inputs.get("op_baseline_result")
    ):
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
        # **基准命令未提案时不派基线**，与采集、精度那两步同一条规则：参数由提案给
        # 的动作，参数没到就不该派——派了也只是把同一个必然失败重复到失败上限。
        #
        # 这处对称性是我漏的：写这段时基线还不需要提案参数（当时以为 result_saver
        # 会自己测），改成"先跑基准命令再记录"之后它就需要了，而这个判断没跟着加。
        # 真机表现是进 OPERATOR_TUNING 后 op.baseline 连失败 4 次然后阻塞，而那
        # 4 次全都不可能成功——agent 根本还没被调起提 op.plan。
        #
        # 判断本身在 ``om.pending_proposal``：**提示词渲染"你现在该提什么"读的是
        # 同一个函数**。此前这里拦住了而提示词没说在等什么，于是 agent 取了一遍
        # state 就收手——两边各自等对方，而谁都不报错。edit_refusal 是门判断用不
        # 上的事实（有拒收也照样要调 agent），但必填键保证没人能漏传——漏传＝
        # 提示词侧退回无条件「等 op.edit」（#56，serial 26 的环点）
        if (
            om.pending_proposal(
                context.inputs,
                bound_analyzed=False,
                edit_refusal=om.last_edit_refusal(
                    context.store,
                    phase=context.phase,
                    round_no=context.round_no,
                ),
            )
            is not None
        ):
            return []  # 规划不出 → 混合通道据此调起 agent 提 op.plan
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
                    # 量具身份章（#51）：冻结侧同一份（``om.bench_failure_state``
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

    if state == om.OP_PROFILE:
        # 采集参数由提案给出；没有就先让 agent 提 op.plan，不替它构造
        if (
            om.pending_proposal(
                context.inputs,
                bound_analyzed=False,
                edit_refusal=om.last_edit_refusal(
                    context.store,
                    phase=context.phase,
                    round_no=context.round_no,
                ),
            )
            is not None
        ):
            return []
        # 重试门只数这份代码判定的成功：旧代码把"退 0 无 CSV"记成功又被复用
        # 三次，四行存量永远顶死上限为 2 的门——修复装上后一次都派不出去
        attempts = context.count_since_code("op.msopprof")
        if attempts <= int(context.inputs.get("op_profile_retries") or 0):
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
                        # 采集身份章（#53）：冻结侧同一份（``om.prof_failure_state``
                        # 算出、经 ``_OP_PLANNER_KEYS`` 白名单到派发层）——失败行按
                        # 它归连败账，改 msopprof_args 重提即换章清账。执行器不消费
                        # 它，纯审计键
                        "prof_gauge": context.inputs.get("op_prof_gauge"),
                        # 重采这条分支与首采共用同一组执行约束：工作目录与可见卡
                        # 不能只在一条路径上设——漏的那条正是不会被注意到的那条
                        "cwd": plan.get("work_dir") or _repo_root(context),
                        "npu_devices": _npu_devices(context),
                    },
                    resources=["npu"],
                )
            ]
        return []

    if state == om.BOUND_ANALYSIS:
        # 初筛是确定性的；证据与置信度由 op.bound_verdict 提案补齐
        if not context.done("op.bound_analyze"):
            return [context.task("op.bound_analyze", base)]
        return []

    if state == om.CANDIDATE_EDIT:
        return []  # 机制选择与写 patch 全是判断类，交提案

    if state == om.OP_ACCURACY and not (
        # 完成记录须有产物背书：转移门看 ``accuracy_pass``（产物在不在），派发门
        # 此前却只看任务表——口径拨回把旧 rounds/ 归档后，记录还在、产物没了，
        # 机器停在 OP_ACCURACY 既不派也不走（真机 r13/r14 即如此空转）。
        # ``op_accuracy_pass`` 是它的白名单别名（``_op_facts`` 落）
        context.done("op.accuracy")
        and context.inputs.get("op_accuracy_pass") is not None
    ):
        command = plan.get("accuracy_command")
        if (
            om.pending_proposal(
                context.inputs,
                bound_analyzed=False,
                edit_refusal=om.last_edit_refusal(
                    context.store,
                    phase=context.phase,
                    round_no=context.round_no,
                ),
            )
            is not None
        ):
            return []  # 容差只能来自工程现有测试，不替它构造命令
        # 精度全集打在同一条推理服务上（真机 27B 第二次假 pass：op.accuracy
        # 直派比 service.start 早 3 个事件——origin=coordinator 的 resume 直派，
        # warmup 全灭时 aisbench 外壳照样退出码 0，判读层再准也是对着空转的
        # 外壳出结论）。与基准/采集/性能同一条"先确保服务"纪律。注意它只管
        # "活着"这半：改动态 cann-src/ops-nn 要 build+install+重启才生效，
        # 服务活着但载着旧 kernel 时测的仍是旧货——那一半靠 agent 侧的
        # 重部署交接纪律，控制面看不见 build 是否发生
        restart = _ensure_service(context)
        if restart is not None:
            return [restart]
        return [
            context.task(
                "op.accuracy",
                {
                    **base,
                    "edit_round": edit_round,
                    "command": command,
                    # 精度读法同源传下（plan 冻结的 accuracy_regex）：给了它，
                    # 精度结论按"退出码 0 且输出命中读数"双重判据收——退出码
                    # 是外壳的不是结论的，服务未起时外壳照样 0（真机 27B 假 pass）
                    "accuracy_regex": plan.get("accuracy_regex"),
                    # 套件自爆退出码同源传下（#50，真机 1.95 r27）：这些码表示
                    # 套件自身错误＝测量无效，执行器撞码判任务失败不落精度结论
                    # ——不传的话套件自爆会被记成 accuracy_pass=false 照走
                    # ACCURACY_FAIL_RETRY，烧 edit_round 逼换机制而机制从未被测过。
                    # 取冻结事实里的 ``op_suite_error_codes``（om.suite_error_codes
                    # 的合并口径：plan 优先、config 回退）而非直读 plan——冻结侧
                    # 无效化判定吃的就是它，两侧各读各的会漂成两个口径
                    "accuracy_suite_error_codes": context.inputs.get(
                        "op_suite_error_codes"
                    ),
                    # 精度测试路径通常相对工程仓根；不给 cwd 的话 pytest 在控制面的
                    # 工作目录里跑，找不到那个文件而表现为"测试失败"
                    "cwd": plan.get("work_dir") or _repo_root(context),
                    "npu_devices": _npu_devices(context),
                },
                resources=["npu"],
            )
        ]

    if state == om.OP_PERF and not (
        # 与 op.accuracy 同一条产物背书：perf.json 随 rounds/ 归档或轮次翻新后，
        # 旧成功记录不再顶门（本次 run 的 op.perf 只有失败记录没踩到，重入必踩）。
        # ``op_perf_measured`` 是 perf_measured 的白名单别名
        context.done("op.perf")
        and context.inputs.get("op_perf_measured")
    ):
        # 与基准/采集/精度同一条"等提案"门，而这里曾是唯一没有门的派发分支：
        # op.perf 的基准命令来自 scope（提案冻结）、工作目录来自 plan，内容被
        # 执行器拒收时（卡钉门等）重派只会重复同一个失败。真机四连败熔断、
        # 每次 --unblock 再烧一次，就是没有门的硬派——拒收事实在
        # ``om.pending_proposal`` 的首分支，与提示词同源
        if (
            om.pending_proposal(
                context.inputs,
                bound_analyzed=False,
                edit_refusal=om.last_edit_refusal(
                    context.store,
                    phase=context.phase,
                    round_no=context.round_no,
                ),
            )
            is not None
        ):
            return []
        # 性能复测走同一条基准命令，同一条"先确保服务"的纪律
        restart = _ensure_service(context)
        if restart is not None:
            return [restart]
        return [
            context.task(
                "op.perf",
                {
                    **base,
                    "edit_round": edit_round,
                    "cwd": plan.get("work_dir") or _repo_root(context),
                    "npu_devices": _npu_devices(context),
                },
                resources=["npu"],
            )
        ]

    if state == om.OP_REVIEW:
        # 对比报告键控在它量的那两份 result 上：``after_result`` 路径内嵌编辑轮次
        # 与时间戳，翻轮或同轮重测都会换文件，旧记录对不上即重出。多轮编辑是
        # MAX_EDIT_ROUNDS=8 的主路径——不键控的话第二轮起机器会拿着第一轮的
        # comparison 直接判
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
            return []  # 两份 result 还没齐：等，不造
        # 停止准则跟着对比走：对比重算过，旧 verdict 就不是这份量测的结论
        # （verdict 文件本身也盖了状态摘要章，转移门同源键控——见 freeze）。
        # 派发门同样要产物背书：多轮编辑同住一个 round_no，``done`` 只知道
        # "本阶段本轮成功过"——只认记录的话，第二轮起旧记录把重判顶住，转移门
        # 等重判、这里不派，机器死锁在 OP_REVIEW（verdict 损坏亦然）
        if not (
            context.done("op.stop_eval")
            and context.inputs.get("op_stop_verdict_present")
        ):
            return [
                context.task(
                    "op.stop_eval",
                    {
                        **base,
                        "edit_round": edit_round,
                        "state": context.inputs.get("op_iteration_state") or {},
                        # 停止准则的采信开关走 run 级参数（与 config/npu_devices
                        # 同一先例）：硬件上限证据默认仅记录不终止，由人按 run
                        # 决定是否采信——提案不能自证收手
                        "stop_conditions": context.params.get("stop_conditions"),
                    },
                )
            ]
        return []

    if state == om.CRITIC_GATE and not (
        context.done_with(
            # critic 的结论属于某一轮的 comparison——翻轮后旧 verdict 不顶门，重审
            "op.critic", {"edit_round": edit_round}
        )
        # 记录之外还要产物在：critic.json 损坏时记录对不上账，只认记录会让
        # 转移门（critic_present 键控）等重审、这里不派——与 stop_eval 同款死锁
        and context.inputs.get("op_critic_present")
    ):
        return [context.task("op.critic", {**base, "edit_round": edit_round})]

    return []


def _golden_index(scope: str) -> str:
    """入：``scope`` 范围目录名（``baseline`` 或 ``round-N``）。
    出：该范围下 golden 清单的相对路径。

    路径由 ``bench.golden`` 固定落在 ``<范围>/e2e/accuracy/golden.json``，故可直接
    推算——此前它从 run 级参数读（``golden_baseline_index``），而那个参数没有产出方，
    于是整个精度比对分支**永远不会被规划**，连带使 EV-2 恒假、E2E_VALIDATE 过不去。
    """
    return f"{scope}/e2e/accuracy/golden.json"


def _e2e_validate(context: PlanContext) -> list[Task]:
    """E2E_VALIDATE：同口径复测 → 汇总 → 精度比对 → 折算报告 → 轮次摘要。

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
    if not context.done("bench.aggregate"):
        return [context.task("bench.aggregate", {"scope": context.round_no})]

    # 精度比对：基线侧有 golden 清单才做（无 golden 数据集时基线侧也没跑，
    # 两侧对称）。本轮侧的清单由 bench.golden 落在同构位置。
    baseline_index = _golden_index("baseline")
    if (run_dir / baseline_index).is_file() and not context.done(
        "report.golden_compare"
    ):
        dataset = context.params.get("custom_dataset_path")
        if dataset and not context.done("bench.golden"):
            return [
                context.task(
                    "bench.golden",
                    {**bench_params, "custom_dataset_path": dataset},
                    resources=["service"],
                )
            ]
        round_index = _golden_index(f"round-{context.round_no}")
        return [
            context.task(
                "report.golden_compare",
                {
                    "round_no": context.round_no,
                    "baseline": str(run_dir / baseline_index),
                    "optimized": (
                        str(run_dir / round_index)
                        if (run_dir / round_index).is_file()
                        else None
                    ),
                },
            )
        ]

    if not context.done("report.projection"):
        projection_params = context.params.get("projection")
        if isinstance(projection_params, dict) and projection_params:
            return [
                context.task(
                    "report.projection",
                    {"round_no": context.round_no, **projection_params},
                )
            ]
        # 折算报告需算子级结果，来自调优阶段的交接产物；缺失时由 EV 门禁拦住

    if not context.done("report.round_summary"):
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

    两项合一：压测参数逐字段一致（``bench_lock_match``，EV-1 同源）与环境未显著漂移
    （基线/本轮两份快照逐项比）。任一不满足即不可比。

    **分开记原因**：读的人要知道"为什么不可比"才能处置——参数不符是配置问题（改回去
    重测），环境漂移是现场问题（等环境恢复或换时段重测）。只给一个 false 两种都没法处理。

    ``unknown`` 一并带出：缺快照时本函数不判不可比（老 run 没有快照），但"这次没真查"
    必须出现在产物里，否则"可比"这个结论会在从未校验的情况下被当成已校验。
    """
    run_dir = context.store.run_dir
    result = envsnap.compare(
        _json_or_none(envsnap.snapshot_path(run_dir, "baseline")),
        _json_or_none(envsnap.snapshot_path(run_dir, f"round-{context.round_no}")),
    )
    if not bool(context.inputs.get("bench_lock_match", True)):
        result.comparable = False
        result.reasons.insert(0, "压测参数与基线锁定值不一致（EV-1）")
    return result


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

    判定一轮只需一次，重复执行无意义。

    **声明 ``state_write`` 副作用，使其不参与幂等复用。** 判定虽是对产物的纯计算，
    但幂等键只覆盖动作参数，不覆盖它读的那些磁盘产物——而 ``ROLLBACK → DECIDE``
    是合法迁移，同一轮里第二次判定的参数与第一次完全相同。若允许复用，第二次会
    拿回上一次那条"回退"结论，再次路由到 ROLLBACK，在两阶段间来回弹。这与真机
    第 17 轮"复用了一个并不存在的运行中服务"是同一类：**幂等的前提是输入全在键
    里，读磁盘的动作不满足这个前提**。
    """
    if not context.done("decide.evaluate"):
        return [
            context.task(
                "decide.evaluate",
                {
                    "round_no": context.round_no,
                    "max_rounds": context.params.get("max_rounds"),
                    "target_gain_pct": context.params.get("target_gain_pct"),
                },
                side_effects=["state_write"],
            )
        ]
    return []


def _rollback(context: PlanContext) -> list[Task]:
    """ROLLBACK：执行回退序列。

    回退会改动代码与服务，故声明相应资源与副作用，确保执行期间不与度量并发。
    """
    if not context.done("rollback.execute"):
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
                },
                resources=["service", "worktree"],
                side_effects=["service_lifecycle", "workspace_write"],
            )
        ]
    return []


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
    """入：``context`` 规划上下文。出：已完成采集的原始数据目录列表。

    目录名由服务侧落盘时生成，无法预先推算，故从采集任务的结果指标中取回。
    """
    dirs: list[str] = []
    for row in context.store.tasks_by_state("succeeded"):
        if row.get("kind") != "profile.collect":
            continue
        if int(row.get("round_no") or 0) != context.round_no:
            continue
        raw_dir = context.store.task_metric(row["task_id"], "raw_dir")
        if raw_dir:
            dirs.append(str(raw_dir))
    return dirs


_HANDLERS = {
    pm.INIT: _init,
    pm.PREFLIGHT: _preflight,
    pm.BASELINE: _baseline,
    pm.PROFILE: _profile,
    pm.OPERATOR_TUNING: _operator_tuning,
    pm.E2E_VALIDATE: _e2e_validate,
    pm.DECIDE: _decide,
    pm.ROLLBACK: _rollback,
    pm.REDEPLOY: _redeploy,
    pm.CLOSE: _close,
}
