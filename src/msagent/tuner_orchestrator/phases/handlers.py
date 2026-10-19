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

P1 范围内只规划八个确定性阶段。归因、算子调优与回灌仍由原 AI 会话承担，协调器
在这些阶段的入口交接并暂停。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.tasks.model import Task, make_task_id

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["HANDOFF_PHASES", "PlanContext", "plan_tasks"]

# 由原 AI 会话承担的阶段：协调器在其入口交接并暂停（P1 分期接入）
HANDOFF_PHASES: frozenset[str] = frozenset(
    {pm.ATTRIBUTION, pm.OPERATOR_TUNING, pm.REDEPLOY}
)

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
    ) -> None:
        self.store = store
        self.phase = phase
        self.round_no = round_no
        self.inputs = inputs
        self.resolved = resolved or {}
        self.params = params or {}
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

    def next_seq(self) -> int:
        """出：本轮内下一个任务的序号（用于生成任务标识）。"""
        return len(self.store.tasks_by_round(self.round_no)) + 1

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
                {
                    "env_cmd": context.params.get("env_cmd"),
                    "python": context.params.get("aisbench_python"),
                },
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
        # 反复重启仍不存活时不再规划，交由 BL-1 门禁判阻塞——那才是正确结局
        if context.count("service.start") < MAX_SERVICE_STARTS:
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


def _e2e_validate(context: PlanContext) -> list[Task]:
    """E2E_VALIDATE：同口径复测 → 汇总 → 精度比对 → 折算报告 → 轮次摘要。

    轮次摘要必须最后组装：它要汇总前面全部结果，且它就是判定阶段的唯一输入。
    """
    resolved = context.resolved
    bench_params = {"resolved": resolved, "scope": context.round_no}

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

    if not context.done("report.golden_compare"):
        baseline_index = context.params.get("golden_baseline_index")
        if baseline_index:
            dataset = context.params.get("custom_dataset_path")
            if dataset and not context.done("bench.golden"):
                return [
                    context.task(
                        "bench.golden",
                        {**bench_params, "custom_dataset_path": dataset},
                        resources=["service"],
                    )
                ]
            return [
                context.task(
                    "report.golden_compare",
                    {
                        "round_no": context.round_no,
                        "baseline": baseline_index,
                        "optimized": context.params.get("golden_round_index"),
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
        return [
            context.task(
                "report.round_summary",
                {
                    "round_no": context.round_no,
                    "candidates_remaining": context.params.get(
                        "candidates_remaining", 0
                    ),
                    "precision_pass": context.params.get("precision_pass"),
                    "service_stable": context.params.get("service_stable", True),
                    "comparable": context.params.get("comparable", True),
                },
            )
        ]
    return []


def _decide(context: PlanContext) -> list[Task]:
    """DECIDE：执行判定。

    判定只读产物、不改状态，故可安全重算；但一轮只需一次，重复执行无意义。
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
                    "repo_dir": context.params.get("repo_dir"),
                    "serve_command": context.resolved.get("serve_command"),
                    "port": context.resolved.get("port"),
                    "env": context.resolved.get("env"),
                    "probe": context.params.get("effective_probe"),
                },
                resources=["service", "worktree"],
                side_effects=["service_lifecycle", "workspace_write"],
            )
        ]
    return []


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
    pm.E2E_VALIDATE: _e2e_validate,
    pm.DECIDE: _decide,
    pm.ROLLBACK: _rollback,
    pm.CLOSE: _close,
}
