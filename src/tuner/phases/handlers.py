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
import logging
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
        self._measurement_rows: list[dict[str, Any]] | None = None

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

    def measurement_failed(self, kind: str, number: int | None = None) -> bool:
        """终测允许跳过失败轮。基线失败已在派发时停止，恢复后要重派失败任务。"""
        if self._measurement_rows is None:
            self._measurement_rows = self.store.tasks_by_round(self.round_no)
        for row in self._measurement_rows:
            if (row["kind"] != kind or row["phase"] != self.phase or row.get("error_class") == "dead_holder"
                    or row["state"] not in {"failed", "succeeded"}):
                continue
            if self.phase == pm.BASELINE and kind != "env.snapshot" and row["state"] == "failed":
                continue
            if number is None:
                if row["state"] == "failed":
                    return True
                continue
            try:
                attempted = Task.from_row(row).params.get("round")
            except (ValueError, TypeError, AttributeError, KeyError):
                continue
            if attempted == number:
                if row["state"] == "succeeded":
                    logging.getLogger(__name__).warning("%s r%s 已执行但轮件不可用，继续下一步", kind, number)
                return True
        return False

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
        if finished_at.tzinfo is None:
            finished_at = finished_at.replace(tzinfo=timezone.utc)
        elapsed_s = (datetime.now(timezone.utc) - finished_at).total_seconds()
        return max(0.0, delay_s - max(0.0, elapsed_s))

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
        params = dict(params or {})
        if kind in {"service.start", "bench.perf", "bench.golden", "bench.pressure",
                    "baseline.aisbench_perf", "baseline.aisbench_gpqa"}:
            # Model selection belongs to planning, never to a service executor.
            from domain_agents.common.model_service.inputs import bind_model
            # FINAL_BENCH already froze the model and all launch parameters.
            frozen = self.phase == pm.FINAL_BENCH and (self.done("final.compose") or self.measurement_failed("final.compose"))
            base = None if frozen or self.phase in {pm.INIT, pm.PREFLIGHT, pm.BASELINE} else _model_base(self.store.run_dir)
            params["resolved"] = bind_model(params.get("resolved") or self.resolved, base)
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
    """PREFLIGHT：解析配置 → 核对环境事实（含 agent 后端链） → 检查 AISBench 环境 → 落版本快照。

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
                    "total_rounds": context.params.get("total_rounds"),
                    "budget_minutes": context.params.get("budget_minutes"),
                    "legacy_round_limits": context.params.get("max_rounds") is not None,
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


def _run_baseline_eval(
    context: PlanContext,
    *,
    scope: str,
    snapshot_phase: str,
    resolved: dict[str, Any] | None = None,
) -> list[Task]:
    """AISBench 多轮测量 → 统计 → 快照 → 精度轮 → 统计 → 总摘要（BASELINE / FINAL_BENCH 共用）。

    每 tick 推进一步。基线测量失败时停止，终测失败只结束当前测量轮。
    性能按 perf_rounds 推进，精度基线固定 3 轮，终测首轮后按
    2pp（绝对百分点）门限决定是否补满（§6.3）。
    """
    from tuner import measurement
    from tuner.executors.aisbench_baseline import PROTOCOL

    resolved = resolved if isinstance(resolved, dict) else context.resolved
    plan = measurement.round_plan(resolved)
    params = {"resolved": resolved, "scope": scope, **plan}
    run_dir = context.store.run_dir

    def needs_aggregate(kind: str, task: str) -> bool:
        if context.measurement_failed(task):
            return False
        if not context.done(task):
            return True
        if measurement.sources_match(run_dir, scope, kind, protocol=PROTOCOL):
            return False
        # 已有统计与轮件不符时允许重算。重算仍无可用产物，不能无限重派。
        if context.count(task) < 2:
            return True
        logging.getLogger(__name__).warning("%s %s 重算后仍缺少匹配的统计，继续后续任务", scope, kind)
        return False

    perf_rounds = measurement.read_rounds(run_dir, scope, measurement.PERF, protocol=PROTOCOL)
    specs = measurement.round_roles(plan["perf_warmup_rounds"], plan["perf_rounds"])
    missing = next((spec for spec in specs if spec.number not in perf_rounds.numbers
                    and not context.measurement_failed("baseline.aisbench_perf", spec.number)), None)
    if missing is not None:
        return [
            context.task(
                "baseline.aisbench_perf",
                {**params, "round": missing.number, "role": missing.role,
                 "repeat": missing.number, "eval_only": missing.number > 1},
                resources=["service", "port"],
                side_effects=["evaluation", "service_lifecycle"],
                timeout_sec=86400,
            )
        ]
    if needs_aggregate(measurement.PERF, "report.perf_aggregate"):
        return [context.task("report.perf_aggregate", params)]
    if not context.done("env.snapshot") and not context.measurement_failed("env.snapshot"):
        return [context.task("env.snapshot", {"scope": scope, "phase": snapshot_phase})]

    accuracy_rounds = measurement.read_rounds(run_dir, scope, measurement.ACCURACY, protocol=PROTOCOL)
    missing_accuracy = next(
        (number for number in range(1, plan["accuracy_rounds"] + 1)
         if number not in accuracy_rounds.numbers
         and not context.measurement_failed("baseline.aisbench_gpqa", number)), None)
    if scope == measurement.FINAL and accuracy_rounds.numbers and measurement.final_closed(
            run_dir, threshold_pp=plan["accuracy_drift_threshold_pp"]) is True:
        # 终测分叉是纯读盘判断：首轮与基线差 ≤ 阈值即闭环，不再补轮
        missing_accuracy = None
    if missing_accuracy is not None:
        return [
            context.task(
                "baseline.aisbench_gpqa",
                {**params, "round": missing_accuracy, "repeat": missing_accuracy,
                 "role": measurement.MEASURED, "eval_only": True},
                resources=["service"],
                side_effects=["evaluation"],
                timeout_sec=86400,
            )
        ]
    if needs_aggregate(measurement.ACCURACY, "report.accuracy_aggregate"):
        return [context.task("report.accuracy_aggregate",
                             {**params, "trim": scope == measurement.BASELINE})]
    if not context.done("report.baseline_summary") and not context.measurement_failed("report.baseline_summary"):
        return [context.task("report.baseline_summary", params)]
    return []


def _baseline(context: PlanContext) -> list[Task]:
    """BASELINE：起服务 → 环境快照 → AISBench 性能和 GPQA → 基线摘要。

    基线完成后由角色接管资源，profiling 采集和解析由角色自行组织。
    """
    return _run_baseline_eval(context, scope="baseline", snapshot_phase="before")


def _accepted_deliveries(store: StateStore) -> dict[str, dict[str, Any]]:
    """Use collect order. Only launch deltas need a result path."""
    results = {
        item["produced_by_task"]: item for item in store.all_artifacts()
        if item.get("type") == "domain_result" and item.get("produced_by_task")
    }
    accepted = {}
    for row in store.tasks_by_state("succeeded"):
        if row["kind"] != "domain.collect":
            continue
        try:
            metrics = store.task_metrics(row["task_id"])
            params = Task.from_row(row).params
            slot = params.get("slot")
        except (KeyError, TypeError, ValueError, AttributeError):
            logging.getLogger(__name__).warning("FINAL_BENCH 跳过不可读的收账记录 %s", row.get("task_id"))
            continue
        if not isinstance(metrics, dict):
            continue
        positive = metrics.get("status") in ("completed", "partial") and bool(metrics.get("proposals"))
        if slot == "kernel":
            if positive:
                accepted[slot] = {}
            continue
        if slot not in ("quant", "hyperparam"):
            continue
        workload = metrics.get("workload_recommendation")
        item = results.get(row["task_id"]) or {}
        if not positive:
            # Independent workload deliveries preserve an earlier service proposal.
            if (metrics.get("status") == "exhausted" and not metrics.get("proposals")
                    and workload and item.get("path") and not accepted.get(slot, {}).get("path")):
                accepted[slot] = {"workload": workload, "workload_result": item["path"]}
            continue
        model = metrics.get("model_delivery")
        if slot == "quant" and isinstance(model, dict) and model.get("ok") is False:
            continue
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            # Only the exact, successfully collected invocation is eligible.
            # Never scan sibling rounds: a newer one may have failed.
            from tuner.domains.brief import domain_round_dir

            cycle, number = params.get("macro_cycle"), params.get("round_no")
            path = None
            if type(cycle) is int and type(number) is int:
                candidate = domain_round_dir(store.run_dir, slot, cycle, number) / "result.json"
                if candidate.is_file():
                    path = candidate.relative_to(store.run_dir).as_posix()
            logging.getLogger(__name__).warning(
                "FINAL_BENCH %s 缺少产物登记，%s", slot,
                f"按收账轮次恢复 {path}" if path else "保留已有交付",
            )
            if not path and slot in accepted:
                continue
        accepted[slot] = {"path": path} if path else {}
        if workload:
            accepted[slot]["workload"] = workload
        rejected = metrics.get("proposals_rejected")
        if isinstance(rejected, list) and rejected:
            accepted[slot]["rejected"] = [
                p["path"] for p in rejected if isinstance(p, dict) and isinstance(p.get("path"), str)
            ]
    return accepted


def _final_bench(context: PlanContext) -> list[Task]:
    """FINAL_BENCH: compose quant/kernel/hyperparam delivery, then re-measure."""
    run_dir = context.store.run_dir
    composed_path = run_dir / "final_bench" / "resolved.json"
    compose_failed = context.measurement_failed("final.compose")
    if not context.done("final.compose") and not compose_failed:
        # Legacy runs that already produced final_bench before composition existed
        # must keep their historical result; never retrofit a different config.
        legacy_done = any(
            path.is_file()
            for path in (
                run_dir / "final_bench" / "e2e" / "perf_summary.json",
                run_dir / "final_bench" / "e2e" / "accuracy" / "gpqa.json",
                run_dir / "final_bench" / "baseline.json",
            )
        )
        if legacy_done and not composed_path.is_file():
            return _run_baseline_eval(
                context, scope="final_bench", snapshot_phase="after"
            )
        return [
            context.task(
                "final.compose",
                {"resolved": context.resolved, "accepted": _accepted_deliveries(context.store)},
                timeout_sec=300,
            )
        ]
    resolved = None if compose_failed else _json_or_none(composed_path)
    if not resolved or not (resolved.get("serve_command") or resolved.get("deployment")):
        from tuner.final_compose import compose_final_resolved, write_final_composition

        logger = logging.getLogger(__name__)
        logger.warning("FINAL_BENCH 最终配置缺失或不可读，按收账记录重新合成")
        try:
            resolved, composition = compose_final_resolved(
                run_dir, context.resolved, accepted=_accepted_deliveries(context.store)
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            logger.warning("终测无法合成调优配置，沿用已知起服配置：%s", exc)
            resolved = context.resolved
        else:
            for warning in composition["warnings"]:
                logger.warning("FINAL_BENCH %s", warning)
            try:
                write_final_composition(run_dir, resolved, composition)
            except OSError as exc:
                logger.warning("终测配置无法写入，沿用内存中的调优配置：%s", exc)
    return _run_baseline_eval(
        context, scope="final_bench", snapshot_phase="after", resolved=resolved
    )


def _latency_slo_for(slot: str, resolved: dict[str, Any]) -> dict[str, float]:
    """入：域槽位、resolved 配置。出：该槽位 brief 的延迟 SLO（``{轴: 毫秒}``）。

    延迟 SLO 只属于 hyperparam（OptiX 服务参数寻优）：声明面是 e2e_config 的
    ``optix.ttft_limit_ms`` / ``optix.tpot_limit_ms``。kernel/quant 的 brief
    不携带这两项（空字典），因此 kernel 评估器不会因 TPOT/TTFT 上限回退候选。
    """
    if slot != "hyperparam":
        return {}
    optix = resolved.get("optix") or {}
    if not isinstance(optix, dict):
        return {}
    slo: dict[str, float] = {}
    for axis, key in (("ttft", "ttft_limit_ms"), ("tpot", "tpot_limit_ms")):
        value = optix.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            slo[axis] = float(value)
    return slo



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


# ---------------------------------------------------------------- KERNEL 外部 agent


def _json_or_none(path: Path) -> dict | None:
    """入：``path`` 文件路径。出：解析后的字典；不可读或非字典时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None




# ---------------------------------------------------------------- 域相位


def _yield_service_task(context: PlanContext) -> Task | None:
    """让渡（leased 序列第一步，§3.2 发车序列）：自家服务可能还占着卡/
    端口，发车前先确认停毕——出：``service.stop`` 未完成时的任务，已完成
    则 None（调用方据此判断可以继续往下发车）。

    域轮（``_domain_phase``）各槽位共用同一个让渡检查——leased 形态下
    "先停自家服务再发车"是资源生命周期层的通用纪律，不分槽位；此前 KERNEL
    走的是另一套简化规划器、独立复刻了一份不带这步的 spawn 逻辑，两份
    实现分叉出真 bug（leased 切换后真机会撞服务/卡冲突）。
    """
    if context.done("service.stop"):
        return None
    return context.task(
        "service.stop",
        {"timeout_sec": context.params.get("stop_timeout_sec", 30)},
        side_effects=["service_lifecycle"],
    )


def _domain_phase(context: PlanContext) -> list[Task]:
    """域相位族（DOMAIN_QUANT / DOMAIN_KERNEL / DOMAIN_HYPERPARAM）：按域子状态派确定性任务。

    kernel 与域 agent 同走本规划器（11-19 定谳：语义相同——都是租借型自足
    单元）。分工与 op 线同构：本函数只回答「派什么」，子状态走到哪由
    ``domain_machine`` 判定（协调器每 tick 先推一格再重新冻结——见
    ``Coordinator._advance_domain_state``）。CONTROL 不派（相位出口谓词的
    戏）。
    """
    inputs = context.inputs
    state = str(inputs.get("domain_state") or "")
    if state == dm.DOMAIN_YIELD:
        # 让渡先派停服任务，失败也保留回执并转到发车环节。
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
    return []


def _domain_spawn(context: PlanContext) -> list[Task]:
    """SPAWN：装配 brief＋租约窗，派 domain.spawn（尝试号键控）。

    已发车的尝试不重复派发，装配失败随任务落账，由域状态机继续调度。

    租约口径（11-26 起统一）：**不设租约上限**——``lease_window_s`` 恒为
    ``None``，domain.spawn 不计算 ``deadline_epoch``、不注入自停预算，
    domain.collect 也不再按租约到期判定/报错。run 级 ``time_budget``／
    ``round_budget``／``budget_control`` 与 bench 任务自己的 timeout 是别的
    预算账，照旧生效。
    """
    inputs = context.inputs
    attempt = int(inputs.get("spawn_attempts") or 1)
    if context.done_with("domain.spawn", {"spawn_attempt": attempt}):
        return []
    # 网关瞬时抖动退避（B24）：上一次 collect 判定为共享网关自愈窗口内的
    # 瞬时信号时，新发车按递增退避等够时间——真错误（非此 error_class）
    # 不受影响，仍原速进入下面的发车/熔断
    # 人工解除已确认可以重试，旧尝试的退避只约束自动重派。
    if not inputs.get("retry_agent") and context.gateway_backoff_remaining_s("domain.collect") > 0:
        return []
    from tuner.domains import registry as dreg

    slot = str(inputs.get("slot") or "")
    registry = dreg.builtin_registry(skip=context.store_skip_domains())
    from tuner.round_budget import read_plan
    frozen_plan = read_plan(context.store.run_dir)
    if frozen_plan is not None:
        registry = dreg.DomainRegistry({s: e for s, e in registry.entries.items()
                                       if s in frozen_plan["allocations"] and not frozen_plan["allocations"][s].get("skipped", False)})
    if registry is None or not registry.is_active:
        return []  # 老 run（键缺席）或登记表空（全跳过）＝域相位不存在
    entry = registry.entry_for(slot) if slot else None
    if entry is None:
        return []

    params: dict[str, Any] = {
        "slot": slot,
        "macro_cycle": int(inputs.get("macro_cycle") or 0),
        "round_no": int(inputs.get("slot_invocation_no") or context.round_no),
        "invocation": list(entry.invocation),
        "min_run_window_s": 1 if frozen_plan and frozen_plan.get("version") == 2 else int(entry.min_run_window_s),
        "spawn_attempt": attempt,
    }
    if inputs.get("retry_agent"):
        params["retry_agent"] = True
    try:
        if slot == pm.KERNEL_SLOT_KEY:
            brief = _kernel_brief_at_plan(context)
        else:
            brief = _domain_brief(context, entry, None)
        # 不设租约上限：编排层不再按墙钟/余量切租约（None 恒传下去——
        # domain.spawn 不产 deadline_epoch、不注入自停预算，collect 不按
        # 到期收队）。其它预算账（time_budget/round_budget/budget_control/
        # bench 任务自己的 timeout）不在此列。
        lease_window_s = None
        params["lease_window_s"] = lease_window_s
        params["brief"] = brief
        # grant_cards 是执行器租借闸/设备注入面的参数侧；卡号坐标从装配
        # 好的 brief 取（v1.2 翻 nodes[]：resource_grant.nodes[0].cards
        # 与 hardware.nodes[0].cards 同源——生成器内部单源解析，派发面
        # 不第二次解析）
        grant = brief.get("resource_grant") or {}
        nodes = grant.get("nodes") or []
        params["grant_cards"] = list(nodes[0]["cards"]) if nodes else []
    except (ValueError, OSError, TypeError, AttributeError, KeyError, IndexError, OverflowError) as exc:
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
    context: PlanContext, entry: Any, lease_window_s: int | None = None
) -> dict[str, Any]:
    """装配 handoff_brief（brief 生成器的调起面——单源抄送，装配期 fail-closed）。

    ``lease_window_s`` 恒传 ``None``（不设租约上限）：brief 的
    ``resource_grant.lease_window_s`` 与 ``process.deadline_wall_clock_s``
    照旧**出现但值为 null**——键位保留是契约形状，值 null 是「不设上限」。

    吞吐缺测时留空，噪声带缺失时沿用 AISBench 默认值。

    源面（契约 v1.2）：prior_artifacts＝上一域轮 result.json 的
    proposals 产物路径（跨域续链——链上一域的输出物即「上一轮 subagent
    输出」，首轮为空）；脊柱自家热点件走 read_only_extras（读侧白名单，
    不进 shared_evidence）；prior_state＝上一域轮 result.json 指针；
    dataset_ref＝负载数据集指针（custom_dataset_path 有则透传）。
    """
    from tuner.domains import brief as dbrief

    inputs = context.inputs
    run_dir = context.store.run_dir
    resolved = context.resolved
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    baseline_median = perf.get("throughput_median")
    noise_band = 2.0 if perf.get("baseline_protocol") == "aisbench-subagent/v1" else perf.get("noise_band_pct")
    if not isinstance(baseline_median, (int, float)) or isinstance(
        baseline_median, bool
    ):
        logging.getLogger(__name__).warning("基线无可用吞吐，继续派发任务，不填充估算值")
        baseline_median = None
    if not isinstance(noise_band, (int, float)) or isinstance(noise_band, bool):
        logging.getLogger(__name__).warning("基线缺 noise_band_pct，沿用 AISBench 默认 2%%")
        noise_band = 2.0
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
    memory_gb_per_card = _memory_gb_per_card(devices)
    # 延迟 SLO 只作用于 hyperparam（OptiX）：声明面在 e2e_config 的 optix 段；
    # kernel/quant 不感知这两项，brief 的 constraints.latency_slo 为空。
    slot_name = str(inputs.get("slot") or "")
    latency_slo = _latency_slo_for(slot_name, resolved)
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
    # 卡号解析单源：生成器内部的解析器直用（再写一份必然漂移——
    # 「一个字段两套契约」的老病）
    grant = dbrief.lease_from_resolved(resolved, lease_window_s)
    # 量化底座（11-25 R2）：quant 自己不吃底座（它就是产底座的那一环），
    # 其余槽位读 run 级记账件——缺席＝沿用 resolved 的原始模型。
    model_base = None if slot_name == "quant" else _model_base(run_dir)
    from tuner.execution import freeze_recipe
    _, recipe = freeze_recipe(run_dir, resolved, model_base)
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
            memory_gb_per_card=memory_gb_per_card,
            baseline_metrics=dbrief.baseline_axes(
                baseline_median, perf.get("latency")
            ),
            noise_band_pct=float(noise_band),
            deadline_wall_clock_s=lease_window_s,
            max_turns=int(context.params["agent_max_turns"]) if context.params.get("agent_max_turns") is not None else None,
            code_id=str(
                (
                    _json_or_none(run_dir / "state" / "code_id.json") or {}
                ).get("code_id")
                or ""
            ),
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
            model_base=model_base,
            recipe_ref=str(recipe),
            dataset_ref=dataset_ref,
            grant=grant,
        )
    )


def _memory_gb_per_card(devices: Any) -> float | None:
    """Single-card HBM capacity (GiB) from the latest health npu_devices snapshot."""
    if not isinstance(devices, list):
        return None
    totals = [
        device["hbm_total_mb"]
        for device in devices
        if isinstance(device, dict)
        and isinstance(device.get("hbm_total_mb"), (int, float))
        and not isinstance(device.get("hbm_total_mb"), bool)
        and device["hbm_total_mb"] > 0
    ]
    return round(max(totals) / 1024.0, 2) if totals else None


def _model_base(run_dir: Any) -> dict[str, Any] | None:
    """出：量化底座记账（``state/delivered-model.json``）或 None。

    单源转发：不在两个调起面各写一份解析——
    :func:`tuner.delivery.load_base` 是唯一读口。
    """
    from tuner import delivery

    return delivery.load_base(run_dir)




def _kernel_brief_at_plan(context: PlanContext) -> dict[str, Any]:
    """出：本次 kernel 调用的任务书（规划时物化——在场即读，不再写）。

    物化时机与域统一（域＝规划时装配；kernel 此前＝进相位时由协调器写盘，
    11-19 收归域链一并统一到规划时）。幂等＝按调用坐标
    （macro_cycle×slot_invocation_no）落位的 ``kernel_brief.json`` 在场即
    读它——冻结面不许重写：重试/解除停车回到同一调用时，人补的料与既有
    brief 必须原样传下去。装配失败＝ValueError（调用方 fail-closed 同域）。
    """
    from tuner.domains import brief as dbrief
    from tuner.domains import kernel_slot

    inputs = context.inputs
    run_dir = context.store.run_dir
    macro_cycle = int(inputs.get("macro_cycle") or 0)
    invocation_no = int(inputs.get("slot_invocation_no") or 1)
    workspace = dbrief.kernel_round_dir(run_dir, macro_cycle, invocation_no)
    brief_path = workspace / "kernel_brief.json"
    existing = _json_or_none(brief_path)
    if isinstance(existing, dict):
        _announce_kernel_brief(context, brief_path, macro_cycle, invocation_no)
        return existing
    # 跨槽续链（单源＝coordinator 的 extras：prior_slot_artifacts/
    # prior_slot_result_path/prior_own_*——迁移历史的坐标重建归冻结面，
    # 规划面只消费）；同槽上一次调用的 private_state 指针按契约 §2 段语义 4
    # 盲转（相对路径锚该次工作区）
    prior_artifacts, prior_result_path = (
        tuple(inputs.get("prior_slot_artifacts") or ()),
        inputs.get("prior_slot_result_path"),
    )
    own_prior = inputs.get("prior_own_result")
    if prior_result_path is None and isinstance(
        inputs.get("prior_own_workspace"), str
    ):
        prior_result_path = (
            Path(inputs["prior_own_workspace"]) / kernel_slot.KERNEL_RESULT_NAME
        )
    kernel_slot.materialize_kernel_brief(
        run_dir=run_dir,
        resolved=context.resolved or {},
        params=context.params,
        previous_phase=inputs.get("kernel_previous_phase"),
        previous_result=inputs.get("prior_slot_result_path"),
        macro_cycle=macro_cycle,
        invocation_no=invocation_no,
        # 首入＝本槧位第一次调用；此后（reloop/再调起）都算 reloop 形
        entry="first" if invocation_no <= 1 else "reloop",
        code_id=str(
            (_json_or_none(run_dir / "state" / "code_id.json") or {}).get(
                "code_id"
            )
            or ""
        ),
        time_budget=inputs.get("time_budget"),
        prior_artifacts=prior_artifacts,
        prior_state=(
            str(prior_result_path) if prior_result_path is not None else None
        ),
        prior_private_state=_anchor_prior_private_state(
            own_prior, inputs.get("prior_own_workspace")
        ),
        prior_workspace=inputs.get("prior_own_workspace"),
    )
    brief = _json_or_none(brief_path)
    if not isinstance(brief, dict):
        raise ValueError(
            f"kernel brief 物化后读不出（{brief_path}）"
            "——盘面异常，核工作区"
        )
    _announce_kernel_brief(context, brief_path, macro_cycle, invocation_no)
    return brief


def _announce_kernel_brief(
    context: PlanContext, path: Path, macro_cycle: int, invocation_no: int
) -> None:
    """给监控恢复本次工作区入口，续跑读取原 brief 时沿用已有事件。"""
    rel = path.relative_to(context.store.run_dir).as_posix()
    if any(
        event["payload"].get("path") == rel
        for event in context.store.events(event_type="kernel_brief_materialized")
    ):
        return
    context.store.append_event(
        "kernel_brief_materialized",
        {
            "path": rel,
            "entry": "first" if invocation_no == 1 else "reloop",
            "macro_cycle": macro_cycle,
            "invocation_no": invocation_no,
        },
        phase=context.phase,
        round_no=context.round_no,
    )


_HANDLERS = {
    pm.INIT: _init,
    pm.PREFLIGHT: _preflight,
    pm.BASELINE: _baseline,
    pm.DOMAIN_QUANT: _domain_phase,
    pm.DOMAIN_KERNEL: _domain_phase,
    pm.FINAL_BENCH: _final_bench,
    pm.CLOSE: _close,
    pm.DOMAIN_HYPERPARAM: _domain_phase,
}
