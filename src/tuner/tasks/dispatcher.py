"""任务派发：从排队到执行完成的全过程。

每次派发按以下顺序处理：

1. **任务门禁** —— 派发时重放校验（手里的任务与控制态登记行一致）、声明的输入
   存在、**参数里出现的已登记产物与登记的 sha256 一致**。不通过即判失败，不执行。
2. **幂等检查** —— 若已有相同幂等键的成功记录，直接复用其结果，不重复执行。
   中断恢复后重跑未完成任务时，这避免了已完成的工作被重做。
3. **租约申请** —— 按任务声明的资源申请租约；资源被占用则本 tick 跳过该任务，
   下一 tick 重试（不阻塞等待）。
4. **执行** —— 调用注册表中对应类型的执行器，带超时控制。
5. **结果提交** —— 校验结果结构、登记产物、更新任务状态、写入事件。
6. **释放租约** —— 无论成功失败都释放，避免资源泄漏。

**门禁在幂等之前**：顺序反了会先复用一个成功记录再去校验输入，而复用路径根本不读
输入——于是被改过的产物在复用时永远查不出来。

**执行器注册表**（``registry``）把任务类型映射到具体实现。确定性阶段的执行器由
Coordinator 在启动时注册；合成测试中可注册假执行器，无需真实环境即可验证全流程。

**重试**：仅对基础设施类失败（超时、资源不可用）重试，且有次数上限；业务失败
（精度不通过、收益未达门槛）不重试——那是需要换方案而非重试的情形。门禁拒绝同样
不重试：输入被改过，重试一次还是被改过的。

**两族时机、同一扇门（v7 S2c 时机分裂收口）**：任务进入本层的时机有两族——
**同步触发**（``run_test``／``bound_*``／``caller_scan`` 等 ``tasks/`` 触发工具：
agent 会话内按扳机、机器当场执行回传，改-测循环靠这一族成立）与**会后统一派发**
（intent 提案经 ``IntentChannel`` 缓冲、会话收工后由协调器
``_dispatch_agent_tasks`` 批量取走）。分裂**保留**：先测后提契约依赖会话内测试
结果（M1 假阴性教训），全量批量化会拆掉编辑-测试环；统一的是门与账——两族都
只能经 ``submit``＋``execute`` 进来（append-only 登记、任务门禁、幂等、租约
同一套），任务行、事件与 L4 熔断账（v7 S2b 梯）同一本，幂等键不含 origin。
契约钉在 ``test_dispatch_timing.py``：两族失败同烧 L4 账、幂等账本跨时机共享。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tuner.policy import taskgate
from tuner.tasks.model import RunnerContext, Task, TaskResult

if TYPE_CHECKING:
    from tuner.resources.leases import ResourceManager
    from tuner.state.artifacts import ArtifactStore
    from tuner.state.store import StateStore

__all__ = ["Dispatcher", "ExecutorRegistry"]

# 可重试的失败类别：基础设施问题，重试有意义
RETRYABLE_ERROR_CLASSES: frozenset[str] = frozenset(
    {"timeout", "resource_busy", "transient_io"}
)
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_TIMEOUT_SEC = 1800


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log_task_failure(run_dir: Path, task: Task, exc: BaseException) -> None:
    """把执行器异常的完整 traceback 落到 ``logs/task-failures.log``。

    入：``run_dir`` run 根、``task`` 出错任务、``exc`` 异常本体。出：无。

    为什么单独落盘：``TaskResult.error`` 只承载 ``str(exc)``（一行），
    traceback 在 ``except`` 块结束后不再可达；没有它，一个
    ``AttributeError: 'function' object has no attribute 'get'`` 在几千行
    执行器代码里无法定位到帧。这是**诊断面**，不改变任务判定：写失败静默
    （与 ``_log_runtime`` 同纪律，善后不拦主线）。
    """
    try:
        path = Path(run_dir) / "logs" / "task-failures.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        attempt = getattr(task, "attempt", None)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"\n=== {_now()} task={task.task_id} kind={task.kind} "
                f"round={getattr(task, 'round_no', None)} attempt={attempt}\n"
            )
            handle.write("".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            ))
    except Exception:  # noqa: BLE001 — 诊断面自身故障不拦派发
        return


def _params_fingerprint(params: dict | None) -> str | None:
    """入：``params`` 任务参数。出：16 位 sha256 指纹（不可序列化返回 None）。

    只给 ``task_submit_refused`` 事件用——重放侧的参数不必整段入账（旧的在
    已有任务行里，整段照抄两份是账面噪声），一个可与既有行 params_json 对
    比的指纹够定位差异。
    """
    try:
        canonical = json.dumps(params or {}, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class ExecutorRegistry:
    """任务类型到执行器的映射。

    执行器签名为 ``(RunnerContext) -> TaskResult | dict``——返回字典时自动转换，
    便于直接包装现有脚本的输出。
    """

    def __init__(self) -> None:
        self._executors: dict[str, Callable[[RunnerContext], Any]] = {}

    def register(self, kind: str, executor: Callable[[RunnerContext], Any]) -> None:
        """入：``kind`` 任务类型、``executor`` 执行函数。出：无（同名覆盖）。"""
        self._executors[kind] = executor

    def get(self, kind: str) -> Callable[[RunnerContext], Any] | None:
        """入：``kind`` 任务类型。出：对应执行器；未注册返回 None。"""
        return self._executors.get(kind)

    def kinds(self) -> list[str]:
        """出：已注册的任务类型列表。"""
        return sorted(self._executors)


class Dispatcher:
    """任务的派发与执行。

    入参 ``store`` 用于记录任务状态与事件，``resources`` 用于租约分配，
    ``artifacts`` 用于登记产物，``registry`` 提供执行器。
    """

    def __init__(
        self,
        run_dir: Path,
        store: StateStore,
        resources: ResourceManager,
        registry: ExecutorRegistry,
        *,
        artifacts: ArtifactStore | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        code_boundary: str = "",
    ) -> None:
        self.run_dir = Path(run_dir)
        self.store = store
        self.resources = resources
        self.registry = registry
        self.artifacts = artifacts
        self.max_attempts = max_attempts
        # 代码分界点（ISO 时刻；空串=无分界，复用全部历史）。在此之后判定的
        # 成功才可复用——见 ``execute`` 里的复用过滤
        self.code_boundary = code_boundary
        # 本 tick 内因资源占用而跳过的任务，供 Coordinator 决定是否结束本 tick
        self.deferred: list[str] = []

    # ------------------------------------------------------------ 派发

    def submit(self, task: Task) -> bool:
        """登记一个待执行任务。

        入：``task`` 任务对象。出：是否登记成功（``task_id`` 已存在时拒收，
        返回 False 且**不覆盖、不执行**——调用方须检查返回值，False 时不得
        再调 :meth:`execute`）。

        任务行 append-only（11-08 件2）：真机 r2 的 op.plan-0036 于 13:00
        succeeded 落终稿，13:09 同 task id 重放、params 带旧判据，INSERT OR
        REPLACE 把终态行洗掉后重执行——判据面静默回退到旧版，attempt-9 才
        自诊出来、plan-0038 重修解冻。重放从此在这里被拒收留痕：同内容重放
        有幂等复用盖着（execute 第 1 步，succeeded 才匹配），能走到同 id
        重提的都是换参数的越轨形态——拒收并把两侧 params 指纹入账，供审计
        比对差异。
        """
        if not self.store.insert_task(task.to_dict()):
            existing = self.store.get_task(task.task_id)
            self.store.append_event(
                "task_submit_refused",
                {
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "origin": task.origin,
                    "reason": "duplicate_task_id",
                    "existing_state": (existing or {}).get("state"),
                    "existing_params": (existing or {}).get("params_json"),
                    "incoming_params": _params_fingerprint(task.params),
                    "hint": (
                        "任务行 append-only，同 id 不重放不覆盖。同内容重放由幂等"
                        "复用盖着（不需要同 id 重提）；修订提案走新意图（新 id 自动"
                        "分配）"
                    ),
                },
                phase=task.phase,
                round_no=task.round_no,
            )
            return False
        self.store.append_event(
            "task_submitted",
            {"task_id": task.task_id, "kind": task.kind, "origin": task.origin},
            phase=task.phase,
            round_no=task.round_no,
        )
        return True

    def execute(self, task: Task, *, extra: dict[str, Any] | None = None) -> TaskResult:
        """执行单个任务（含幂等检查、租约、超时、结果提交）。

        入：``task`` 任务对象、``extra`` 注入执行器的运行期上下文（run_dir、
        已解析配置、生效态等）。
        出：:class:`TaskResult`。资源被占用时返回 status 为 ``blocked`` 的结果，
        并把任务 ID 记入 ``deferred``，由 Coordinator 下一 tick 重试。
        """
        # 0. 任务门禁（PolicyGate 第二层）。在幂等之前：顺序反了会先复用一个成功
        # 记录再校验输入，而复用路径根本不读输入——被改过的产物就永远查不出来。
        gate = taskgate.validate_dispatch(
            task, store=self.store, artifacts=self.artifacts, run_dir=self.run_dir
        )
        if not gate.ok:
            result = TaskResult(
                status="failed", error=gate.summary(), error_class="gate_denied"
            )
            self.store.append_event(
                "task_gate_denied",
                {
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "rules": gate.rules,
                    "violations": gate.violations,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
            self._commit(task, result)
            return result

        # 1. 幂等：已有成功记录则复用。
        # **声明了副作用的任务不参与复用**——幂等的前提是"同样的输入必然得到同样的
        # 结果"，这对可重算的纯工作成立（解析配置、归一化结果、聚合），对改变外部
        # 状态的动作不成立：服务可能已被停掉、代码可能已被回退，而复用会断言那个
        # 副作用仍然存在。真机实测：resume 后 service.start 的参数不变，幂等键命中
        # 上一个 run 的成功记录，于是"复用"了一个并不存在的运行中服务，而服务始终
        # 未起，规划器每 tick 重排一次，累计近千条排队任务。
        # 轮件或汇总丢失后，规划器要求重算时不能再复用同一条空的成功记录。
        cached = (
            None
            if task.side_effects or task.kind in {"report.perf_aggregate", "report.accuracy_aggregate"}
            else self.store.find_task_by_idempotency(task.idempotency_key)
        )
        if cached is not None and self.code_boundary:
            # **旧代码判下的成功不复用。**"同样的输入必然得到同样的结果"还有半个
            # 前提：判定的代码没换。真机验出反例：msprof 对键名序列报错却退出 0，
            # 旧代码把空交付件记成功，新代码同输入判失败——复用一个由旧判据钦定
            # 的结论，等于让已修掉的缺陷继续做主。分界语义与失败计数同一条
            # （``Coordinator._observe_code_identity``）：换了代码，旧账不算新
            # 代码的。无分界点时照旧全复用——缺分界不该把纯任务全量重跑
            from tuner.state import codeid

            if not codeid.rows_since([cached], self.code_boundary):
                cached = None
        if cached is not None and cached["task_id"] != task.task_id:
            # 复用时须一并落定本任务的状态：留在 queued 会使迁移栅栏认为仍有在途
            # 任务，迁移永远推迟
            self.store.update_task(
                task.task_id,
                state="succeeded",
                exit_code=0,
                finished_at=_now(),
            )
            task.state = "succeeded"
            self.store.append_event(
                "task_reused",
                {
                    "task_id": task.task_id,
                    "reused_from": cached["task_id"],
                    "idempotency_key": task.idempotency_key,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
            return TaskResult(
                status="succeeded", metrics={"reused_from": cached["task_id"]}
            )

        # 2. 租约
        lease = None
        if task.requires_resources:
            lease = self.resources.try_acquire(
                task.task_id, task.requires_resources, ttl_sec=task.lease_ttl_sec
            )
            if lease is None:
                self.deferred.append(task.task_id)
                return TaskResult(
                    status="blocked",
                    error="所需资源正被占用，本 tick 跳过",
                    error_class="resource_busy",
                )
            self.store.update_task(task.task_id, lease_id=lease.lease_id)

        # 3. 执行
        try:
            return self._run_with_retry(task, lease, extra or {})
        finally:
            if lease is not None:
                self.resources.release(lease)

    def _run_with_retry(
        self, task: Task, lease: Any, extra: dict[str, Any]
    ) -> TaskResult:
        """按重试策略执行任务。基础设施类失败重试，业务失败不重试。"""
        result = TaskResult(status="failed", error="未执行")
        for attempt in range(1, self.max_attempts + 1):
            task.attempt = attempt
            result = self._run_once(task, lease, extra)
            if result.ok or result.error_class not in RETRYABLE_ERROR_CLASSES:
                break
            self.store.append_event(
                "task_retry",
                {
                    "task_id": task.task_id,
                    "attempt": attempt,
                    "error_class": result.error_class,
                    "error": result.error,
                },
                phase=task.phase,
                round_no=task.round_no,
            )
        return result

    def _run_once(self, task: Task, lease: Any, extra: dict[str, Any]) -> TaskResult:
        """执行一次，并把结果落入控制态。"""
        executor = self.registry.get(task.kind)
        if executor is None:
            result = TaskResult(
                status="failed",
                error=f"未注册执行器：{task.kind}",
                error_class="no_executor",
            )
            self._commit(task, result)
            return result

        aisbench_tasks = {"domain.post_run_verifier", "baseline.aisbench_perf", "baseline.aisbench_gpqa"}
        holder = {"lease_id": f"pid:{os.getpid()}"} if task.kind in aisbench_tasks else {}
        self.store.update_task(
            task.task_id, state="running", attempt=task.attempt, started_at=_now(), **holder
        )
        context = RunnerContext(
            task=task,
            run_dir=self.run_dir,
            lease=lease,
            extra={"artifacts": self.artifacts, **extra},
        )

        started = time.monotonic()
        timeout = task.timeout_sec or DEFAULT_TIMEOUT_SEC
        try:
            raw = executor(context)
            result = (
                raw if isinstance(raw, TaskResult) else TaskResult.from_dict(raw or {})
            )
        except TimeoutError as exc:
            result = TaskResult(status="failed", error=str(exc), error_class="timeout")
        except Exception as exc:  # 执行器内部异常不应中断整个 tick
            _log_task_failure(self.run_dir, task, exc)
            result = TaskResult(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                error_class="crash",
            )

        elapsed = time.monotonic() - started
        if task.kind == "domain.post_run_verifier" and result.status == "blocked":
            if result.metrics.get("human_required"):
                result.status = "failed"
            else:
                self.store.update_task(task.task_id, state="queued", started_at=None, lease_id=None)
                return result
        if result.ok and elapsed > timeout:
            # 执行器未自行超时但已超预算，记为超时以便上层处理
            result = TaskResult(
                status="failed",
                error=f"执行耗时 {elapsed:.0f}s 超过上限 {timeout}s",
                error_class="timeout",
            )

        self._commit(task, result, elapsed=elapsed)
        return result

    # ------------------------------------------------------------ 结果提交

    def _commit(self, task: Task, result: TaskResult, *, elapsed: float = 0.0) -> None:
        """登记产物、更新任务状态、写入事件。"""
        if self.artifacts is not None:
            for artifact in result.artifacts:
                path = artifact.get("path")
                if path:
                    try:
                        self.artifacts.register(
                            path,
                            type_=artifact.get("type", ""),
                            produced_by_task=task.task_id,
                            round_no=task.round_no,
                        )
                    except FileNotFoundError:
                        result.error = (
                            f"{result.error or ''} 产物声明但不存在：{path}".strip()
                        )
                        result.status = "failed"
                        result.error_class = result.error_class or "missing_artifact"

        state = "succeeded" if result.ok else "failed"
        self.store.update_task(
            task.task_id,
            state=state,
            exit_code=result.exit_code,
            error=result.error,
            error_class=result.error_class,
            finished_at=_now(),
            **({"metrics_json": json.dumps(result.metrics)} if result.metrics else {}),
        )
        task.state = state
        self.store.append_event(
            "task_done",
            {
                "task_id": task.task_id,
                "kind": task.kind,
                "status": result.status,
                "elapsed_sec": round(elapsed, 2),
                "metrics": result.metrics,
                "error": result.error,
                "error_class": result.error_class,
            },
            phase=task.phase,
            round_no=task.round_no,
        )

    # ------------------------------------------------------------ 取消与清理

    def cancel_queued(self, reason: str, allowed_kinds: frozenset[str]) -> int:
        """取消排队中、且类型不在允许集合内的任务（迁移栅栏调用）。

        入：``reason`` 取消原因（记入事件）、``allowed_kinds`` 目标阶段接纳的
        任务类型集合。出：取消的任务数量。
        """
        cancelled = 0
        for row in self.store.tasks_by_state("queued"):
            if row["kind"] in allowed_kinds:
                continue
            self.store.update_task(
                row["task_id"], state="cancelled", error=reason, finished_at=_now()
            )
            self.resources.release_by_task(row["task_id"])
            cancelled += 1
        if cancelled:
            self.store.append_event(
                "tasks_cancelled", {"reason": reason, "count": cancelled}
            )
        return cancelled

    def running_count(self) -> int:
        """出：当前处于 running 状态的任务数（迁移栅栏据此决定是否推迟迁移）。"""
        return len(self.store.tasks_by_state("running"))

    def fail_deferred(self, task: Task, result: TaskResult) -> None:
        """为未获得租约的本次任务记录失败，沿用普通任务的终态与事件。"""
        self.reset_deferred()
        result.status = "failed"
        self._commit(task, result)

    def reset_deferred(self) -> list[str]:
        """清空并返回本 tick 被跳过的任务 ID 列表（供 Coordinator 记录）。"""
        deferred, self.deferred = self.deferred, []
        return deferred
