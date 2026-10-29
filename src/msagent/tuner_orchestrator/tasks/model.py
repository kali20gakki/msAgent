"""任务的数据结构与状态机。

一个任务对应一次具体执行：解析环境、起服务、跑一轮 benchmark、应用补丁等。任务由
Coordinator 规划（确定性阶段）或由 AI 提议经校验后生成（归因与调优阶段），统一经
Dispatcher 派发给执行器。

**状态机**（``TRANSITIONS``）：queued → running → succeeded / failed / cancelled。
终态不可再变更——这保证已验收的结果不会被后续重试覆盖。

**幂等键**（``idempotency_key``）由任务类型与输入指纹组成。重复派发同一键的任务时，
若已有成功记录则直接复用，不重复执行；这使得中断恢复后可以安全重跑未完成的任务。

**来源**（``origin``）区分任务由谁发起：``coordinator`` 为确定性阶段直接派发，
``agent`` 为 AI 提议经校验后生成（此时 ``origin_intent_id`` 记录提议来源，供审计
追溯；字面常量在 ``intents.router.AGENT_ORIGIN``）。度量类任务只能由 coordinator
发起。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "TASK_STATES",
    "TERMINAL_STATES",
    "TRANSITIONS",
    "RunnerContext",
    "Task",
    "TaskResult",
    "is_legal_task_transition",
    "make_idempotency_key",
    "make_task_id",
]

TASK_STATES: tuple[str, ...] = ("queued", "running", "succeeded", "failed", "cancelled")

TERMINAL_STATES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})

TRANSITIONS: dict[str, frozenset[str]] = {
    "queued": frozenset({"running", "cancelled"}),
    "running": frozenset({"succeeded", "failed", "cancelled"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}


def is_legal_task_transition(source: str, target: str) -> bool:
    """入：``source`` 当前状态、``target`` 目标状态。出：该转移是否合法（终态不可变更）。"""
    return target in TRANSITIONS.get(source, frozenset())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_task_id(round_no: int, kind: str, seq: int) -> str:
    """入：``round_no`` 轮号、``kind`` 任务类型、``seq`` 本轮内序号。
    出：形如 ``r001-env.resolve-0001`` 的任务标识（含轮号便于归档定位）。
    """
    safe_kind = kind.replace("/", "-")
    return f"r{round_no:03d}-{safe_kind}-{seq:04d}"


def make_idempotency_key(kind: str, params: dict[str, Any]) -> str:
    """入：``kind`` 任务类型、``params`` 执行参数。
    出：幂等键——同类型且参数相同的任务视为同一次执行，可复用已成功的结果。
    参数序列化时键排序，故参数书写顺序不影响结果。
    """
    canonical = json.dumps(params, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{kind}:{digest}"


@dataclass
class Task:
    """一次待执行或已执行的任务。

    ``requires_resources`` 声明需要的资源名（``service`` / ``npu`` / ``port`` /
    ``worktree``），Dispatcher 据此申请租约；``side_effects`` 声明副作用类别
    （如 ``service_lifecycle`` / ``workspace_write``），用于迁移栅栏判断是否需要
    等待任务结束。
    """

    task_id: str
    kind: str
    phase: str = ""
    round_no: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    state: str = "queued"
    attempt: int = 1
    idempotency_key: str = ""
    requires_resources: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    lease_ttl_sec: int = 0
    timeout_sec: int = 0
    origin: str = "coordinator"
    origin_intent_id: str | None = None
    lease_id: str | None = None
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None

    def __post_init__(self) -> None:
        if not self.idempotency_key:
            self.idempotency_key = make_idempotency_key(self.kind, self.params)

    @property
    def is_terminal(self) -> bool:
        """出：任务是否已到终态（终态不可再变更）。"""
        return self.state in TERMINAL_STATES

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供 ``StateStore.insert_task`` 与事件记录）。"""
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "phase": self.phase,
            "round_no": self.round_no,
            "params": self.params,
            "state": self.state,
            "attempt": self.attempt,
            "idempotency_key": self.idempotency_key,
            "requires_resources": self.requires_resources,
            "side_effects": self.side_effects,
            "lease_ttl_sec": self.lease_ttl_sec,
            "timeout_sec": self.timeout_sec,
            "origin": self.origin,
            "origin_intent_id": self.origin_intent_id,
            "lease_id": self.lease_id,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> Task:
        """入：``row`` tasks 表的一行（``params_json`` 为字符串）。出：:class:`Task` 实例。"""
        params = row.get("params_json") or "{}"
        return cls(
            task_id=row["task_id"],
            kind=row["kind"],
            phase=row.get("phase", ""),
            round_no=int(row.get("round_no", 1)),
            params=json.loads(params) if isinstance(params, str) else dict(params),
            state=row.get("state", "queued"),
            attempt=int(row.get("attempt", 1)),
            idempotency_key=row.get("idempotency_key") or "",
            origin=row.get("origin", "coordinator"),
            origin_intent_id=row.get("origin_intent_id"),
            lease_id=row.get("lease_id"),
            created_at=row.get("created_at") or _now(),
            started_at=row.get("started_at"),
            finished_at=row.get("finished_at"),
        )


@dataclass
class RunnerContext:
    """执行器的入参容器。

    执行器只通过本对象获取上下文，不直接访问控制态——这使执行器可以被单独测试，
    也便于在合成测试中用假执行器替换。

    ``extra`` 承载 Coordinator 注入的运行期信息，常见键：``run_dir``（run 目录）、
    ``artifacts``（产物写入器）、``resolved``（已解析的环境配置）、
    ``effective``（当前生效态）。
    """

    task: Task
    run_dir: Any
    lease: Any | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """执行器的返回结果。

    ``status`` 取值：``succeeded``（完成）、``failed``（执行失败）、
    ``blocked``（需外部介入，如审批未决）、``needs_review``（结果不确定，交由
    上层判定）。

    ``artifacts`` 列出本次产出的产物（``{path, sha256, size_bytes}``）；
    ``metrics`` 为结构化指标（供阶段谓词消费）；``evidence`` 记录结论所引用的
    文件与字段，用于审计溯源。
    """

    status: str = "succeeded"
    exit_code: int = 0
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    error_class: str = ""

    @property
    def ok(self) -> bool:
        """出：是否执行成功。"""
        return self.status == "succeeded"

    def as_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供事件记录与产物登记）。"""
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "artifacts": self.artifacts,
            "metrics": self.metrics,
            "evidence": self.evidence,
            "error": self.error,
            "error_class": self.error_class,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskResult:
        """入：``data`` 执行器返回的字典（缺失字段取默认）。出：:class:`TaskResult`。"""
        return cls(
            status=data.get("status", "succeeded"),
            exit_code=int(data.get("exit_code", 0)),
            artifacts=list(data.get("artifacts", [])),
            metrics=dict(data.get("metrics", {})),
            evidence=list(data.get("evidence", [])),
            error=data.get("error"),
            error_class=data.get("error_class", ""),
        )
