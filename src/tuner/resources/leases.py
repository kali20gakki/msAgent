"""资源租约：避免多个任务同时占用同一资源。

四类资源：``service``（推理服务实例）、``npu``（计算卡）、``port``（端口）、
``worktree``（隔离的代码副本）。任务在派发前声明所需资源，由本模块分配租约；
执行结束后释放。

**互斥规则**（``CONFLICTS``）：声明冲突关系的资源不能同时被不同任务持有。例如
benchmark 与 profiling 都需要独占服务与计算卡，不能并行——否则两者互相干扰，
测出的数字都不可信。**同名资源无需出现在互斥表里：它本来就独占**，空的冲突集只表示
"持有它不额外阻塞别的资源"。

**租约超时**：每个租约带 TTL，持有者进程异常退出时由 Reconciler 回收，不会永久
占用。TTL 为 0 表示不限时（如长时间的算子编译）。

租约状态保存在内存，不持久化——Coordinator 重启后所有租约自然失效，由 Reconciler
负责清理残留的实际资源占用（如孤儿服务进程）。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

__all__ = ["CONFLICTS", "KNOWN_RESOURCES", "Lease", "LeaseBusy", "ResourceManager"]

KNOWN_RESOURCES: tuple[str, ...] = ("service", "npu", "port", "worktree")

# 互斥关系：键资源被占用时，值中的资源也不能被其他任务获取。
#
# **空集不表示"该资源可并发持有"。** 同名资源本来就独占——``_first_conflict`` 先查
# ``holder_of(resource)`` 自身。空集只说"持有它不额外阻塞别的资源"。这条写在这里是
# 因为它曾被误读：worktree 旁边原本的注释是"代码副本可以并行持有多个"，而实现从来
# 不是那样，连那条用例的断言都写的是互斥——只有名字和注释在说可并行。
CONFLICTS: dict[str, frozenset[str]] = {
    # 服务与计算卡是同一套物理资源的两面：跑 benchmark 时不能同时采 profiling
    "service": frozenset({"npu"}),
    "npu": frozenset({"service"}),
    "port": frozenset(),
    # 本 run 的代码工作树**只有一个**，这里的独占正是要依赖的：它把写 patch 与
    # 回滚串起来，而"patch 打了一半时回滚"是 state/observe.py 的
    # patch_half_applied 要善后的那种局面。
    #
    # 不与 npu 互斥是有意的：写文件本身不扰动正在跑的测量，扰动测量的是**重新编译
    # 安装**。所以回灌阶段的重建动作必须自己声明 npu——批次 5 加那个动作时这是硬
    # 要求，漏了就会出现"一边重建一边测量"而数字看起来仍然正常。
    "worktree": frozenset(),
}

_SEQ = itertools.count(1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class LeaseBusy(RuntimeError):
    """所需资源正被其他任务持有。"""

    def __init__(self, resource: str, holder: str) -> None:
        super().__init__(f"资源 {resource} 正被任务 {holder} 持有")
        self.resource = resource
        self.holder = holder


@dataclass
class Lease:
    """一次资源占用。

    ``resources`` 为本次占用的资源名列表；``expires_at`` 为 None 表示不限时。
    """

    lease_id: str
    task_id: str
    resources: list[str]
    acquired_at: datetime = field(default_factory=_now)
    expires_at: datetime | None = None

    @property
    def is_expired(self) -> bool:
        """出：租约是否已超时（不限时的租约永不超时）。"""
        return self.expires_at is not None and _now() > self.expires_at

    def as_dict(self) -> dict[str, object]:
        """出：可序列化字典（供事件记录）。"""
        return {
            "lease_id": self.lease_id,
            "task_id": self.task_id,
            "resources": self.resources,
            "acquired_at": self.acquired_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }


class ResourceManager:
    """租约的分配与释放。

    单线程使用（Coordinator 的 tick 循环内），故不加锁。
    """

    def __init__(self) -> None:
        self._leases: dict[str, Lease] = {}
        # 资源名 → 持有它的租约 ID
        self._holders: dict[str, str] = {}

    # ------------------------------------------------------------ 查询

    def holder_of(self, resource: str) -> str | None:
        """入：``resource`` 资源名。出：持有它的任务 ID；空闲则返回 None。"""
        lease_id = self._holders.get(resource)
        if lease_id is None:
            return None
        lease = self._leases.get(lease_id)
        return lease.task_id if lease else None

    def is_available(self, resources: list[str]) -> bool:
        """入：``resources`` 需要的资源名列表。出：是否全部可获取（含互斥检查）。"""
        return self._first_conflict(resources) is None

    def active_leases(self) -> list[Lease]:
        """出：当前有效的租约列表。"""
        return list(self._leases.values())

    # ------------------------------------------------------------ 分配与释放

    def acquire(self, task_id: str, resources: list[str], *, ttl_sec: int = 0) -> Lease:
        """申请租约。

        入：``task_id`` 申请者、``resources`` 资源名列表（未知资源名会被忽略）、
        ``ttl_sec`` 超时秒数（0 表示不限时）。
        出：:class:`Lease`；任一资源被占用时抛 :class:`LeaseBusy`。
        """
        wanted = [r for r in resources if r in KNOWN_RESOURCES]
        conflict = self._first_conflict(wanted)
        if conflict is not None:
            resource, holder = conflict
            raise LeaseBusy(resource, holder)

        lease = Lease(
            lease_id=f"lease-{next(_SEQ):04d}",
            task_id=task_id,
            resources=wanted,
            expires_at=_now() + timedelta(seconds=ttl_sec) if ttl_sec > 0 else None,
        )
        self._leases[lease.lease_id] = lease
        for resource in wanted:
            self._holders[resource] = lease.lease_id
        return lease

    def try_acquire(
        self, task_id: str, resources: list[str], *, ttl_sec: int = 0
    ) -> Lease | None:
        """同 :meth:`acquire`，但资源被占用时返回 None 而不抛异常。

        入：同 :meth:`acquire`。出：租约或 None——Dispatcher 据此决定本 tick 是否
        跳过该任务。
        """
        try:
            return self.acquire(task_id, resources, ttl_sec=ttl_sec)
        except LeaseBusy:
            return None

    def release(self, lease: Lease | str) -> bool:
        """释放租约。

        入：``lease`` 租约对象或租约 ID。出：是否确实释放了（已释放的返回 False）。
        """
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        entry = self._leases.pop(lease_id, None)
        if entry is None:
            return False
        for resource in entry.resources:
            if self._holders.get(resource) == lease_id:
                del self._holders[resource]
        return True

    def release_by_task(self, task_id: str) -> int:
        """释放某任务持有的全部租约（任务失败或取消时调用）。

        入：``task_id``。出：释放的租约数量。
        """
        targets = [
            lid for lid, lease in self._leases.items() if lease.task_id == task_id
        ]
        return sum(1 for lid in targets if self.release(lid))

    def reap_expired(self) -> list[Lease]:
        """回收已超时的租约（由 Reconciler 每 tick 调用）。

        入：无。出：被回收的租约列表（供事件记录与告警）。
        """
        expired = [lease for lease in self._leases.values() if lease.is_expired]
        for lease in expired:
            self.release(lease)
        return expired

    # ------------------------------------------------------------ 内部

    def _first_conflict(self, resources: list[str]) -> tuple[str, str] | None:
        """返回第一个冲突的 ``(资源名, 持有者任务 ID)``，无冲突返回 None。"""
        for resource in resources:
            holder = self.holder_of(resource)
            if holder is not None:
                return resource, holder
            for blocked in CONFLICTS.get(resource, frozenset()):
                holder = self.holder_of(blocked)
                if holder is not None:
                    return blocked, holder
        return None
