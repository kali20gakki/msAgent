"""生效态记录与对账。

**生效态**指服务当前实际加载的代码与配置。每次改动合入成功或回退完成后写入一条
不可变记录，包含四组指纹：

* ``source`` —— 代码 commit 与工作树 diff 的摘要
* ``service`` —— 服务进程 PID、端口、启动命令摘要
* ``binary`` —— 算子二进制文件的 sha256 与修改时间
* ``measurement`` —— 测量口径（bench_lock）的指纹

**对账**（:func:`compare`）在恢复与开始新一轮前执行：将现实世界的观测值与最近一条
记录逐项比对，得出三种结论——一致可直接继续；不一致但可自动校准则停服务、恢复
代码、重新部署；无法判定（典型情形是改动只应用了一半）则拒绝继续，因为后续所有
性能数字都会建立在未知的代码状态上。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["EffectiveState", "ReconcileVerdict", "compare", "fingerprint_dict"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fingerprint_dict(data: dict[str, Any]) -> str:
    """对字典做稳定指纹（键排序后 sha256）——用于 bench_lock 等口径比对。

    入：``data`` 任意可序列化字典。出：sha256 十六进制串；**键顺序不影响结果**
    （否则同一口径会算出不同指纹）。
    """
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class EffectiveState:
    """一条不可变的生效态记录。"""

    state_id: str
    round_no: int
    action: str = "keep"  # keep | rollback
    source: dict[str, Any] = field(default_factory=dict)
    service: dict[str, Any] = field(default_factory=dict)
    binary: list[dict[str, Any]] = field(default_factory=list)
    measurement: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_now)

    @classmethod
    def build(
        cls,
        round_no: int,
        *,
        action: str = "keep",
        commit: str = "",
        diff_sha256: str = "",
        repo: str = "",
        service_pid: int | None = None,
        port: int | None = None,
        launch_sha256: str = "",
        binaries: list[dict[str, Any]] | None = None,
        bench_lock: dict[str, Any] | None = None,
        evidence: list[str] | None = None,
    ) -> EffectiveState:
        """构造一条生效态记录（四组指纹的组装入口）。

        入：``round_no`` 轮号、``action`` keep/rollback、``commit``/``diff_sha256``
        /``repo`` 代码态、``service_pid``/``port``/``launch_sha256`` 服务态、
        ``binaries`` 二进制列表（每项 ``{path, sha256, mtime_ns}``）、
        ``bench_lock`` 测量口径字典（自动算指纹）、``evidence`` 证据路径列表。
        出：:class:`EffectiveState` 实例（state_id 由轮号与 action 生成）。
        """
        return cls(
            state_id=f"effective-r{round_no:03d}-{action}",
            round_no=round_no,
            action=action,
            source={"repo": repo, "commit": commit, "diff_sha256": diff_sha256},
            service={"pid": service_pid, "port": port, "launch_sha256": launch_sha256},
            binary=binaries or [],
            measurement={
                "bench_lock_sha256": fingerprint_dict(bench_lock or {}),
                "bench_lock": bench_lock or {},
            },
            evidence=evidence or [],
        )

    def to_dict(self) -> dict[str, Any]:
        """入：无。出：可序列化字典（供 ``record_effective_state`` 与落盘）。"""
        return {
            "state_id": self.state_id,
            "round_no": self.round_no,
            "action": self.action,
            "source": self.source,
            "service": self.service,
            "binary": self.binary,
            "measurement": self.measurement,
            "evidence": self.evidence,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EffectiveState:
        """入：``data`` :meth:`to_dict` 的产物（``state_id`` 必填）。
        出：:class:`EffectiveState` 实例。
        """
        return cls(
            state_id=data["state_id"],
            round_no=int(data.get("round_no", 0)),
            action=data.get("action", "keep"),
            source=dict(data.get("source", {})),
            service=dict(data.get("service", {})),
            binary=list(data.get("binary", [])),
            measurement=dict(data.get("measurement", {})),
            evidence=list(data.get("evidence", [])),
            created_at=data.get("created_at", _now()),
        )

    def write(self, run_dir: Path) -> None:
        """落盘为 ``state/effective_state.json``（当前生效态指针）。

        入：``run_dir`` run 目录。出：无（原子写）。
        """
        from msagent.tuner_orchestrator.state.artifacts import atomic_write_json

        atomic_write_json(
            Path(run_dir) / "state" / "effective_state.json", self.to_dict()
        )

    @staticmethod
    def read(run_dir: Path) -> EffectiveState | None:
        """入：``run_dir`` run 目录。出：当前生效态；文件缺失或损坏返回 None
        （视为尚未 keep 过，生效态即基线）。
        """
        path = Path(run_dir) / "state" / "effective_state.json"
        try:
            return EffectiveState.from_dict(
                json.loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, KeyError):
            return None


@dataclass
class ReconcileVerdict:
    """对账结论。

    ``status``：
    * ``consistent`` —— 一致，可直接继续
    * ``rebuildable`` —— 不一致但可自动校准（停不匹配服务、恢复代码、重部署）
    * ``undecidable`` —— 无法判定（典型：patch 装了一半），**拒绝在度量前继续**
    """

    status: str
    mismatches: list[str] = field(default_factory=list)
    detail: str = ""

    @property
    def is_consistent(self) -> bool:
        """出：是否一致（可直接继续，无需校准）。"""
        return self.status == "consistent"

    @property
    def needs_block(self) -> bool:
        """出：是否必须 BLOCKED（无法判定代码态，拒绝在度量前继续）。"""
        return self.status == "undecidable"


def compare(
    expected: EffectiveState | None, actual: dict[str, Any]
) -> ReconcileVerdict:
    """把现实世界的观测值与生效态记录对账。

    入：``expected`` 最近一条生效态记录（None 表示尚未 keep 过）；``actual``
    现实世界的观测值，由 Reconciler 采集，字段为
    ``{commit, diff_sha256, diff_sha256_raw, service_pid, port,
    binary: [{path, sha256}], bench_lock_sha256, patch_half_applied}``——其中
    ``diff_sha256_raw`` 是 diff 文件原样口径（AI 会话交接的约定），
    ``diff_sha256`` 是 fingerprint_dict 包装口径（执行器口径）；
    ``patch_half_applied``
    为真表示 patch 处于半应用状态（最危险的情形）。
    出：:class:`ReconcileVerdict`（status + 不符项列表 + 说明）。

    判定逻辑：
    * 无记录（首轮尚未 keep）→ 一致（基线态本身就是起点）
    * ``patch_half_applied`` → undecidable（最危险的情形，必须停）
    * 仅服务信息不符 → rebuildable（重启即可恢复）
    * 代码态或二进制不符 → rebuildable（恢复代码 + 重部署）
    """
    if expected is None:
        return ReconcileVerdict("consistent", detail="尚无生效态记录，以基线为起点")

    if actual.get("patch_half_applied"):
        return ReconcileVerdict(
            "undecidable",
            ["patch_half_applied"],
            "patch 处于半应用状态，无法判定代码态——拒绝在度量前继续",
        )

    mismatches: list[str] = []
    expected_commit = expected.source.get("commit")
    if expected_commit and actual.get("commit") != expected_commit:
        mismatches.append(
            f"commit：记录 {expected_commit} / 实际 {actual.get('commit')}"
        )
    expected_diff = expected.source.get("diff_sha256")
    # 双口径任一吻合即一致（10-31 1.95 实锤）：账本里这条摘要有两种写账人——
    # 执行器走 observe 的 fingerprint_dict 包装口径，AI 会话交接天然给 diff 文件
    # 原样 sha256sum。只认一种会把 agent 路径报成"未登记改动"的假阳性，并经
    # rebuildable 档漏成错判恢复动作。两种口径都是对全部内容的等强度承诺，
    # 容双口径不弱化漂移检测。
    if expected_diff and expected_diff not in (
        actual.get("diff_sha256"),
        actual.get("diff_sha256_raw"),
    ):
        mismatches.append("diff_sha256 不符（工作树有未登记的改动）")

    expected_binaries = {b.get("path"): b.get("sha256") for b in expected.binary}
    actual_binaries = {b.get("path"): b.get("sha256") for b in actual.get("binary", [])}
    for path, digest in expected_binaries.items():
        if path and actual_binaries.get(path) != digest:
            mismatches.append(f"二进制 {path} sha256 不符")

    expected_lock = expected.measurement.get("bench_lock_sha256")
    if expected_lock and actual.get("bench_lock_sha256") != expected_lock:
        mismatches.append("bench_lock 口径指纹不符")

    service_mismatch: list[str] = []
    expected_pid = expected.service.get("pid")
    if expected_pid and actual.get("service_pid") != expected_pid:
        service_mismatch.append(
            f"服务 PID：记录 {expected_pid} / 实际 {actual.get('service_pid')}"
        )
    expected_port = expected.service.get("port")
    if expected_port and actual.get("port") != expected_port:
        service_mismatch.append("服务端口不符")

    if not mismatches and not service_mismatch:
        return ReconcileVerdict("consistent", detail="四组指纹全部一致")

    all_mismatches = mismatches + service_mismatch
    if not mismatches:
        return ReconcileVerdict(
            "rebuildable", all_mismatches, "仅服务态不符，重启服务即可恢复"
        )
    return ReconcileVerdict(
        "rebuildable", all_mismatches, "代码态或二进制不符，需恢复代码后重新部署"
    )
