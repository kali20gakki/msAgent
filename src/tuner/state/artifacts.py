"""产物文件的写入与登记。

**原子写入**：所有产物先写临时文件再整体替换，确保进程中途退出时不会留下内容
不完整的文件。判定逻辑读到半截 JSON 会误判，这是 P0 阶段修复的缺陷之一的根因。

**写入即登记**：每份产物落盘后立即将路径、sha256、大小记入 artifacts 表。恢复
流程据此校验产物未被外部改动——不一致则拒绝继续，避免基于被篡改的数据做判定。

**登记即留底**：小件产物（≤ ``MAX_BACKUP_BYTES``）登记时在 ``state/artifact-backup/``
下留内容副本。只算 sha 不留底，"同一性"检出了也无从恢复——真机 #31：agent 会话
把已登记产物扩写，门禁拦下了，但原版没有副本，人工只剩"转正改动"一条路。留底后
越轨改动可以**隔离改动版 + 恢复登记版**，判定依据回到登记内容而不必停机等人工。

路径一律使用相对 run 目录的形式，便于整体打包移交与审计。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tuner.state.store import StateStore

__all__ = [
    "ArtifactStore",
    "BACKUP_ROOT",
    "MAX_BACKUP_BYTES",
    "QUARANTINE_ROOT",
    "atomic_write_json",
    "atomic_write_text",
    "sha256_of",
]

# 登记时留内容副本的体量上限。与 coordinator 的 MAX_VERIFY_BYTES 是同一把
# "小件"尺——校验跳过的与留副本的应是同一批（决策依据的 JSON 都很小，跳过的
# 是体量大而不被直接读数的采集件）。coordinator 处以别名引用本常量，单一事实源
# 在这里；两处若各写一个数，"校验得了的却恢复不了"就会在某天悄悄出现。
MAX_BACKUP_BYTES = 8 * 1024 * 1024

# 副本与隔离件的根目录（相对 run 目录）。放在 state/ 下：那是控制面自己的地盘，
# 提示词从不给 agent 指路到这里；它们也不进 artifacts 表——不是产物，是产物的
# 保全机制。
BACKUP_ROOT = "state/artifact-backup"
QUARANTINE_ROOT = "state/artifact-quarantine"


def sha256_of(path: Path) -> str:
    """入：``path`` 文件绝对路径。出：内容的 sha256 十六进制串（分块读，大文件安全）。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """原子写文本：临时文件 + os.replace，避免半截产物。

    入：``path`` 目标绝对路径（父目录自动创建）、``content`` 文本内容。出：无。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    os.replace(handle.name, path)


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    """入：``path`` 目标绝对路径、``data`` 可序列化对象、``indent`` 缩进。
    出：无（UTF-8 落盘，末尾补换行）。
    """
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent) + "\n")


class ArtifactStore:
    """产物的写入与登记。路径一律相对 run 目录，便于移交与审计。"""

    def __init__(self, run_dir: Path, store: StateStore | None = None) -> None:
        """入：``run_dir`` run 目录（所有路径相对它）、``store`` 控制态
        （给 None 则只写文件不登记，用于无状态场景）。出：无。
        """
        self.run_dir = Path(run_dir)
        self._store = store

    def _abs(self, rel_path: str) -> Path:
        return self.run_dir / rel_path

    def write_json(
        self,
        rel_path: str,
        data: Any,
        *,
        type_: str = "json",
        schema_id: str = "",
        produced_by_task: str = "",
        round_no: int | None = None,
    ) -> dict[str, Any]:
        """写 JSON 产物并登记。

        入：``rel_path`` run 目录内相对路径、``data`` 内容、``type_`` 产物类型、
        ``schema_id`` 契约标识、``produced_by_task`` 产出任务、``round_no`` 所属轮。
        出：``{path, sha256, size_bytes}``。
        """
        target = self._abs(rel_path)
        atomic_write_json(target, data)
        return self.register(
            rel_path,
            type_=type_,
            schema_id=schema_id,
            produced_by_task=produced_by_task,
            round_no=round_no,
        )

    def write_text(
        self,
        rel_path: str,
        content: str,
        *,
        type_: str = "text",
        produced_by_task: str = "",
        round_no: int | None = None,
    ) -> dict[str, Any]:
        """入：``rel_path`` 相对路径、``content`` 文本、``type_``/``produced_by_task``
        /``round_no`` 同 :meth:`write_json`。出：``{path, sha256, size_bytes}``。
        """
        target = self._abs(rel_path)
        atomic_write_text(target, content)
        return self.register(
            rel_path, type_=type_, produced_by_task=produced_by_task, round_no=round_no
        )

    def append_text(self, rel_path: str, content: str) -> None:
        """追加写（如 redeploy.log）——不走原子写，但写完重新登记 hash。

        入：``rel_path`` 相对路径、``content`` 追加内容。出：无。
        """
        target = self._abs(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(content)
        self.register(rel_path, type_="log")

    def register(
        self,
        rel_path: str,
        *,
        type_: str = "",
        schema_id: str = "",
        produced_by_task: str = "",
        round_no: int | None = None,
    ) -> dict[str, Any]:
        """登记已存在的产物（含外部工具落盘的）。

        入：``rel_path`` 相对路径（文件须已存在，否则抛 FileNotFoundError）、
        ``type_``/``schema_id``/``produced_by_task``/``round_no`` 元信息。
        出：``{path, sha256, size_bytes}``。
        """
        target = self._abs(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"产物不存在，无法登记：{rel_path}")
        digest = sha256_of(target)
        size = target.stat().st_size
        self._keep_backup(rel_path, target, size)
        if self._store is not None:
            self._store.record_artifact(
                rel_path,
                sha256=digest,
                size_bytes=size,
                type_=type_,
                schema_id=schema_id,
                produced_by_task=produced_by_task,
                round_no=round_no,
            )
        return {"path": rel_path, "sha256": digest, "size_bytes": size}

    def read_json(self, rel_path: str) -> Any | None:
        """入：``rel_path`` 相对路径。出：解析后的对象；不存在或解析失败返回 None
        （不抛异常——缺产物是判定的正常输入，由谓词决定是否 blocked）。
        """
        target = self._abs(rel_path)
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def verify(self, rel_path: str) -> tuple[bool, str]:
        """校验产物与登记的 hash 是否一致（恢复时用）。

        入：``rel_path`` 相对路径。出：``(是否一致, 说明)``——文件缺失或 hash
        不符返回 ``(False, 原因)``；未登记过的产物视为一致（无基准可比，
        不能因此拦住流程）。

        AISBench 的 runtime ``task.jsonl`` 是 append-only journal：登记后由
        runtime 继续追加生命周期回执（release.completed 等，真机实锤：perf
        收账登记后 stop/release 各追一行）。追加是日志的本职，不是改动——
        只要**登记时那份内容仍是现在的前缀**，判定依据（已有的 boundary 事件）
        一字未动，前缀校验通过即放行。
        """
        target = self._abs(rel_path)
        if not target.is_file():
            return False, f"产物缺失：{rel_path}"
        if self._store is None:
            return True, "未接入控制态，跳过 hash 校验"
        record = self._store.get_artifact(rel_path)
        if record is None or not record.get("sha256"):
            return True, "未登记过，无基准可比"
        actual = sha256_of(target)
        if actual != record["sha256"]:
            if (rel_path.endswith("/task.jsonl") or rel_path.endswith("\\task.jsonl")) \
                    and self._append_only_ok(rel_path, target, str(record.get("size_bytes") or 0)):
                return True, "journal 追加（登记内容仍是前缀，判定依据未动）"
            return False, (
                f"产物已被改动：{rel_path}（登记 {record['sha256'][:12]}…，"
                f"实际 {actual[:12]}…）"
            )
        return True, "一致"

    def _append_only_ok(self, rel_path: str, target: Path, registered_size: str) -> bool:
        """出：文件是否只比登记时**追加**了内容（登记字节仍是原样前缀）。

        依据登记时留的备份副本做前缀比对——改写/删行/中间插入都不算追加。
        备份不在（超限或旧记录）退化为「现文件不小于登记尺寸」的弱判据：
        只放行变长，不放行变短。
        """
        try:
            registered = int(registered_size)
        except (TypeError, ValueError):
            return False
        if target.stat().st_size < registered:
            return False
        backup = self._backup_abs(rel_path)
        if backup is not None:
            registered_bytes = backup.read_bytes()
            with target.open("rb") as handle:
                head = handle.read(len(registered_bytes))
            return head == registered_bytes
        return True

    def _backup_abs(self, rel_path: str) -> Path | None:
        """出：登记时留的备份副本路径；不在场时 None。"""
        path = self.run_dir / self.backup_rel(rel_path)
        return path if path.is_file() else None

    # ------------------------------------------------------------ 留底与恢复

    def _keep_backup(self, rel_path: str, target: Path, size: int) -> None:
        """登记时留内容副本（≤ ``MAX_BACKUP_BYTES`` 的产物）。

        入：``rel_path`` 产物相对路径、``target`` 产物绝对路径、``size`` 字节数。
        出：无。副本路径见 :meth:`backup_rel`，与产物相对路径一一对应。

        **留底失败不拦登记**：副本是恢复能力，锚（sha 记录）才是判定依据。盘满等
        场景下退化为"只检不恢"——与没有留底机制时的行为一致，而不是让任务提交
        失败；恢复时副本缺失照实报"无副本"，交人工裁决。
        """
        if size > MAX_BACKUP_BYTES:
            return
        backup = self.run_dir / self.backup_rel(rel_path)
        try:
            backup.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                "wb", dir=backup.parent, delete=False, suffix=".tmp"
            )
            try:
                with target.open("rb") as source:
                    for chunk in iter(lambda: source.read(65536), b""):
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(handle.name, backup)
        except OSError:
            # 退化为只检不恢（见 docstring）；锚照记，事后事件里说得清
            pass

    def backup_rel(self, rel_path: str) -> str:
        """入：``rel_path`` 产物相对路径。出：其登记副本的相对路径（无论副本是否存在）。"""
        return f"{BACKUP_ROOT}/{rel_path}"

    def restore(self, rel_path: str) -> str:
        """把产物恢复为登记副本的内容。

        入：``rel_path`` 产物相对路径。出：成功为空串；失败为原因（无副本、
        副本读不到、写不进目标）。目标当前缺失不在此列——恢复的正是不在或不对
        的那份，有副本就写回去。
        """
        backup = self.run_dir / self.backup_rel(rel_path)
        if not backup.is_file():
            return "无登记副本"
        target = self._abs(rel_path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                "wb", dir=target.parent, delete=False, suffix=".tmp"
            )
            try:
                with backup.open("rb") as source:
                    for chunk in iter(lambda: source.read(65536), b""):
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(handle.name, target)
        except OSError as exc:
            return f"恢复失败（{type(exc).__name__}: {exc}）"
        return ""

    def quarantine(self, rel_path: str, *, tag: str) -> str:
        """把产物当前内容隔离存档（恢复登记版之前先留越轨改动）。

        入：``rel_path`` 产物相对路径、``tag`` 区分同一路径多次隔离的短标记
        （调用方给改动版摘要的前 12 位）。出：隔离件的相对路径；产物不存在
        返回空串——没有内容可隔离，如实报告而不是造出一份空档。

        隔离不是惩罚是留证：越轨不等于无价值——真机 #31 的越轨扩写里就有对
        stop_state 的正当勘误，恢复登记版之后它只在这里存活。
        """
        source = self._abs(rel_path)
        if not source.is_file():
            return ""
        target = self.run_dir / QUARANTINE_ROOT / f"{rel_path}.{tag}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return f"{QUARANTINE_ROOT}/{rel_path}.{tag}"
