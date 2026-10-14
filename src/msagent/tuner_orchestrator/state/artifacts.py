"""产物文件的写入与登记。

**原子写入**：所有产物先写临时文件再整体替换，确保进程中途退出时不会留下内容
不完整的文件。判定逻辑读到半截 JSON 会误判，这是 P0 阶段修复的缺陷之一的根因。

**写入即登记**：每份产物落盘后立即将路径、sha256、大小记入 artifacts 表。恢复
流程据此校验产物未被外部改动——不一致则拒绝继续，避免基于被篡改的数据做判定。

路径一律使用相对 run 目录的形式，便于整体打包移交与审计。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["ArtifactStore", "atomic_write_json", "atomic_write_text", "sha256_of"]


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
            return False, (
                f"产物已被改动：{rel_path}（登记 {record['sha256'][:12]}…，"
                f"实际 {actual[:12]}…）"
            )
        return True, "一致"
