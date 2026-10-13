"""产物索引：原子写入、sha256、与控制态的关联。

两条纪律：

* **原子写入**——先写临时文件再 ``os.replace``，避免进程中途被杀留下半截 JSON
  （P0 的缺陷②就是这种半截产物导致的）。
* **落盘即登记**——每份产物写完立刻记入 artifacts 表（路径 + sha256 + 大小），
  恢复时据此校验产物未被外部篡改。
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, content: str) -> None:
    """原子写文本：临时文件 + os.replace，避免半截产物。"""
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
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent) + "\n")


class ArtifactStore:
    """产物的写入与登记。路径一律相对 run 目录，便于移交与审计。"""

    def __init__(self, run_dir: Path, store: StateStore | None = None) -> None:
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
        """写 JSON 产物并登记。返回 ``{path, sha256, size_bytes}``。"""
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
        target = self._abs(rel_path)
        atomic_write_text(target, content)
        return self.register(
            rel_path, type_=type_, produced_by_task=produced_by_task, round_no=round_no
        )

    def append_text(self, rel_path: str, content: str) -> None:
        """追加写（如 redeploy.log）——不走原子写，但写完重新登记 hash。"""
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
        """登记已存在的产物（含外部工具落盘的）。"""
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
        target = self._abs(rel_path)
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def verify(self, rel_path: str) -> tuple[bool, str]:
        """校验产物与登记的 hash 是否一致（恢复时用）。

        返回 ``(是否一致, 说明)``。未登记过的产物视为一致（无基准可比）。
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
