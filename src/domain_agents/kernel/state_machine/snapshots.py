"""original / verified_best / working 纯文件快照：冻结、还原、diff 备份与指纹。

快照布局（取代 CAS 与裸 Git）：

    states/snapshots/<name>/            # 被跟踪文件的完整副本（保留相对路径）
    states/snapshots/<name>.manifest.json   # {"files": {relpath: sha256}, "fingerprint": "sha256:..."}

整树指纹算法（Agent 端可独立复算）：
    fingerprint = "sha256:" + sha256(json.dumps({relpath: file_sha256}, sort_keys=True))
"""

from __future__ import annotations

import difflib
import hashlib
import json
import shutil
from pathlib import Path

from ..contracts import ContractError, atomic_json, read_json

SNAPSHOT_NAMES = ("original", "verified_best", "working")
_MANIFEST_SUFFIX = ".manifest.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_manifest(root: Path) -> dict[str, str]:
    """递归扫描 root 下全部文件 → {相对 POSIX 路径: sha256}。"""
    if not root.is_dir():
        raise ContractError(f"isolated source root 不存在: {root}")
    manifest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            manifest[path.relative_to(root).as_posix()] = file_sha256(path)
    if not manifest:
        raise ContractError(f"isolated source root 为空: {root}")
    return manifest


def fingerprint(manifest: dict[str, str]) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()


def fingerprint_tree(root: Path) -> str:
    return fingerprint(tree_manifest(root))


class SnapshotStore:
    """states/snapshots/ 下三指针快照的读写器。"""

    def __init__(self, states_dir: Path):
        self.root = states_dir / "snapshots"

    def dir(self, name: str) -> Path:
        return self.root / name

    def manifest_path(self, name: str) -> Path:
        return self.root / f"{name}{_MANIFEST_SUFFIX}"

    def exists(self, name: str) -> bool:
        return self.manifest_path(name).is_file()

    def manifest(self, name: str) -> dict[str, str]:
        if not self.exists(name):
            raise ContractError(f"快照缺失: states/snapshots/{name}")
        data = read_json(self.manifest_path(name))
        files = data.get("files")
        if not isinstance(files, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in files.items()
        ):
            raise ContractError(f"快照 manifest 损坏: {self.manifest_path(name)}")
        return files

    def fingerprint(self, name: str) -> str:
        return fingerprint(self.manifest(name))

    def freeze(self, name: str, source_root: Path) -> str:
        """把 source_root 全量冻结为快照 name，返回指纹。"""
        manifest = tree_manifest(source_root)
        target = self.dir(name)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        for rel, digest in manifest.items():
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_root / rel, dest)
        atomic_json(self.manifest_path(name), {"files": manifest, "fingerprint": fingerprint(manifest)})
        return fingerprint(manifest)

    def restore(self, name: str, target_root: Path) -> None:
        """把 target_root 精确还原为快照内容（删除快照外文件）。"""
        manifest = self.manifest(name)
        source = self.dir(name)
        target_root.mkdir(parents=True, exist_ok=True)
        for path in sorted(target_root.rglob("*"), reverse=True):
            if path.is_file():
                rel = path.relative_to(target_root).as_posix()
                if rel not in manifest:
                    path.unlink()
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        for rel in manifest:
            dest = target_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, dest)

    def diff_against(self, name: str, source_root: Path) -> list[str]:
        """source_root 相对快照 name 的差异行（缺失/多余/哈希不同）。"""
        expected = self.manifest(name)
        actual = tree_manifest(source_root) if source_root.is_dir() else {}
        diffs: list[str] = []
        for rel in sorted(set(expected) | set(actual)):
            if rel not in actual:
                diffs.append(f"missing: {rel}")
            elif rel not in expected:
                diffs.append(f"extra: {rel}")
            elif expected[rel] != actual[rel]:
                diffs.append(f"modified: {rel}")
        return diffs

    def backup_diff(self, name: str, source_root: Path, dest: Path) -> None:
        """把 source_root 相对快照 name 的逐文件 unified diff 备份到 dest。"""
        expected = self.manifest(name)
        lines: list[str] = []
        for rel in sorted(tree_manifest(source_root)):
            current = (source_root / rel).read_bytes()
            base_path = self.dir(name) / rel
            base = base_path.read_bytes() if rel in expected and base_path.is_file() else None
            if base == current:
                continue
            try:
                before = (base or b"").decode()
                after = current.decode()
            except UnicodeDecodeError:
                lines.append(f"--- snapshot/{rel}\n+++ working/{rel}\n(binary file changed)\n")
                continue
            lines.extend(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"snapshot/{rel}",
                    tofile=f"working/{rel}",
                )
            )
        for rel in sorted(set(expected) - set(tree_manifest(source_root))):
            lines.append(f"--- snapshot/{rel}\n(deleted in working tree)\n")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(lines) or "(no differences)\n", encoding="utf-8")
