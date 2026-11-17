"""仓库卫生守卫：tracked 面单件尺寸帽＋fixtures 结构规则（测试用例方案 v2）。

背景（事故叙事）：S0 期真机 run 档全保真快照（GB 级、3.7 万件）原样入仓，
S3 胖件 commit 2a3936a0 压断 origin 拉码——2026-11-11 用户直令「**不允许推
GB 级测试用例文件**」。方案 v2（两层语料库、蒸馏薄切面入仓）靠
``.gitignore`` 拦全保真档的**未跟踪**面；本守卫是第二道独立防线——量
**tracked 面**（index 里的 blob，即 git 真要推的对象）：

- ``tests/`` 下任何 tracked 件 ≤ 5MB（与蒸馏器 :data:`distill_corpus.
  SIZE_CAP_BYTES` 同数同源——蒸馏件天然过帽；超帽＝蒸馏面或任何测试资产
  出了 GB 级件，当场红）；
- 全仓任何 tracked 件 ≤ 20MB（现存最大＝docs/images 的 10.4MB gif，预存
  件不掀翻；这顶帽防的是「下一个 2a3936a0」从任何目录进来）；
- ``tests/tuner/characterization/fixtures/`` 的 tracked 面只认 README 与
  ``*-distilled-*`` 目录——全保真语料进了 tracked 面（force-add 绕过
  .gitignore 的那条路）＝当场红。

量 blob 不量工作区：``git ls-files -s -z`` + ``git cat-file --batch-check``
——push 的按对象库算，工作区与 index 不同步时工作区尺寸会说谎。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from distill_corpus import SIZE_CAP_BYTES

_REPO_ROOT = Path(__file__).resolve().parents[3]
#: 全仓单件帽：现存最大 tracked 件是 docs/images 的 10.4MB gif（预存），
#: 帽取其上方留余量——GB 级件从任何路径进来都翻红
_REPO_FILE_CAP_BYTES = 20 * 1024 * 1024
_FIXTURES_PREFIX = "tests/tuner/characterization/fixtures/"

#: ``ls-files -s`` 记录的 meta 段（mode SP hash SP stage）；路径段按
#: ``-z`` 字节原样（quotepath 关闭，非 ASCII 路径不转义）
_META_RE = re.compile(rb"^(\d{6}) (?P<hash>[0-9a-f]{40}) (\d)$")


def _ls_index_entries() -> list[tuple[str, str]]:
    """出：``[(blob hash, 路径), ...]``＝tracked 面（index）逐件。

    兼容 ``ls-files -s -z`` 的两种形态（git 版本演化）：老形态＝
    ``meta\\tpath\\0`` 一段两件（本仓 Windows git 实测）；新形态＝
    ``meta\\0path\\0`` meta 与路径各自成段。
    """
    proc = subprocess.run(
        ["git", "ls-files", "-s", "-z"],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=True,
    )
    entries: list[tuple[str, str]] = []
    pending_hash: str | None = None
    for token in proc.stdout.split(b"\0"):
        if not token:
            continue
        meta = _META_RE.match(token)
        if meta and meta.end() == len(token):
            pending_hash = meta.group("hash").decode("ascii")  # 纯 meta 段
            continue
        head, tab, path = token.partition(b"\t")
        head_match = _META_RE.match(head)
        if tab and head_match:  # 一段两件（meta\tpath）
            entries.append(
                (
                    head_match.group("hash").decode("ascii"),
                    path.decode("utf-8", "surrogateescape"),
                )
            )
        elif pending_hash is not None:  # meta 段之后的路径段
            entries.append(
                (pending_hash, token.decode("utf-8", "surrogateescape"))
            )
            pending_hash = None
    return entries


def _index_blob_sizes() -> dict[str, int]:
    """出：``{路径: blob 字节数}``。cat-file 批量问尺寸（同 hash 去重——
    fixtures 时代同名同内容件多，逐件问浪费）。"""
    entries = _ls_index_entries()
    unique = {hash_ for hash_, _ in entries}
    proc = subprocess.run(
        ["git", "cat-file", "--batch-check"],
        cwd=_REPO_ROOT,
        input=b"\n".join(hash_.encode("ascii") for hash_ in unique) + b"\n",
        capture_output=True,
        check=True,
    )
    sizes: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if not line:
            continue
        hash_, _kind, size = line.decode("ascii").split(" ", 2)
        sizes[hash_] = size
    return {path: int(sizes[hash_]) for hash_, path in entries}


def _top_offenders(
    offenders: list[str], sizes: dict[str, int]
) -> str:
    """红文点名：按尺寸降序前十（红文要能直接指路，不是一串裸名）。"""
    ranked = sorted(offenders, key=lambda p: sizes[p], reverse=True)[:10]
    return "\n".join(f"- {p}（{sizes[p]:,} B）" for p in ranked)


def test_tests_tree_tracked_files_fit_single_cap():
    """tests/ 单件 ≤ 5MB（蒸馏帽同数同源）——蒸馏薄件天然过帽，超帽＝
    测试资产里出了 GB 级件。"""
    sizes = _index_blob_sizes()
    over = [
        path
        for path, size in sizes.items()
        if path.startswith("tests/") and size > SIZE_CAP_BYTES
    ]
    assert not over, (
        f"tests/ 下 tracked 件超 {SIZE_CAP_BYTES} B 单件帽"
        f"（与 distill_corpus.SIZE_CAP_BYTES 同数同源，调整须两处同改）：\n"
        + _top_offenders(over, sizes)
    )


def test_repo_tracked_files_fit_single_cap():
    """全仓单件 ≤ 20MB——「下一个 2a3936a0」从任何目录进来都翻红
    （docs/images 的 10.4MB gif 系预存、帽取其上方）。"""
    sizes = _index_blob_sizes()
    over = [path for path, size in sizes.items() if size > _REPO_FILE_CAP_BYTES]
    assert not over, (
        f"全仓 tracked 件超 {_REPO_FILE_CAP_BYTES} B 单件帽"
        "（GB 级产物入仓＝2026-11-11 origin 断拉码事故的直接成因，"
        "全保真语料走 local-only 层）：\n" + _top_offenders(over, sizes)
    )


def test_characterization_fixtures_tracked_face_is_distilled_only():
    """fixtures 的 tracked 面只认 README 与 ``*-distilled-*`` 目录——
    ``.gitignore`` 拦未跟踪面，本钉拦 force-add/历史遗留的 tracked 面
    （两道防线独立失效模式）。"""
    sizes = _index_blob_sizes()
    bad: list[str] = []
    for path in sizes:
        if not path.startswith(_FIXTURES_PREFIX):
            continue
        rel = path[len(_FIXTURES_PREFIX) :]
        first, sep, _rest = rel.partition("/")
        if rel == "README.md" or (sep and "-distilled-" in first):
            continue  # 登记面 / 蒸馏薄切面：随仓分发的合法席位
        bad.append(path)
    assert not bad, (
        "tests/tuner/characterization/fixtures/ 的 tracked 面出现登记面/蒸馏面"
        "之外的内容（全保真 GB 级语料只许 local-only：盘上留、不进 git——"
        "方案 v2 两层纪律）：\n" + _top_offenders(bad, sizes)
    )
