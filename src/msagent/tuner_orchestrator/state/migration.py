"""读时迁移链基架（v7 重构 S0，开发计划 §4.2）。

管什么：**盘面控制产物的格式版本**（phase.json 双层、hotspots 共享位、op_state
词表……）——与 ``StateStore.SCHEMA_VERSION``（SQLite 库结构版本，:data:`2`）是
**两条互不相干的版本轴**：库结构坏了库自己拒开；这里管的是「事件流以外的、
会被升级后的代码**重新解读**的盘面 JSON」。``events/events.jsonl`` **永不迁移**
（事件流是不可变历史，重写＝洗账）。

四条家法（§4.2，逐条对应本模块的形状）：

1. **查表可判定**——格式版本戳 ``state/format_version.json`` 落盘；无戳＝v0
   （迁移纪元前的全部存量 run，零行为差异）。每个迁移是 ``FormatMigration``
   数据类：版本、名字、触碰面（glob 列表）、变换函数（幂等：同一输入跑两遍
   结果一致——断点续跑安全）。
2. **迁移即记账**——迁移前后各落一笔：版本戳 + ``run_format_migrated`` 事件
   （经 ``on_event`` 回调进事件流）+ 原件备份到
   ``state/migration_backup/v<版本>-<名字>/<相对路径>``。
3. **fixture 全测**——每个迁移对全部 fixture 语料跑一遍（收口门 ④），测试
   落在 ``tests/migration/``。
4. **拒新读，响亮**——盘面版本高于本构建：抛 :class:`NewerFormatError`，绝不
   静默降级解读（旧代码读新盘＝用旧眼光解释新事实，比拒绝危险得多）。戳损坏
   （非 JSON / 缺整数 ``version`` 键）同样响亮：:class:`FormatStampError`。

S0 建基架、**S3f 落首个真实迁移**（热点中性文件升 run 级共享位，开发计划
§S3f＋§4.2 迁移链版本表 v0）：FORMAT_VERSION 升 1，链上有一行。此后新迁移
照此登记（版本连续、家法四条不变）。
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "FORMAT_VERSION",
    "MIGRATIONS",
    "MIGRATION_EVENT",
    "FormatMigration",
    "FormatStampError",
    "NewerFormatError",
    "backup_rel_dir",
    "migrate_run_dir",
    "read_format_version",
]

# 当前盘面格式版本。**唯一升版方**：往 MIGRATIONS 登记新迁移并同步改此数
# （版本数 = 迁移链长度；链上的迁移 version 从 0 起连续编号）。
FORMAT_VERSION = 1

MIGRATION_EVENT = "run_format_migrated"

# 版本戳落点。state/ 由 StateStore 建库时 mkdir，存量 run 也必有该目录。
_STAMP_REL = Path("state") / "format_version.json"


class FormatStampError(RuntimeError):
    """版本戳损坏（不可读 / 非 JSON / 缺整数 ``version`` 键）。

    查表判定的前提是戳可信——戳坏了谈「读还是拒」没有意义，故装载面就地熔断，
    由人工修戳（对照 ``state/migration_backup/`` 里的记账还原）。
    """


class NewerFormatError(RuntimeError):
    """盘面格式版本高于本构建（家法 ④）。

    该 run 由**更新的代码**写出：本构建拒绝解读，消息里带两面版本数。处理路
    径只有两条——升级本构建到对应版本，或用写出该 run 的版本处理。绝不静默
    降级：旧眼光解释新事实＝把没见过的字段当垃圾丢掉，等发现时账已洗不回来。
    """


@dataclass(frozen=True)
class FormatMigration:
    """单个盘面格式迁移（家法 ①：查表可判定的「表」里的一行）。

    ``version``：迁移的起点版本（0→1 的迁移填 0，连续编号、链上无缺口）。
    ``name``：短名（进事件与备份目录名，kebab-case）。
    ``touches``：本迁移触碰的文件面（相对 run_dir 的 glob，如
    ``("round-*/hotspots.json", "state/op-r*.json")``）——备份按此清单**先备后改**。
    ``transform``：``run_dir -> payload``，原地改造盘面；返回的 dict 并进
    ``run_format_migrated`` 事件（改造事实的记账，如搬了哪些文件）。
    **必须幂等**：fixture 测试与断点续跑都依赖「跑两遍结果一致」。
    """

    version: int
    name: str
    touches: tuple[str, ...]
    transform: Callable[[Path], dict[str, Any]]


# v0→1 触碰面与目标位（与 executors.distill 的 NEUTRAL_NAME/NEUTRAL_REL 同名
# 同值——两处字面量由 tests/migration/ 的契约钉对账：迁移搬的正是 E′ 落的那个
# 件；state 层不 import executors（层次单向），靠钉测试锁一致性）。
_LEGACY_NEUTRAL_GLOB = "round-*/hotspots_neutral.json"
_NEUTRAL_SHARED_NAME = "hotspots_neutral.json"


def _migrate_hotspots_shared(run_dir: Path) -> dict[str, Any]:
    """v0→1 变换（S3f）：热点中性文件从轮私有位（``round-N/hotspots_
    neutral.json``）升 run 级共享位（``hotspots_neutral.json``）——§5.2
    「位置」行：共享证据位脊柱持有、跨轮共享（换候选边的新轮不走 PROFILE，
    共享先验是它唯一的结构先验来源）。

    搬移规则：只搬**最高轮**的在盘件（共享位持有一份现行先验；旧轮件原样
    留档＝旧轮证据不因迁移消失，与候选结转的「旧轮原样留档」同纪律）；
    run 级已有件在场则**不搬**（幂等守卫：已迁移过／新代码已直写共享位，
    绝不覆盖在场的证据）。搬移＝移动而非拷贝——备份面已按 ``touches``
    先备后改，原件对照物在 ``state/migration_backup/v0-hotspots-shared-
    location/``。空盘（无任何旧位件）＝合法输入：只落戳不搬件。
    """
    target = run_dir / _NEUTRAL_SHARED_NAME
    if target.is_file():
        return {"moved": None, "shared_present": True}
    rounds: list[tuple[int, Path]] = []
    for path in run_dir.glob(_LEGACY_NEUTRAL_GLOB):
        match = re.fullmatch(r"round-(\d+)", path.parent.name)
        if match and path.is_file():
            rounds.append((int(match.group(1)), path))
    if not rounds:
        return {"moved": None, "shared_present": False}
    highest, source = max(rounds, key=lambda item: item[0])
    shutil.move(str(source), str(target))
    return {
        "moved": {
            "from": source.relative_to(run_dir).as_posix(),
            "to": _NEUTRAL_SHARED_NAME,
            "round": highest,
        },
        "shared_present": False,
    }


# 迁移链（S0 空链 → S3f 首行）。此后新迁移在尾追加登记，版本连续：
#   MIGRATIONS = (
#       FormatMigration(version=0, ..., transform=_migrate_hotspots_shared),
#       FormatMigration(version=1, name="<下一刀>", touches=(...), transform=...),
#   )
#   并 FORMAT_VERSION 升 2。
MIGRATIONS: tuple[FormatMigration, ...] = (
    FormatMigration(
        version=0,
        name="hotspots-shared-location",
        touches=(_LEGACY_NEUTRAL_GLOB,),
        transform=_migrate_hotspots_shared,
    ),
)


def read_format_version(run_dir: Path) -> int:
    """入：``run_dir``。出：盘面格式版本（**只读 probe**，零写副作用）。

    - 无戳 → 0（迁移纪元前的存量 run）；
    - 戳在但坏 → :class:`FormatStampError`（响亮，家法 ④ 的另一半）。

    这是 S0 接进 ``StateStore.__init__`` 的唯一探针：装载面在打开库之后读一
    次版本号挂到 ``self.format_version``，**不做任何迁移**——迁移（写面）在
    后续阶段接进装载点，届时凡读 run 必先过 :func:`migrate_run_dir`。
    """
    stamp_path = Path(run_dir) / _STAMP_REL
    try:
        raw = stamp_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise FormatStampError(f"版本戳不可读：{stamp_path}（{exc}）") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FormatStampError(f"版本戳非 JSON：{stamp_path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise FormatStampError(f"版本戳非对象：{stamp_path}")
    version = data.get("version")
    # bool 是 int 的子类——"version": true 会溜过 isinstance 检查，显式排除
    if not isinstance(version, int) or isinstance(version, bool):
        raise FormatStampError(
            f"版本戳缺整数 version 键：{stamp_path}（当前值 {version!r}）"
        )
    return version


def backup_rel_dir(migration: FormatMigration) -> Path:
    """出：该迁移备份目录的 run 内相对路径（备份与记账的路径单源）。"""
    return Path("state") / "migration_backup" / f"v{migration.version}-{migration.name}"


def migrate_run_dir(
    run_dir: Path, *, on_event: Callable[[str, dict[str, Any]], None] | None = None
) -> int:
    """入：``run_dir``、``on_event``（``(事件类型, payload)`` 回调，落事件流；
    缺省 None＝不落账，仅自测/fixture 面用）。出：迁移后的格式版本。

    走链规则（家法 ①④ 的执行面）：

    - 戳版本 > FORMAT_VERSION → :class:`NewerFormatError`（先判后走，链上一次
      都不动）；
    - 戳版本 == FORMAT_VERSION → **零动作**：不改一个字节（链空/已到位的存量
      run 重开 N 次也不该有任何写副作用）；
    - 戳版本 < FORMAT_VERSION → 逐级前进：每级**先备份 ``touches`` 命中的现存
      文件**（原件不动、拷进 ``state/migration_backup/v<N>-<名字>/``，家法 ②），
      再跑 ``transform``（幂等，断点续跑安全：改到一半断掉的 run 重跑只补不
      重复），随后落新戳 + ``run_format_migrated`` 事件（from/to/名字/备份
      位置 + transform 返回的改造事实）；
    - 链上缺当前版本对应的迁移 → :class:`FormatStampError`：迁移链必须连续，
      缺口意味着中间版本的盘面**无法可验证地前进**，静默跳级＝未测路径。
    """
    run_dir = Path(run_dir)
    version = read_format_version(run_dir)
    if version > FORMAT_VERSION:
        raise NewerFormatError(
            f"盘面格式版本 {version} 高于本构建 {FORMAT_VERSION}：该 run 由更新的"
            "代码写出，本构建拒绝解读（升级本构建，或用写出该 run 的版本处理）"
        )
    by_version = {migration.version: migration for migration in MIGRATIONS}
    while version < FORMAT_VERSION:
        migration = by_version.get(version)
        if migration is None:
            raise FormatStampError(
                f"格式版本 {version} 无可用迁移（链长 {FORMAT_VERSION}，期望逐级"
                "升到顶）：迁移链不连续，缺口级盘面不可放行"
            )
        backed_up = _backup_touched(run_dir, migration)
        payload = migration.transform(run_dir) or {}
        version += 1
        _write_stamp(run_dir, version, migration.name)
        if on_event is not None:
            on_event(
                MIGRATION_EVENT,
                {
                    "from_version": version - 1,
                    "to_version": version,
                    "name": migration.name,
                    # as_posix：事件流内容不得随平台摇摆（jsonl 是可移交的档案）
                    "backup": backup_rel_dir(migration).as_posix(),
                    "backed_up_files": backed_up,
                    **payload,
                },
            )
    return version


def _backup_touched(run_dir: Path, migration: FormatMigration) -> list[str]:
    """``touches`` 命中的现存文件拷进备份目录（相对路径保形）。出：备份清单。

    拷贝而非移动：备份面永远不该改变源件的存在性——迁移失败时盘面保持在
    「原样 + 有备份」状态，人工介入有完整的对照物。
    """
    backed_up: list[str] = []
    backup_root = run_dir / backup_rel_dir(migration)
    for pattern in migration.touches:
        for src in sorted(run_dir.glob(pattern)):
            if not src.is_file():
                continue
            rel = src.relative_to(run_dir)
            dst = backup_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            backed_up.append(str(rel).replace("\\", "/"))
    return backed_up


def _write_stamp(run_dir: Path, version: int, name: str) -> None:
    """落版本戳（迁移记账的「迁移后」半笔，家法 ②）。"""
    stamp_path = run_dir / _STAMP_REL
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(
        json.dumps(
            {
                "version": version,
                "name": name,
                "ts": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
