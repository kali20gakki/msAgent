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
   落在 ``tests/tuner/migration/``。
4. **拒新读，响亮**——盘面版本高于本构建：抛 :class:`NewerFormatError`，绝不
   静默降级解读（旧代码读新盘＝用旧眼光解释新事实，比拒绝危险得多）。戳损坏
   （非 JSON / 缺整数 ``version`` 键）同样响亮：:class:`FormatStampError`。

S0 建基架、**S3f 落首个真实迁移**（热点中性文件升 run 级共享位，开发计划
§S3f＋§4.2 迁移链版本表 v0）：FORMAT_VERSION 升 1。**S4a-5 落第二个**
（phase.json 单层→双层补键，1112 档 §7）：FORMAT_VERSION 升 2。**S4b-8 落
第三个**（phase.json 的 ATTRIBUTION 纪元词面 → 当前座位）：FORMAT_VERSION
升 3。此后新迁移照此登记（版本连续、家法四条不变）。
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from tuner.state.artifacts import atomic_write_json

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
FORMAT_VERSION = 3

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
# 同值——两处字面量由 tests/tuner/migration/ 的契约钉对账：迁移搬的正是 E′ 落的那个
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


# v1→2 触碰面与冻结词表（S4a-5）。词表是 **v1 纪元冻结字面量**，刻意不
# import phases.model 的活表：S4b 起内层词表要换名（E′/F..R），v1 戳的 run
# 永远按 v1 语义迁移——活表跟着新刀走会把这些 run 迁错。冻结表与 v1 纪元
# 活表的一致性由 tests/tuner/migration/ 的契约钉锁（与 hotspots NEUTRAL 同款纪律：
# state 层不 import phases，层次单向，靠钉测试锁一致性）。DOMAIN_HYPERPARAM
# 不在表内：它与本迁移同刀出生，v1 戳的盘面上不可能出现它。
_PHASE_JSON_REL = Path("state") / "phase.json"
_PHASE_LAYERS_V1: dict[str, tuple[str, str | None]] = {
    # PRELUDE 内层（五相）
    "INIT": ("PRELUDE", "INIT"),
    "PREFLIGHT": ("PRELUDE", "PREFLIGHT"),
    "BASELINE": ("PRELUDE", "BASELINE"),
    "PROFILE": ("PRELUDE", "PROFILE"),
    "ATTRIBUTION": ("PRELUDE", "ATTRIBUTION"),
    # KERNEL 内层（五相）
    "OPERATOR_TUNING": ("KERNEL", "OPERATOR_TUNING"),
    "REDEPLOY": ("KERNEL", "REDEPLOY"),
    "E2E_VALIDATE": ("KERNEL", "E2E_VALIDATE"),
    "DECIDE": ("KERNEL", "DECIDE"),
    "ROLLBACK": ("KERNEL", "ROLLBACK"),
    # 外层直驻（无内层）
    "DOMAIN_SERVING": ("DOMAIN_SERVING", None),
    "DOMAIN_QUANT": ("DOMAIN_QUANT", None),
    "CLOSE": ("CLOSE", None),
    "BLOCKED": ("BLOCKED", None),
}


def _key_history_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """给单条迁移历史注入双键（``to`` 侧分解）。

    出：``None``＝该条不动（``to`` 缺席或不在 v1 词表＝存档容忍，不熔断整个
    迁移；顶层游标才是控制面事实，历史条目是档案）；否则为带 ``outer``/
    ``inner`` 的**新**条目——原键全保留、双键落在 ``to_letter`` 后与
    advance 写侧同形。
    """
    if "outer" in entry:  # 幂等：已注入（断点续跑第二遍）不再动
        return None
    target = entry.get("to")
    layers = _PHASE_LAYERS_V1.get(target) if isinstance(target, str) else None
    if layers is None:
        return None
    keyed: dict[str, Any] = {}
    injected = False
    for key, value in entry.items():
        keyed[key] = value
        if key == "to_letter":
            keyed["outer"] = layers[0]
            keyed["inner"] = layers[1]
            injected = True
    if not injected:  # 条目无 to_letter（更老的面）：双键落条目尾
        keyed["outer"] = layers[0]
        keyed["inner"] = layers[1]
    return keyed


def _migrate_phase_dual_layer(run_dir: Path) -> dict[str, Any]:
    """v1→2 变换（S4a-5，1112 档 §7）：``state/phase.json`` 单层→双层补键。

    顶层 ``phase`` 全名旁补 ``outer``/``inner``（**迁入相位的分层分解**——与
    写侧 :meth:`PhaseState.to_dict` 同款双键、旧键全保留，读方旧代码照用）；
    ``history`` 逐条按 ``to`` 侧补同款双键。

    失败面响亮（家法 ④ 同族）：phase.json 非法 JSON／非对象／顶层 ``phase``
    缺席或不在 v1 词表 → :class:`FormatStampError`——戳不前进、原件完好
    （备份在 transform 之前已按 ``touches`` 先备后改）。``phase.json`` 缺席
    ＝合法输入（首持久化前崩掉的 run）：只落戳不动件。history 条目 ``to``
    缺席或表外＝存档容忍：该条不注入、计入 ``history_unkeyed``。
    """
    path = run_dir / _PHASE_JSON_REL
    if not path.is_file():
        return {"phase_json": False}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FormatStampError(f"phase.json 不可读：{path}（{exc}）") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FormatStampError(f"phase.json 非 JSON：{path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise FormatStampError(
            f"phase.json 非对象：{path}（实际为 {type(data).__name__}）"
        )

    if "outer" in data:
        # 幂等守卫：顶层已带双键（上一遍改完、戳没来得及落的断点续跑）
        # ——零动作，不覆盖任何在场键。
        return {"phase_json": True, "already_dual": True}

    phase = data.get("phase")
    layers = _PHASE_LAYERS_V1.get(phase) if isinstance(phase, str) else None
    if layers is None:
        raise FormatStampError(
            f"phase.json 顶层 phase 不在 v1 词表：{path}（当前值 {phase!r}）"
        )

    # 顶层补双键：phase/outer/inner 打头、余键原序保留——与写侧 to_dict 的
    # 键序同形（fixture 差分可逐字节对照）。
    keyed_top: dict[str, Any] = {
        "phase": phase,
        "outer": layers[0],
        "inner": layers[1],
    }
    keyed_top.update(
        {key: value for key, value in data.items() if key not in keyed_top}
    )

    history = data.get("history")
    if isinstance(history, list):
        keyed_history: list[Any] = []
        keyed_n = unkeyed_n = 0
        for entry in history:
            replacement = (
                _key_history_entry(entry) if isinstance(entry, dict) else None
            )
            if replacement is not None:
                keyed_history.append(replacement)
                keyed_n += 1
            else:
                keyed_history.append(entry)
                if isinstance(entry, dict) and "outer" in entry:
                    keyed_n += 1  # 已注入（幂等二遍）计 keyed
                else:
                    unkeyed_n += 1
        keyed_top["history"] = keyed_history
    else:
        keyed_n = unkeyed_n = 0  # history 缺席/异形：不为本迁移添键

    atomic_write_json(path, keyed_top)
    return {
        "phase_json": True,
        "already_dual": False,
        "phase": phase,
        "outer": layers[0],
        "history_entries": len(history) if isinstance(history, list) else 0,
        "history_keyed": keyed_n,
        "history_unkeyed": unkeyed_n,
    }


# v2→3 触碰面与冻结词表（S4b-8）：ATTRIBUTION 纪元词面 → 当前座位。旧
# ATTRIBUTION 相位整体退役：其**判定座位**（等热点产物/判读选型）＝G_PLAN；
# 两条宏边的**目标**按边换——OPERATOR_TUNING→ATTRIBUTION（换候选）＝F_DISTILL、
# PROFILE→ATTRIBUTION（归因入口）＝E_PRIME_REPROFILE；域 reloop 边
# （DOMAIN_*→PROFILE）＝E_PRIME_REPROFILE。词表是 v2 纪元冻结字面量（与
# _PHASE_LAYERS_V1 同款纪律：state 层不 import phases，靠 tests/tuner/migration/
# 的契约钉锁与活表一致）。
_REKEY_WORD = {"ATTRIBUTION": "G_PLAN"}
_REKEY_EDGE = {
    ("OPERATOR_TUNING", "ATTRIBUTION"): "F_DISTILL",
    ("PROFILE", "ATTRIBUTION"): "E_PRIME_REPROFILE",
    ("DECIDE", "PROFILE"): "E_PRIME_REPROFILE",
    ("DOMAIN_SERVING", "PROFILE"): "E_PRIME_REPROFILE",
    ("DOMAIN_QUANT", "PROFILE"): "E_PRIME_REPROFILE",
}
# 新词的双层分解（outer, inner）与字母简写——迁移写侧与 to_dict 同形
_REKEY_LAYERS = {
    "G_PLAN": ("KERNEL", "G_PLAN"),
    "F_DISTILL": ("KERNEL", "F_DISTILL"),
    "E_PRIME_REPROFILE": ("KERNEL", "E_PRIME_REPROFILE"),
}
_REKEY_LETTER = {
    "G_PLAN": "G",
    "F_DISTILL": "F",
    "E_PRIME_REPROFILE": "E′",
}
# v2 戳盘面顶层 phase 的合法词集＝v1 全词表 ∪ 换词目标（新代码直写的新 run
# 不会停在 v2 戳，但防御面完整）
_V2_PHASE_VOCAB = frozenset(_PHASE_LAYERS_V1) | frozenset(_REKEY_LAYERS)


def _rekey_edge(frm: Any, to: Any) -> tuple[Any, Any]:
    """出：换词后的 ``(from, to)``。to 侧先查边表（宏边目标），未命中再按
    词表（座位换名）；from 侧按词表。当前词面不命中任何表、原样返回。"""
    target = _REKEY_EDGE.get((frm, to))
    if target is None:
        target = _REKEY_WORD.get(to, to)
    return (_REKEY_WORD.get(frm, frm), target)


def _migrate_phase_word_rekey(run_dir: Path) -> dict[str, Any]:
    """v2→3 变换（S4b-8）：``state/phase.json`` 的 ATTRIBUTION 纪元词面 →
    当前座位。

    顶层 ``phase``：ATTRIBUTION（判定座位）→ G_PLAN，``outer``/``inner``
    双键按新词的分层分解同步重写；history 逐条按边翻译 ``from``/``to``，
    被翻译一侧的 ``from_letter``/``to_letter`` 简写与 ``to`` 侧双键同步重写
    （与写侧 to_dict 同形）。旧键全保留。

    失败面响亮（家法 ④ 同族）：phase.json 非法 JSON／非对象 →
    :class:`FormatStampError`——戳不前进、原件完好。``phase.json`` 缺席＝
    合法输入（只落戳）。旧词不在场＝零动作零写（幂等：断点续跑第二遍、
    新代码直写的新 run 重开，都不改一个字节）。
    """
    path = run_dir / _PHASE_JSON_REL
    if not path.is_file():
        return {"phase_json": False}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FormatStampError(f"phase.json 不可读：{path}（{exc}）") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FormatStampError(f"phase.json 非 JSON：{path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise FormatStampError(
            f"phase.json 非对象：{path}（实际为 {type(data).__name__}）"
        )
    phase = data.get("phase")
    if not isinstance(phase, str) or phase not in _V2_PHASE_VOCAB:
        raise FormatStampError(
            f"phase.json 顶层 phase 不在 v2 词表：{path}（当前值 {phase!r}）"
        )

    rekeyed_phase = False
    new_phase = _REKEY_WORD.get(data.get("phase"))
    if new_phase is not None:
        data["phase"] = new_phase
        data["outer"], data["inner"] = _REKEY_LAYERS[new_phase]
        rekeyed_phase = True

    history_rekeyed = 0
    history = data.get("history")
    if isinstance(history, list):
        for entry in history:
            if not isinstance(entry, dict):
                continue
            frm, to = entry.get("from"), entry.get("to")
            new_frm, new_to = _rekey_edge(frm, to)
            if new_frm == frm and new_to == to:
                continue
            entry["from"] = new_frm
            entry["to"] = new_to
            if "from_letter" in entry and new_frm in _REKEY_LETTER:
                entry["from_letter"] = _REKEY_LETTER[new_frm]
            if "to_letter" in entry and new_to in _REKEY_LETTER:
                entry["to_letter"] = _REKEY_LETTER[new_to]
            layers = _REKEY_LAYERS.get(new_to)
            if layers is not None and "outer" in entry:
                entry["outer"], entry["inner"] = layers
            history_rekeyed += 1

    if not rekeyed_phase and not history_rekeyed:
        return {"phase_json": True, "rekeyed": False}
    atomic_write_json(path, data)
    return {
        "phase_json": True,
        "rekeyed": True,
        "phase": new_phase if rekeyed_phase else data.get("phase"),
        "history_rekeyed": history_rekeyed,
    }


# 迁移链（S0 空链 → S3f 首行 → S4a-5 第二行 → S4b-8 第三行）。此后新迁移
# 在尾追加登记，版本连续：
#   MIGRATIONS = (
#       FormatMigration(version=0, ..., transform=_migrate_hotspots_shared),
#       FormatMigration(version=1, ..., transform=_migrate_phase_dual_layer),
#       FormatMigration(version=2, ..., transform=_migrate_phase_word_rekey),
#       FormatMigration(version=3, name="<下一刀>", touches=(...), transform=...),
#   )
#   并 FORMAT_VERSION 升 4。
MIGRATIONS: tuple[FormatMigration, ...] = (
    FormatMigration(
        version=0,
        name="hotspots-shared-location",
        touches=(_LEGACY_NEUTRAL_GLOB,),
        transform=_migrate_hotspots_shared,
    ),
    FormatMigration(
        version=1,
        name="phase-dual-layer",
        touches=("state/phase.json",),
        transform=_migrate_phase_dual_layer,
    ),
    FormatMigration(
        version=2,
        name="phase-word-rekey",
        touches=("state/phase.json",),
        transform=_migrate_phase_word_rekey,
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
