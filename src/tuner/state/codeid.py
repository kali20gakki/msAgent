"""代码身份：记录**真正被执行的那份代码**是哪一份。

起因是真机上一次完整白跑的调起。现象是：`op.baseline` 被派了四次，而规划器里那段
"基准命令未提案就不派基线"的防护明明在位、就在构造点前五行、同一个 `if` 块内，全仓
也只有那一个构造点。查了三轮——先怀疑分支走错、再怀疑子状态不对、再拿任务参数的
键集当版本指纹——最后发现这些全是在回答错的问题。**仓库里有那段防护，跑着的那份
代码里没有。**（成因是非 editable 安装：代码被拷进了 site-packages，之后 `git pull`
只改工作树。）

从那次得到两条，这个模块把它们都代码化：

1. **"仓库有修复"是必要条件，不是充分条件。** 问"修了没有"要去问 import 进来的那份
   代码，不是问 git。故 :func:`compute` 哈希的是**安装位置**的文件，而不是任何
   版本控制信息——commit 在非 editable 安装下取不到，在脏工作树下还会说谎。
2. **失败计数要按代码版本分段。** `MAX_KIND_FAILURES` 想拦的是"再试多少次结果都
   一样"的确定性失败，而这句话只在代码没变时为真。代码换了，旧账就不该再算在新
   代码头上——那四次必然失败至今仍压在计数里，使修好之后的第一次真实失败立刻触发
   阻塞。:func:`observe` 在代码变化时记一个分界点，计数从那里重新起算。

**降级方向一律朝"多算"。** 哈希算不出来时返回固定哨兵（所有未知值彼此相等，于是
计数照常累积）；分界点读不到时按"全算"。反过来——每次都算出一个新身份——会使那道
护栏静默失效，而失效的护栏不报错，只是在某天让一个必然失败的任务无限重试下去。

**身份只在进程内算一次（:data:`_CACHE`），这一条是正确性而非性能。** 真机那次的
实际成因是安装晚于派发 43 分钟：协调器进程已经 import 了旧代码，安装才把新文件写
完，而进程一旦 import 完成，换文件对它无效。若每个 tick 都去哈希磁盘，算出来的就是
**新文件的身份**，而跑着的是**旧逻辑**——这个模块会亲手制造它要抓的那种错判。算一次
并缓存，取到的就是贴近 import 时刻的那份。

残余竞态关不住，得靠纪律：进程启动与安装重叠时（安装还在写文件），这里读到的是个
半新半旧的混合态，它与新旧两份都不相等，于是下一次 run 会多出一个分界点。无法在
进程内彻底消除——本代码库大量使用函数内 import，故进程启动时并非所有模块都已加载，
"只哈希已加载模块的字节码"会让身份随执行路径变化，那更糟。正确的闭合方式是外部
顺序约束：**装完 → 验完 → 才起进程，三步不交叠。**

**覆盖范围有限且必须说清**：只覆盖 ``msagent`` 包内的 ``.py``。skill 目录下的脚本
按路径调用、不随包安装，改它们不会改变这里的身份——这是故意的保守选择（宁可不该忘
的没忘，不可不该忘的忘了），但谁拿这个身份当"全部代码的指纹"就会判错。
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "UNKNOWN",
    "compute",
    "describe",
    "producer_matches_current",
    "rows_since",
    "observe",
    "reset_cache",
    "state_path",
]

# 算不出身份时的固定取值。**固定**是要害：随机或带时间戳的哨兵会让每次比较都判
# "代码变了"，从而把失败计数那道护栏变成无限重试。
UNKNOWN = "unknown"

# 身份记录在 run 目录里的位置。不进 SQLite——现有 run 的库里没有这一列，而给正在
# 跑的 run 加列是在验证期动表结构。
_REL_PATH = "state/code_id.json"

# 记录多少条历史。只为了让"这个 run 期间换过几次代码"可查；无界增长没有意义。
MAX_HISTORY = 50

# 进程内的身份缓存。见模块说明：这是正确性要求——身份要贴近 import 时刻，而不是
# 贴近当前 tick 时刻的磁盘状态。``None`` 表示尚未算过。
_CACHE: dict[str, Any] | None = None


def reset_cache() -> None:
    """清空进程内身份缓存。

    入：无。出：无。只给测试用——同一个进程里要验"代码变了"必须能重算，而生产
    路径上重算就是这个模块要防的那个错。
    """
    global _CACHE
    _CACHE = None


def state_path(run_dir: Path) -> Path:
    """入：``run_dir`` run 目录。出：身份记录文件路径。"""
    return Path(run_dir) / _REL_PATH


def compute() -> dict[str, Any]:
    """算出当前进程实际 import 的两份顶层包（``tuner``＋``domain_agents``）的
    身份（进程内只算一次）。

    入：无。出：``{"code_id", "package", "files", "bytes"}``；算不出时 ``code_id``
    为 :data:`UNKNOWN`。

    哈希的是**安装位置**的 ``.py`` 内容，故同一份代码重装多少次身份不变，而换了
    代码必变。相对路径一并入摘要——只哈希内容的话，挪动文件不改变身份。两个
    顶层包都必须进摘要：只哈希编排器会漏掉 agent 侧代码变更，换码续跑的
    code-boundary 就看漏半边。``package`` 报双包根的拼接串（审计面；单包定位
    另有各自的 ``__file__``）。

    结果缓存在进程内：首次调用应尽早发生（协调器构造时），此后即便磁盘上的文件被
    换掉，返回的仍是贴近 import 时刻的那份身份。理由见模块说明。
    """
    global _CACHE
    if _CACHE is None:
        _CACHE = _compute_uncached()
    return dict(_CACHE)


# 身份覆盖的两个顶层包：编排器与外部 agent/公共面。缺一漏半边 code-boundary。
_IDENTITY_PACKAGES = ("tuner", "domain_agents")


def _compute_uncached() -> dict[str, Any]:
    """入：无。出：现读磁盘算出的身份（不经缓存）。"""
    roots: list[Path] = []
    for name in _IDENTITY_PACKAGES:
        try:
            module = __import__(name)
            roots.append(Path(module.__file__).resolve().parent)
        except (ImportError, AttributeError, TypeError, OSError):
            continue
    if not roots:
        return {"code_id": UNKNOWN, "package": "", "files": 0, "bytes": 0}

    digest = hashlib.sha256()
    count = 0
    total = 0
    try:
        for root in roots:
            paths = sorted(
                path
                for path in root.rglob("*.py")
                if "__pycache__" not in path.parts and path.is_file()
            )
            for path in paths:
                data = path.read_bytes()
                digest.update(f"{root.name}/".encode("utf-8"))
                digest.update(path.relative_to(root).as_posix().encode("utf-8"))
                digest.update(b"\0")
                digest.update(data)
                digest.update(b"\0")
                count += 1
                total += len(data)
    except OSError:
        # 读不下来就别给一个半成品摘要——那会与完整摘要不相等，表现为"代码变了"
        return {"code_id": UNKNOWN, "package": "+".join(str(r) for r in roots), "files": 0, "bytes": 0}

    if not count:
        return {"code_id": UNKNOWN, "package": "+".join(str(r) for r in roots), "files": 0, "bytes": 0}
    return {
        "code_id": digest.hexdigest()[:16],
        "package": "+".join(str(r) for r in roots),
        "files": count,
        "bytes": total,
    }


def producer_matches_current(payload: dict[str, Any]) -> bool:
    """入：``payload`` 落盘产物内容（如 round-N.json）。出：其 producer 戳是否与
    当前进程代码身份**一致**（含三种"不拦"形态）。

    【第六刀消费面·单源】消费侧出处核：写侧（report.round_summary）落的是**写它
    那份代码**的身份（:func:`compute` 进程内缓存、贴近 import 时刻）；本函数算当前
    身份与之比对。判据只用"有戳且失配"——旧盘无戳（升级前落盘的轮）不核（115
    round-4 那类旧产物由 ④ 的 comparable 面拦，不由身份面拦），当前身份 UNKNOWN
    也不核（哈希不出身份时的降级方向是"多算/不拦"，见模块说明），producer 段
    非字典或戳非非空字符串同样不核（无戳不核）。

    语义自 decision.collect 的原地内联逐条照抄、行为等价；两张消费面——decision
    的 ``stale_producer_rounds``（DECIDE 面）与 predicates 冻结的
    ``round_json_current_producer``（EV-5 面）——自此同源。这正是第五案（一个
    产物两套新鲜度契约）的接线点：装机续行时旧戳轮摘要若从 EV 面直通 DECIDE 才
    被拦（resume24 的 BLOCKED_ROUND_ARTIFACT），两套契约各说各话；单源后 EV-5
    加严，失配轮在装配面就停下等重派刷新，不再漏到消费面兜底。
    """
    current = compute()["code_id"]
    if current == UNKNOWN:
        return True
    producer = payload.get("producer") if isinstance(payload, dict) else None
    stamp = producer.get("code_id") if isinstance(producer, dict) else None
    if not (isinstance(stamp, str) and stamp):
        return True
    return stamp == current


def observe(run_dir: Path, *, now: str) -> dict[str, Any]:
    """比对当前代码身份与该 run 上次记录的身份，变了就落一个分界点。

    入：``run_dir`` run 目录、``now`` 当前时刻（ISO，与任务表同一来源）。
    出：``{"code_id", "package", "files", "bytes", "since", "changed", "previous"}``；
    ``since`` 是失败计数的起算时刻，``changed`` 表示本次调用是否观察到代码变化。

    **记录文件不存在也算变化**，并同样落分界点。这不是图省事：文件缺失本身就是证据
    ——这个 run 之前是由还没有本模块的代码驱动的，故代码必定换过。老 run 拉到新代码
    后，此前那些由旧代码派出的失败因此被赦免一次；分界点之后的失败照常累积，三次
    即阻塞，所以最坏情况是多试三次，而不是无限重试。

    给一个全新的 run 设分界点无副作用——那时本来就没有历史失败可赦免。
    """
    current = compute()
    path = state_path(run_dir)
    previous: dict[str, Any] = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            previous = loaded
    except (OSError, json.JSONDecodeError):
        previous = {}

    prior_id = str(previous.get("code_id") or "")
    changed = prior_id != current["code_id"]

    if not changed:
        return {
            **current,
            "since": str(previous.get("since") or ""),
            "changed": False,
            "previous": prior_id,
        }

    # 身份算不出来时不设分界点：此时无从判断代码是否真的换了，而降级方向是多算。
    since = "" if current["code_id"] == UNKNOWN else now
    history = previous.get("history")
    history = list(history) if isinstance(history, list) else []
    history.append({"code_id": current["code_id"], "at": now, "previous": prior_id})
    record = {**current, "since": since, "history": history[-MAX_HISTORY:]}
    try:
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(path, record)
    except OSError:
        # 记不下来不该挡住这个 tick：下次再记，代价只是分界点晚一点生效
        pass
    return {**current, "since": since, "changed": True, "previous": prior_id}


def rows_since(
    rows: list[dict[str, Any]],
    since: str,
    *,
    keys: tuple[str, ...] = ("finished_at", "created_at"),
) -> list[dict[str, Any]]:
    """从带时刻的记录里筛出分界点之后的那些。

    入：``rows`` 记录（任务行或事件行）、``since`` 起算时刻（空串表示全算）、
    ``keys`` 按先后顺序尝试的时刻字段名。出：计入的那些行。

    ``keys`` 可配是因为它服务两种记录：任务行的时刻在 ``finished_at`` /
    ``created_at``，事件行在 ``ts``。两处要用同一条分界语义——**换了代码就不该再拿
    旧代码的账算在新代码头上**，这句话对"失败了几次"与"调起了几次"同样成立。

    时刻解析不了的行**计入**而不是跳过：解析失败说明这一行的时间信息不可信，而
    不可信的时候要选严的那一侧。
    """
    if not since:
        return list(rows)
    boundary = _parse(since)
    if boundary is None:
        return list(rows)
    kept: list[dict[str, Any]] = []
    for row in rows:
        raw = ""
        for key in keys:
            value = row.get(key)
            if value:
                raw = str(value)
                break
        stamp = _parse(raw)
        if stamp is None or stamp >= boundary:
            kept.append(row)
    return kept


def describe(info: dict[str, Any]) -> str:
    """入：:func:`compute` 或 :func:`observe` 的结果。出：给人看的多行文本。

    覆盖范围写在输出里——这个身份只管包内的 ``.py``，而看到一串哈希的人会默认它
    管全部代码。
    """
    lines = [
        f"code_id : {info.get('code_id') or UNKNOWN}",
        f"package : {info.get('package') or '未取到'}",
        f"覆盖    : {info.get('files') or 0} 个 .py、{info.get('bytes') or 0} 字节"
        "（只含包内 .py；skill 目录下的脚本不计入）",
    ]
    if info.get("code_id") == UNKNOWN:
        lines.append("⚠ 身份算不出来——此时失败计数按全部历史累积，不会被赦免")
    if "since" in info:
        lines.append(f"失败计数起算: {info.get('since') or '该 run 全部历史'}")
    if info.get("changed"):
        lines.append(f"本次观察到代码变化（上一份 {info.get('previous') or '无'}）")
    return "\n".join(lines)


def _parse(value: str) -> datetime | None:
    """入：``value`` ISO 时刻文本。出：:class:`datetime`；解析不了则为 None。"""
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
