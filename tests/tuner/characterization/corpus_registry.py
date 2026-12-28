"""fixture 语料库登记表（事实源在 ``fixtures/README.md``，本模块是它的解析面）。

登记表为什么是 README 而不是代码：语料是**测试的事实源**，登记行让人在一处
看全「库里有谁的档、从哪来、哪天冻结、什么状态」；解析器只做四件事——

1. ``registered()``：README 表里的全部行（name/status 元组）；
2. ``present()``：盘上实际在库、且带 ``events/events.jsonl`` 的目录
   （缺事件流的目录是残件，不进语料）；
3. ``active_fixtures()``：参跑面＝登记 ``active``（**入仓常驻层**——随仓库
   分发、任何克隆缺席都红）∪ 登记 ``local``（**全保真 local-only 层**——
   GB 级真机冻结档，仅持档机器在场时参跑、缺席软跳）且在盘的语料；
4. 校验断言由消费方做：**active 必在盘**（登记了没拷进来＝语料缺口，测试当场
   红——「空语料绿跑」是 characterization 最大的自欺面）；**盘上必登记**
   （拷进来了没登记＝来路不明，同样红）。

表格式（Markdown，四列，任何一行缺列都不解析）：

    | name | provenance | frozen | status |
    | --- | --- | --- | --- |
    | run-a-27b-... | 1.95 run A 全弧 | 2026-11-11 | active |

``status``：``pending``＝已批准入库、拷贝在途（允许缺席）；``active``＝在库
跑测试（11-11 起语义收紧为**入仓常驻层**——缺席即红，只配蒸馏薄切面）；
``local``＝全保真 local-only 层（GB 级真机冻结档不入仓——2026-11-11 用户
直令「不允许推 GB 级测试用例文件」；持档机器在场即参跑、缺席软跳）。
其余值一律按非法处理（登记表拼错＝当场红，不静默跳过）。
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "CORPUS_DIR",
    "GOLDEN_DIR",
    "RegistryError",
    "active_fixtures",
    "parse_registry",
    "present_fixtures",
]

_HERE = Path(__file__).resolve().parent
CORPUS_DIR = _HERE / "fixtures"
GOLDEN_DIR = _HERE / "golden"

_README = CORPUS_DIR / "README.md"
_VALID_STATUS = ("pending", "active", "local")

# 登记表外的「非语料」文件允许出现在 fixtures/ 下（README 本身等）
_CORPUS_ALLOWED_FILES = {"README.md"}


class RegistryError(RuntimeError):
    """登记表本身不可解析 / 行非法——语料库的门禁问题，当场红。"""


def parse_registry() -> list[tuple[str, str]]:
    """出：全部登记行 ``[(name, status), ...]``（README 缺席＝未开库，空表）。

    行 ``| a | b | c | d |`` 取第 1、4 列；表头与 ``---`` 分隔行跳过；status
    不在合法集内抛 :class:`RegistryError`（拼错的登记行比缺行更危险——它会
    让「该跑的语料」静默消失）。
    """
    if not _README.is_file():
        return []
    rows: list[tuple[str, str]] = []
    for line in _README.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 4 or set(cells[0]) <= {"-", " ", ":"}:
            continue  # 分隔行（---）| 列数不对的行
        if cells == ["name", "provenance", "frozen", "status"]:
            continue  # 表头行
        name, _provenance, _frozen, status = cells
        if not name or status not in _VALID_STATUS:
            raise RegistryError(
                f"语料登记行非法（name={name!r} status={status!r}）："
                f"status 只认 {_VALID_STATUS}"
            )
        rows.append((name, status))
    return rows


def present_fixtures() -> dict[str, Path]:
    """出：盘上实际在库的语料 ``{name: 目录}``（带事件流才算；残件不算）。"""
    if not CORPUS_DIR.is_dir():
        return {}
    corpus: dict[str, Path] = {}
    for entry in sorted(CORPUS_DIR.iterdir()):
        if entry.name in _CORPUS_ALLOWED_FILES or not entry.is_dir():
            continue
        if (entry / "events" / "events.jsonl").is_file():
            corpus[entry.name] = entry
    return corpus


def active_fixtures() -> list[Path]:
    """出：参跑语料目录（测试参数化的唯一来源）＝入仓常驻层（``active``，
    缺席在一致性对账里红）∪ 全保真 local-only 层（``local``，在场即参跑、
    缺席软跳——两层都要求在盘）。"""
    present = present_fixtures()
    return [
        present[name]
        for name, status in parse_registry()
        if status in ("active", "local") and name in present
    ]


def assert_registry_consistent() -> None:
    """登记面与盘面对账（两个方向都查）。开库前置——所有语料消费方先调它。

    - 登记行 status 不合法 → :class:`RegistryError`（parse 面抛）；
    - ``active`` 不在盘 → 红（入仓常驻层缺席＝库缺口——它承诺随仓库分发，
      任何克隆都该有）；
    - ``local`` 不在盘 → 软跳（全保真层本来就不随仓走，缺席是常态非缺口）；
    - 盘上目录未登记 → 红（来路不明）。
    """
    registered = dict(parse_registry())
    present = present_fixtures()
    missing_active = sorted(
        name for name, status in registered.items() if status == "active" and name not in present
    )
    if missing_active:
        raise RegistryError(
            f"登记 active 的语料不在盘上：{missing_active}——「登记了没拷进来」"
            "或拷贝失败，语料缺口不许静默绿跑"
        )
    unregistered = sorted(set(present) - set(registered))
    if unregistered:
        raise RegistryError(
            f"盘上语料未登记：{unregistered}——fixtures/ 只收登记过的档，"
            "来路不明的数据不进 characterization"
        )
