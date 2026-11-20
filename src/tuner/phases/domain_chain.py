"""域链结构的装载面：顺序＋槽位间合法边随包分发为 YAML（仅服务"调整/开关
现有槽位"，不支持新增全新域类型）。

不预设谁是链首——``chain_order[0]`` 即链首（入口/出口点）；kernel 可排任意
位次、可缺省（缺省＝本部署不跑该槽位，链与边表同步收窄；Python 相位词表
仍是全集，缺省只收窄链成员、不删词汇）。

**本模块只产出槽位名图**（``quant``/``kernel``/``hyperparam`` 这
层词表），不碰相位名常量（``DOMAIN_KERNEL`` 等）——那层词表在
:mod:`tuner.phases.model`，本模块若反向导入会成环（model.py 要在
``TRANSITIONS`` 里拼入本模块的产出）。槽位名→相位名的翻译交回 model.py 自己
做（它已经有 ``DOMAIN_PHASE_NAMES``，不必在此另存一份）。

**装载期 fail-loud**：YAML 坏、``chain_order``/``transitions`` 不满足
forward-only 规则、或两者不一致，都在模块导入的当下报错——这是本仓一贯的
纪律（装载面坏了就该让进程起不来，不是等某条路径真被走到才炸）。
"""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "DOMAIN_CHAIN_ORDER",
    "DOMAIN_CHAIN_TRANSITIONS",
    "current_fingerprint",
    "parse_structure",
    "structure_fingerprint",
]

_RESOURCE_REL = "domain_chain.yaml"


def _resource_path() -> Path:
    """出：随包分发的 ``domain_chain.yaml`` 绝对路径。

    不开运行期覆盖口（CLI/环境变量）——这份文件描述的是状态机的图本身，
    改动须经代码评审随 commit 走，不是装机面可换的 profile（与
    ``domain_agents.kernel`` 的 ``agent-sdk.yaml`` 故意不同款）。
    """
    candidate = files("tuner.phases").joinpath(_RESOURCE_REL)
    if not candidate.is_file():
        raise RuntimeError(
            f"定位不到随包的 {_RESOURCE_REL}——包资源面异常（装机不完整），"
            "请核安装体"
        )
    return Path(str(candidate))


def _expected_transitions(order: tuple[str, ...]) -> dict[str, frozenset[str]]:
    """出：forward-only 规则现算出的「应然」边表（槽位名键，供校验用）。

    规则：链首（``order[0]``——位置性指认，不预设哪个槽位任链首）能到达
    全部槽位（含自己）；其余槽位只能到达排在自己之后的槽位，外加链首
    （reloop 回边）。
    """
    if not order:
        raise ValueError("chain_order 不能为空——空链＝无域相位")
    head, rest = order[0], order[1:]
    expected: dict[str, frozenset[str]] = {head: frozenset(order)}
    for index, slot in enumerate(rest):
        expected[slot] = frozenset((*rest[index + 1 :], head))
    return expected


def parse_structure(
    raw: Any, *, source: str
) -> tuple[tuple[str, ...], dict[str, frozenset[str]]]:
    """出：``(chain_order, transitions)``——纯函数，无 IO，供真实装载与测试
    共用。``source`` 只用于错误文案（真实装载传文件路径，测试传描述串）。

    结构校验＋一致性校验两道门全过才返回；任一门不过抛 :class:`RuntimeError`。
    """
    if not isinstance(raw, dict):
        raise RuntimeError(f"{source} 顶层须为映射，实际为 {type(raw).__name__}")

    order_raw = raw.get("chain_order")
    if (
        not isinstance(order_raw, list)
        or not order_raw
        or not all(isinstance(item, str) and item for item in order_raw)
    ):
        raise RuntimeError(f"{source} 的 chain_order 须为非空字符串列表")
    order = tuple(order_raw)
    if len(set(order)) != len(order):
        raise RuntimeError(f"{source} 的 chain_order 含重复槽位：{order!r}")

    transitions_raw: dict[str, Any] | None = raw.get("transitions")
    if not isinstance(transitions_raw, dict):
        raise RuntimeError(f"{source} 缺 transitions 或其类型不是映射")
    if set(transitions_raw) != set(order):
        raise RuntimeError(
            f"{source} 的 transitions 键集与 chain_order 不一致——"
            f"transitions 多出 {set(transitions_raw) - set(order)}、"
            f"缺 {set(order) - set(transitions_raw)}"
        )
    declared: dict[str, frozenset[str]] = {}
    for slot, targets_raw in transitions_raw.items():
        if not isinstance(targets_raw, list) or not all(
            isinstance(t, str) for t in targets_raw
        ):
            raise RuntimeError(f"{source} 的 transitions.{slot} 须为字符串列表")
        unknown = set(targets_raw) - set(order)
        if unknown:
            raise RuntimeError(
                f"{source} 的 transitions.{slot} 引用未在 chain_order 声明的槽位："
                f"{sorted(unknown)}"
            )
        declared[slot] = frozenset(targets_raw)

    expected = _expected_transitions(order)
    mismatched = {
        slot: (declared[slot], expected[slot])
        for slot in order
        if declared[slot] != expected[slot]
    }
    if mismatched:
        detail = "；".join(
            f"{slot}: 实际 {sorted(have)} ≠ 应为 {sorted(want)}"
            for slot, (have, want) in sorted(mismatched.items())
        )
        raise RuntimeError(
            f"{source} 的 transitions 与 chain_order 推出的 forward-only 规则不"
            f"一致（改了顺序没跟着改边，或边写错）：{detail}"
        )
    return order, expected


def _load() -> tuple[tuple[str, ...], dict[str, frozenset[str]]]:
    """出：``(chain_order, transitions)``——定位随包资源＋读取＋解析 YAML，
    结构/一致性校验交给 :func:`parse_structure`。"""
    path = _resource_path()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RuntimeError(f"{path} 不是合法 YAML：{exc}") from exc
    return parse_structure(raw, source=str(path))


DOMAIN_CHAIN_ORDER, DOMAIN_CHAIN_TRANSITIONS = _load()


def structure_fingerprint(
    order: tuple[str, ...] | list[str],
    transitions: dict[str, frozenset[str] | set[str] | list[str]],
) -> str:
    """入：``order`` 链序、``transitions`` 槽位边表。出：该链结构的指纹
    （sha256 前 16 位十六进制）。

    指纹认**结构**不认**字节**：注释、排版、键序的改动不动指纹，顺序/成员/
    边任一改动必动——续跑比对门（coordinator）要判的是"图变没变"，不是
    "文件动没动"。定形规则：``chain_order`` 保序原样、``transitions`` 的目标
    集排序列表后整体按键排序（frozenset/set 无序，直序列化会抖）。

    纯函数、无 IO（与 :func:`parse_structure` 同纪律），真实装载与测试
    共用。
    """
    canonical = {
        "chain_order": list(order),
        "transitions": {
            str(slot): sorted(str(target) for target in targets)
            for slot, targets in transitions.items()
        },
    }
    return hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def current_fingerprint() -> str:
    """出：当前装载出的域链结构指纹（续跑比对门的"当前"侧）。

    读模块级装载结果（:data:`DOMAIN_CHAIN_ORDER`/
    :data:`DOMAIN_CHAIN_TRANSITIONS`）而非重读文件——装载期校验已把盘上
    那份翻成合法结构，身份以进程装载的这份为准（与 codeid「身份贴近
    import 时刻」同纪律）；测试 monkeypatch 模块全局即等价于换了一份装载
    结果。
    """
    return structure_fingerprint(DOMAIN_CHAIN_ORDER, DOMAIN_CHAIN_TRANSITIONS)
