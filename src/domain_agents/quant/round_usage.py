"""quant 域的业务轮申报：``round_budget/v1`` 的域侧适配器。

**一轮是什么**：一次量化 + 一次评测（一次策略迭代）。判据与 ``iteration_log.json``
同源——``work/round_<N>/eval_result.json`` 存在且没有 ``state_failure``，这一轮才算跑完；
只量化没评测、或评测被截断的轮不计入。

**为什么是脚本**：轮账是确定性的（数目录、读状态字段），不该交给 LLM 自报。
交卷时 :func:`derive` 生成 ``result.round_usage``；收卷时脊柱按登记表
``round_validator = domain_agents.quant.round_usage:verify_usage`` 调 :func:`verify_usage` 做交叉核验。
本模块只读工作区：不写盘、不起进程、不改任何产物。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

STATE_REF = "work/iteration_log.json"
"""``round_usage.state_ref``：轮账指针（mapping 交卷时写的同一份文件）。"""

UNIT = "quant_strategy_iteration/v1"
"""``round_unit``：业务轮单位——一次量化 + 一次评测。"""

_ROUND_DIR_RE = re.compile(r"round_(\d+)$")
_SHORTFALL_REASONS = (
    "time_exhausted",
    "candidates_exhausted",
    "needs_input",
    "execution_failed",
)

_TERMINAL_STATUSES = frozenset({"completed", "partial", "exhausted", "failed", "needs_input"})
"""交卷终局状态——它们都表示"本调用结束"，配额账按 finished 报（见 derive）。"""


def _load(path: Path) -> dict[str, Any]:
    """出：JSON 对象（读不出或不是对象→空字典）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _rounds(workspace: Path) -> list[dict[str, Any]]:
    """出：``work/round_<N>/`` 各轮（轮号、评测读数、该轮账本），按轮号升序。"""
    work = Path(workspace) / "work"
    rounds: list[dict[str, Any]] = []
    if not work.is_dir():
        return rounds
    for directory in work.iterdir():
        match = _ROUND_DIR_RE.match(directory.name)
        if match is None or not directory.is_dir():
            continue
        rounds.append(
            {
                "round": int(match.group(1)),
                "eval": _load(directory / "eval_result.json"),
                "manifest": _load(directory / "quant_manifest.json"),
            }
        )
    rounds.sort(key=lambda item: int(item["round"]))
    return rounds


def _measured(item: dict[str, Any]) -> bool:
    """出：这一轮是否「量化 + 评测」都跑完（与 iteration_log 同一判据）。"""
    evaluation = item["eval"]
    return bool(evaluation) and evaluation.get("state_failure") is None


def measured_rounds(workspace: Path | str) -> int:
    """出：跑完的业务轮数（有评测读数且没有 ``state_failure``）。"""
    return sum(1 for item in _rounds(Path(workspace)) if _measured(item))


def allocation(brief: dict[str, Any]) -> dict[str, Any] | None:
    """出：本 brief 的业务轮授权（``process.round_budget``）；不带＝不参与轮预算。"""
    grant = (brief.get("process") or {}).get("round_budget")
    return grant if isinstance(grant, dict) else None


def workspace_of(brief: dict[str, Any], run_root: Path | str | None = None) -> Path:
    """出：brief 指的工作区（相对路径按 ``run_root`` 解）。"""
    raw = str((brief.get("process") or {}).get("workspace_dir") or ".")
    path = Path(raw)
    if not path.is_absolute() and run_root is not None:
        path = Path(run_root) / path
    return path


def derive(
    brief: dict[str, Any],
    workspace: Path | str,
    status: str,
    *,
    exploration_complete: bool | None = None,
) -> dict[str, Any] | None:
    """出：交卷用的 ``round_usage``；brief 没带业务轮授权时为 ``None``。

    入：``status`` 是这次要交的 result 状态，``exploration_complete`` 取该轮账本的同名字段
    ——两者只用来解释「没跑满」，配额本身只认盘上产物。
    """
    grant = allocation(brief)
    if grant is None:
        return None
    rounds = _rounds(Path(workspace))
    # 不设预算（YAML 里 round_budget 空值/null）时 allocation 的 assigned_rounds
    # 是 None＝不限额：此时 completed 取实测轮数，不能再 int(None)（真机 11-26
    # 首跑就死在 TypeError: int() argument ... not 'NoneType'）。
    assigned_raw = grant.get("assigned_rounds")
    unlimited = assigned_raw is None
    assigned = None if unlimited else int(assigned_raw)
    measured = sum(1 for item in rounds if _measured(item))
    completed = measured if unlimited else min(measured, assigned)
    # v2 预算把每个分配都标成 cap：交卷即"这一调用结束"，所以终局状态报
    # finished + 停止理由（即使跑满了配额），只有还在跑才报 running。老口径的
    # fulfilled/unfulfilled 会让脊柱的 cap 校验判"最终结果缺停止理由"。
    if status in _TERMINAL_STATUSES:
        return {
            "allocation_id": str(grant["allocation_id"]),
            "assigned_rounds": assigned,
            "completed_rounds": completed,
            "quota_status": "finished",
            "shortfall_reason": _shortfall(
                status, exploration_complete,
                truncated=any(not _measured(item) for item in rounds),
            ),
            "state_ref": STATE_REF,
        }
    return {
        "allocation_id": str(grant["allocation_id"]),
        "assigned_rounds": assigned,
        "completed_rounds": completed,
        "quota_status": "running",
        "shortfall_reason": None,
        "state_ref": STATE_REF,
    }


def _shortfall(status: str, exploration_complete: bool | None, *, truncated: bool) -> str:
    """出：没跑满时怎么解释——必须与盘上证据和 result ``status`` 同时自洽。

    ``truncated`` 为真＝某一轮被截断（评测没跑完），那是时间到点；否则是流自己收了手，
    按候选耗尽记。两条都不许与 result 状态打架（脊柱侧硬对账）。
    """
    if status == "needs_input":
        return "needs_input"
    if status == "failed":
        return "execution_failed"
    if status == "exhausted" or exploration_complete is False:
        return "candidates_exhausted"
    if truncated:
        return "time_exhausted"
    return "candidates_exhausted"


def verify_usage(
    brief: dict[str, Any],
    run_root: Path | str,
    claimed: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """脊柱侧核验：按盘上产物重算轮数，并核 ``claimed`` 的短欠理由有无凭据。

    入：``brief``、``run_root``（run 根，工作区相对路径的基准）、``claimed``
    （交卷值；刷新路径传 ``None``，此时只报进度、不下结论）。
    出：核过的 ``round_usage``；无授权时为 ``None``。
    """
    grant = allocation(brief)
    if grant is None:
        if claimed is not None:
            raise ValueError("quant: round_usage without a frozen allocation")
        return None
    assigned_raw = grant.get("assigned_rounds")
    unlimited = assigned_raw is None
    assigned = None if unlimited else int(assigned_raw)
    workspace = workspace_of(brief, run_root)
    measured = measured_rounds(workspace)
    completed = measured if unlimited else min(measured, assigned)
    if claimed is None:
        fulfilled = (not unlimited) and completed == assigned
        return {
            "allocation_id": str(grant["allocation_id"]),
            "assigned_rounds": assigned,
            "completed_rounds": completed,
            # 不限额没有"跑满"概念：刷新面按 running 报，终局由角色交卷时收口
            "quota_status": "running" if unlimited else ("fulfilled" if fulfilled else "unfulfilled"),
            "shortfall_reason": None if (unlimited or fulfilled) else "execution_failed",
            "state_ref": STATE_REF,
        }
    if not isinstance(claimed, dict):
        raise ValueError("quant: round_usage must be an object")
    if claimed.get("state_ref") != STATE_REF:
        raise ValueError("unexpected quant round state reference")
    if str(claimed.get("allocation_id")) != str(grant["allocation_id"]):
        raise ValueError("result allocation mismatch")
    if claimed.get("assigned_rounds") != assigned:
        raise ValueError("result assigned_rounds mismatch")
    if claimed.get("completed_rounds") != completed:
        raise ValueError(
            f"claimed {claimed.get('completed_rounds')} rounds but only {completed} are measured"
        )
    reason = claimed.get("shortfall_reason")
    if unlimited:
        # 不限额：不存在"跑满/跑不满"，理由可空；给了就要有盘上凭据。
        if reason is not None:
            if reason not in _SHORTFALL_REASONS:
                raise ValueError("invalid quant shortfall reason")
            _check_evidence(reason, Path(workspace))
    elif completed == assigned:
        # v2 cap 语义：跑满配额也会以 finished + 停止理由交卷（这次调用结束了），
        # 只有老口径 fulfilled 才禁止带理由。给出理由时仍要有盘上凭据。
        if reason is not None:
            if claimed.get("quota_status") == "fulfilled":
                raise ValueError("fulfilled allocation cannot report a shortfall")
            if reason not in _SHORTFALL_REASONS:
                raise ValueError("invalid quant shortfall reason")
            _check_evidence(reason, Path(workspace))
    else:
        if reason not in _SHORTFALL_REASONS:
            raise ValueError("invalid quant shortfall reason")
        _check_evidence(reason, Path(workspace))
    return dict(claimed)


def _check_evidence(reason: str, workspace: Path) -> None:
    """核短欠理由的盘上凭据（与 kernel 同一律：理由要有证据，不能随口报）。"""
    rounds = _rounds(workspace)
    truncated = any(not _measured(item) for item in rounds)
    quantified = any(
        str(item["manifest"].get("quantized_path") or "").strip() for item in rounds
    )
    if reason == "needs_input":
        if rounds and not truncated:
            raise ValueError("needs_input but every round already ran to completion")
        return
    if reason == "execution_failed":
        if rounds and quantified and not truncated:
            raise ValueError("execution_failed but every round has a quantized candidate")
        return
    if reason == "time_exhausted":
        if rounds and not truncated:
            raise ValueError("time_exhausted but every round has a complete measurement")
        return
    # candidates_exhausted：被截断却报「候选耗尽」是两回事——那是时间到点。
    final = rounds[-1]["manifest"] if rounds else {}
    if truncated and final.get("exploration_complete") is not False:
        raise ValueError("candidates_exhausted without an exhausted exploration record")
