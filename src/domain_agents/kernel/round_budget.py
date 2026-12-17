"""Kernel 轮次验账：以 states/ 状态链为唯一真源（取代 .kernel-checkpoints 台账）。

外层契约（tuner/domains/registry.py 注册的 round_validator）：
    verify_usage(brief, run_root, claimed=None) -> 恰 6 键 round_usage 结构
进度面（tuner/round_budget.py::refresh_usage）：
    state(context) -> {allocation_id, assigned_rounds, completed_rounds,
                       attempts_started, active_attempt, turns_used}
轮次口径与状态机一致：defer_e2e 轮 + 紧随同轮 ready_for_verify 的 verify 轮。
"""

from __future__ import annotations

import time
from pathlib import Path

from domain_agents.common.round_budget import validate_usage

from .contracts import ContractError
from .state_machine.engine import Engine
from .turn_usage import read_turns

STATE_REF = "states/"
# 与 Engine 默认 e2e_reserve_s 一致：进入收尾窗口才允许申报 time_exhausted
RESERVE_SECONDS = 900.0


def _chain(workspace, brief):
    try:
        return Engine(Path(workspace), brief).load_chain()
    except ContractError as exc:
        raise ContractError(f"round accounting requires a valid state chain: {exc}") from exc


def _progress(workspace, brief):
    grant = (brief.get("process") or {}).get("round_budget") or {}
    ledger = _chain(workspace, brief).ledger
    return {"allocation_id": grant.get("allocation_id"),
            "assigned_rounds": grant.get("assigned_rounds"),
            "completed_rounds": ledger.completed_rounds,
            "attempts_started": ledger.attempts_started,
            "active_attempt": None,
            "turns_used": read_turns(workspace)}


def state(context):
    """进度投影：attempts_started 计局部失败回退次数，无活跃 operator 概念。"""
    return _progress(context.workspace, context.brief)


def usage(context, *, reason=None):
    grant = (context.brief.get("process") or {}).get("round_budget") or {}
    progress = state(context)
    base = {k: progress[k] for k in ("allocation_id", "assigned_rounds", "completed_rounds")}
    if grant.get("semantics") == "cap":
        return validate_usage({**base, "quota_status": "finished" if reason else "running",
                               "shortfall_reason": reason, "state_ref": STATE_REF})
    fulfilled = progress["completed_rounds"] == progress["assigned_rounds"]
    return validate_usage({**base, "quota_status": "fulfilled" if fulfilled else "unfulfilled",
                           "shortfall_reason": None if fulfilled else reason or "execution_failed",
                           "state_ref": STATE_REF})


def verify_usage(brief, run_root, claimed=None):
    """重放 states/ 状态链独立验账；返回值与 claimed 不符即被外层判伪。"""
    if claimed is not None and claimed["state_ref"] != STATE_REF:
        raise ContractError("unexpected Kernel round state reference")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if not (workspace / "states").is_dir():
        raise ContractError("missing state chain (states/)")
    reason = claimed["shortfall_reason"] if claimed else None
    if reason == "time_exhausted":
        control = (brief.get("process") or {}).get("budget_control") or {}
        deadline = control.get("deadline_epoch")
        if not isinstance(deadline, (int, float)) or deadline - time.time() > RESERVE_SECONDS:
            raise ContractError("time exhaustion differs from the original deadline")

    class _Context:  # 仅承载 usage() 需要的两个属性，避免装配完整 KernelContext
        def __init__(self):
            self.workspace = workspace
            self.brief = brief

    return usage(_Context(), reason=reason)
