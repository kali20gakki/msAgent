"""Build domain-contract result objects (v1.4); round accounting comes from states/.

状态机架构下本件只保留「组装一份合法 kernel_result 对象」这一件事：
正式正结果由 Agent 产出并经 deliver 校验器 + verify_domain_result 验收；
本件主要服务 host 侧兜底落账（launcher 的 max_turns 兜底）与负结果组装。
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from . import __version__
from .artifacts import identity_echo
from .context import KernelContext
from .contracts import ContractError

_STATUS_REASON = {"needs_input": "needs_input", "failed": "execution_failed",
                  "partial": "partial_delivery"}


def result_object(context: KernelContext, *, status: str, detail: str,
                  proposals: list[str], turns_used: int, runtime: str,
                  budget_exhausted: bool, iteration_log: str | None = None,
                  best_proposal_id: str | None = None,
                  shortfall_reason: str | None = None,
                  claimed_latency: dict | None = None,
                  claimed_throughput: dict | None = None) -> dict:
    if type(turns_used) is not int or turns_used < 0:
        raise ContractError("turns_used must be a known nonnegative integer, never a fabricated default")
    if not runtime.strip():
        raise ContractError("runtime must identify the actual caller")
    state = context.start()
    now = time.time()
    elapsed = now - state["started_epoch"]
    if elapsed < 0:
        raise ContractError("clock moved backwards")
    quota_fields = {}
    if context.brief["process"].get("round_budget") is not None:
        from .round_budget import usage
        cap = context.brief["process"]["round_budget"].get("semantics") == "cap"
        reason = (shortfall_reason or _STATUS_REASON.get(status)
                  or ("time_exhausted" if budget_exhausted and not cap else "candidates_exhausted"))
        quota_fields["round_usage"] = usage(context, reason=reason)
    return {"schema_version": "1.4" if quota_fields else "1.3", **quota_fields, "brief_id": context.brief["brief_id"],
            "status": status, "status_detail": detail, "identity_echo": identity_echo(context),
            "proposals": proposals, "iteration_log": iteration_log, "private_state": None,
            # claimed_latency 只在调用方给了才落键（缺席合法——支持库自己
            # 不测 E2E/延迟，测了的是绕过支持库自跑 pair 的代理；给它一个
            # 契约位置，免得它自造表外键把整卷拖进拒收）
            "claimed_summary": {"best_proposal_id": best_proposal_id,
                                "claimed_e2e_delta_pct": None, "claimed_vs": None, "best_round": None,
                                **({"claimed_latency": claimed_latency}
                                   if claimed_latency is not None else {}),
                                # 同理：吞吐的两个绝对读数（算出 delta 的原始数）
                                # 给个契约位，免得被塞进 claimed_vs 自由文本——
                                # 那里的数字机器读不出来
                                **({"claimed_throughput": claimed_throughput}
                                   if claimed_throughput is not None else {})},
            "provenance": {"agent": {"name": "kernel-agent", "version": __version__, "runtime": runtime},
                           "timing": {"started": state["started"],
                                      "ended": datetime.fromtimestamp(now, UTC).isoformat(),
                                      "wall_clock_s": int(elapsed), "turns_used": turns_used},
                           "budget_exhausted": budget_exhausted}}
