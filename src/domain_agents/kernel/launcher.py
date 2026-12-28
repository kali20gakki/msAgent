"""Standalone SDK invocation on the declarative state machine; never registered with the old Coordinator.

薄编排（设计文档 §8）：``state resume`` 恢复/初始化状态链并编译 Resume Digest
→ 单次拉起 SDK（Agent 自主驱动 status/check/next/abort 走完状态机）
→ 未达终态（deliver/aborted committed）即报错提示 ``--resume`` 重入
→ cleanup + 独立 review。所有业务裁决由 state_machine 校验器承担，本件不替
Agent 做任何 keep/rollback/stop 判断。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from .context import KernelContext, digest
from .contracts import ContractError, atomic_json, read_json
from .lifecycle import DELIVERY_RECEIPT, REPORT_NAME, SDKInvocationError
from .state_machine.engine import Engine
from .state_machine.spec import TERMINAL
from .turn_usage import read_turns, record_turns


FINALIZATION_CHECKPOINT = "workflow/launcher-finalization.json"


def _attempt_id(context):
    path = context.workspace / REPORT_NAME
    if path.is_file():
        report = read_json(path)
        if report.get("pid") == os.getpid() and report.get("state") == "running":
            return report.get("attempt_id")
    return None


async def invoke_kernel(*, brief_path, run_root, config_path, run_dir, cleanup=None, review=None, sdk=None,
                        resume=False):
    """Keep progress observation outside the invocation's business contract."""
    from .progress import execution_progress

    context = KernelContext.load(brief_path, run_root)
    async with execution_progress(context, _attempt_id(context)) as progress:
        return await _invoke_kernel(context=context, brief_path=brief_path, config_path=config_path,
                                    run_dir=run_dir, cleanup=cleanup, review=review, sdk=sdk,
                                    resume=resume, progress_store=progress)


async def _cleanup_after_sdk(context, cleanup, progress_store, sdk=None):
    """Only housekeeping is best effort. Keep SDK, review and install errors distinct."""
    import logging
    from .progress import finalizing

    try:
        with finalizing(progress_store, cleanup is not None):
            try:
                if cleanup is not None:
                    await cleanup(context)
            finally:
                if sdk is not None:
                    await sdk.aclose()
    except Exception as exc:
        logging.getLogger(__name__).warning("Kernel 清理未确认，保留现场并继续交付：%s", exc)


async def _invoke_kernel(*, context, brief_path, config_path, run_dir, cleanup=None, review=None, sdk=None,
                         resume=False, progress_store):
    """Resume the state chain, run the role once, then enforce the terminal gate.

    A leased caller supplies an async cleanup(context) that stops and waits for
    resources it owns. No host/port/process guessing is performed by this library.
    """
    if context.brief["resource_grant"] is not None and cleanup is None:
        raise ContractError("leased standalone invocation requires a resource cleanup callback")
    checkpoint_path = context.writable(context.evidence / FINALIZATION_CHECKPOINT)
    if resume and checkpoint_path.is_file() and not (context.evidence / DELIVERY_RECEIPT).exists():
        return await _resume_finalization(context, checkpoint_path, cleanup, review, progress_store)
    frozen = json.dumps(context.brief, ensure_ascii=False, allow_nan=False)
    owned = sdk is None
    try:
        from .config import load_config

        kernel_config = {k: v for k, v in load_config(context).items() if k != "brief"}
        atomic_json(context.writable(context.evidence / "workflow/effective-kernel-config.json"),
                    kernel_config)
        used_turns = read_turns(context.workspace)
        cooperative = context.brief["process"].get("budget_control") is not None
        budget = context.brief["process"].get("budget") or {}
        max_turns = budget.get("max_turns")
        if cooperative or max_turns is None:
            maximum = None
        else:
            maximum = max_turns - used_turns
            if maximum <= 0:
                raise ContractError("shared Kernel turn budget exhausted")
        resume_digest = Engine(context.workspace, context.brief).resume()["digest"]
        prompt = (
            f"冻结输入文件：{brief_path}\nrun_root：{context.run_root}\n"
            f"支持命令的 Python 解释器：{sys.executable}\n"
            f"Kernel 有效配置：{json.dumps(kernel_config['options'], ensure_ascii=False)}\n"
            f"状态机 Resume Digest：{json.dumps(resume_digest, ensure_ascii=False)}\n"
            + ("本次为宿主续跑调用；凭 states/ 状态链接续，不要假设推理服务仍在线。\n" if resume else "")
            + ("状态链已达终态，请确认已有交付并结束本次 SDK 会话，不再启动寻优或改写交付。\n"
               if resume_digest["situation"] == "terminal" else "")
            + frozen
        )
        if sdk is None:
            from domain_agents.common.agent_sdk import AgentSDK
            # max_depth=1：装配注册的原生子代理（profile-agent）；max_calls=32：
            # 根调用与每次原生 spawn 各扣一次，须给子代理留预算（真机实锤）。
            sdk = AgentSDK(config_path=config_path, max_depth=1, max_calls=32)
        remaining_s = context.remaining()
        kwargs = {"prompt": prompt, "workspace": context.workspace, "run_dir": run_dir,
                  "run_id": context.brief["run_id"],
                  "timeout_sec": None if cooperative or not math.isfinite(remaining_s) else remaining_s,
                  "max_turns": maximum, "result_path": context.result_path}
        if cooperative:
            kwargs["cooperative_budget"] = True
        result = await sdk.run_role("kernel", **kwargs)
        if read_json(brief_path) != context.brief:
            raise ContractError("frozen brief was changed during invocation")
    finally:
        await _cleanup_after_sdk(context, cleanup, progress_store, sdk if owned else None)
    turns = result.usage.get("num_turns") if isinstance(result.usage, dict) else None
    valid_turns = type(turns) is int and turns >= 0
    if result.status != "completed":
        if (
            result.error
            and result.error.get("code") == "error_max_turns"
            and not context.result_path.exists()
        ):
            # SDK 硬截断在 Agent 落卷之前——不落账会被 collect 当进程崩溃（B29
            # 真机实锤）。host 侧兜底走契约已有的 exhausted 出口。
            from .delivery import result_object
            max_turns_value = (context.brief["process"].get("budget") or {}).get("max_turns")
            if valid_turns:
                turns_used = used_turns + turns
            elif maximum is not None:
                turns_used = used_turns + maximum
            else:
                turns_used = used_turns
            record_turns(context.workspace, turns_used)
            exhausted = result_object(
                context, status="failed" if context.brief["process"].get("round_budget") else "exhausted",
                detail=f"轮数耗尽（max_turns={max_turns_value}）前未交付任何结构化结果——host 侧兜底落账",
                proposals=[], turns_used=turns_used, runtime="launcher:max_turns_exhausted",
                budget_exhausted=True,
            )
            atomic_json(context.writable(context.result_path), exhausted)
            atomic_json(context.evidence / "invocation_receipt.json", {
                "attempt_id": _attempt_id(context), "domain_status": exhausted["status"],
                "invocation_id": result.invocation_id, "turns_used": turns_used,
                "sdk_status": result.status, "independent_review": None,
                "framework_accepted": False,
            })
            return result
        if valid_turns:
            record_turns(context.workspace, used_turns + turns)
        raise SDKInvocationError(result.status, result.error)
    if not valid_turns:
        # Same conservative fallback as the interrupted SDK path. Never
        # replenish an allocated window because telemetry was absent.
        print(f"kernel delivery warning: invalid SDK num_turns={turns!r}", file=sys.stderr)
        turns = maximum if maximum is not None else 0
    total_turns = used_turns + turns
    if not cooperative and max_turns is not None and total_turns > max_turns:
        print("kernel delivery warning: runtime exceeded the turn budget", file=sys.stderr)
    try:
        tip, result_data = _terminal_delivery(context)
    except ContractError:
        record_turns(context.workspace, total_turns)
        raise
    # Persist successful SDK completion before the fallible review/install phase.
    # The turn ledger can be replayed if an interruption occurs between writes.
    atomic_json(checkpoint_path, {
        "brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
        "result_sha256": digest(result_data), "sdk_status": result.status,
        "turns_before": used_turns, "turns_used": total_turns,
        "invocation_id": result.invocation_id, "usage": result.usage,
        "trace_dir": str(getattr(result, "trace_dir", context.evidence)),
        "backend_session_id": getattr(result, "backend_session_id", None),
    })
    record_turns(context.workspace, total_turns)
    await _finish_delivery(context, result_data, total_turns, result.status, review)
    return result


def _terminal_delivery(context):
    """Read the validated terminal state and its domain result."""
    engine = Engine(context.workspace, context.brief)
    chain = engine.load_chain()
    tip = chain.committed_tip
    if tip is None or tip.state not in TERMINAL:
        detail = ""
        if chain.draft is not None:
            check = engine.check()
            if not check["errors"]:
                detail = f"；draft states/{chain.draft.name} 已可提交"
            else:
                shown = "; ".join(f"{e['field']}: {e['location']}" for e in check["errors"][:5])
                detail = f"；draft states/{chain.draft.name} 校验未过: {shown}"
        raise ContractError(
            f"SDK 调用结束但状态机未达终态（committed tip={tip.name if tip else None}）"
            f"——以 --resume 重入续跑{detail}")
    result_data = read_json(context.writable(
        context.workspace / tip.data["results"]["kernel_result_ref"]))
    return tip, result_data


async def _resume_finalization(context, checkpoint_path, cleanup, review, progress_store):
    """Retry only host-side finalization of the same successful SDK invocation."""
    from domain_agents.common.agent_sdk.models import AgentResult

    checkpoint = read_json(checkpoint_path)
    tip, result_data = _terminal_delivery(context)
    expected = {"brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
                "result_sha256": digest(result_data), "sdk_status": "completed"}
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ContractError("Kernel finalization checkpoint differs from the frozen delivery")
    before, total = checkpoint.get("turns_before"), checkpoint.get("turns_used")
    usage = checkpoint.get("usage")
    if type(before) is not int or type(total) is not int or not 0 <= before <= total:
        print("kernel delivery warning: invalid turn totals, retaining ledger", file=sys.stderr)
        total = read_turns(context.workspace)
    else:
        turns = usage.get("num_turns") if isinstance(usage, dict) else None
        if turns != total - before:
            print("kernel delivery warning: SDK usage differs from checkpoint", file=sys.stderr)
        total = max(total, read_turns(context.workspace))
    if not isinstance(usage, dict):
        usage = {}
    result = AgentResult(role_id="kernel", run_id=context.brief["run_id"],
                       invocation_id=checkpoint["invocation_id"], status=checkpoint["sdk_status"],
                       text="", data=result_data, backend_session_id=checkpoint.get("backend_session_id"),
                       usage=usage, trace_dir=Path(checkpoint["trace_dir"]), error=None)
    record_turns(context.workspace, total)
    await _cleanup_after_sdk(context, cleanup, progress_store)
    await _finish_delivery(context, result_data, total, checkpoint["sdk_status"], review)
    return result


async def _finish_delivery(context, result_data, total_turns, sdk_status, review):
    """One finalization path for fresh and recovered terminal results."""
    atomic_json(context.writable(context.result_path), result_data)

    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    for warning in check.get("warnings", []):
        print(f"kernel delivery warning: {warning}", file=sys.stderr)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
    from tuner.domains.result import delivery_status
    review_result = None
    install_receipt = None
    if delivery_status(result_data) in ("completed", "partial"):
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result_data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
        for warning in review_result.get("warnings") or []:
            print(f"kernel review warning: {warning}", file=sys.stderr)
            check["warnings"].append(warning)
        from .runtime_install import install_best
        install_receipt = install_best(context, result_data, completion={
            "attempt_id": _attempt_id(context), "turns_used": total_turns,
            "sdk_status": sdk_status,
            "result_sha256": digest(result_data),
            "independent_review": review_result})
    attempts = _attempt_id(context)
    atomic_json(context.evidence / DELIVERY_RECEIPT, {
        "schema_version": "1.0",
        "brief_sha256": digest(context.brief),
        "result_sha256": digest(result_data),
        "attempt_id": attempts,
        "sdk_status": sdk_status,
        "framework_accepted": True,
        "domain_status": delivery_status(result_data),
        "contract_warnings": list(check.get("warnings", [])),
        "runtime_install": (
            "installed" if isinstance(install_receipt, dict)
            and install_receipt.get("state") == "installed"
            else "not_required"
        ),
    })
