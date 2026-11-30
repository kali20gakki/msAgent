"""Explicit standalone SDK invocation; never registered with the old Coordinator."""

from __future__ import annotations

import json
import math
import os
import sys

from .artifacts import inspect_output
from .checkpoints import begin_attempt, last_completed_round
from .context import KernelContext, digest
from .contracts import ContractError, atomic_json, read_json
from .delivery import result_object
from .lifecycle import REPORT_NAME, SDKInvocationError
from .model_loop import validate_model_stop


def _attempt_id(context):
    path = context.workspace / REPORT_NAME
    if path.is_file():
        report = read_json(path)
        if report.get("pid") == os.getpid() and report.get("state") == "running":
            return report.get("attempt_id")
    return None


async def _run_model_loop(sdk, context, brief_path, run_dir, prompt, progress_store):
    """Keep premature final replies inside Kernel, resuming the native session."""
    used, session, attempts = 0, None, []
    quota = context.brief["process"].get("round_budget")
    if quota:
        from .round_budget import state, update_metadata
        used = state(context).get("turns_used", 0)
    cooperative = context.brief["process"].get("budget_control") is not None
    maximum = None if cooperative else context.brief["process"]["budget"]["max_turns"]
    while True:
        if maximum is not None and used >= maximum:
            raise ContractError("shared Kernel turn budget exhausted")
        # remaining() 返回 inf ＝不设租约/墙钟上限；SDK 只收有限正数超时，
        # 此时按「无角色级 deadline」传 None（与 cooperative 同形态）
        remaining_s = context.remaining()
        invocation_timeout = (
            None
            if cooperative or not math.isfinite(remaining_s)
            else remaining_s
        )
        kwargs = {"prompt": prompt, "workspace": context.workspace, "run_dir": run_dir,
                  "run_id": context.brief["run_id"], "timeout_sec": invocation_timeout,
                  "max_turns": None if maximum is None else maximum - used}
        if cooperative:
            kwargs["cooperative_budget"] = True
        if session is not None:
            kwargs["resume"] = session
        from .progress import tool_registry
        kwargs["tool_registry"] = tool_registry(progress_store)
        if quota and not cooperative:
            # An interrupted SDK call has unknown consumption until the host receives usage.
            update_metadata(context, lambda progress: progress.update(turns_used=maximum))
        result = await sdk.run_role("kernel", **kwargs)
        if read_json(brief_path) != context.brief:
            raise ContractError("frozen brief was changed during invocation")
        turns = result.usage.get("num_turns")
        valid_turns = type(turns) is int and turns >= 0
        if quota and not valid_turns:
            # Unknown consumption must never turn into a fresh budget on resume.
            update_metadata(context, lambda progress: progress.update(turns_used=used if maximum is None else maximum))
            raise ContractError("runtime turn usage unknown; shared turn budget closed")
        if valid_turns:
            used += turns
            if quota:
                update_metadata(context, lambda progress: progress.update(turns_used=used if maximum is None else min(used, maximum)))
        attempts.append({"invocation_id": result.invocation_id, "turns_used": turns})
        if maximum is not None and used > maximum:
            raise ContractError("runtime exceeded the shared turn budget")
        if result.status != "completed" or not isinstance(result.data, dict):
            if valid_turns:
                result.usage["num_turns"] = used
            return result, attempts
        # A mismatched file is a contract failure, never erase it to force a retry.
        if context.result_path.exists() and result.data != read_json(context.result_path):
            raise ContractError("SDK data differs from the delivered result file")
        try:
            from .knowledge import validate_knowledge
            await validate_knowledge(context, result.data)
            validate_model_stop(context, result.data)
        except ContractError as exc:
            if not valid_turns or turns == 0 or maximum is not None and used >= maximum:
                raise ContractError(f"premature model delivery; cannot resume within turn budget: {exc}") from exc
            session = getattr(result, "backend_session_id", None)
            if not session:
                raise ContractError(f"premature model delivery; native resume session missing: {exc}") from exc
            rejected = context.writable(context.evidence / "workflow" / "rejected-deliveries"
                                        / f"{len(attempts):03d}.json")
            atomic_json(rejected, {"result": result.data, "reason": str(exc),
                                   "invocation_id": result.invocation_id, "turns_used": used})
            context.writable(context.result_path).unlink(missing_ok=True)
            prompt = (
                f"Kernel 内部拒绝提前交卷：{exc}\n"
                f"已拒结果保存在 {rejected}。原检查点和实验文件保留；共享 turns 已用 {used}/{maximum}。"
                "不要重复写最终结果。读取候选账和当前模型态，补全 profiling/排除证据，"
                "执行 workflow-evaluate。continue 时执行 directive 后回 E/G 优化下一热点；"
                "未启用 process.round_budget 且已有实际算子任务、没有 pending 候选、剩余工作有真实阻塞证据时，使用 "
                "workflow-handoff --reason <具体阻塞> --evidence <证据> 申请 partial/needs_input 交接。"
                "启用冻结轮次额度时，真实阻塞按轮次契约交 needs_input 和实际已完成轮数。"
                "时间预算是上限，不得 sleep 或空轮询等待到期，也不得伪造预算耗尽。"
                "stop 时恢复并复验最终 best、清场后再交付；真实缺料或故障如实报告。"
            )
            continue
        if result.data != read_json(context.result_path):
            raise ContractError("SDK data differs from the delivered result file")
        if valid_turns:
            result.usage["num_turns"] = used
        return result, attempts


async def invoke_kernel(*, brief_path, run_root, config_path, run_dir, cleanup=None, review=None, sdk=None,
                        resume=False):
    """Keep progress observation outside the invocation's business contract."""
    from .progress import execution_progress

    context = KernelContext.load(brief_path, run_root)
    async with execution_progress(context, _attempt_id(context)) as progress:
        result = await _invoke_kernel(context=context, brief_path=brief_path, config_path=config_path,
                                      run_dir=run_dir, cleanup=cleanup, review=review, sdk=sdk,
                                      resume=resume, progress_store=progress)
        return result


async def _invoke_kernel(*, context, brief_path, config_path, run_dir, cleanup=None, review=None, sdk=None,
                         resume=False, progress_store):
    """Call a configured role, enforce shared budgets, and validate its delivery.

    A leased caller supplies an async cleanup(context) that stops and waits for
    resources it owns. No host/port/process guessing is performed by this library.
    """
    if context.brief["resource_grant"] is not None and cleanup is None:
        raise ContractError("leased standalone invocation requires a resource cleanup callback")
    import copy
    prompt_brief = copy.deepcopy(context.brief)
    prompt_process = prompt_brief.get("process") or {}
    prompt_budget = prompt_process.get("budget_control")
    if (
        prompt_process.get("time_budget") is None
        and not (isinstance(prompt_budget, dict) and prompt_budget.get("deadline_epoch") is not None)
    ):
        prompt_process.pop("deadline_wall_clock_s", None)
        if isinstance(prompt_brief.get("resource_grant"), dict):
            prompt_brief["resource_grant"].pop("lease_window_s", None)
    frozen = json.dumps(prompt_brief, ensure_ascii=False, allow_nan=False)
    result = None
    owned = sdk is None
    try:
        state = begin_attempt(context, resume=resume)
        if resume:
            progress_store.safe(lambda: progress_store.resumed(state))
        from .config import load_config
        kernel_config = {k: v for k, v in load_config(context).items() if k != "brief"}
        from .knowledge import policy as knowledge_policy
        knowledge_config = knowledge_policy(context)
        from .knowledge import prepare_knowledge
        knowledge_bootstrap = prepare_knowledge(context)
        atomic_json(context.writable(context.evidence / "workflow/effective-kernel-config.json"), kernel_config)
        # On resume this must use the recovered manifest, not the interrupted worktree.
        previous_base = context.scratch / "baseline-source/manifest.json"
        legacy = previous_base.is_file() and "source_commit" not in read_json(previous_base)
        # The CLI is also available to production roles with no kernel-local plan.
        progress = {k: state[k] for k in ("round", "decision", "best_round", "summary", "evidence")}
        progress["model_best_round"] = state.get("model_best_round", 0 if state["round"] >= 0 else None)
        if "round_budget" in state:
            progress["round_budget"] = state["round_budget"]
        checkpoint_prompt = (
            f"算子检查点：{json.dumps(progress, ensure_ascii=False)}。"
            f"从第 {state['round'] + 1} 轮开始；0 是基线。"
            f"支持命令的 Python 解释器：{sys.executable}。遵守角色说明中的 checkpoint 流程。"
            f"Kernel 有效配置（目标以此处 judge 为准）：{json.dumps(kernel_config, ensure_ascii=False)}。"
        )
        if resume:
            checkpoint_prompt += " 本次为续跑，代码和证据已恢复。读取最近证据，使用新进程重新确认载体生效。"
        if knowledge_config:
            checkpoint_prompt += (
                " 知识库仅提供辅助信息，查询或写回失败不影响原调优流程，不要求伪造闭环。配置："
                + json.dumps(knowledge_config, ensure_ascii=False)
                + " 方法预查询回执：" + json.dumps(knowledge_bootstrap, ensure_ascii=False)
                + " 对象确定后可用 Kernel CLI knowledge-search --request <JSON> 查询；"
                "请求带 operator_id 和 domain=kernel 的 context。沿用宿主回执环境事实。"
            )
        if sdk is None:
            from domain_agents.common.agent_sdk import AgentSDK
            # max_depth=1：装配注册的原生子代理（profile-agent——同后端/同
            # env/无角色时限，走原生同会话路径；其自身无下级，深度 1 封顶）。
            # 预算语义（真机实锤修正）：根调用与每次原生 Agent spawn 各扣一次
            # max_calls——sdk._run 对 depth=0 的根调用也扣、NativeAgents.
            # tool_hook 对 spawn 扣同一份 dict。旧注释「不消耗调用预算／
            # 只计顶层」两处皆误：max_calls=1 时根调用独占预算，profile-agent
            # 的任何 Agent 调用都被 "Subagent call budget exhausted" 拒绝，
            # 生产入口结构性调不起子代理。32＝SDK 缺省口径（sdk_entry 域
            # 槽位同值）；真预算是会话步数（max_turns），不靠调用数设帽。
            sdk = AgentSDK(config_path=config_path, max_depth=1, max_calls=32)
        result, invocations = await _run_model_loop(
            sdk, context, brief_path, run_dir,
            f"冻结输入文件：{brief_path}\nrun_root：{context.run_root}\n{checkpoint_prompt}\n{frozen}", progress_store,
        )
    finally:
        from .progress import finalizing
        with finalizing(progress_store, cleanup is not None):
            try:
                if cleanup is not None:
                    await cleanup(context)
            finally:
                if owned and sdk is not None:
                    await sdk.aclose()
    if read_json(brief_path) != context.brief:
        raise ContractError("frozen brief was changed during invocation")
    if result.status != "completed":
        if (
            result.error
            and result.error.get("code") == "error_max_turns"
            and not context.result_path.exists()
        ):
            # SDK 硬截断在模型自己落卷之前——不落账会被 collect 当成进程崩溃
            # 处理，3 次就触发熔断且不留任何可读产物（B29 真机实锤：一天烧两
            # 机合计 5 次，其中一次烧掉 $50.66 API 费用、账面空白）。host 侧
            # 兜底走契约已有的 exhausted 出口（不能用 partial——schema 要求
            # proposals 非空才能报 partial，而这里压根没有真实产出；
            # negative_result() 本身也只收 needs_input/exhausted/failed，
            # 三者都不是"还有料、retry 有意义"的语义——这是契约词表的缺口，
            # 不是选错枚举值，候用户裁是否要开一个新状态）。
            max_turns = context.brief["process"]["budget"]["max_turns"]
            turns_used = result.usage.get("num_turns")
            if type(turns_used) is not int or turns_used < 0:
                turns_used = max_turns
            # Host-observed SDK interruption is not a normal workflow stop.
            exhausted = result_object(
                context, status="failed" if context.brief["process"].get("round_budget") else "exhausted",
                detail=f"轮数耗尽（max_turns={max_turns}）前未交付任何结构化结果——host 侧兜底落账",
                proposals=[], turns_used=turns_used, runtime="launcher:max_turns_exhausted",
                budget_exhausted=True,
            )
            atomic_json(context.writable(context.result_path), exhausted)
            atomic_json(context.evidence / "invocation_receipt.json", {
                "attempt_id": _attempt_id(context), "result_sha256": digest(exhausted),
                "domain_status": exhausted["status"],
                "invocation_id": result.invocation_id, "turns_used": turns_used,
                "sdk_status": result.status, "delivery_check": inspect_output(context, exhausted),
                "invocations": invocations,
                "reported_turns_used": exhausted["provenance"]["timing"]["turns_used"],
                "independent_review": None,
                "framework_accepted": False,
            })
            return result
        raise SDKInvocationError(result.status, result.error)
    if result.data != read_json(context.result_path):
        raise ContractError("SDK data differs from the delivered result file")
    check = inspect_output(context, result.data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
    log_ref = result.data.get("iteration_log")
    if log_ref and not any(w.startswith("iteration history unavailable") for w in check["warnings"]):
        from .artifacts import relative_path
        rounds = read_json(relative_path(context.workspace, log_ref))["rounds"]
        if isinstance(rounds, list) and len(rounds) > (last_completed_round(context) or 0):
            raise ContractError("delivery claims optimization rounds without completed kernel checkpoints")
    turns = result.usage.get("num_turns")
    if type(turns) is not int or turns < 0:
        raise ContractError("runtime did not provide a valid actual turn count")
    max_turns = context.brief["process"]["budget"]["max_turns"]
    if not context.brief["process"].get("budget_control") and max_turns is not None and turns > max_turns:
        raise ContractError("runtime exceeded the turn budget")
    review_result = None
    if result.data["status"] in {"completed", "partial"}:
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        from .artifacts import verify_source_history
        verify_source_history(context, result.data, legacy=legacy)
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result.data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
        # Cleanup has stopped owned services; publish only independently approved best.
        from .runtime_install import install_best
        install_best(context, result.data)
    # Actual final usage is unavailable to a model before its own final reply.
    # Keep the model/file mirror immutable and record host accounting separately.
    atomic_json(context.evidence / "invocation_receipt.json", {
        "attempt_id": _attempt_id(context), "result_sha256": digest(result.data),
        "domain_status": result.data["status"],
        "invocation_id": result.invocation_id, "turns_used": turns,
        "sdk_status": result.status, "delivery_check": check,
        "invocations": invocations,
        "reported_turns_used": result.data["provenance"]["timing"]["turns_used"],
        "independent_review": review_result,
        "framework_accepted": False,
    })
    return result
