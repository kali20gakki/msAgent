"""把角色装配描述变成一次真实的 agent 运行。

**本模块是 ``tuner_orchestrator`` 里唯一依赖 agent 框架的地方。** 它把
:class:`~msagent.tuner_orchestrator.agents.registry.AgentRequest` 交给 msagent 的
bootstrap 栈：按角色取配置、建图、把本次调起的控制面工具绑进 ``run_tool`` 读的那份
目录、``ainvoke``、把结果归一成 :class:`AgentOutcome`。

**工具绑定的接入点是真机验出来的。** 第一版按 ``AgentContext.tool_catalog`` 注入，
那条路不通：``tools/catalog/tools.py`` 里三个入口的形参写作 ``runtime: Any = None``，
而 langchain 只给标注成 ``ToolRuntime`` 的形参做注入，故 ``runtime`` 恒为 None、
目录恒回落到 ``initializer.cached_tools_in_catalog``。真机表现是 agent 反复
``get_tool('emit_intent')`` 拿到 ``not found``，40 步耗尽后撞递归上限，一条 intent
都没提。现在改为绑定那份**真正被读**的目录（见 :func:`_catalog_binding`），同时仍往
context 里放一份——若将来核心把注入修好，两条路同值，不会分叉。

**失败一律转成 ``ok=False``，不抛。** 协调器在交接阶段调它，抛异常会让整个 tick 崩掉，
而那一步本该能退回人工接管。网关抖动、配置缺失、预算耗尽都属常态输入。
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents.tools import build_tool_catalog
from msagent.tuner_orchestrator.state.schema import CRITIC_VERDICT_VALUES

__all__ = ["ROLE_AGENT_NAMES", "build_critic", "build_runner", "run_agent"]

# 边界日志的 logger。INFO 级进 app.log：间歇性挂死（真机 27B 四发、零 connect
# 零 retry 日志）没法复刻探针，只能让每次调起的免费采样常在——挂死时最后一行
# 边界日志=挂点前最后一个已知位置，与 MSAGENT_TRACE_HTTP 的 httpcore 轨迹
# 一起把"请求发出之前"的暗区夹在中间
_log = logging.getLogger("msagent.tuner.runner")

# 清理护栏的时限。正常清理（MCP close + checkpointer close）亚秒级；60s 是给
# 挂死现场的——结论已到手，清理被放弃（资源泄漏）换 agent_finished 必然入账。
# 没有这道护栏时清理若挂在同一个死资源上（如卡死的 aiosqlite 线程），finally
# 永不返回、调起结论连同 budget_exhausted 一起被吞——挂死从"无声"变"更无声"
CLEANUP_TIMEOUT_SEC = 60.0

# 角色 → agent 配置名。配置文件在 resources/configs/default/agents/ 下，决定该角色
# 挂哪些 skill、用哪个模型、prompt 从哪来。
ROLE_AGENT_NAMES: dict[str, str] = {
    "analyst": "TunerAnalyst",
    "operator": "TunerOperator",
}


def build_runner(*, working_dir: Path | None = None) -> reg.AgentRunner:
    """出：一个绑定到 msagent bootstrap 栈的 :class:`AgentRunner`。

    入：``working_dir`` 配置与 skill 的解析根目录（缺省取 run 目录的父目录——
    ``e2e_config.yaml`` 与 ``.msagent`` 通常在那里）。

    返回同步可调用对象：控制面全程同步，内部的异步在本函数内收口，不让异步性渗进
    tick 循环。
    """

    def _runner(request: reg.AgentRequest) -> reg.AgentOutcome:
        root = working_dir or Path(request.run_dir).parent
        try:
            return asyncio.run(run_agent(request, working_dir=root))
        except Exception as exc:  # 契约要求不抛
            return reg.AgentOutcome(ok=False, error=f"{type(exc).__name__}: {exc}")

    return _runner


class _AgentBudgetSpent(Exception):
    """调起的时间预算耗尽（或单步挂死到预算线）。由 ``run_agent`` 归一为失败。"""


async def _ainvoke_within_deadline(
    graph: Any, payload: Any, config: dict[str, Any], context: Any, deadline: float | None
) -> Any:
    """带预算的 ``ainvoke``：预算到了就杀，不陪挂。

    入：``graph``、``payload``、``config``、``context`` 同 ``ainvoke``；
    ``deadline`` ``time.monotonic`` 基准的截止时刻，None 即无时间预算
    （仅 max_turns 一层护栏）。
    出：``ainvoke`` 的返回；预算耗尽/超时抛 :class:`_AgentBudgetSpent`。

    ``deadline`` 由 ``AgentRequest`` 带进来（``run(deadline=...)`` 的循环预算），
    此前它传了却没人消费——单次 chat 请求挂死在代理层时 ``ainvoke`` 无超时，
    整个调起陪挂（真机：GLM 代理间歇挂死 26min，CPU 8s 挂起，杀进程重试又
    挂在下一个请求上）。与 ``_run_critic`` 的 ``wait_for`` 同一条纪律，两条路
    不另造一套超时语义。审批应答轮的 ``ainvoke`` 同样要走这里。
    """
    if deadline is None:
        return await graph.ainvoke(payload, config, context=context)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _AgentBudgetSpent
    try:
        return await asyncio.wait_for(
            graph.ainvoke(payload, config, context=context), timeout=remaining
        )
    except asyncio.TimeoutError:
        raise _AgentBudgetSpent from None


async def run_agent(
    request: reg.AgentRequest, *, working_dir: Path
) -> reg.AgentOutcome:
    """跑一次 agent 并归一化结果。

    入：``request`` 调起输入、``working_dir`` 配置解析根目录。
    出：:class:`AgentOutcome`。

    提交计数取自通道而非 agent 的自述：**agent 说自己提了几条不作数**，事件流里
    有几条才作数。
    """
    agent_name = ROLE_AGENT_NAMES.get(request.role)
    if agent_name is None:
        return reg.AgentOutcome(
            ok=False, error=f"角色 {request.role} 没有对应的 agent 配置"
        )

    before = _channel_counts(request.channel)
    approved_commands: list[str] = []
    if request.deadline is not None and time.monotonic() > request.deadline:
        return reg.AgentOutcome(ok=False, error="调起前时间预算已耗尽——不再建图起会话")
    _log.info("runner: 建图开始（%s，根 %s）", agent_name, working_dir)
    try:
        graph, cleanup = await _create_graph(agent_name, working_dir)
    except Exception as exc:
        return reg.AgentOutcome(
            ok=False, error=f"建图失败（{type(exc).__name__}: {exc}）"
        )
    _log.info("runner: 建图完成")

    try:
        catalog = build_tool_catalog(
            request.role,
            channel=request.channel,
            tester=request.tester,
            bound=request.bound,
            caller=request.caller,
            lab=request.lab,
        )
        context = _build_context(request, working_dir, catalog)
        payload = {"messages": [{"role": "user", "content": request.prompt}]}
        config = {
            # **每次调起一个新会话**：标识带上调起序号。只按 phase/round 取时，同一
            # 阶段同一轮的三次调起会共用一个 checkpoint 线程，后一次恢复前一次的历史——
            # 一次失败就永久污染了这个位置，而修好之后在原地复验仍会拿到失败的表象。
            # 真机就是这么撞上的：第三次读到的是第二次留下的几十条"工具不存在"。
            "configurable": {
                "thread_id": f"{request.phase}-r{request.round_no}-a{request.attempt}"
            },
            # 轮次上限：agent 自己停不下来时由框架截断。它与阶段预算是两层护栏——
            # 这层防单次调起失控，预算那层防整体超支
            "recursion_limit": request.max_turns,
        }
        # 绑定必须在建图之后：``create_graph`` 结束时会重写那份目录，先绑会被覆盖
        with _catalog_binding(catalog):
            _log.info(
                "runner: ainvoke 进入（thread=%s-r%d-a%d，turns 上限 %d，prompt %d 字符）",
                request.phase,
                request.round_no,
                request.attempt,
                request.max_turns,
                len(request.prompt),
            )
            result = await _ainvoke_within_deadline(
                graph, payload, config, context, request.deadline
            )
            _log.info("runner: ainvoke 返回")
            # 审批中断的自动应答。**auto-agent 是无人值守的**，而 HITL 中间件会在
            # execute 类工具前挂起等一个永远不会来的人——真机验出的后果：agent 从没
            # 能执行过任何命令（连统计 shape 分布都做不了），会话以 Interrupt 挂起
            # 结束，而 agent_finished 报的是 ok=true、error=""。挂起被当成成功，
            # 是最隐蔽的一种不诚实。
            #
            # 放行账由本函数持有、就地追加：应答中途崩掉时（真机撞过递归上限），
            # 已放行的命令不随异常丢失——那些命令真实执行过，审计面必须留住它们。
            unresolved, result = await _resolve_approvals(
                graph, config, context, request, result, approved_commands
            )
            if unresolved is not None:
                counts = _delta(before, _channel_counts(request.channel))
                return reg.AgentOutcome(
                    ok=False,
                    error=unresolved,
                    turns=None,
                    intents=counts["intents"],
                    accepted=counts["accepted"],
                    denied=counts["denied"],
                    auto_approved=approved_commands,
                )
        turns = len(result.get("messages", []) or []) if isinstance(result, dict) else 0
    except _AgentBudgetSpent:
        # 预算耗尽/单步挂死到线：与其它失败同一条归一（不抛、退回人工），但文案
        # 单列——排查方向完全不同（预算与代理异常 vs 图执行缺陷）
        counts = _delta(before, _channel_counts(request.channel))
        return reg.AgentOutcome(
            ok=False,
            error=(
                "调起达时间预算被截断（若发生在首轮请求，多半是代理/网关挂死——"
                "预算这层是挂死时唯一会到期的护栏；详见 stop_reason=budget_exhausted）"
            ),
            # turns 留空：与异常路径同理，"没跑"与"跑了很久被截断"的处置不同
            turns=None,
            intents=counts["intents"],
            accepted=counts["accepted"],
            denied=counts["denied"],
            # 放行账照带：截断前已批准并执行的命令不能从审计面上消失
            auto_approved=approved_commands,
        )
    except Exception as exc:
        counts = _delta(before, _channel_counts(request.channel))
        return reg.AgentOutcome(
            ok=False,
            error=f"运行失败（{type(exc).__name__}: {exc}）",
            # turns 留空而非记 0：异常路径上拿不到 messages，而"没跑"与"跑了很多步
            # 之后撞上限"的处置完全不同。真机第一次就撞上了这个歧义——40 步图执行
            # 报成了 turns: 0
            turns=None,
            intents=counts["intents"],
            accepted=counts["accepted"],
            denied=counts["denied"],
            # 放行账照带：异常前已批准并执行的命令不能从审计面上消失
            auto_approved=approved_commands,
        )
    finally:
        # 清理带护栏：挂死现场清理若卡在同一个死资源上（aiosqlite 线程之类），
        # finally 永不返回会把 agent_finished/budget_exhausted 一起吞掉——挂死
        # 从"无声"变"更无声"。护栏语义是**结论先行**：超时即放弃清理（资源
        # 泄漏：一条 aiosqlite 线程与若干句柄，进程后续调起各建各的连接不受
        # 影响），换取调起结论必然入账。日志用 WARNING 留痕——泄漏不能无声
        try:
            await asyncio.wait_for(cleanup(), timeout=CLEANUP_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            _log.warning(
                "runner: 清理超 %.0fs 被放弃（资源泄漏，调起结论不受影响）",
                CLEANUP_TIMEOUT_SEC,
            )
        except Exception:  # 清理失败不该改写运行结论
            pass

    counts = _delta(before, _channel_counts(request.channel))
    return reg.AgentOutcome(
        ok=True,
        turns=turns,
        intents=counts["intents"],
        accepted=counts["accepted"],
        denied=counts["denied"],
        # 结束语一并带回。**早停只能从它看出来**：计数说得出"提了几条"，说不出
        # "它为什么认为自己做完了"，而真机上 operator 恰恰是 11 步、1 条 REQUEST、
        # ok 且无 error 地收手的——那一步在全部产物里没有留下任何可读的痕迹。
        last_message=_last_text(result),
        # 控制面替它放行过的命令。审计需要：无人值守时"谁批准了这条 execute"的
        # 答案在这里，而不在没人看的对话记录里
        auto_approved=approved_commands,
    )


# 审批自动应答的轮数下限。**按应答轮计而非按放行数计**：被拒后立刻重试的循环不
# 产生放行，但同样在空转，一样要拦。这道上限不能拆、只能按预算定标：langgraph 的
# 步数上限按 invoke 计（``_loop`` 里 ``stop = step + recursion_limit``，resume 从
# 断点重新起算），每次应答 resume 都是一次新的 ainvoke——**它是应答环上唯一跨
# resume 的总界**。定值 50 真机 115 实锤过反例：operator 编辑会话是 execute 重
# 探索型（翻 cann 源码、写探测脚本、试错自纠），50+ 应答轮是正常工作量而非病态
# ——定值把一次正常编辑拦腰斩断，attempt 账烧在工具量纲错配上（与 #51 量具自爆
# 同类：基础设施墙烧候选判决）。有效上限按角色步数预算缩放：max(下限,
# 2×max_turns)——正常调用的工具数约步数的一半（见 RoleSpec.max_turns 的注），
# 翻倍即"合法工作的天花板再加余量"；真循环不靠这道总界慢杀，由否决重复快杀拦。
MAX_AUTO_APPROVALS = 50

# 否决重复的连击上限：**同一批被否决的命令指纹连续 N 轮一字不改地重试**＝真
# "被拒后立刻重试"型循环（agent 已连续 N-1 轮无视否决回执）。点名命令快杀——
# 总界升到预算级之后，这型空转若靠慢慢撞墙要烧掉整段预算，而它的签名是确定的。
DENIED_REPEAT_STRIKES = 3


async def _resolve_approvals(
    graph: Any,
    config: dict[str, Any],
    context: Any,
    request: reg.AgentRequest,
    result: Any,
    approved: list[str],
) -> tuple[str | None, Any]:
    """自动应答图执行中的审批中断。

    入：``graph``、``config``、``context`` 同 ``ainvoke``；``request`` 携带审批策略；
    ``result`` 主流程 ``ainvoke`` 的返回（审批中断就挂在它上面）；``approved``
    调用方持有的放行账，**就地追加**——应答中途异常时已放行的命令不丢失。
    出：``(未决说明, 应答完毕后的最终 result)``——全部应答完毕时说明为 None；
    策略不允许自动应答、或应答轮数超上限时为非空，调用方须按调起失败处理。

    **auto-agent 是无人值守的**：HITL 中间件在 execute 类工具前挂起等审批，而这里
    没有人会来。真机验出的后果：agent 从没能执行过任何命令（连统计 shape 分布都做
    不了），会话以 Interrupt 挂起结束，而 agent_finished 报的是 ok=true、error=""。
    **挂起被当成成功，是最隐蔽的一种不诚实。**

    应答协议与交互 CLI 的 ``InterruptHandler`` 完全同构（单个中断回灌决策本体、多个
    按中断 id 映射），不另造一套——两套应答协议就是两个事实源。

    **否决名单优先于策略**：``rm -rf``、``git push``、``pkill`` 这类命令即使策略是
    approve 也不放行，直接回 reject。策略放行的是"探索"，名单拦的是"不可逆"——
    auto 的含义是无人值守，不是无人负责。

    轮数上限按**应答轮**计而非按放行数计，并按角色步数预算缩放（定标见
    :data:`MAX_AUTO_APPROVALS`）；"被拒后原样重试"型循环另设快门——同一批被否决
    命令连续 :data:`DENIED_REPEAT_STRIKES` 轮一字不改即点名收手，不靠总界慢杀。
    """
    from langgraph.types import Command

    rounds = 0
    # 定标见常量注：总界按角色预算缩放，这是应答环上唯一跨 resume 的界
    cap = max(MAX_AUTO_APPROVALS, 2 * int(request.max_turns or 0))
    denied_fingerprint: tuple[str, ...] = ()
    denied_streak = 0
    # 最近几笔已应答命令：总界收手时点名它——"超过 N 轮"说不出它在循环什么，
    # 人工判断"是病态还是重探索"要看的就是这几条
    answered_tail: list[str] = []
    while True:
        interrupts = _pending_interrupts(result)
        if not interrupts:
            return None, result
        rounds += 1
        if rounds > cap:
            return (
                f"审批应答达 {cap} 轮仍有未决中断——最近应答过的命令："
                f"{'；'.join(answered_tail[-3:]) or '（无）'}。这更像 agent 在"
                "循环触发审批而非正常工作，按失败处理交人工"
            ), result

        resume: dict[str, Any] = {}
        batch_denied: list[str] = []
        for interrupt in interrupts:
            value = getattr(interrupt, "value", None)
            if not (isinstance(value, dict) and value.get("action_requests")):
                # 非审批类中断（提问等）：不经本函数应答，如实报未决
                return (
                    f"会话停在非审批类中断上（{str(value)[:200]}），"
                    "auto-agent 无法应答，交人工"
                ), result
            decisions = []
            for action in value["action_requests"]:
                name = str(action.get("name") or "")
                command = str((action.get("args") or {}).get("command") or "")
                answered_tail.append(f"{name} {command[:80]}".rstrip())
                if request.approval_policy == "error":
                    return (
                        "会话停在审批中断上，而审批策略为 error（不自动应答）——"
                        f"待审批动作：{name} {command[:120]}"
                    ), result
                if request.approval_policy == "reject":
                    decisions.append(
                        {"type": "reject", "message": "非交互审批策略为 reject。"}
                    )
                    batch_denied.append(command)
                elif _is_denied(name, command):
                    decisions.append(
                        {
                            "type": "reject",
                            "message": (
                                f"命令被控制面否决（{command[:120]}）：不可逆操作"
                                "不在自动放行范围内"
                            ),
                        }
                    )
                    batch_denied.append(command)
                else:
                    decisions.append({"type": "approve"})
                    if command:
                        approved.append(command)
            resume[interrupt.id] = {"decisions": decisions}

        # 否决重复快杀：整批指纹比对而非单条——批里任何一条换了都算"换了打法"，
        # 回到慢杀轨道。点破即收手：第 3 轮的应答备好也不再 resume，不白付那一轮图执行
        fingerprint = tuple(batch_denied)
        if fingerprint:
            if fingerprint == denied_fingerprint:
                denied_streak += 1
            else:
                denied_fingerprint, denied_streak = fingerprint, 1
            if denied_streak >= DENIED_REPEAT_STRIKES:
                return (
                    f"同一批被否决的命令连续 {denied_streak} 轮原样重试"
                    f"（{fingerprint[0][:120]}）——agent 无视否决回执，"
                    "按失败处理交人工"
                ), result
        else:
            denied_fingerprint, denied_streak = (), 0

        payload: Any = list(resume.values())[0] if len(resume) == 1 else resume
        # 应答轮与主流程同一条预算线：挂死在应答请求上同样要被截断
        _log.info("runner: 审批应答轮进入（第 %d 轮，%d 个中断）", rounds, len(interrupts))
        result = await _ainvoke_within_deadline(
            graph, Command(resume=payload), config, context, request.deadline
        )


def _pending_interrupts(result: Any) -> list[Any]:
    """入：``ainvoke`` 的返回。出：其中未决的审批中断列表。"""
    if not isinstance(result, dict):
        return []
    raw = result.get("__interrupt__")
    return [item for item in (raw or ()) if getattr(item, "id", None)]


def _is_denied(tool_name: str, command: str) -> bool:
    """入：``tool_name`` 工具名、``command`` 命令文本。出：是否命中否决名单。

    名单只拦**不可逆**的操作：删库（rm -rf / mkfs）、改远端（git push）、扫杀进程
    （pkill——防自杀纪律的执行面）、停机（shutdown / reboot）。可逆的探索性命令
    一律不在名单上，那是策略的事。
    """
    if tool_name != "execute" or not command:
        return False
    lowered = command.lower()
    return any(
        pattern in lowered
        for pattern in (
            "rm -rf",
            "rm -fr",
            "mkfs",
            "git push",
            "pkill",
            "shutdown",
            "reboot",
        )
    )


@contextmanager
def _catalog_binding(tools: list[Any]) -> Iterator[None]:
    """把控制面工具并入 ``run_tool`` 读的那份目录，退出时还原。

    入：``tools`` 本次调起的控制面工具。出：无（上下文管理器）。

    **并入而非替换**：MCP 与内置工具仍须可达——analyst 做归因要用 msprof 那组 MCP
    工具。同名者以本次绑定为准（控制面的 ``emit_intent`` 不该被同名工具遮蔽）。

    **退出时还原**，因为 ``initializer`` 是进程级单例：不还原会让下一次调起继续看到
    上一次的通道，而那条通道绑的是上一个阶段与轮号。还原到"绑定前的那份"而不是清空，
    否则命令行侧在同进程里会丢掉自己的目录。
    """
    from msagent.cli.bootstrap.initializer import initializer

    before = list(getattr(initializer, "cached_tools_in_catalog", []) or [])
    names = {getattr(item, "name", "") for item in tools}
    merged = [item for item in before if getattr(item, "name", "") not in names]
    initializer.cached_tools_in_catalog = merged + list(tools)
    try:
        yield
    finally:
        initializer.cached_tools_in_catalog = before


async def _create_graph(agent_name: str, working_dir: Path) -> tuple[Any, Any]:
    """入：``agent_name`` 配置名、``working_dir`` 解析根。出：``(图, 清理回调)``。

    走与命令行同一条建图路径，故 agent 的工具面、skill 面、模型与重试策略都由它的
    配置决定——**不在此处另开口子**，否则角色的权限面就有两个事实源。
    """
    from msagent.cli.bootstrap.initializer import initializer

    return await initializer.create_graph(
        agent=agent_name, model=None, working_dir=working_dir
    )


def _build_context(
    request: reg.AgentRequest, working_dir: Path, catalog: list[Any]
) -> Any:
    """入：``request`` 调起输入、``working_dir`` 配置解析根、``catalog`` 控制面工具。
    出：``AgentContext``。

    **AgentContext 的 ``working_dir`` 用 run 目录，不用解析根**——两个旋钮曾是同一个
    值，而它们服务不同的角色：解析根（run 目录的父目录）是 ``e2e_config.yaml`` 与
    ``.msagent`` 所在处，建图要从那里解析配置；run 目录是 agent 的**工作目录**，
    提示词里明确说"你上次产出的文件仍在 run 目录（就是你的工作目录）"。共用一个值
    时后者是假的：agent 的 shell cwd 落在 runs 根上，相对路径的读写全都不在它以为的
    地方——真机上一次调起把三步全花在从 ``/`` 开始找目录上。

    这里放的 ``tool_catalog`` **当前不被工具侧读到**（见模块说明：注入要求形参标注
    ``ToolRuntime``）。仍然放，是为了两条路同值：核心若把注入修好，``run_tool`` 从
    context 取到的与 :func:`_catalog_binding` 绑的是同一份，不会出现"看哪条路取决于
    版本"。工具真正的可达性由那个绑定保证。
    """
    from msagent.agents.context import AgentContext

    return AgentContext(
        working_dir=Path(request.run_dir).resolve(),
        tool_catalog=catalog,
    )


def _channel_counts(channel: Any) -> tuple[int, int, int]:
    """入：``channel`` 写入通道。出：``(已提交数, 已接纳数, 被拒条数)``。

    从事件流数，不问 agent。它自述提了几条不作数——事件流里有几条才作数。

    **被拒数也必须从事件流数。** 原先它是 ``提交 - 接纳`` 算出来的，于是
    ``REQUEST``（只读取事实的正常路径，本就没有"接纳/拒绝"之分）被全算成了拒绝：
    真机一次调起 5 条 intent（3 条 REQUEST + 2 条提案，1 条提案被接纳），报出
    ``denied: 4``，而事件流里只有 1 条 ``policy_denial``。测试会话核出了这处不吻合。
    这是我自己立的规矩（"从事件流数，不信自述"）在同一个函数里破了一半。

    **按 ``intent_id`` 去重**：门禁逐条规则各写一条事件（规则名是审计的分组键），
    一条提案撞两条规则会写两条事件，而被拒的提交仍是一条。
    """
    store = getattr(channel, "store", None)
    if store is None:
        return (0, 0, 0)
    submitted = len(store.events(event_type="intent_submitted"))
    accepted = len(store.events(event_type="intent_accepted"))
    denied_ids = {
        (event.get("payload") or {}).get("intent_id")
        for event in store.events(event_type="policy_denial")
    }
    return (submitted, accepted, len(denied_ids - {None}))


def _delta(before: tuple[int, int, int], after: tuple[int, int, int]) -> dict[str, int]:
    """入：调起前后的 ``(提交, 接纳, 被拒)`` 计数。出：本次的三项增量。

    三项不构成"提交 = 接纳 + 被拒"：差额是 ``REQUEST`` 这类被正常服务、既未转成
    任务也未被拒的提交。硬让它们相等，就只能把其中一类算错。
    """
    return {
        "intents": max(after[0] - before[0], 0),
        "accepted": max(after[1] - before[1], 0),
        "denied": max(after[2] - before[2], 0),
    }


# ---------------------------------------------------------------- 独立审查

# 审查结论的封闭词表，真同源自 schema（此前手抄三值而 schema/executors 各执一词，
# redirect 在 op_machine 有消费分支却在这里产不出——真机 1.95 round 2 的 +8.299%
# 真收益被「证据三缺」终审烧掉，回炉通道机制上不可达）
CRITIC_VERDICTS: tuple[str, ...] = CRITIC_VERDICT_VALUES

# 单份证据读入提示词的上限。证据是给审查者看的，太大的交付件（采集 CSV）不该整份
# 塞进去——截断并说明比塞爆上下文强，而**说明被截断**比静默截断强：它据此知道
# 自己看到的不是全部。
MAX_EVIDENCE_BYTES = 32 * 1024

# 解析结论用的锚。取最后一次出现，故正文里讨论"为什么不是 reject"不受影响。
_VERDICT_PATTERN = re.compile(
    r"VERDICT:\s*(approve|advise|redirect|reject)", re.IGNORECASE
)
_REASON_PATTERN = re.compile(r"REASON:\s*(.+)")


def build_critic(*, working_dir: Path) -> Any:
    """出：一个可注入 ``ExecutorDeps.critic`` 的审查者。

    入：``working_dir`` 配置与 skill 的解析根目录。

    签名为 ``(证据路径列表, 超时秒或 None) -> {verdict, rationale, timed_out}``，与
    ``executors/operator.py::critic`` 期望的一致（``None``＝不设超时，候裁⑤）。

    **此前这个注入点全仓没有产出方**：审查执行器拿不到审查者时落 ``reject``
    （无人审查时默认不合入，这条是对的），于是 OT-8 永远不通过，**算子调优阶段
    永远走不完**。而用例里注入假审查者之后全绿——一个未完成的功能看起来像完成了。

    **证据写进提示词，不给工具。** critic 的角色描述里工具面为空：它看不到调优者的
    推理，也不能去翻别的材料为某个结论找支持。独立性由构造保证，不靠提示词请它自觉。
    """

    def _review(evidence: list[str], timeout_sec: float | None) -> dict[str, Any]:
        try:
            return asyncio.run(
                _run_critic(evidence, timeout_sec, working_dir=working_dir)
            )
        except Exception as exc:  # 审查失败不得抛：拿不到结论按 reject 处置
            return {
                "verdict": "reject",
                "rationale": f"审查调起失败（{type(exc).__name__}: {exc}），按 reject 处理",
                "timed_out": False,
            }

    return _review


async def _run_critic(
    evidence: list[str], timeout_sec: float | None, *, working_dir: Path
) -> dict[str, Any]:
    """跑一次审查并解析结论。

    入：``evidence`` 证据文件路径、``timeout_sec`` 超时（``None``＝不设，
    ``wait_for`` 不限时——候裁⑤缺省即此）、``working_dir`` 解析根。
    出：``{verdict, rationale, timed_out}``。
    """
    graph, cleanup = await _create_graph("TunerCritic", working_dir)
    try:
        payload = {"messages": [{"role": "user", "content": _critic_prompt(evidence)}]}
        config = {"configurable": {"thread_id": f"critic-{int(time.time())}"}}
        try:
            result = await asyncio.wait_for(
                graph.ainvoke(payload, config), timeout=timeout_sec
            )
        except asyncio.TimeoutError:
            return {
                "verdict": "reject",
                "rationale": f"审查超时（{timeout_sec:.0f}s），按 reject 处理",
                "timed_out": True,
            }
    finally:
        try:
            await cleanup()
        except Exception:
            pass
    return _parse_verdict(_last_text(result))


def _critic_prompt(evidence: list[str]) -> str:
    """入：``evidence`` 证据文件路径。出：提示词正文（证据就地展开）。

    读不到的证据**如实写"读不到"**，而不是省略：审查者的纪律是"证据缺失就是 reject
    的理由"，而省略会让它以为那份证据不存在于本次审查的范围内。
    """
    blocks = ["以下是本轮改动的全部证据。请只依据它们给结论。\n"]
    for item in evidence:
        path = Path(str(item))
        blocks.append(f"\n===== {path.name}（{item}）=====")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            blocks.append(f"[读不到：{type(exc).__name__}]")
            continue
        text = raw[:MAX_EVIDENCE_BYTES].decode("utf-8", errors="replace")
        blocks.append(text)
        if len(raw) > MAX_EVIDENCE_BYTES:
            blocks.append(
                f"\n[已截断：原文 {len(raw)} 字节，此处只给前 {MAX_EVIDENCE_BYTES} 字节。"
                "若判断依赖被截断的部分，请据此判 reject 并说明缺什么]"
            )
    if len(blocks) == 1:
        blocks.append("\n[本次没有任何证据可读]")
    return "\n".join(blocks)


def _last_text(result: Any) -> str:
    """入：``ainvoke`` 的返回。出：最后一条消息的文本；取不到为空串。"""
    messages = result.get("messages") if isinstance(result, dict) else None
    for message in reversed(list(messages or [])):
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):  # 分块内容：拼接其中的文本块
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict)
            ]
            if any(parts):
                return "\n".join(parts)
    return ""


def _parse_verdict(text: str) -> dict[str, Any]:
    """入：``text`` 审查者的回答。出：``{verdict, rationale, timed_out}``。

    **格式不对即 reject**，并把原文尾部带回去供排查。控制面无法从一段散文里可靠地
    读出一个裁决，而读错的方向可能是放行一个不该合入的改动。
    """
    matches = _VERDICT_PATTERN.findall(text or "")
    if not matches:
        return {
            "verdict": "reject",
            "rationale": (
                "结论未按约定格式给出（缺 VERDICT: 行），按 reject 处理。"
                f"回答尾部：{(text or '')[-300:]}"
            ),
            "timed_out": False,
        }
    reason = _REASON_PATTERN.search(text or "")
    return {
        "verdict": matches[-1].lower(),
        "rationale": (reason.group(1).strip() if reason else "").strip(),
        "timed_out": False,
    }
