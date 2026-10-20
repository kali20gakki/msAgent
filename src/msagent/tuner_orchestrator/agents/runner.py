"""把角色装配描述变成一次真实的 agent 运行。

**本模块是 ``tuner_orchestrator`` 里唯一依赖 agent 框架的地方。** 它把
:class:`~msagent.tuner_orchestrator.agents.registry.AgentRequest` 交给 msagent 的
bootstrap 栈：按角色取配置、建图、把按次绑定的工具目录塞进 ``AgentContext``、
``ainvoke``、把结果归一成 :class:`AgentOutcome`。

**未经真机验证。** 写它时本机没有 LLM 网关，故只能保证类型与假件单测通过；
``create_graph`` 的实际行为、``AgentContext`` 的字段齐备性、``ainvoke`` 的返回结构
都要在能跑的环境里冒烟一次才算数。所有不确定之处就地标了"未验证"，便于第一次真跑时
照着核。

**失败一律转成 ``ok=False``，不抛。** 协调器在交接阶段调它，抛异常会让整个 tick 崩掉，
而那一步本该能退回人工接管。网关抖动、配置缺失、预算耗尽都属常态输入。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents.tools import build_tool_catalog

__all__ = ["ROLE_AGENT_NAMES", "build_runner", "run_agent"]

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
    try:
        graph, cleanup = await _create_graph(agent_name, working_dir)
    except Exception as exc:
        return reg.AgentOutcome(
            ok=False, error=f"建图失败（{type(exc).__name__}: {exc}）"
        )

    try:
        context = _build_context(request, working_dir)
        payload = {"messages": [{"role": "user", "content": request.prompt}]}
        config = {
            "configurable": {"thread_id": f"{request.phase}-r{request.round_no}"},
            # 轮次上限：agent 自己停不下来时由框架截断。它与阶段预算是两层护栏——
            # 这层防单次调起失控，预算那层防整体超支
            "recursion_limit": request.max_turns,
        }
        # 未验证：ainvoke 的返回结构（取 messages 数作 turns 是按 CLI 侧的用法推的）
        result = await graph.ainvoke(payload, config, context=context)
        turns = len(result.get("messages", []) or []) if isinstance(result, dict) else 0
    except Exception as exc:
        counts = _delta(before, _channel_counts(request.channel))
        return reg.AgentOutcome(
            ok=False,
            error=f"运行失败（{type(exc).__name__}: {exc}）",
            intents=counts["intents"],
            accepted=counts["accepted"],
            denied=counts["denied"],
        )
    finally:
        try:
            await cleanup()
        except Exception:  # 清理失败不该改写运行结论
            pass

    counts = _delta(before, _channel_counts(request.channel))
    return reg.AgentOutcome(
        ok=True,
        turns=turns,
        intents=counts["intents"],
        accepted=counts["accepted"],
        denied=counts["denied"],
    )


async def _create_graph(agent_name: str, working_dir: Path) -> tuple[Any, Any]:
    """入：``agent_name`` 配置名、``working_dir`` 解析根。出：``(图, 清理回调)``。

    走与命令行同一条建图路径，故 agent 的工具面、skill 面、模型与重试策略都由它的
    配置决定——**不在此处另开口子**，否则角色的权限面就有两个事实源。
    """
    from msagent.cli.bootstrap.initializer import initializer

    return await initializer.create_graph(
        agent=agent_name, model=None, working_dir=working_dir
    )


def _build_context(request: reg.AgentRequest, working_dir: Path) -> Any:
    """入：``request`` 调起输入、``working_dir`` 解析根。出：``AgentContext``。

    **工具目录在这里按次绑定**：``run_tool`` 从 ``runtime.context.tool_catalog`` 取，
    而 context 是 ``ainvoke`` 的入参，故同一个 agent 配置在不同 run、不同阶段拿到的
    是不同的通道——"阶段由控制面给定"由构造保证，不靠提示词请它自觉。
    """
    from msagent.agents.context import AgentContext

    return AgentContext(
        working_dir=Path(working_dir).resolve(),
        tool_catalog=build_tool_catalog(request.role, channel=request.channel),
    )


def _channel_counts(channel: Any) -> tuple[int, int]:
    """入：``channel`` 写入通道。出：``(已提交数, 已接纳数)``。

    从事件流数，不问 agent。它自述提了几条不作数——事件流里有几条才作数。
    """
    store = getattr(channel, "store", None)
    if store is None:
        return (0, 0)
    submitted = len(store.events(event_type="intent_submitted"))
    accepted = len(store.events(event_type="intent_accepted"))
    return (submitted, accepted)


def _delta(before: tuple[int, int], after: tuple[int, int]) -> dict[str, int]:
    """入：调起前后的 ``(提交, 接纳)`` 计数。出：本次的提交/接纳/被拒数。"""
    intents = max(after[0] - before[0], 0)
    accepted = max(after[1] - before[1], 0)
    return {
        "intents": intents,
        "accepted": accepted,
        "denied": max(intents - accepted, 0),
    }
