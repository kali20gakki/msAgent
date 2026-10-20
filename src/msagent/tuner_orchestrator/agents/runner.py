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
from collections.abc import Iterator
from contextlib import contextmanager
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
        catalog = build_tool_catalog(request.role, channel=request.channel)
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
            result = await graph.ainvoke(payload, config, context=context)
        turns = len(result.get("messages", []) or []) if isinstance(result, dict) else 0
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
    """入：``request`` 调起输入、``working_dir`` 解析根、``catalog`` 本次的控制面工具。
    出：``AgentContext``。

    这里放的 ``tool_catalog`` **当前不被工具侧读到**（见模块说明：注入要求形参标注
    ``ToolRuntime``）。仍然放，是为了两条路同值：核心若把注入修好，``run_tool`` 从
    context 取到的与 :func:`_catalog_binding` 绑的是同一份，不会出现"看哪条路取决于
    版本"。工具真正的可达性由那个绑定保证。
    """
    from msagent.agents.context import AgentContext

    return AgentContext(
        working_dir=Path(working_dir).resolve(),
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
