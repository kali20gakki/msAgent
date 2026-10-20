"""把写入通道与只读通道包成按次绑定的工具目录。

agent 经 ``run_tool(tool_name=..., tool_args=...)`` 调用这些工具，而 ``run_tool``
从 ``runtime.context.tool_catalog`` 取目录——那是 ``ainvoke`` 的入参，故**目录是按次
绑定的**，正好匹配"写入通道必须绑定到某个 run 与某个流程位置"这个要求。

**不改 AgentFactory，也不起独立 MCP 进程。** Hyperloom 把 ``emit_intent`` 做成进程内
MCP server，是因为 Claude Agent SDK 只接受经 MCP 注册的工具；msagent 的栈接受
``BaseTool`` 列表，而 ``AgentContext.tool_catalog`` 就是那个入口。照搬 MCP 会引入一层
专为绕开另一个 SDK 才需要的间接。

**权限面由目录内容决定，不靠纪律。** ``run_tool`` 是通用执行入口，但它只能执行目录里
有的东西——给 analyst 的目录里只放写入通道与三个只读工具，它就只能调这四个。
critic 的目录为空（它只看传入的证据，不检索、不读文件），这一点由
:func:`build_tool_catalog` 按角色描述构造时保证，而非写在提示词里请它自觉。

工具说明里就地展开契约（必填字段、封闭词表、约定落点），与交接提示词里的那份同源。
这样 agent 读 ``get_tool`` 拿到的说明与它收到的提示词不会分叉。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

__all__ = ["CATALOG_TOOL_NAMES", "build_tool_catalog"]

# 本目录可能提供的工具名。与 RoleSpec.tools 的取值域一致——角色描述里写了哪些，
# 这里就能构造出哪些；写了构造不出的名字会在装配时被发现（有用例钉住）。
CATALOG_TOOL_NAMES: tuple[str, ...] = (
    "emit_intent",
    "get_state",
    "get_artifact",
    "why_denied",
)


def _emit_intent_description() -> str:
    """出：``emit_intent`` 的工具说明（契约就地展开）。

    必填字段与封闭词表写进说明而不是让 agent 去别处查——契约放在真正需要它的位置，
    这是真机那 27 条字段名错误换来的教训。
    """
    required = "；".join(
        f"{name} 需 {'、'.join(fields)}" for name, fields in im.PAYLOAD_REQUIRED.items()
    )
    return (
        "向控制面提交一条 intent。**这是你唯一的写入路径**：动作提案、产物提交、"
        "数据索取都经它。提交先过门禁，不合规时返回 rule 与可操作的 hint，不会执行。\n"
        f"intent_type 取值：{' / '.join(im.INTENT_TYPES)}。\n"
        f"payload 必填字段：{required}。\n"
        f"REQUEST 的 kind 取值：{' / '.join(im.REQUEST_KINDS)}。\n"
        f"ESCALATE 的 hint 取值：{' / '.join(im.ESCALATE_HINTS)}。\n"
        "evidence 为引用的产物字段名列表；提案动作声明了证据要求时必须齐备。\n"
        "阶段与轮号由控制面绑定，不要在 payload 里自报——自报无效。"
    )


def build_tool_catalog(
    role: str,
    *,
    channel: ich.IntentChannel,
) -> list[BaseTool]:
    """按角色构造本次调起可用的工具目录。

    入：``role`` 角色名、``channel`` 已绑定到当前 run 与流程位置的写入通道。
    出：``list[BaseTool]``；角色描述里没声明的工具不会出现在目录里。

    **目录为空是合法结果**（critic 即如此），不是构造失败——独立性要求它无工具。
    """
    from langchain_core.tools import StructuredTool

    spec = reg.role_spec(role)
    if spec is None:
        return []
    allowed = set(spec.tools)
    reader = channel.reader
    tools: list[BaseTool] = []

    if "emit_intent" in allowed:

        async def _emit(
            intent_type: str,
            payload: dict[str, Any] | None = None,
            evidence: list[str] | None = None,
            runtime: Any = None,
        ) -> dict[str, Any]:
            del runtime  # 位置由通道绑定，不从 runtime 取
            return channel.emit(intent_type, payload, evidence)

        tools.append(
            StructuredTool.from_function(
                coroutine=_emit,
                name="emit_intent",
                description=_emit_intent_description(),
            )
        )

    if "get_state" in allowed:

        async def _get_state(runtime: Any = None) -> dict[str, Any]:
            del runtime
            return reader("state", {})

        tools.append(
            StructuredTool.from_function(
                coroutine=_get_state,
                name="get_state",
                description=(
                    "读当前状态投影：阶段、轮号、目标、度量口径、基线吞吐、各采集负载"
                    "有无算子级统计、选中候选、历史各轮裁决、缺失的事实清单。"
                    "**一律拉取，不靠对话记忆**——长上下文里数字必然漂移，而产物是唯一事实。"
                ),
            )
        )

    if "get_artifact" in allowed:

        async def _get_artifact(path: str, runtime: Any = None) -> dict[str, Any]:
            del runtime
            return reader("artifact", {"path": path})

        tools.append(
            StructuredTool.from_function(
                coroutine=_get_artifact,
                name="get_artifact",
                description=(
                    "读 run 目录内的一份产物。path 须是**相对 run 目录**的路径，"
                    "不接受绝对路径、不含 `..`。JSON 会被解析后返回；过大的交付件会"
                    "返回大小与建议而不是内容。"
                ),
            )
        )

    if "why_denied" in allowed:

        async def _why_denied(
            action_name: str | None = None, runtime: Any = None
        ) -> dict[str, Any]:
            del runtime
            return reader("why_denied", {"action_name": action_name})

        tools.append(
            StructuredTool.from_function(
                coroutine=_why_denied,
                name="why_denied",
                description=(
                    "读自己此前被拒的提案（rule + hint）。给 action_name 可只看某个"
                    "动作的。**连续撞同一条 rule 说明没在读 hint**。"
                ),
            )
        )

    return tools
