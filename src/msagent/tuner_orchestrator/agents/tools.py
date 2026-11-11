"""把写入通道与只读通道包成按次绑定的工具面。

claude 底座下（SB1-1/2）工具经 :mod:`~msagent.tuner_orchestrator.agents.spine_mcp`
挂成**会话专属 MCP server**、agent 按名直调——本模块只产**工具规格**
（:func:`session_tools` 按角色声明×绑定在场性裁决可见性），
"写入通道必须绑定到某个 run 与某个流程位置"由构造保证，不靠提示词请它自觉。
``build_tool_catalog`` 保留旧底座（msagent ``run_tool`` 目录）的装配面，两面的
契约等价由 ``test_served_face_equals_the_langchain_face`` 钉住。

**旧底座的接入史照录**（为什么目录那条路不回头）：目录接入点是真机验出来的
不是推出来的——``runtime`` 注入从未生效（形参 ``Any`` 标注永远拿不到），
``get_tool('emit_intent')`` 真机返回 ``not found`` 外加一份控制面工具全不在场
的清单，接入点因此改成 ``initializer.cached_tools_in_catalog`` 那个真正被读的
目录。SB1-1 起换成进程内 MCP server（Hyperloom 同构：Claude 会话只认经 MCP
注册的工具），规格面零改、发现机制换血。

**权限面不由这份工具面决定。** 角色真正的权限面在 claude 会话配置
（:mod:`~msagent.tuner_orchestrator.agents.session_config` 的内置工具配给）里，
不在这里；此处只保证**写入路径只有一条**：``emit_intent`` 是工具面里唯一能改
状态的东西。

每个工具都给显式 ``args_schema``：模型看到的参数表因此不含内部形参。

工具说明里就地展开契约（必填字段、封闭词表、约定落点），与交接提示词里的那份同源。
这样 agent 读到的工具说明与它收到的提示词不会分叉。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

__all__ = ["CATALOG_TOOL_NAMES", "SessionTool", "build_tool_catalog", "session_tools"]

# 本目录可能提供的工具名。与 RoleSpec.tools 的取值域一致——角色描述里写了哪些，
# 这里就能构造出哪些；写了构造不出的名字会在装配时被发现（有用例钉住）。
# run_test 与 bound_analyze/bound_verdict（⑥a）、caller_scan（⑥d）、
# analysis_run（analyst 放宽刀）例外地需要第三种绑定（``tester`` / ``bound`` /
# ``caller`` / ``lab``，同步触发通道）：未绑定时它们不出现在目录里，这不是与
# RoleSpec 漂移——绑定未齐即不可达，同样有用例钉住。code_search（刀B S1-9）
# 同款绑定（``search``，``tasks/code_search_tools.py``）：S1 只声明取值域——
# RoleSpec 未声明、接线层未构造＝dormant（生产零感），绑定窗随 analyst 面接线
# 另定。
CATALOG_TOOL_NAMES: tuple[str, ...] = (
    "emit_intent",
    "get_state",
    "get_artifact",
    "why_denied",
    "run_test",
    "bound_analyze",
    "bound_verdict",
    "caller_scan",
    "analysis_run",
    "code_search",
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
        "被接纳的提案转成任务、**在你当前会话结束后**由派发层统一执行——会话内"
        "不会派发也不会出现执行产物，提交完继续本会话剩余工作或收工即可，"
        "**不要原地等待执行结果**。\n"
        f"intent_type 取值：{' / '.join(im.INTENT_TYPES)}。\n"
        f"payload 必填字段：{required}。\n"
        f"REQUEST 的 kind 取值：{' / '.join(im.REQUEST_KINDS)}。\n"
        f"ESCALATE 的 hint 取值：{' / '.join(im.ESCALATE_HINTS)}。\n"
        "evidence 为引用的产物字段名列表，放在 tool_args 顶层（与 "
        "intent_type/payload 平级）；提案动作声明了证据要求时必须齐备。\n"
        "payload 里没有 evidence 这个位置——放进去门禁读不到（payload.args 里的"
        "同名字段是动作自己的参数，两者不是一回事）。\n"
        "阶段与轮号由控制面绑定，不要在 payload 里自报——自报无效。\n"
        "已登记产物不可改写：勘误/补充走 UPDATE_NOTE，不要直接改其他产物文件——"
        "控制面留有登记副本，越轨改动会被恢复。\n"
        "UPDATE_NOTE 的 handoff_memory 用五字段对象（phase、task_summary、"
        "attempts、failure_evidence、conclusion）——缺字段或带未知键会被门禁"
        "拒收并逐项点名；纯字符串＝旧形态仍合法。"
    )


class _EmitIntentArgs(BaseModel):
    """``emit_intent`` 的参数表。

    显式给 schema（而非由签名推断）有两层作用：模型看到的参数表不含内部形参，
    且 ``run_tool`` 多传的 ``runtime`` 会在校验时被滤掉。
    """

    intent_type: str = Field(description="intent 类型，取封闭词表中的一个")
    payload: dict[str, Any] | None = Field(
        default=None, description="该类型要求的字段；缺字段会被门禁拒并给出 hint"
    )
    evidence: list[str] | None = Field(default=None, description="引用的产物字段名列表")


class _GetStateArgs(BaseModel):
    """``get_state`` 的参数表（无参数）。"""


class _GetArtifactArgs(BaseModel):
    """``get_artifact`` 的参数表。"""

    path: str = Field(description="相对 run 目录的产物路径；不接受绝对路径或 ..")
    offset: int | None = Field(
        default=None,
        description="行窗起点（0 起的行号偏移）；不给则从行首开始",
    )
    limit: int | None = Field(
        default=None,
        description="行窗长度（返回行数上限）；与 offset 配合翻页读大件",
    )
    contains: str | None = Field(
        default=None,
        description="子串过滤：只返回含该子串的行（先过滤后开窗）",
    )


class _WhyDeniedArgs(BaseModel):
    """``why_denied`` 的参数表。"""

    action_name: str | None = Field(
        default=None, description="只看某个动作的拒绝记录；不给则看全部"
    )


def _run_test_description() -> str:
    """出：``run_test`` 的工具说明（契约就地展开）。"""
    return (
        "触发一次控制面测量（P2.7 thin-trigger）：kind=accuracy 跑本轮改动的工程"
        "精度全集，kind=perf 跑同口径 microbench。**测量由控制面执行**——命令、"
        "口径、目录、卡号全部代码侧绑定，与你无关；结论直接落产物，不经你转述。\n"
        "返回的只有：跑没跑成、产物路径、失败说明与下一步指引。**数字要用 "
        "get_artifact 读产物**——工具不回传数字，这是防自证的设计，不是缺陷。\n"
        "只在改码会话（子状态 CANDIDATE_EDIT）里可用；次数上限缺省不设、显式"
        "配置才有（配了超限拒绝并说明）；perf 需要推理服务在运行。\n"
        "两条纪律：**测完别再改码**——提交 op.edit 时校验测量指纹与提交时的工作树"
        "一致，不一致会被拒（先重测再提交）；**精度先行**——perf 会把缺失的精度"
        "结论记为 fail，先 accuracy 后 perf。"
    )


class _RunTestArgs(BaseModel):
    """``run_test`` 的参数表。"""

    kind: str = Field(
        description="测哪一类：accuracy（精度全集）或 perf（同口径 microbench）"
    )


def _bound_analyze_description() -> str:
    """出：``bound_analyze`` 的工具说明（⑥a，契约就地展开）。"""
    return (
        "触发一次 Bound 初筛（⑥a：分析判读是会话工具，执行在控制面）——读当前"
        "采集交付件出候选方向，无参数：算子、轮号、目录全部由控制面绑定。\n"
        "**初筛给的是候选方向不是结论**——初筛读数要用 get_artifact 读"
        "bound_report.json（工具不回传数字，防自证）；补上证据链与置信度后用"
        " bound_verdict 落判读。\n"
        "同一份采集基准下幂等复用——采集参数没变的程序性重提 op.plan（机制"
        "收口等）不算换、复用旧初筛；真换了采集参数（或工程树）再调才会真跑"
        "新交付件、次数账重起。有次数上限。"
    )


def _bound_verdict_description() -> str:
    """出：``bound_verdict`` 的工具说明（⑥a，契约就地展开）。"""
    return (
        "落盘证据化的 Bound 判读（⑥a：判读内容归你，核验与落盘归控制面）。"
        "四要素缺一会被拒收——无证据不得先猜瓶颈：一份没有证据的判定比不落"
        "更糟，后面整条调优路线会建立在一个没人能反驳的结论上。\n"
        "channel 选判读通道（缺省 msopprof＝bound_analyze 初筛路）：msopprof "
        "CLI 覆盖不了该算子（如通信算子无 PipeUtilization CSV）时走 backup "
        "弹性判读路——自己采集（如 torch_npu profiler）或引用 skill 的 "
        "diagnose-* 文档判读，basis 必填（引用的交付件或文档哪一节）。"
        "通道选择与判读依据随判读落盘可回放——审计面不丢。\n"
        "落盘自动盖当前采集纪元戳：真换了采集参数（或工程树）重提 op.plan 后"
        "旧判读才过期，提交时被按纪元失配拒收——须在新交付件上重新初筛"
        "（bound_analyze）与本判读；采集参数没变的程序性重提不推进纪元，判读"
        "照常顶账。"
    )


class _BoundAnalyzeArgs(BaseModel):
    """``bound_analyze`` 的参数表（无参数：位置由控制面绑定）。"""


class _BoundVerdictArgs(BaseModel):
    """``bound_verdict`` 的参数表。"""

    bound: str = Field(description="Bound 结论（如 memory_bound / compute_bound）")
    evidence: str = Field(
        description="支撑该结论的证据链——引用初筛读数里的具体数字与出处"
    )
    confidence: float = Field(description="置信度，0 到 1")
    counter_evidence: str | None = Field(
        default=None, description="反证或不支持该结论的观测；没有可不给"
    )
    channel: str = Field(
        default="msopprof",
        description="判读通道：msopprof＝bound_analyze 初筛路（缺省）；"
        "backup＝CLI 覆盖不了该算子时的弹性判读路（自己采集或引用 "
        "diagnose-* 文档）",
    )
    basis: str | None = Field(
        default=None,
        description="判读依据——backup 通道必填：引用的交付件（如 "
        "torch_npu profiler 交付件）或 diagnose-* 文档的哪一节，"
        "随判读落盘供审计回放",
    )


def _caller_scan_description() -> str:
    """出：``caller_scan`` 的工具说明（⑥d，契约就地展开）。"""
    return (
        "反查算子调用方（⑥d：机制②的会话内通道）——在工程树里 grep 引用该算子"
        "或指定符号的每一行，清单逐条给文件、行号与命中行。\n"
        "**清单在产物里，用 get_artifact 读**——工具只回产物路径不回清单"
        "（与 bound 初筛同一条防自证纪律）。树与算子由控制面绑定：grep 的是 "
        "op.plan 落盘 work_dir 的那棵工程树，缺省查算子名；``term`` 可换更具体"
        "的符号沿包装链上溯（谁调了调用方）。\n"
        "同一搜索词同一次采集下幂等复用，换词即新任务；有次数上限。改码后的"
        "验证走 run_test——反查是发现工具，不是测量。"
    )


class _CallerScanArgs(BaseModel):
    """``caller_scan`` 的参数表。"""

    term: str | None = Field(
        default=None,
        description="搜索词；缺省查算子名。换更具体的符号可沿包装链上溯",
    )


def _analysis_run_description() -> str:
    """出：``analysis_run`` 的工具说明（analyst 放宽刀，契约就地展开）。"""
    return (
        "在 CPU 沙箱里跑一段你自己写的分析脚本（analyst 放宽刀：分析计算放开、"
        "测量不放开）。files 给文件名→内容（最多 32 件、单件 256KB、总量 2MB），"
        "entry 指定入口文件名，timeout_sec 缺省 300、上限 900。\n"
        "**沙箱事实**：cwd 焊死在 run 目录旁的实验目录里（run 目录在 `../..`，"
        "已采交付件按相对路径自由读入验算）；写侧只在沙箱目录内——写沙箱外"
        "（工程树、已登记产物）任务即失败；**无 NPU**（env 清空可见卡，torch_npu "
        "初始化即败——CPU 分析环境的设计形态，别在脚本里 import 它）；依赖优先"
        "标准库。\n"
        "返回带 exit_code/stderr_tail 等 4KB 预览——沙箱输出是你的推演不是控制面"
        "测量，直接回传（防自证纪律不适用）；全量输出与每个脚本的 sha256 落 "
        "lab_result.json，get_artifact 可读。\n"
        "幂等：同 files+entry+timeout 复用旧结果，改一个字才是新实验；本会话有"
        "次数上限（缺省 20）。\n"
        "**主权纪律**：沙箱产物是辅助证据（定向假设、敏感性验算、解析 roofline）"
        "——入池排名的 score_pct 仍须引自控制面采集件；结论与排行冲突时写 "
        "key_findings 或 ESCALATE，不得静默改序。"
    )


class _AnalysisRunArgs(BaseModel):
    """``analysis_run`` 的参数表。"""

    files: dict[str, str] = Field(
        description="文件名→内容（相对名，可含子目录）；entry 须是其中之一"
    )
    entry: str = Field(description="入口脚本文件名（机器以 python 跑它）")
    timeout_sec: int = Field(
        default=300, description="执行超时秒数，缺省 300、上限 900"
    )


def _code_search_description() -> str:
    """出：``code_search`` 的工具说明（刀B S1-9，契约就地展开——真机 27 条
    字段名错误的教训：契约写在真正需要它的位置）。"""
    return (
        "在工程树里做一次只读源码检索（刀B：analyst 源码检索面）——按**子串**找"
        "引用，逐条给文件、行号与命中行。\n"
        "**pattern 是字面量子串、不是正则**：给符号名/短句（算子名、函数名、宏、"
        "报错里的关键字），别给 pattern 语法——正则元字符按字面匹配。"
        "``path_glob`` 可选（fnmatch 形、按各树内相对路径，如 ``*.cc``），用于"
        "把范围收窄到某类文件。\n"
        "检索哪几棵树由控制面绑定（接线层定的工程树集），你只给搜索词。同一 "
        "pattern＋glob＋树集幂等复用旧清单，改一个字才是新检索；**零命中也算成功"
        "——「树里没有」本身是证据**；本会话有次数上限（缺省 12）。\n"
        "返回带 matches 计数与前几条预览；全量清单落 run 目录内 "
        "code-search/<task_id>.json，用 get_artifact 读。命中清单是判读线索不是"
        "结论：入池排名的 score_pct 仍须引自控制面采集件（沙箱/检索产物同一条"
        "主权纪律）。"
    )


class _CodeSearchArgs(BaseModel):
    """``code_search`` 的参数表。"""

    pattern: str = Field(description="搜索子串（字面量，不是正则）")
    path_glob: str | None = Field(
        default=None,
        description="可选路径过滤（fnmatch 形，按树内相对路径，如 ``*.cc``）",
    )


@dataclass(frozen=True)
class SessionTool:
    """会话工具骨架：名、契约文、底层可调用、参数表——两个渲染面共用的单源。

    langchain 目录（:func:`build_tool_catalog`，旧底座）与脊柱 MCP server
    （:mod:`.spine_mcp`，claude 底座）从同一份骨架渲染各自的传输形态；工具的
    可见性、契约文、参数表、转发语义只在这一处定义。两渲染面各写一份＝两个
    事实源，那正是本 dataclass 要消灭的东西——SB1-1 的「工具清单与权限语义
    零改」据此成立：换底座只换传输形态，不换契约。
    """

    name: str
    description: str
    fn: Any  # async 可调用；签名与 args_model 字段一致（FastMCP 据签名校验实参）
    args_model: type[BaseModel] | None


def session_tools(
    role: str,
    *,
    channel: ich.IntentChannel,
    tester: Any | None = None,
    bound: Any | None = None,
    caller: Any | None = None,
    lab: Any | None = None,
    search: Any | None = None,
) -> list[SessionTool]:
    """按角色与绑定在场性给出会话工具集——**唯一可见性源**。

    入：``role`` 角色名、``channel`` 已绑定到当前 run 与流程位置的写入通道、
    ``tester`` 同步触发通道（``tasks/run_test.py`` 的 :class:`RunTestTrigger`，
    按次构造）、``bound`` bound 工具通道、``caller`` 调用方反查通道（⑥d）、
    ``lab`` 分析实验沙箱（``tasks/lab_tools.py`` 的 :class:`LabTools`，按次
    构造）、``search`` 只读源码检索（``tasks/code_search_tools.py``，刀B
    S1-9——未接线＝dormant）。
    出：会话工具骨架列表。角色描述里没声明的工具不在其中；声明了但绑定未齐
    的也不在——**绑定未齐即不可达**，这不是与 RoleSpec 漂移，同样有用例钉住。

    **返回空列表是合法结果**（critic 即如此），不是构造失败——独立性要求它
    无工具。``run_test`` 的执行权在控制面，绑定未齐即不可达——与"位置由
    控制面绑定"是同一条纪律的另一种形态。
    """
    spec = reg.role_spec(role)
    if spec is None:
        return []
    allowed = set(spec.tools)
    reader = channel.reader
    out: list[SessionTool] = []

    if "emit_intent" in allowed:

        async def _emit(
            intent_type: str,
            payload: dict[str, Any] | None = None,
            evidence: list[str] | None = None,
        ) -> dict[str, Any]:
            return channel.emit(intent_type, payload, evidence)

        out.append(
            SessionTool(
                name="emit_intent",
                description=_emit_intent_description(),
                fn=_emit,
                args_model=_EmitIntentArgs,
            )
        )

    if "get_state" in allowed:

        async def _get_state() -> dict[str, Any]:
            return reader("state", {})

        out.append(
            SessionTool(
                name="get_state",
                description=(
                    "读当前状态投影：阶段、轮号、目标、度量口径、基线吞吐、各采集负载"
                    "有无算子级统计、选中候选、历史各轮裁决、缺失的事实清单。"
                    "**一律拉取，不靠对话记忆**——长上下文里数字必然漂移，而产物是唯一事实。"
                ),
                fn=_get_state,
                args_model=_GetStateArgs,
            )
        )

    if "get_artifact" in allowed:

        async def _get_artifact(
            path: str,
            offset: int | None = None,
            limit: int | None = None,
            contains: str | None = None,
        ) -> dict[str, Any]:
            return reader(
                "artifact",
                {
                    "path": path,
                    "offset": offset,
                    "limit": limit,
                    "contains": contains,
                },
            )

        out.append(
            SessionTool(
                name="get_artifact",
                description=(
                    "读 run 目录内的一份产物。path 须是**相对 run 目录**的路径，"
                    "不接受绝对路径、不含 `..`。JSON 会被解析后返回；过大的交付件会"
                    "返回大小与建议而不是内容。\n"
                    "大件切片（offset/limit/contains 三个参数都可选）：offset 是"
                    " 0 起的行号偏移、limit 是返回行数上限（两者配合翻页），contains"
                    " 只保留含该子串的行（先过滤后开窗）——返回里带 total_lines/"
                    "returned_lines/truncated_by_size，翻页用 offset 前移；切片"
                    "读出量仍受单次上限约束，超限停在行边界而不是拒绝。\n"
                    "MB 级 shape 明细（operator_details 等）优先读解析期伴生的"
                    " op_shape_topn.csv 预聚合摘要（<100KB，在场分析件清单里可见），"
                    "要更细再切片。"
                ),
                fn=_get_artifact,
                args_model=_GetArtifactArgs,
            )
        )

    if "why_denied" in allowed:

        async def _why_denied(action_name: str | None = None) -> dict[str, Any]:
            return reader("why_denied", {"action_name": action_name})

        out.append(
            SessionTool(
                name="why_denied",
                description=(
                    "读自己此前被拒的提案（rule + hint）。给 action_name 可只看某个"
                    "动作的。**连续撞同一条 rule 说明没在读 hint**。"
                ),
                fn=_why_denied,
                args_model=_WhyDeniedArgs,
            )
        )

    if "run_test" in allowed and tester is not None:

        async def _run_test(kind: str) -> dict[str, Any]:
            # 同步调用（与 channel.emit 同款形态）：阻塞在事件循环里直到测量完成
            # ——这正是"同步触发"的设计（见 tasks/run_test.py 模块头）
            return tester(kind)

        out.append(
            SessionTool(
                name="run_test",
                description=_run_test_description(),
                fn=_run_test,
                args_model=_RunTestArgs,
            )
        )

    if "bound_analyze" in allowed and bound is not None:

        async def _bound_analyze() -> dict[str, Any]:
            # 同步触发同款（tasks/bound_tools.py）：初筛以秒到分钟计，
            # 阻塞在事件循环里直到执行完成
            return bound.analyze()

        out.append(
            SessionTool(
                name="bound_analyze",
                description=_bound_analyze_description(),
                fn=_bound_analyze,
                args_model=_BoundAnalyzeArgs,
            )
        )

    if "bound_verdict" in allowed and bound is not None:
        # 形参名与 args_schema 字段一致（agent 传参按字段名）；两个判读通道字段
        # （channel/basis）直传 underlying verdict——此前闭包漏收这两参，会话面
        # 走 backup 通道即 TypeError：schema 承诺了而闭包不认，属「文档面与
        # 执行面分叉」（辩点 4 的 backup 判读路经会话工具结构性不可达），
        # 随 SB1-1 单源化一并修，双向对照钉测试。外层通道对象取别名再进闭包
        bound_channel = bound

        async def _bound_verdict(
            bound: str,
            evidence: str,
            confidence: float,
            counter_evidence: str | None = None,
            channel: str = "msopprof",
            basis: str | None = None,
        ) -> dict[str, Any]:
            return bound_channel.verdict(
                bound,
                evidence,
                confidence,
                counter_evidence,
                channel=channel,
                basis=basis,
            )

        out.append(
            SessionTool(
                name="bound_verdict",
                description=_bound_verdict_description(),
                fn=_bound_verdict,
                args_model=_BoundVerdictArgs,
            )
        )

    if "caller_scan" in allowed and caller is not None:

        async def _caller_scan(term: str | None = None) -> dict[str, Any]:
            # 同步触发同款（tasks/caller_tools.py）：grep 以秒计，阻塞在事件
            # 循环里直到清单落盘。形参名与 args_schema 字段一致，与外层通道
            # 参数名（``caller``）不同名，无需取别名
            return caller.scan(term)

        out.append(
            SessionTool(
                name="caller_scan",
                description=_caller_scan_description(),
                fn=_caller_scan,
                args_model=_CallerScanArgs,
            )
        )

    if "analysis_run" in allowed and lab is not None:

        async def _analysis_run(
            files: dict[str, str], entry: str, timeout_sec: int = 300
        ) -> dict[str, Any]:
            # 同步触发同款（tasks/lab_tools.py）：CPU 分析脚本以秒到分钟计，
            # 阻塞在事件循环里直到实验完成。形参名与 args_schema 字段一致，
            # 与外层通道参数名（``lab``）不同名，无需取别名
            return lab.run(files, entry, timeout_sec)

        out.append(
            SessionTool(
                name="analysis_run",
                description=_analysis_run_description(),
                fn=_analysis_run,
                args_model=_AnalysisRunArgs,
            )
        )

    if "code_search" in allowed and search is not None:

        async def _code_search(
            pattern: str, path_glob: str | None = None
        ) -> dict[str, Any]:
            # 同步触发同款（tasks/code_search_tools.py）：子串检索以秒计，
            # 阻塞在事件循环里直到清单落盘。形参名与 args_schema 字段一致，
            # 与外层通道参数名（``search``）不同名，无需取别名
            return search.search(pattern, path_glob)

        out.append(
            SessionTool(
                name="code_search",
                description=_code_search_description(),
                fn=_code_search,
                args_model=_CodeSearchArgs,
            )
        )

    return out


def build_tool_catalog(
    role: str,
    *,
    channel: ich.IntentChannel,
    tester: Any | None = None,
    bound: Any | None = None,
    caller: Any | None = None,
    lab: Any | None = None,
    search: Any | None = None,
) -> list[BaseTool]:
    """按角色构造本次调起可用的控制面工具（langchain 渲染面，契约零改）。

    入参与 :func:`session_tools` 同义（见彼处）。出：``list[BaseTool]``。
    可见性、契约文、参数表、转发语义全部来自 :func:`session_tools` 单源，
    本函数只做 ``StructuredTool`` 渲染——旧底座（msagent agent framework 的
    ``run_tool`` 目录）与新底座（claude 会话经 :mod:`.spine_mcp`）看的是
    同一份契约。

    **返回空列表是合法结果**（critic 即如此），不是构造失败。
    """
    from langchain_core.tools import StructuredTool

    return [
        StructuredTool.from_function(
            coroutine=spec.fn,
            name=spec.name,
            description=spec.description,
            args_schema=spec.args_model,
        )
        for spec in session_tools(
            role,
            channel=channel,
            tester=tester,
            bound=bound,
            caller=caller,
            lab=lab,
            search=search,
        )
    ]
