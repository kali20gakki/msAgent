"""三角色的注册与装配描述。

**本模块只描述"该装什么"，不做框架绑定。** 角色定义（承接哪个阶段、挂哪些工具、读
哪几份 prompt、能用哪些 skill）是纯数据；把它变成一个真能跑的 agent 需要 LLM 网关与
bootstrap 栈，那层经 :class:`AgentRunner` 注入。

分开的理由与写入通道一样：装配描述的全部判断都能单测（谁能用什么工具、越界会不会被
拦），而框架绑定只能在真环境里验——混在一个模块里，前者的可测性会被后者拖累。

**四个角色，三条纪律**（设计 §6）：

* **工具面不同就拆角色**。analyst 要 profiler 工具链，operator 要编译与源码改写
  权限（改动落在工程仓原地，批次 4 定形），越权面完全不同。
* **独立性是机制要求就拆**。critic 必须在不知道 operator 推理过程的独立上下文里只看
  证据，故它**不挂任何工具**、也不走 intent 通道。
* **不按阶段拆角色**。窄上下文来自每轮按阶段装配的 prompt，不来自角色数量；按阶段拆
  会造出一批只差 prompt 的空壳。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from msagent.tuner_orchestrator.agents.prompts import ROLE_BY_PHASE
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac

__all__ = [
    "AGENT_ROLES",
    "AgentOutcome",
    "AgentRequest",
    "AgentRunner",
    "RoleSpec",
    "role_for_phase",
    "role_spec",
]

# 所有角色共用的只读上下文工具。它们是"拉取式上下文"的载体——长参考不进 prompt
# 常驻，由 agent 按需取。
CONTEXT_TOOLS: tuple[str, ...] = ("get_state", "get_artifact", "why_denied")

# 写入工具。**只有一个**：唯一性是分层控制的根基，若 agent 还能从别处创建任务或
# 登记产物，"每次写入都经校验且留痕"这个性质就不成立。
WRITE_TOOLS: tuple[str, ...] = ("emit_intent",)

# 触发工具（P2.7 thin-trigger）。它不是写入：``run_test`` 只能选"测哪一类"，
# 测量的命令、口径与执行全在代码侧——触发权归 agent，执行权归代码。
# bound_analyze/bound_verdict 同一形态（⑥a，10-29 用户：分析判读＝会话工具）：
# 前者无参数全绑定，后者的判读内容归 agent、核验落盘归代码。
# caller_scan 同一形态（⑥d，10-29 用户裁「给通道」）：机制②的调用方反查——
# 树与算子绑定，``term`` 是 agent 的问题焦点，grep 执行在代码侧。各只有一个
# 入口（``tasks/run_test.py`` / ``tasks/bound_tools.py`` /
# ``tasks/caller_tools.py``），不开放成通用"帮我跑个任务"。
TRIGGER_TOOLS: tuple[str, ...] = (
    "run_test",
    "bound_analyze",
    "bound_verdict",
    "caller_scan",
)

# 分析实验沙箱（analyst 放宽刀，第五条触发通道）。同 thin-trigger 形态：agent
# 提供脚本、机器执行、幂等与门禁复用 Dispatcher。**不并进 TRIGGER_TOOLS**：
# 那个元组装给 operator——operator 本就有全量 shell，再给一条受限沙箱通道只
# 会教它绕远路；analysis_run 是 analyst 专属（analyst 无 shell，沙箱是它唯一
# 的「自己动手算」入口）。入口在 ``tasks/lab_tools.py``，与 run_test/bound/
# caller 同一条「不开放成通用跑任务」纪律。
LAB_TOOLS: tuple[str, ...] = ("analysis_run",)


@dataclass(frozen=True)
class RoleSpec:
    """一个角色的装配描述。

    ``tools`` 是**工具名**而非工具对象：本模块不构造工具，只声明该角色够得着哪些。
    ``skills`` 为该角色可见的 skill 模式清单（``category:name``，``*`` 通配）——
    SB1-3 起它是**单一事实源**：session_config 按它物化 skill 进会话目录，
    角色 yml 的 skills patterns 已随 yml 退役迁入此处。
    ``prompt_sources`` 为角色说明的相对路径，装配时与按阶段渲染的提示词拼接。
    """

    name: str
    phases: tuple[str, ...]
    description: str
    tools: tuple[str, ...]
    skills: tuple[str, ...] = ()
    prompt_sources: tuple[str, ...] = ()
    # 经 intent 通道提交；critic 为假——它的 verdict 是同步调用的返回值
    uses_intent_channel: bool = True
    forbidden: tuple[str, ...] = field(default_factory=tuple)
    # 单次调起的图执行步数上限。**按角色给，因为一次调起要做的事量差一个量级。**
    # 真机验出 40 对归因不够：agent 节奏正常（取事实 → 提案被拒 → 读 hint 改对 →
    # 再取事实），但 40 步耗尽时还没走到写产物那一步。一次归因要读 manifest、读
    # profiling 交付件、排占比、定候选、再落盘，而每次工具调用要占两步。
    # 整体超支由调起次数上限（``MAX_AGENT_INVOCATIONS``）那层兜，不靠把这个数压小。
    max_turns: int = 120

    def proposable_actions(self) -> tuple[str, ...]:
        """出：该角色在其承接阶段内可提案的动作名（取自动作目录）。

        不另维护一份清单：角色能提什么由"动作目录 × 阶段 scope"决定，再写一份就会
        与目录漂移，而漂移的那份会被当成权威渲染进 prompt。
        """
        names: list[str] = []
        for phase in self.phases:
            for meta in ac.proposable_in_phase(phase):
                if meta.name not in names:
                    names.append(meta.name)
        return tuple(names)


_ROLES: tuple[RoleSpec, ...] = (
    RoleSpec(
        name="analyst",
        phases=(pm.ATTRIBUTION,),
        description="归因域：瓶颈在哪、是否可落地为算子问题、本轮选哪个候选",
        tools=CONTEXT_TOOLS + WRITE_TOOLS + LAB_TOOLS,
        # TunerAnalyst.yml skills patterns 的迁移面（SB1-3，含漂移修正：旧
        # registry 只有前两条，yml 里另给的三来源映射 skill 从未进 registry
        # ——两处各执一份时 yml 是生效面，现在只剩这一份，按 yml 收编）
        skills=(
            "profiler:*",
            "tuner:hotspot-op-attribution",
            "tuner:glue-waste-elimination",
            "tuner:triton-pattern-cards",
            "basic:*",
            "default:*",
        ),
        prompt_sources=("prompts/roles/analyst.md",),
        # 放宽刀后的边界重述（11-08「要放宽」）：分析计算放开（沙箱 CPU 脚本），
        # 测量不放开（起负载/采数/跑基准/NPU 仍只在控制面）。三条各管一件事：
        # 写入位置、度量主权、结论口径
        forbidden=(
            "在沙箱外写文件（分析实验经 analysis_run，产物落 analysis-lab/）",
            "发起采集、起负载、跑 NPU（测量不经沙箱——env 无卡，torch_npu 即败）",
            "把沙箱数字当测量结论（入池排名的 score_pct 仍须引自控制面采集件）",
        ),
    ),
    RoleSpec(
        name="operator",
        phases=(pm.OPERATOR_TUNING, pm.REDEPLOY),
        description="算子域：瓶颈机制是什么、怎么改、改到什么程度收手、走哪条回灌路径",
        tools=CONTEXT_TOOLS + WRITE_TOOLS + TRIGGER_TOOLS,
        # TunerOperator.yml skills patterns 的迁移面（SB1-3，含漂移修正：旧
        # registry 的 operator:* 通配在 yml 里被刻意收窄为显式清单「避免
        # Operator 侧演进隐式改变本角色能力面」——收编按显式清单，通配撤）
        skills=(
            "operator:ops-performance-tuning",
            "operator:msot-msopprof-operator-profiler",
            "operator:mssanitizer-basic-usage",
            "operator:msdebug-basic-usage",
            "operator:mstx-report-soft-sync",
            "tuner:ascend-op-rebuild",
            "tuner:vllm-operator-e2e-test",
            "tuner:glue-waste-elimination",
            "tuner:triton-pattern-cards",
            "tuner:operator-accuracy-suite-generator",
            "tuner:operator-performance-suite-generator",
            "basic:*",
            "default:*",
        ),
        prompt_sources=("prompts/roles/operator.md",),
        # 第三条原为"worktree 租约外写文件"——那个 worktree 从来没有被创建过（批次 4
        # 开工前扫描查明），改法是工程仓原地改 + 控制面生成 diff 并回退。禁止事项随
        # 之说真话：约束的真实形态是"改动范围"，不是"写入位置"
        # 第一条在 P2.7 后收窄：测量可以经 run_test 触发（执行在代码侧），禁止的
        # 是用 shell 自跑——自跑的数字与基线不同口径，不可比也不可采信
        forbidden=(
            "用 shell 自跑精度/性能测量（测量经 run_test 触发，口径与执行在代码侧）",
            "宣称整网收益",
            "改选中算子涉及文件之外的源码",
        ),
    ),
    RoleSpec(
        name="critic",
        phases=(),  # 不承接阶段：它是 OPERATOR_TUNING 内的一道门禁，不是一段流程
        description="合入门禁：这份证据是否支撑它声称的结论",
        # **无工具**。独立性是门禁前提：它只看传入的证据，不检索、不读文件、不跑命令
        tools=(),
        prompt_sources=("prompts/roles/critic.md",),
        uses_intent_channel=False,
        forbidden=("任何副作用", "读取证据以外的东西"),
    ),
    # 前台入口角色 facade（收意图/报状态/转审批）已随 SB1-5 退役：人面职能
    # 并入监控壳 skill ``/tuner``（skills/monitor/tuner/，起跑/查状态/审批
    # 转达/收工报告），脊柱 CLI（cli.py）保留为内部机制面。三件工具
    # （tuner_run/tuner_status/tuner_approve）同批摘注册，模块体
    # tools/internal/tuner.py 留档（零导入者）。
)

AGENT_ROLES: dict[str, RoleSpec] = {spec.name: spec for spec in _ROLES}


def role_for_phase(phase: str) -> str | None:
    """入：``phase`` 阶段名。出：承接它的角色名；无则为 None。

    与提示词装配共用 :data:`ROLE_BY_PHASE`——两处各写一份必然漂移，而漂移后
    "装配给谁的提示词"与"实际起哪个角色"会对不上。
    """
    return ROLE_BY_PHASE.get(phase)


def role_spec(name: str) -> RoleSpec | None:
    """入：``name`` 角色名。出：其装配描述；无则为 None。"""
    return AGENT_ROLES.get(name)


# ---------------------------------------------------------------- 调起协议


@dataclass
class AgentRequest:
    """一次 agent 调起的全部输入。

    ``prompt`` 是按阶段渲染好的提示词；``role`` 决定工具面与可读 skill；
    ``channel`` 是它唯一的写入路径；``reader`` 是三条只读路径的入口。

    **位置（phase / round_no）由控制面给定并已烘进 prompt**，不交给 agent 自报——
    否则它能声明自己在别的阶段从而绕过阶段 scope 检查。
    """

    role: str
    phase: str
    round_no: int
    prompt: str
    run_dir: Any
    channel: Any
    reader: Any
    deadline: float | None = None
    max_turns: int = 120
    # 同步触发通道（P2.7）：``tasks/run_test.py`` 的 RunTestTrigger，按次构造。
    # None 时 run_test 不进目录——绑定未齐即不可达（见 tools.build_tool_catalog）。
    # 它与 channel 并列是第三个桥：channel 管写入（提案），reader 管只读，tester
    # 管触发（测量）——三条通道各管一类交互，不共用一条
    tester: Any = None
    # bound 工具通道（⑥a）：``tasks/bound_tools.py`` 的 BoundTools，按次构造。
    # None 时 bound_analyze/bound_verdict 不进目录——绑定未齐即不可达
    #（与 tester 同一条纪律，见 tools.build_tool_catalog）
    bound: Any = None
    # 调用方反查通道（⑥d）：``tasks/caller_tools.py`` 的 CallerTools，按次构造。
    # None 时 caller_scan 不进目录——同一条「声明才构造、绑定未齐即不可达」纪律
    caller: Any = None
    # 分析实验沙箱（analyst 放宽刀）：``tasks/lab_tools.py`` 的 LabTools，按次
    # 构造（预算随实例）。None 时 analysis_run 不进目录——同一条纪律
    lab: Any = None
    # 本阶段本轮的第几次调起（从 1 起）。**它进会话标识，故每次调起都是新会话。**
    # 真机验出的后果：标识只按 phase/round 取时，三次调起共用一个会话，第三次恢复的
    # 是第二次的历史——而那段历史里全是"工具不存在"的既有事实。于是修好之后在原地
    # 复验，拿到的仍是失败的表象，且看起来像"修了还是不行"。
    #
    # 不复用会话也与本设计一致：事实一律从状态投影拉取（``get_state``），被拒原因
    # 从事件流拉取（``why_denied``）——两者都不依赖对话记忆，故跨调起的历史只会带来
    # 污染与 token 开销，不带来连续性。
    attempt: int = 1
    # 非交互审批策略：approve（自动放行，不可逆命令仍被否决名单拦下）、reject
    # （一律回拒）、error（不自动应答，调起按失败处理交人工）。auto-agent 无人值守，
    # 默认等不来人，只能是 approve——真机验出默认挂起的代价：HITL 中间件在 execute
    # 前等一个不会来的人，agent 从没能执行过任何命令，而会话以 Interrupt 挂起结束
    # 时 agent_finished 仍报 ok=true。挂起被当成成功，是最隐蔽的不诚实。
    approval_policy: str = "approve"


@dataclass
class AgentOutcome:
    """一次 agent 调起的结果。

    ``ok`` 为假表示调起本身失败（网关不可用、超时、崩溃）——**不是"提案被拒"**：
    被拒是正常结局，由通道答复里的 rule/hint 承载。两者混为一谈会让"模型提了个
    不该提的动作"被当成故障处置。
    """

    ok: bool
    # None 表示"没测到"而非 0 次：异常退出时拿不到消息列表，而"一步没跑"与"跑满
    # 上限后被截断"的处置完全不同。记 0 会把后者伪装成前者
    turns: int | None = None
    intents: int = 0
    accepted: int = 0
    denied: int = 0
    error: str = ""
    detail: str = ""
    # agent 结束时说的最后一段话。**不记它的代价真机付过**：operator 跑了 11 步、
    # 一条 REQUEST、`ok: true`、无 error 就收手了，而"它为什么认为自己做完了"在全部
    # 产物里无从回答——消息列表此前只被用来数长度。计数能说它做了多少，说不出它在想
    # 什么，而早停恰恰是个"想法"问题。
    last_message: str = ""
    # 控制面替 agent 放行过的 execute 命令（审批自动应答的审计面）。无人值守时
    # "谁批准了这条命令"的答案在这里，而不在没人看的对话记录里。
    auto_approved: list[str] = field(default_factory=list)
    # 收尾结构化回账（SB1-2 接线 S1-4）：会话收尾时给的 ``{"handoff_memory": ...}``
    # 五字段对象（或旧形态字符串），经 UPDATE_NOTE 门禁的同一份校验器采纳
    # （agents/runner.py 的 ``_closing_note``）。提不出／不合 schema 为 None——
    # 回账是增益不是门，会话结论不因它翻盘。
    closing_note: Any = None


class AgentRunner(Protocol):
    """调起一个 agent 并等它结束。

    实现方负责把 :class:`AgentRequest` 变成一次真实的 agent 运行（装配工具、起
    会话、喂提示词、循环到它停下），并返回 :class:`AgentOutcome`。

    **同步签名**：控制面的 tick 循环全程同步（sqlite、子进程、HTTP 皆同步），已在
    命令行入口经线程执行。实现方内部若是异步，自行在该线程内收口，不要让异步性
    渗透进控制面。

    **不得抛异常**：调起失败是常态输入（网关抖动、预算耗尽），返回 ``ok=False`` 即可。
    抛异常会让整个 tick 崩掉，而那一步本该可以退回人工接管。
    """

    def __call__(self, request: AgentRequest) -> AgentOutcome: ...
