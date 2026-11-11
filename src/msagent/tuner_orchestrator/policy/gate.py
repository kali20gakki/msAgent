"""PolicyGate：intent 的双层校验。

两层分工明确：

* **准入层**（4 项）回答"你现在能不能提这个"——intent 类型是否已知、payload 必填
  字段是否齐备、动作是否可提案、动作是否在当前阶段 scope 内。
* **产物层**（6 项）回答"你提交或引用的东西合不合规"——证据字段是否齐备、路径是否
  在 run 目录沙箱内、是否含路径穿越、产物类型是否已知、产物路径是否落在约定位置、
  升级方向与索取类别是否取自词表。

**拒绝分两类，本模块只产生软拒绝。** 动作越界、字段缺失、路径越界属于 AI 可以
自己改正的事，故写 observation（含 ``rule`` + 可操作 ``hint``）回灌给它下一轮自纠，
**不进 BLOCKED、不计入失败、不触发停止**。硬阻塞（缺输入、环境故障、审批未决、
口径不一致、产物损坏）由阶段谓词判定，与本模块无关。

把"LLM 越界"送进需人介入的阻塞态是上一版设计的错误：模型偶尔提个不该提的动作是
常态而非故障，停机等人处置会让无人值守闭环形同虚设。

**hint 必须可操作。** 只说"动作不可提案"没有用；要说清这个动作由谁执行、结果在哪
取、当前阶段能提的是哪几个。本模块的全部价值在 hint 的质量上——它是 AI 唯一的
纠错信息源。

本模块是纯函数：入参为 intent 与一份状态投影，无 IO、无副作用，故可完整单测，
也可对历史 intent 重放以定位"校验规则变更影响了哪些历史提案"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.policy import actions as ac

__all__ = [
    "ADMISSION_RULES",
    "PRODUCT_RULES",
    "PolicyDecision",
    "PolicyDenial",
    "validate_intent",
]

# 准入层规则名（4 项）。规则名进事件流，故取值须稳定——它是事后审计"AI 常撞哪道
# 门"的分组键。
ADMISSION_RULES: tuple[str, ...] = (
    "unknown_intent_type",
    "payload_incomplete",
    "coordinator_managed_action",
    "action_not_in_phase",
)

# 产物层规则名（7 项）
PRODUCT_RULES: tuple[str, ...] = (
    "evidence_incomplete",
    # 动作参数缺失。与 evidence_incomplete 分成两条规则而非合并：规则名是事后审计
    # "AI 常撞哪道门"的分组键，而"不知道据什么判断"与"没说作用在谁身上"是两类不同
    # 的失误，合并会让分组失真。
    "args_incomplete",
    "path_outside_run_dir",
    "path_traversal",
    "unknown_artifact_type",
    "artifact_path_mismatch",
    "unknown_vocabulary_value",
)


@dataclass(frozen=True)
class PolicyDenial:
    """一次软拒绝。

    ``rule`` 取自 :data:`ADMISSION_RULES` 或 :data:`PRODUCT_RULES`，用于审计分组；
    ``hint`` 是给 AI 的可操作指引，必须说清"接下来该怎么做"而非只说"这样不行"。
    """

    rule: str
    hint: str
    field_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供 ``policy_denial`` 事件与被拒历史）。"""
        payload: dict[str, Any] = {"rule": self.rule, "hint": self.hint}
        if self.field_name:
            payload["field"] = self.field_name
        return payload


@dataclass(frozen=True)
class PolicyDecision:
    """校验结论。

    ``allowed`` 为真表示可交路由器转成任务；为假时 ``denials`` 非空。
    **一次返回全部不合规项而非只报第一条**：逐条反馈等于让 AI 每轮只改一个字段，
    一个缺三项的提案要三轮才能对——交接边界的 27 条错误正是这个教训的来源。
    """

    allowed: bool
    denials: tuple[PolicyDenial, ...] = field(default_factory=tuple)

    @property
    def rules(self) -> tuple[str, ...]:
        """出：被触发的规则名（去重保序）。"""
        seen: list[str] = []
        for item in self.denials:
            if item.rule not in seen:
                seen.append(item.rule)
        return tuple(seen)

    def observation(self) -> str:
        """出：回灌给 AI 的 observation 文本；通过时为空串。

        逐条列出 ``rule`` 与 ``hint``——AI 读到的就是这段，故格式即接口。
        """
        if self.allowed:
            return ""
        lines = [f"提案未通过校验（{len(self.denials)} 项），本次未执行："]
        for item in self.denials:
            where = f"（{item.field_name}）" if item.field_name else ""
            lines.append(f"  rule: {item.rule}{where}")
            lines.append(f"  hint: {item.hint}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供事件落盘）。"""
        return {
            "allowed": self.allowed,
            "denials": [item.to_dict() for item in self.denials],
        }


def validate_intent(
    intent: im.Intent, *, available_evidence: set[str] | None = None
) -> PolicyDecision:
    """校验一条 intent。

    入：``intent`` 提交内容；``available_evidence`` 本阶段当前可引用的产物字段名
    集合（由状态投影给出，缺省表示不校验证据齐备性——仅用于尚未接入投影的调用方）。
    出：:class:`PolicyDecision`。

    **不抛异常**：非法提交是常态输入而非错误，必须能被记录下来。
    """
    denials: list[PolicyDenial] = []
    denials.extend(_check_admission(intent))
    # 准入不过时不再查产物层：动作名都不合法，再说"证据不齐"只会干扰自纠方向
    if not denials:
        denials.extend(_check_products(intent, available_evidence))
    return PolicyDecision(allowed=not denials, denials=tuple(denials))


# ---------------------------------------------------------------- 准入层


def _check_admission(intent: im.Intent) -> list[PolicyDenial]:
    """准入层 4 项检查。入：``intent``。出：软拒绝列表。"""
    denials: list[PolicyDenial] = []

    # 1. intent 类型已知
    if intent.intent_type not in im.INTENT_TYPES:
        return [
            PolicyDenial(
                "unknown_intent_type",
                f"intent_type={intent.intent_type!r} 不存在；可用："
                + " / ".join(im.INTENT_TYPES),
                "intent_type",
            )
        ]

    # 2. payload 必填字段齐备
    missing = im.missing_payload_fields(intent)
    for key in missing:
        required = im.PAYLOAD_REQUIRED.get(intent.intent_type, ())
        denials.append(
            PolicyDenial(
                "payload_incomplete",
                f"{intent.intent_type} 的 payload 缺 {key}；必填字段："
                + "、".join(required),
                key,
            )
        )
    if missing:
        return denials  # 字段都没齐，动作名很可能也没有，不必继续

    # 回账结构化（v7 S2d 接线 S1-4 校验器）：UPDATE_NOTE 的 handoff_memory 为
    # dict 时走封闭词表——五字段必填、未知顶层键拒绝（``im.validate_handoff_note``
    # 单点判据）。宽松接纳自由键，回账面就退化成第二份无人对账的自由文本；
    # 纯字符串＝旧形态照旧合法（schema 落地不强制翻版）
    if intent.intent_type == im.UPDATE_NOTE:
        for problem in im.validate_handoff_note(intent.payload):
            denials.append(
                PolicyDenial("malformed_handoff_note", problem, "handoff_memory")
            )
        return denials

    if intent.intent_type != im.PROPOSE_ACTION:
        return denials

    name = intent.action_name
    meta = ac.action(name)

    # 3. 动作存在且可提案
    if meta is None:
        # 意图类型名被当动作名时当场说破两个轴（a30 家族，serial 4 第三次复发）：
        # 拒词只报「不在目录」时，agent 下一轮往往换个同样不存在的动作名再撞；
        # freeze 文案指路 SUBMIT_RESULT、它照字面塞进 action_name 就是这么撞的
        axis_note = ""
        if name in im.INTENT_TYPES:
            axis_note = (
                f"{name} 是独立意图类型（intent_type），不是动作名（action_name），"
                f"不要塞进 PROPOSE_ACTION 的 action_name；以 intent_type={name} 提交"
            )
            if name == im.SUBMIT_RESULT:
                axis_note += "，payload 必填字段：artifact_type、path"
            axis_note += "。"
        return [
            PolicyDenial(
                "coordinator_managed_action",
                f"动作 {name!r} 不在动作目录内。{axis_note}本阶段可提案："
                + _proposable_hint(intent.phase),
                "action_name",
            )
        ]
    if not meta.proposable:
        return [
            PolicyDenial(
                "coordinator_managed_action",
                f"{name} 由协调器执行，不接受提案"
                f"（{meta.description}）。需要它的结果请用 REQUEST；"
                f"本阶段可提案：{_proposable_hint(intent.phase)}",
                "action_name",
            )
        ]

    # 4. 动作在当前阶段 scope 内
    if not meta.available_in(intent.phase):
        return [
            PolicyDenial(
                "action_not_in_phase",
                f"{name} 只在 {'/'.join(meta.phase_scope)} 阶段可用，"
                f"当前为 {intent.phase}；本阶段可提案："
                + _proposable_hint(intent.phase),
                "action_name",
            )
        ]

    return denials


def _proposable_hint(phase: str) -> str:
    """入：``phase`` 阶段名。出：该阶段可提案动作的清单文本。

    拒绝时一并给出"那我现在能提什么"——没有这一句，AI 只知道此路不通，不知道
    哪条路通，下一轮往往换个同样不可提案的动作再撞一次。
    """
    names = [m.name for m in ac.proposable_in_phase(phase)]
    if not names:
        return f"{phase} 阶段无可提案动作（全部动作由协调器直派）"
    return " / ".join(names)


# ---------------------------------------------------------------- 产物层


def _check_products(
    intent: im.Intent, available_evidence: set[str] | None
) -> list[PolicyDenial]:
    """产物层 6 项检查。入：``intent``、``available_evidence``。出：软拒绝列表。"""
    denials: list[PolicyDenial] = []

    # 5. 证据字段齐备（形式校验：查引没引，不查引得对不对）
    if intent.intent_type == im.PROPOSE_ACTION:
        meta = ac.action(intent.action_name)
        if meta is not None and meta.args_required:
            # 5′. 动作参数齐备。**与 evidence 分开查**：evidence 是"据什么判断"，
            # args 是"作用在谁身上"，两者缺失的后果不同，hint 也不同。
            #
            # 真机验出少了这一项的后果：三条提案的 evidence 全给对、门禁判合格、
            # 路由成任务、派发，**执行器才说"缺少算子名"**。于是任务以
            # contract_violation 失败，而 agent 侧 denied 为 0——它收到的反馈全是
            # "提案被接纳"。**而执行器的拒绝不走 policy_denial，故自纠回路在这里断开。**
            # **读路由真正取参数的那个位置**（``payload.args``），不是 payload 顶层。
            # 第一版查了顶层，于是门禁说齐了而路由取到空字典——两个地方对"参数在哪"
            # 有两套理解，正是这次要修的那类缺陷本身。
            supplied = intent.payload.get("args")
            supplied = supplied if isinstance(supplied, dict) else {}
            absent_args = [
                key
                for key in meta.args_required
                if supplied.get(key) in (None, "", [], {})
            ]
            for group in meta.args_any_of:
                if not any(
                    supplied.get(key) not in (None, "", [], {}) for key in group
                ):
                    denials.append(
                        PolicyDenial(
                            "args_incomplete",
                            f"{meta.name} 需 payload.args 里给出 "
                            f"{' 或 '.join(group)} 之一；当前都没给",
                            "payload.args",
                        )
                    )
            if absent_args:
                denials.append(
                    PolicyDenial(
                        "args_incomplete",
                        f"{meta.name} 需 payload.args 含 "
                        f"{'、'.join(meta.args_required)}；当前缺 "
                        f"{'、'.join(absent_args)}。"
                        "这些是动作**作用的对象**（不是证据：证据说你据什么判断，"
                        "参数说这个动作落在谁身上）。"
                        "put 在 payload 的 args 子字典里，形如 "
                        '{"action_name": "...", "args": {...}}',
                        "payload.args",
                    )
                )
        if meta is not None and meta.evidence_required:
            cited = set(intent.evidence)
            absent = [k for k in meta.evidence_required if k not in cited]
            if absent:
                # evidence 塞进 payload 是三层同名里最阴的一种（intent.evidence 是
                # 门禁查的引用列表；payload.evidence 是不存在的槽；payload.args.evidence
                # 是动作自己的参数）。只说"缺"，agent 会去 REQUEST 产物而不是挪位置
                # ——真机 a13 正是这么被引偏，拐进框架反向工程被审批护栏击杀
                if "evidence" in (intent.payload or {}):
                    denials.append(
                        PolicyDenial(
                            "evidence_incomplete",
                            "evidence 放错位置了：引用列表要放在 tool_args 顶层"
                            "（与 intent_type/payload 平级），不是 payload 里——"
                            "payload 里那份门禁读不到。把 payload.evidence 的内容"
                            "挪到顶层 evidence 再提（payload.args.evidence 是动作"
                            "自己的参数，照常给，两者不是一回事）",
                            "evidence",
                        )
                    )
                denials.append(
                    PolicyDenial(
                        "evidence_incomplete",
                        f"{meta.name} 需 evidence 含 "
                        f"{'、'.join(meta.evidence_required)}；当前缺 "
                        f"{'、'.join(absent)}。evidence 是 tool_args 顶层的引用列表"
                        "（引用的产物字段名，与 intent_type/payload 平级）。"
                        "用 REQUEST 取对应产物后再提案",
                        "evidence",
                    )
                )
            if available_evidence is not None:
                unavailable = [
                    k for k in cited if k not in available_evidence and k in absent
                ]
                for key in unavailable:
                    denials.append(
                        PolicyDenial(
                            "evidence_incomplete",
                            f"evidence 引用的 {key} 当前阶段还取不到——"
                            "它由前序步骤产出，先确认该步已完成",
                            "evidence",
                        )
                    )

    # 6/7. 路径沙箱与路径穿越
    raw_path = intent.payload.get("path")
    if isinstance(raw_path, str) and raw_path:
        denials.extend(_check_path(raw_path))

    # 8/9. 产物类型与约定落点
    if intent.intent_type == im.SUBMIT_RESULT:
        denials.extend(_check_artifact(intent))

    # 10. 封闭词表取值
    denials.extend(_check_vocabulary(intent))

    return denials


def _check_path(raw: str) -> list[PolicyDenial]:
    """入：``raw`` intent 给出的产物路径。出：软拒绝列表。

    路径必须是 **run 目录内的相对路径**。只查形式不碰文件系统：门禁是纯函数，
    而"文件是否存在"属任务门禁（派发前查），两道门分工不同。
    """
    denials: list[PolicyDenial] = []
    text = raw.replace("\\", "/")

    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        denials.append(
            PolicyDenial(
                "path_outside_run_dir",
                f"path={raw!r} 是绝对路径；产物一律写 run 目录内的相对路径"
                "（如 round-1/hotspots.json），由控制面拼接根目录",
                "path",
            )
        )
        return denials

    parts = PurePosixPath(text).parts
    if ".." in parts:
        denials.append(
            PolicyDenial(
                "path_traversal",
                f"path={raw!r} 含 `..`，会写到 run 目录之外；产物只能落在 run 目录内",
                "path",
            )
        )
    if "~" in text:
        denials.append(
            PolicyDenial(
                "path_outside_run_dir",
                f"path={raw!r} 含 `~`，指向用户主目录；产物只能落在 run 目录内",
                "path",
            )
        )
    return denials


def _check_artifact(intent: im.Intent) -> list[PolicyDenial]:
    """入：``intent`` 一条 ``SUBMIT_RESULT``。出：软拒绝列表。

    产物类型取自词表，且路径须落在该类型的约定位置——位置自选会使同一类产物散落
    各处，消费方只能扫目录找，而扫目录猜输入是本系统明令禁止的。
    """
    denials: list[PolicyDenial] = []
    kind = str(intent.payload.get("artifact_type") or "")
    template = im.ARTIFACT_TYPES.get(kind)
    if template is None:
        return [
            PolicyDenial(
                "unknown_artifact_type",
                f"artifact_type={kind!r} 不存在；可提交："
                + " / ".join(sorted(im.ARTIFACT_TYPES)),
                "artifact_type",
            )
        ]

    expected = template.format(round=intent.round_no)
    actual = str(intent.payload.get("path") or "").replace("\\", "/")
    if actual and actual != expected:
        denials.append(
            PolicyDenial(
                "artifact_path_mismatch",
                f"{kind} 的约定落点是 {expected}，当前给的是 {actual}；"
                "落点固定是为了让消费方直接读取，而不必扫目录找",
                "path",
            )
        )
    return denials


def _check_vocabulary(intent: im.Intent) -> list[PolicyDenial]:
    """入：``intent``。出：封闭词表取值不合法的软拒绝列表。"""
    denials: list[PolicyDenial] = []
    if intent.intent_type == im.ESCALATE:
        hint = str(intent.payload.get("hint") or "")
        if hint not in im.ESCALATE_HINTS:
            denials.append(
                PolicyDenial(
                    "unknown_vocabulary_value",
                    f"hint={hint!r} 不在可建议的升级方向内；可用："
                    + " / ".join(im.ESCALATE_HINTS),
                    "hint",
                )
            )
    if intent.intent_type == im.REQUEST:
        kind = str(intent.payload.get("kind") or "")
        if kind not in im.REQUEST_KINDS:
            denials.append(
                PolicyDenial(
                    "unknown_vocabulary_value",
                    f"kind={kind!r} 不是可索取的类别；可用："
                    + " / ".join(im.REQUEST_KINDS),
                    "kind",
                )
            )
    return denials
