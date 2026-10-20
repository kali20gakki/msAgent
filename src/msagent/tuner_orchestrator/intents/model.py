"""Intent 契约：AI 会话向控制面写入的唯一路径。

通道 B（判断类阶段）的 AI 会话不直接派任务、不直接写产物索引，一切经 intent
提交，由 PolicyGate 校验后再由路由器转成任务。这样"AI 想做什么"与"系统实际做了
什么"始终是两条可分别审计的记录。

六种 intent（Hyperloom 有 11 种，此处按需裁剪）：

===================  ====================================================
``PROPOSE_ACTION``   提案执行当前阶段的可提案动作
``SUBMIT_RESULT``    提交阶段产物（候选清单、bound 判定、shape 清单）
``REQUEST``          向协调器**索取** internal-only 动作的结果（不是发起执行）
``ESCALATE``         建议跳阶段或加预算
``UPDATE_NOTE``      宏循环边界的交接摘要
``ABORT``            主动放弃本阶段
===================  ====================================================

``REQUEST`` 与 ``PROPOSE_ACTION`` 的区别是本契约的要害：度量类动作不可提案，
但 AI 需要它们的**结果**。若没有 ``REQUEST``，AI 要么反复提案被拒、要么自己跑一遍
度量——后者直接破坏度量主权。所以给它一条合法的索取通道。

**critic 不走 intent 通道**：其 verdict 是 CRITIC_GATE 同步调用的返回值。走通道
意味着 operator 可能通过伪造 intent 自我批准，而同步调用的排他性由构造保证。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ARTIFACT_TYPES",
    "ESCALATE_HINTS",
    "INTENT_TYPES",
    "PAYLOAD_REQUIRED",
    "REQUEST_KINDS",
    "Intent",
    "missing_payload_fields",
]

# ---------------------------------------------------------------- 词表

PROPOSE_ACTION = "PROPOSE_ACTION"
SUBMIT_RESULT = "SUBMIT_RESULT"
REQUEST = "REQUEST"
ESCALATE = "ESCALATE"
UPDATE_NOTE = "UPDATE_NOTE"
ABORT = "ABORT"

INTENT_TYPES: tuple[str, ...] = (
    PROPOSE_ACTION,
    SUBMIT_RESULT,
    REQUEST,
    ESCALATE,
    UPDATE_NOTE,
    ABORT,
)

# 每种 intent 的 payload 必填字段。**缺字段判软拒绝而非替它补默认值**——
# 补默认值等于替 AI 做了它该做的判断，而那个判断本应留痕。
PAYLOAD_REQUIRED: dict[str, tuple[str, ...]] = {
    PROPOSE_ACTION: ("action_name",),
    SUBMIT_RESULT: ("artifact_type", "path"),
    REQUEST: ("kind",),
    ESCALATE: ("hint", "reason"),
    UPDATE_NOTE: ("handoff_memory",),
    ABORT: ("reason",),
}

# 可提交的产物类型，及其约定落点（相对 run 目录，``{round}`` 为轮号占位）。
# 落点写在此处而非让 AI 自选路径：路径自选会使同一类产物散落各处，消费方只能靠
# 扫目录找——而扫目录猜输入正是本系统明令禁止的。
ARTIFACT_TYPES: dict[str, str] = {
    "hotspots": "round-{round}/hotspots.json",
    "tuning_result": "round-{round}/tuning/tuning_result.json",
    "redeploy_result": "round-{round}/redeploy_result.json",
    "bound_verdict": "round-{round}/tuning/bound.json",
    "patch_diff": "round-{round}/tuning/patch.diff",
    "final_report": "final_report.md",
}

# 可索取结果的 internal-only 动作类别。限定词表而非任意动作名：``REQUEST`` 是
# 只读通道，不该成为"换个名字发起执行"的旁路。
REQUEST_KINDS: tuple[str, ...] = (
    "state",  # 状态投影摘要
    "artifact",  # 读某份产物
    "why_denied",  # 被拒历史
    "baseline",  # 基线摘要与度量口径
    "profile_manifest",  # 本轮采集清单
    "op_metrics",  # 算子级精度/性能结果
)

# 可建议的升级方向。封闭词表的意义在于：ESCALATE 是唯一能影响流程形状的 intent，
# 自由文本会让它变成"AI 要求跳步"的万能借口。
ESCALATE_HINTS: tuple[str, ...] = (
    "skip_to_close",  # 瓶颈非算子类，建议收尾
    "extend_op_budget",  # 调优迭代需要更多预算
    "next_candidate",  # 本候选不可行，建议换下一个
    "need_approval",  # 需要人工审批（如全局安装）
    "need_input",  # 缺必要输入，需向用户索取
)


# ---------------------------------------------------------------- 模型


@dataclass
class Intent:
    """一条 intent 提交。

    ``intent_id`` 由调用方生成，用于把被拒理由与后续自纠对应起来；
    ``phase`` / ``round_no`` 是提交时的流程位置，门禁据它判阶段 scope；
    ``evidence`` 是引用的产物字段名列表（形式校验，不做语义判断）。
    """

    intent_id: str
    intent_type: str
    phase: str
    round_no: int = 1
    payload: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    origin: str = "agent"

    @property
    def action_name(self) -> str:
        """出：提案的动作名；非 ``PROPOSE_ACTION`` 或未给出时为空串。"""
        if self.intent_type != PROPOSE_ACTION:
            return ""
        return str(self.payload.get("action_name") or "")

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供事件落盘与被拒历史回放）。"""
        return {
            "intent_id": self.intent_id,
            "intent_type": self.intent_type,
            "phase": self.phase,
            "round_no": self.round_no,
            "payload": self.payload,
            "evidence": list(self.evidence),
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Intent:
        """入：``data`` :meth:`to_dict` 的产物。出：:class:`Intent` 实例。

        ``intent_type`` 与 ``phase`` 不在此处校验——校验是门禁的职责，构造时就抛
        异常会使非法提交无法被记录，而"提了什么被拒了"正是要留痕的东西。
        """
        return cls(
            intent_id=str(data.get("intent_id") or ""),
            intent_type=str(data.get("intent_type") or ""),
            phase=str(data.get("phase") or ""),
            round_no=int(data.get("round_no") or 1),
            payload=dict(data.get("payload") or {}),
            evidence=[str(item) for item in (data.get("evidence") or [])],
            origin=str(data.get("origin") or "agent"),
        )

    def fingerprint(self) -> str:
        """出：提交内容的稳定指纹（键排序）。

        用于识别"同一个提案被重复提交"——连续提同一个被拒的动作不是新信息，
        计入阶段预算即可，不必反复生成同样的 hint。
        """
        import hashlib

        canonical = json.dumps(
            {
                "intent_type": self.intent_type,
                "phase": self.phase,
                "payload": self.payload,
                "evidence": sorted(self.evidence),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def missing_payload_fields(intent: Intent) -> list[str]:
    """入：``intent`` 一条提交。出：缺失的 payload 必填字段名列表。

    判"缺失"用的是键不存在或值为空（空串、空列表、None）；``0`` 与 ``False``
    算有值——用 ``or`` 判空会把它们一并吞掉，这类错误在本仓已出现过三次。
    """
    required = PAYLOAD_REQUIRED.get(intent.intent_type, ())
    missing: list[str] = []
    for key in required:
        if key not in intent.payload:
            missing.append(key)
            continue
        value = intent.payload[key]
        if value is None or (isinstance(value, (str, list, dict)) and not value):
            missing.append(key)
    return missing
