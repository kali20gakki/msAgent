"""``emit_intent``：AI 会话向控制面写入的唯一入口。

把门禁、路由、事件记录串成一个调用。**唯一性是这个模块存在的理由**：若 AI 还能从
别处创建任务或登记产物，那么"每一次写入都经过校验且留痕"这个性质就不成立，而它
正是分层控制的根基。

本模块是框架无关的：它接受一个 ``dict``（提交内容）、返回一个 ``dict``（结果），
不依赖任何 agent 框架。把它包成 MCP 工具暴露给会话是后续批次的事——那层只负责
参数转换与错误呈现，不该含任何判断。

**失败也返回结果，不抛异常。** AI 收到的永远是一个可读的答复：通过则告诉它派了
什么任务，被拒则给出 ``rule`` 与可操作的 ``hint``。抛异常会让它只看到一个栈，而
栈里没有"下一步该怎么做"。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.agents.context_tools import ContextReader
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.intents import router as ir
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.model import Task

__all__ = ["EMIT_INTENT_SCHEMA", "IntentChannel", "emit_intent"]

# 暴露给 AI 会话的工具参数说明。词表就地展开，使 AI 不必去别处查——契约放在真正
# 需要它的位置，这是真机 27 条字段名错误换来的教训。
EMIT_INTENT_SCHEMA: dict[str, Any] = {
    "name": "emit_intent",
    "description": (
        "向控制面提交一条 intent。这是你唯一的写入路径：任何动作提案、产物提交、"
        "数据索取都经它。提交会先过门禁，不合规时返回 rule 与 hint，不会执行。"
    ),
    "parameters": {
        "intent_type": {
            "type": "string",
            "enum": list(im.INTENT_TYPES),
            "description": (
                "PROPOSE_ACTION 提案执行本阶段可提案动作；"
                "SUBMIT_RESULT 提交阶段产物；"
                "REQUEST 索取只读数据（度量类动作不可提案，但可用它取结果）；"
                "ESCALATE 建议跳阶段或加预算；"
                "UPDATE_NOTE 结构化交接摘要（handoff_memory＝五字段对象：phase、"
                "task_summary、attempts、failure_evidence、conclusion；纯字符串＝"
                "旧形态仍合法）；ABORT 放弃本阶段"
            ),
        },
        "payload": {
            "type": "object",
            "description": "按 intent_type 填必填字段："
            + "；".join(
                f"{name} 需 {'、'.join(fields)}"
                for name, fields in im.PAYLOAD_REQUIRED.items()
            ),
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "引用的产物字段名。提案动作声明了 evidence_required 时必须齐备，"
                "否则判证据不齐（形式校验：查引没引，不查引得对不对）"
            ),
        },
    },
}


class IntentChannel:
    """一条绑定到某个 run 与某个流程位置的写入通道。

    入参 ``run_dir`` run 目录、``store`` 控制态、``phase`` / ``round_no`` 当前位置。

    **位置由控制面给定，不由提交内容给定。** 若 AI 能在 payload 里自报阶段，它就能
    声明"我在 OPERATOR_TUNING"从而绕过阶段 scope 检查——那道检查也就形同虚设。
    """

    def __init__(
        self,
        run_dir: Path,
        store: StateStore,
        *,
        phase: str,
        round_no: int,
        available_evidence: set[str] | None = None,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.store = store
        self.phase = phase
        self.round_no = round_no
        self.available_evidence = available_evidence
        # 产物库给路由层查已登记产物守卫用（#31）：agent 的文件写入不经本通道，
        # 越轨改动只能在它下一次控制面交互上被反馈。缺省自建一份——产物库只是
        # run 目录与控制态的无状态包装，自建与注入等价
        self.artifacts = artifacts or ArtifactStore(run_dir, store)
        self.reader = ContextReader(self.run_dir, store, phase=phase, round_no=round_no)
        # 本通道已接纳、尚未派发的任务。协调器取走它们交派发层——**通道自己不派发**，
        # 否则"AI 想做什么"与"系统实际做了什么"会糊成一条记录
        self.pending: list[Task] = []
        self._seq = 0

    def emit(
        self,
        intent_type: str,
        payload: dict[str, Any] | None = None,
        evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        """提交一条 intent。

        入：``intent_type`` 类型、``payload`` 内容、``evidence`` 引用的产物字段。
        出：结果字典，含 ``accepted``；被拒时含 ``rule`` 列表与 ``observation``，
        通过时按去向含 ``task_id`` / ``data`` / ``detail``。
        """
        self._seq += 1
        intent = im.Intent(
            intent_id=f"i-r{self.round_no:03d}-{self._seq:04d}",
            intent_type=str(intent_type),
            phase=self.phase,
            round_no=self.round_no,
            payload=dict(payload or {}),
            evidence=[str(item) for item in (evidence or [])],
        )
        result = ir.route(
            intent,
            store=self.store,
            round_no=self.round_no,
            available_evidence=self.available_evidence,
            reader=self.reader,
            op_state=self._op_state(),
            artifacts=self.artifacts,
            product_errors=self._rejected_product_errors(),
        )
        if result.task is not None:
            self.pending.append(result.task)
        answer = _as_dict(result)
        # 预检回执（真机 1.95 三连拒）：登记回执只说「已登记」，schema 错误要等
        # 收工后的 handoff 才暴露——反馈环慢一整轮，三个 attempt 全是「收工了
        # 才知道错」。放行权仍在阶段谓词（登记不判合规的设计不变），这里只是
        # 把收口校验会说的话**当场**先说一遍：warning 正交于接纳，agent 同会话
        # 即可改文件重提，不必烧一次调起
        if result.accepted and str(intent_type) == im.SUBMIT_RESULT:
            errors = self._product_schema_errors(
                str(intent.payload.get("artifact_type") or "")
            )
            if errors:
                prefix = answer.get("warning") or ""
                answer["warning"] = (
                    (prefix + " " if prefix else "")
                    + f"预检：刚登记的产物有 {len(errors)} 项不合规，收口门禁会"
                    "拒收——当场改当场重提，不要收工："
                    + "；".join(errors[:3])
                    + (f" 等 {len(errors) - 3} 项" if len(errors) > 3 else "")
                )
        # op.plan 修订预检（11-08 件3）：与 SUBMIT_RESULT 预检同一条纪律——接纳
        # 归门禁，这里只把「手拼字段集丢键」当场说破。真机 r2 三连形态：0034 手拼
        # 丢了 align_command（连门都到不了才被发现）、0036 手拼带旧判据静默覆盖
        # 回旧版——修订的正确形态是整面复用盘上已接纳的 plan.json 改参
        if result.accepted and str(intent_type) == im.PROPOSE_ACTION:
            revision_gaps = self._plan_revision_gaps(intent.payload)
            if revision_gaps:
                prefix = answer.get("warning") or ""
                answer["warning"] = (
                    (prefix + " " if prefix else "") + revision_gaps
                )
        return answer

    def _op_state(self) -> str | None:
        """出：当前算子子状态；非算子调优阶段或读不到时为 None。

        每次 emit 现读而非构造时缓存：一次 agent 会话里子状态会随意图执行推进，
        缓存会把会话中段发生的收口（REJECT/ACCEPT）漏给子状态门。
        """
        if self.phase != pm.OPERATOR_TUNING:
            return None
        try:
            data = json.loads(
                (self.run_dir / "state" / f"op-r{self.round_no}.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError):
            return None
        return str(data.get("op_state")) if isinstance(data, dict) else None

    def _rejected_product_errors(self) -> list[str] | None:
        """出：回传产物当前校验错误清单；不存在或合规时为 None。

        与 :meth:`_op_state` 同一条纪律——现读现判不缓存：会话中途把产物补
        合规，提案通道须立即解冻（冻结门跟着最新校验态走）。**只认 OPERATOR_TUNING
        的 tuning_result**（真机实证的使命漂移形态；其他阶段同型场景待实证再推）。
        文件不存在=产物尚未提交，属正常流程不拦；存在但 JSON 坏也是拒收态——
        该修的是它而不是另起炉灶。

        本面保持**文件面直读**（A 案 11-02 落码对齐）：预检的语义是「你写的
        这份对不对」，与 present 的登记维度（freeze 面「交卷了没」）分工不
        同——agent 刚写盘、还没走到 SUBMIT_RESULT 时就要能拿到 schema 反馈，
        在这里设登记维度等于把预检反馈环也掐死。
        """
        if self.phase != pm.OPERATOR_TUNING:
            return None
        from msagent.tuner_orchestrator.state import schema

        rel = f"round-{self.round_no}/tuning/tuning_result.json"
        path = self.run_dir / f"round-{self.round_no}" / "tuning" / "tuning_result.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError:
            return None
        except json.JSONDecodeError as exc:
            return [f"{rel} 不是合法 JSON：{exc}"]
        errors, _ = schema.validate_tuning_result(data, path=rel, round_no=self.round_no)
        return [str(e) for e in errors] or None

    def _plan_revision_gaps(self, payload: dict[str, Any]) -> str | None:
        """出：``op.plan`` 修订形态的缺键/失配告警；非 op.plan、非修订或无缺口
        返回 None。

        三道轻量核对（11-08 件3，真机 r2 三连形态的当面拦截）：

        1. **修订对照**——盘上已有该算子的 plan.json（已接纳）而本次提案没给
           其中的键：修订＝**整面复用盘上那份改参**，手拼字段集丢键＝「提了、
           落盘即丢」（0034 连 align_command 都丢）。只对盘上有值的键报警：
           盘上本就是 None 的键不是损失。
        2. **成对键**——``accuracy_regex`` 给了而 ``accuracy_command`` 没给：
           正则没有可命中的输出源，精度读数判定永不成立。
        3. **work_dir 现存**——量具三处（基准/采集/精度）都在它下面跑，不现存
           即三处同死。

        与收口校验的分工：这里是**告警不拦截**（warning 正交于接纳），把门禁
        要到执行期才说的话提前到回执里——agent 同会话即可改了重提。
        """
        if str(payload.get("action_name") or "") != "op.plan":
            return None
        args = payload.get("args")
        if not isinstance(args, dict):
            return None
        op = str(args.get("op") or "")
        if not op:
            return None
        gaps: list[str] = []
        if args.get("accuracy_regex") and not args.get("accuracy_command"):
            gaps.append(
                "accuracy_regex 给了而 accuracy_command 没给——正则没有可命中的"
                "输出源，精度读数判定永不成立；两者成对给"
            )
        work_dir = str(args.get("work_dir") or "")
        if work_dir and not Path(work_dir).is_dir():
            gaps.append(
                f"work_dir {work_dir} 不是现存目录——基准/采集/精度三处命令都在"
                "它下面跑，会死在同一个 FileNotFoundError 上"
            )
        try:
            plan = json.loads(
                (
                    self.run_dir
                    / f"round-{self.round_no}"
                    / "tuning"
                    / op
                    / "plan.json"
                ).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            plan = None
        if isinstance(plan, dict):
            # 机器自生键不指望提案方复述；盘上值为 None 的键不是损失
            machine_keys = {"prof_epoch", "prof_fingerprint"}
            dropped = sorted(
                key
                for key in plan
                if key not in machine_keys
                and key not in args
                and plan.get(key) is not None
            )
            if dropped:
                gaps.append(
                    "盘上已接纳的 plan.json 里有而本次提案没给的键："
                    + "、".join(dropped)
                    + "——修订＝整面复用盘上那份改参再改你要改的，不要手拼"
                    "字段集（手拼丢键＝提了、落盘即丢）"
                )
        if not gaps:
            return None
        return "预检：" + "；".join(gaps) + "。当场补齐重提，不要收工"

    def _product_schema_errors(self, artifact_type: str) -> list[str] | None:
        """出：本阶段回传产物按收口校验器预检的错误清单；合规或文件不在为 None。

        与 :meth:`_rejected_product_errors` 的差别：那个查冻结门的通道态（只有
        OPERATOR_TUNING），这个对任何阶段的**回传产物**都跑一遍收口同款校验
        （validate_product 与 handoff 收口同一份契约表，不另立口径）。只认
        artifact_type 与本阶段回传产物对上的提交——bound_verdict 等中间产物
        不预检（它们没有收口校验器，警告它们等于答非所问）。文件不在不预检：
        登记了但还没落盘归阶段谓词管，预检不抢这个语义。

        本面同样保持**文件面直读**（A 案 11-02 落码对齐）：预检挂在
        SUBMIT_RESULT 登记回执上、语义是「刚登记的这份当场改」，读盘即正确；
        登记维度是 freeze 面 present 的事，不在此双判（预检不抢收口语义）。
        """
        from msagent.tuner_orchestrator.phases import handoff

        template = handoff.HANDOFF_PRODUCTS.get(self.phase, ("", None, None))[0]
        if not template or im.ARTIFACT_TYPES.get(artifact_type) != template:
            return None
        rel = template.format(round=self.round_no)
        path = self.run_dir / rel
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError:
            return None
        except json.JSONDecodeError as exc:
            return [f"{rel} 不是合法 JSON：{exc}"]
        errors, _ = handoff.validate_product(self.phase, data, path=rel, round_no=self.round_no)
        return errors or None

    def take_pending(self) -> list[Task]:
        """出：取走并清空待派发任务列表（协调器调用）。"""
        tasks, self.pending = self.pending, []
        return tasks


def emit_intent(
    run_dir: Path,
    store: StateStore,
    *,
    phase: str,
    round_no: int,
    intent_type: str,
    payload: dict[str, Any] | None = None,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    """一次性提交（不复用通道时的便捷入口）。

    入：见 :class:`IntentChannel`。出：同 :meth:`IntentChannel.emit`。

    注意它每次新建通道，故 ``intent_id`` 的序号不跨调用递增、待派发任务也不会被
    累积——需要累积的调用方应直接持有 :class:`IntentChannel`。
    """
    channel = IntentChannel(run_dir, store, phase=phase, round_no=round_no)
    result = channel.emit(intent_type, payload, evidence)
    if channel.pending:
        result["task"] = channel.pending[0]
    return result


# ---------------------------------------------------------------- 内部


def _as_dict(result: ir.RouteResult) -> dict[str, Any]:
    """入：``result`` 路由结果。出：给 AI 的答复字典。

    被拒时把 ``rule`` 单列一份：AI 按 ``hint`` 自纠，而 ``rule`` 让它能识别"又撞了
    同一条"——连续撞同一条说明它没在读 hint，那是提示词的问题而非它的。
    """
    answer: dict[str, Any] = {
        "intent_id": result.intent_id,
        "accepted": result.accepted,
    }
    if result.warning:
        # 与 rule/detail 平级的显式字段：warning 说的是"这次接纳了，但有一件事
        # 你必须知道"——混进 detail 会被当成普通回执略过
        answer["warning"] = result.warning
    if result.denial is not None:
        answer["rules"] = list(result.denial.rules)
        answer["denials"] = [item.to_dict() for item in result.denial.denials]
        answer["observation"] = result.observation
        return answer
    if result.task is not None:
        answer["task_id"] = result.task.task_id
        answer["kind"] = result.task.kind
        answer["detail"] = (
            f"已接纳，排入 {result.task.kind}；任务在你本次会话结束后由派发层"
            "统一执行——会话内不派发，不要原地等执行结果（真机上 operator 曾"
            "为此死等 65 分钟后被迫 ESCALATE）。执行与结果由控制面负责，"
            "不要自己跑一遍"
        )
        return answer
    if result.payload is not None:
        answer["data"] = result.payload
    if result.detail:
        answer["detail"] = result.detail
    return answer
