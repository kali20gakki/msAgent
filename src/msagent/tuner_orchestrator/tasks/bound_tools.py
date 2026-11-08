"""bound_analyze / bound_verdict：Bound 分析与判读的会话内触发通道（⑥a）。

设计定位（P2.7 收敛批次，10-29 用户裁定）——机器段与工具面的切线：
**测量采集＝机器锚点，分析判读＝会话工具，校验＝门。** ``bound_analyze`` /
``bound_verdict`` 不是新动作——``op.bound_analyze`` / ``op.bound_verdict``
仍在动作目录里，前者的执行权在代码（初筛脚本），后者原本只能经提案通道
（自述字段）；本通道把两者摆进会话工具面：agent 调、机器执行。与
``run_test`` 同一形态——经同一条 ``Dispatcher.submit/execute``，门禁、
幂等、落盘全部复用，"两条通道产出同一执行器、同一产物 schema"由构造
保证，而非由纪律约定。

与 run_test 的分工：run_test 触发的是**测量**（改码会话内的改-测循环）；
本通道触发的是**分析判读**（读采集交付件出 Bound 结论）。参数纪律同款：
``analyze()`` 无参数——算子、轮号、交付件目录全部由控制面绑定；
``verdict()`` 只收判读内容（bound/evidence/confidence/counter_evidence，
这是 agent 的判断，机器不代拟一个字），四要素由执行器核齐才落盘
（无证据不得先猜瓶颈）。

⑥b 纪元戳随本通道落地：``op.bound_verdict`` 执行体落盘时盖 ``prof_epoch``
（采集纪元，取数口 ``op_machine.plan_epoch`` 单点——刀三起纪元推进键在
采集基准身份〔``collect_args_signature``〕，程序性重提不推进、旧盘无键
回落 mtime）；提交门核「verdict 纪元＝当前采集纪元」，失配拒收
指路重跑——presence-gated 静默沿用旧 verdict 的路径由此消失。

预算：``analyze`` 限额（缺省 3）——初筛是确定性的，同键复用（幂等），
空转重按只烧预算；``verdict`` 不限额——换判读内容即换键，重提是合法
迭代，与 op.edit 的迭代同性质。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.tasks.model import (
    Task,
    make_idempotency_key,
    make_task_id,
)

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

__all__ = ["BOUND_ANALYZE_BUDGET", "BoundTools"]

# 会话内初筛次数上限的缺省。初筛确定性：同 plan 纪元下幂等复用、重按只烧
# 预算；换 plan（重采）纪元变即必真跑。3 的量级＝初筛一次＋判读被拨回（如
# evidence 不足）后带新认识再看一次，再多说明不在初筛而在采集侧
BOUND_ANALYZE_BUDGET = 3


def _read_json(path: Path) -> Any:
    """入：``path``。出：解析后的 JSON；不可读/损坏时为 None（调用方自行回落）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class BoundTools:
    """``op.bound_analyze`` / ``op.bound_verdict`` 的会话内触发器（⑥a）。

    构造后即可调用：``tools.analyze()`` / ``tools.verdict(...)``。每次 agent
    调起一个新实例——预算随实例走，"单会话"由构造寿命保证（与
    RunTestTrigger 同一条纪律）。
    """

    def __init__(
        self,
        *,
        deps: ExecutorDeps,
        store: StateStore,
        dispatcher: Dispatcher,
        run_dir: Path | str,
        phase: str,
        round_no: int,
        analyze_budget: int = BOUND_ANALYZE_BUDGET,
    ) -> None:
        self._deps = deps
        self._store = store
        self._dispatcher = dispatcher
        self._run_dir = Path(run_dir)
        self._phase = phase
        self._round_no = round_no
        self._budget = int(analyze_budget)
        self._used = 0

    def analyze(self) -> dict[str, Any]:
        """触发一次 Bound 初筛（无参数：位置与目录由控制面绑定）。

        出：结果字典——``ok`` / ``status`` / ``tool`` / ``task_id`` /
        ``artifacts``（bound_report.json 相对路径）/ ``error`` / ``hint`` /
        ``used`` / ``budget``。**初筛数字不回传**：结论在产物里，用
        ``get_artifact`` 读（与 run_test 同一条"数字经 agent 转述就是自证"）。
        不抛异常：状态不符、超预算、执行失败都如实返回 ``ok=False`` 与可操作
        指引——工具面抛异常会崩掉整个会话。
        """
        try:
            return self._trigger("analyze", self._analyze_params, {})
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return self._self_error("analyze", exc)

    def verdict(
        self,
        bound: str,
        evidence: str,
        confidence: float,
        counter_evidence: str | None = None,
        channel: str = "msopprof",
        basis: str | None = None,
    ) -> dict[str, Any]:
        """落盘证据化的 Bound 判读（内容归 agent，核验与落盘归机器）。

        入：``bound`` 结论、``evidence`` 证据链、``confidence`` 置信度、
        ``counter_evidence`` 反证（可缺）、``channel`` 判读通道（缺省
        ``msopprof``＝初筛路；``backup``＝CLI 覆盖不了该算子时的弹性
        判读路，此时 ``basis`` 必填——依据落盘可回放，辩点 4 拍板：
        放宽弹性＋保留可审计）。四要素与通道契约由 ``op.bound_verdict``
        执行器核齐才落盘——缺了会被它拒收并说明（无证据不得先猜瓶颈：
        一份没有证据的判定比不落更糟，OT-4 会放行它而整条调优路线就
        建立在一个没人能反驳的结论上）。落盘盖当前采集纪元戳（⑥b）。
        出：与 :meth:`analyze` 同形（``artifacts`` 为 bound.json 相对路径）。
        """
        params = {
            "bound": bound,
            "evidence": evidence,
            "confidence": confidence,
            "counter_evidence": counter_evidence,
            "channel": channel,
            "basis": basis,
        }
        try:
            return self._trigger("verdict", self._verdict_params, params)
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return self._self_error("verdict", exc)

    # ------------------------------------------------------------ 内部

    def _state_gate(self) -> dict[str, Any] | None:
        """状态门：CANDIDATE_EDIT（会话主循环——判读、改码、换 bound 假设重判
        读都在这一场里）可用；别处触发把「分析判读」与流程位置搅在一起，拒（与
        run_test 状态门同形）。四段收敛前判读在 BOUND_ANALYSIS 专属态，收敛后
        判读就是会话主循环的一部分（⑥a）。"""
        state = _read_json(
            self._run_dir / "state" / f"op-r{self._round_no}.json"
        ) or {}
        op_state = str(state.get("op_state") or "")
        if op_state == om.CANDIDATE_EDIT:
            return None
        return self._refusal(
            "bound 工具只在改码会话（CANDIDATE_EDIT 主循环）里可用，"
            f"当前是 {op_state or '未记录'}",
            "本子状态不做 bound 分析——按「控制面此刻在等什么」一节行动",
            reason="state",
        )

    def _selected_op(self) -> str:
        """选调优算子：``round-N/hotspots.json`` 里 status=selected 的候选
        （与投影的 ``selected`` 同一处取数）。"""
        hotspots = (
            _read_json(self._run_dir / f"round-{self._round_no}" / "hotspots.json")
            or {}
        )
        for candidate in hotspots.get("candidates") or []:
            if isinstance(candidate, dict) and candidate.get("status") == "selected":
                return str(candidate.get("op") or "")
        return ""

    def _analyze_params(self, op: str) -> dict[str, Any]:
        """初筛任务参数（机器绑定全量）：``op`` 与 ``round_no``。"""
        return {"op": op, "round_no": self._round_no}

    def _verdict_params(self, op: str) -> dict[str, Any]:
        """判读任务参数：机器绑定的 ``op``/``round_no``＋agent 的判读内容。"""
        return {"op": op, "round_no": self._round_no}

    def _trigger(
        self,
        tool: str,
        param_builder: Any,
        agent_params: dict[str, Any],
    ) -> dict[str, Any]:
        """两工具的公共主干：状态门 → 预算门（analyze） → 选算子 → 构任务
        → 派发执行 → 事件 → 返回。"""
        action = "op.bound_analyze" if tool == "analyze" else "op.bound_verdict"
        blocked = self._state_gate()
        if blocked is not None:
            return blocked

        if tool == "analyze" and self._used >= self._budget:
            return self._refusal(
                f"本会话 bound_analyze 已用 {self._used} 次（上限 {self._budget}）",
                "初筛预算耗尽——初筛是确定性的，复用产物里的结论即可；"
                "要新初筛先经 op.plan 换采集参数（纪元变即必真跑、账重起）。"
                "msopprof CLI 覆盖不了该算子（如通信算子无 PipeUtilization "
                "CSV）时不烧初筛预算：走 backup 弹性判读路——自己采集或引用 "
                "skill 的 diagnose-* 文档判读，用 bound_verdict 带 "
                "channel=\"backup\" 与 basis 落盘",
                reason="budget",
            )

        op = self._selected_op()
        if not op:
            return self._refusal(
                "选不出调优算子（round 目录里没有 status=selected 的候选）",
                "这是状态不一致——用 get_state 核对当前事实，不要猜",
                reason="no_facts",
            )

        params: dict[str, Any] = {**param_builder(op), **agent_params}
        # 幂等键带采集纪元（⑥b）：analyze 在同一份采集基准下确定性复用
        # （程序性重提 op.plan 不推进纪元——刀三）、真换采集参数必真跑
        # ——不带纪元则重采后触发会命中旧成功，agent 拿到的是旧交付件的
        # 初筛幻影；verdict 同判读内容幂等、改判读即新任务。键只进
        # idempotency 不进 params：任务行参数与机器通道同形，读账的人按
        # params 对账不被通道私键干扰
        key_extra: dict[str, Any] = {}
        if tool == "analyze":
            key_extra["prof_epoch"] = om.plan_epoch(
                self._run_dir / f"round-{self._round_no}" / "tuning" / op
            )
        meta = ac.action(action)
        task = Task(
            task_id=make_task_id(
                self._round_no,
                action,
                self._store.next_task_seq(self._round_no),
            ),
            kind=action,
            phase=self._phase,
            round_no=self._round_no,
            params=params,
            idempotency_key=make_idempotency_key(action, {**params, **key_extra}),
            requires_resources=list(meta.requires_resources)
            if meta
            else [],
            side_effects=list(meta.side_effects) if meta else [],
            timeout_sec=0,
            origin="coordinator",
        )
        if not self._dispatcher.submit(task):
            # 同 id 重放被 append-only 拒收（11-08 件2）：不执行不烧预算，
            # 拒收痕在 task_submit_refused 事件里
            return self._refusal(
                f"{tool} 任务 {task.task_id} 与已有任务行撞号，未执行——这是控制面"
                "内部异常，不是你的调用有问题",
                "原样重试一次；再撞就把 task_submit_refused 事件号报给人工",
                reason="duplicate_task_id",
            )
        # 审计键与 intent_* 分开（#55 同款纪律）：工具层被拒的调用也要有机器侧
        # 痕迹——「证据不在渲染面＝不存在」
        self._store.append_event(
            "bound_tool_triggered",
            {
                "tool": tool,
                "action": action,
                "task_id": task.task_id,
                "op": op,
                "used": self._used + 1 if tool == "analyze" else None,
                "budget": self._budget if tool == "analyze" else None,
            },
            phase=self._phase,
            round_no=self._round_no,
        )
        result = self._dispatcher.execute(task)
        if tool == "analyze" and result.status != "blocked":
            self._used += 1

        if result.status == "blocked":
            hint = "资源被占——稍后重试本次调用（不计入次数上限）"
        elif result.ok and result.metrics.get("reused_from"):
            hint = (
                "采集基准没换（纪元未推进），复用了上次执行——结论在产物里，"
                "用 get_artifact 读"
            )
        elif result.ok and tool == "analyze":
            hint = (
                "初筛跑完。初筛给的是候选方向不是结论——补上证据链与置信度"
                '后用 bound_verdict 落判读：run_tool(tool_name="bound_verdict", '
                'tool_args={"bound": ..., "evidence": ..., "confidence": ...})'
            )
        elif result.ok:
            hint = (
                "判读已落盘并盖当前采集纪元戳。注意：真换了采集参数（或工程"
                "树）重提 op.plan 后本判读即过期（提交门按纪元核对失配拒收），"
                "须在新采集上重新初筛与判读；采集参数没变的程序性重提不推进"
                "纪元，判读照常顶账"
            )
        else:
            hint = "读 error 里的说明修正后重试——被拒的说明都带着修法"
        paths = [
            item.get("path") for item in result.artifacts if isinstance(item, dict)
        ]
        return {
            "ok": result.ok,
            "status": result.status,
            "tool": tool,
            "task_id": task.task_id,
            "artifacts": paths,
            "error": result.error if not result.ok else None,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _refusal(self, error: str, hint: str, *, reason: str = "") -> dict[str, Any]:
        """入：拒绝说明、指引、原因。出：未派发的拒绝结果（事件同 ``run_test_refused``
        的 #55 纪律：拒绝也留机器侧痕迹）。"""
        self._store.append_event(
            "bound_tool_refused",
            {"reason": reason, "used": self._used, "budget": self._budget},
            phase=self._phase,
            round_no=self._round_no,
        )
        return {
            "ok": False,
            "status": "refused",
            "tool": "",
            "task_id": "",
            "artifacts": [],
            "error": error,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _self_error(self, tool: str, exc: Exception) -> dict[str, Any]:
        """触发通道自身故障的兜底返回（工具契约：不抛）。"""
        return {
            "ok": False,
            "status": "error",
            "tool": tool,
            "task_id": "",
            "artifacts": [],
            "error": f"触发通道自身故障（{type(exc).__name__}: {exc}）",
            "hint": "这不是分析失败——可重试一次；仍如此则检查 get_state 的事实",
            "used": self._used,
            "budget": self._budget,
        }
