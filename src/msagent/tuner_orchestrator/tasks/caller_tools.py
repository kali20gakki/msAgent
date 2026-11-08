"""caller_scan：调用方反查的会话内触发通道（⑥d）。

设计定位（P2.7 清点 #8，10-29 用户裁定「给通道」）——机制②的可见域缺口：
会话要反查「谁在调这个算子」，而 REQUEST 五 kind（state/artifact/op_metrics/
baseline/why_denied）里没有这一类事实，会话自己也没有文件系统面——verdict 曾
递球「要求控制面反查」被裁不接（分析归会话），可会话拿不到树就做不到「自行
反查」；115 serial 6 若走机制②即预期撞 policy_denial 或绕行。本通道补的是缺的
那一段：**agent 调、机器执行、产出落盘**，与 ⑥a（bound 工具）同一形态——经同
一条 ``Dispatcher.submit/execute``，门禁、幂等、落盘全部复用，"两条通道产出
同一执行器、同一产物 schema"由构造保证，而非由纪律约定。

与 bound 工具的分工：bound 工具判读的是**采集交付件**（这轮采集说明算子卡在
哪里）；本通道反查的是**工程树的调用面**（谁引用了这个符号、哪一行）——判读
Bound 与设计机制②（改调用方侧）都要它，故状态门与 bound 工具同款
（CANDIDATE_EDIT 会话主循环内可用——判读与机制设计都是主循环的一部分）。
参数纪律同款：算子、轮号、树全部
由控制面绑定，``term`` 是 agent 的问题焦点（换更具体的符号沿包装链上溯），
grep 本身一字不由 agent 决定。

幂等键带采集纪元（⑥b 同一口径，``om.plan_epoch`` 单点）：同一搜索词、同一
份采集基准（工程树与口径——刀三起程序性重提不换基准）下复用上次清单；重提
op.plan 换了工程树或口径后纪元变即必真跑——不带纪元则换树后的反查会命中旧
成功，agent 拿到的是旧树的调用面幻影。改码本身不换纪元：反查是发现工具不是
验证工具，单变量改动不搬调用点，验证改动效果走 ``run_test``，不在这里。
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

__all__ = ["CALLER_SCAN_BUDGET", "CallerTools"]

# 会话内反查次数上限的缺省。量级与初筛（``BOUND_ANALYZE_BUDGET``）同格：一次
# 反查＋沿包装链上溯一环＋换词再查；同词同纪元幂等复用（复用也占预算，空转
# 重按只烧预算），新词即新任务不占旧词的账
CALLER_SCAN_BUDGET = 3


def _read_json(path: Path) -> Any:
    """入：``path``。出：解析后的 JSON；不可读/损坏时为 None（调用方自行回落）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


class CallerTools:
    """``op.caller_scan`` 的会话内触发器（⑥d）。

    构造后即可调用：``tools.scan()``（查算子名）或 ``tools.scan("wrapper_fn")``
    （沿链上溯）。每次 agent 调起一个新实例——预算随实例走，"单会话"由构造
    寿命保证（与 RunTestTrigger / BoundTools 同一条纪律）。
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
        budget: int = CALLER_SCAN_BUDGET,
    ) -> None:
        self._deps = deps
        self._store = store
        self._dispatcher = dispatcher
        self._run_dir = Path(run_dir)
        self._phase = phase
        self._round_no = round_no
        self._budget = int(budget)
        self._used = 0

    def scan(self, term: str | None = None) -> dict[str, Any]:
        """触发一次调用方反查（树与算子由控制面绑定，``term`` 是问题焦点）。

        入：``term`` 搜索词；缺省查算子名。出：结果字典——``ok`` / ``status`` /
        ``tool`` / ``task_id`` / ``artifacts``（清单产物相对路径）/ ``error`` /
        ``hint`` / ``used`` / ``budget``。**清单不回传**：逐条命中在产物里，
        用 ``get_artifact`` 读（与 bound 初筛同一条防自证纪律）。不抛异常：
        状态不符、超预算、执行失败都如实返回 ``ok=False`` 与可操作指引——
        工具面抛异常会崩掉整个会话。
        """
        try:
            return self._trigger(term)
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return self._self_error(exc)

    # ------------------------------------------------------------ 内部

    def _state_gate(self) -> dict[str, Any] | None:
        """状态门：与 bound 工具同款——CANDIDATE_EDIT（判读与机制设计都在
        会话主循环里，都要调用面）可用；别处触发把「反查」与流程位置搅在
        一起，拒（与 run_test 状态门同形）。"""
        state = _read_json(
            self._run_dir / "state" / f"op-r{self._round_no}.json"
        ) or {}
        op_state = str(state.get("op_state") or "")
        if op_state == om.CANDIDATE_EDIT:
            return None
        return self._refusal(
            "caller_scan 只在改码会话（CANDIDATE_EDIT 主循环）里可用，"
            f"当前是 {op_state or '未记录'}",
            "本子状态不做调用方反查——按「控制面此刻在等什么」一节行动",
            reason="state",
        )

    def _selected_op(self) -> str:
        """选调优算子：``round-N/hotspots.json`` 里 status=selected 的候选
        （与投影的 ``selected``、bound 工具同一处取数）。"""
        hotspots = (
            _read_json(self._run_dir / f"round-{self._round_no}" / "hotspots.json")
            or {}
        )
        for candidate in hotspots.get("candidates") or []:
            if isinstance(candidate, dict) and candidate.get("status") == "selected":
                return str(candidate.get("op") or "")
        return ""

    def _trigger(self, term: str | None) -> dict[str, Any]:
        """公共主干：状态门 → 预算门 → 选算子 → 构任务 → 派发执行 → 事件 →
        返回。"""
        blocked = self._state_gate()
        if blocked is not None:
            return blocked

        if self._used >= self._budget:
            return self._refusal(
                f"本会话 caller_scan 已用 {self._used} 次（上限 {self._budget}）",
                "反查预算耗尽——清单已落盘的用 get_artifact 复读即可；要查别的"
                "符号，基于已读到的调用面做判断，不必每个符号都扫一遍",
                reason="budget",
            )

        op = self._selected_op()
        if not op:
            return self._refusal(
                "选不出调优算子（round 目录里没有 status=selected 的候选）",
                "这是状态不一致——用 get_state 核对当前事实，不要猜",
                reason="no_facts",
            )

        # term 只收非空短串：空串回落算子名（与执行器同一口径），超长在执行器
        # 拒（触发层不复制契约，见 run_test 的 command 同款分工）
        params: dict[str, Any] = {"op": op, "round_no": self._round_no}
        if term:
            params["term"] = str(term)
        # 幂等键带采集纪元（⑥b 同一口径）：同一搜索词、同一份采集基准下复用
        #（程序性重提不换基准——刀三）、换了树或口径必真跑。键只进 idempotency
        # 不进 params：任务行参数与机器通道同形，读账的人按 params 对账不被
        # 通道私键干扰
        base_dir = self._run_dir / f"round-{self._round_no}" / "tuning" / op
        key_extra = {"prof_epoch": om.plan_epoch(base_dir)}
        action = "op.caller_scan"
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
                f"反查任务 {task.task_id} 与已有任务行撞号，未执行——这是控制面"
                "内部异常，不是你的调用有问题",
                "原样重试一次；再撞就把 task_submit_refused 事件号报给人工",
                reason="duplicate_task_id",
            )
        # 审计键与 intent_* 分开（#55 同款纪律）：工具层被拒的调用也要有机器侧
        # 痕迹——「证据不在渲染面＝不存在」
        self._store.append_event(
            "caller_scan_triggered",
            {
                "tool": "caller_scan",
                "action": action,
                "task_id": task.task_id,
                "op": op,
                "term": params.get("term") or op,
                "used": self._used + 1,
                "budget": self._budget,
            },
            phase=self._phase,
            round_no=self._round_no,
        )
        result = self._dispatcher.execute(task)
        if result.status != "blocked":
            self._used += 1

        if result.status == "blocked":
            hint = "资源被占——稍后重试本次调用（不计入次数上限）"
        elif result.ok and result.metrics.get("reused_from"):
            hint = (
                "没换词也没换采集纪元，复用了上次清单——清单在产物里，"
                "用 get_artifact 读"
            )
        elif result.ok:
            hint = (
                "反查跑完。清单逐条给文件、行号与命中行，用 get_artifact 读；"
                "要沿包装链上溯，换更具体的符号再调 caller_scan(term=...)"
            )
        else:
            hint = "读 error 里的说明修正后重试——被拒的说明都带着修法"
        paths = [
            item.get("path") for item in result.artifacts if isinstance(item, dict)
        ]
        if result.ok and not paths:
            # 复用的成功记录不带产物清单（执行器没跑）；清单文件名按搜索词哈希
            # 生成（执行器同一规则单点），读数的入口不能因为复用而消失——
            # ``run_test`` 复用兜底同款
            from msagent.tuner_orchestrator.executors.operator import (
                caller_scan_filename,
            )

            expected = base_dir / caller_scan_filename(
                params.get("term") or op
            )
            if expected.is_file():
                paths = [expected.relative_to(self._run_dir).as_posix()]
        return {
            "ok": result.ok,
            "status": result.status,
            "tool": "caller_scan",
            "task_id": task.task_id,
            "artifacts": paths,
            "error": result.error if not result.ok else None,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _refusal(self, error: str, hint: str, *, reason: str = "") -> dict[str, Any]:
        """入：拒绝说明、指引、原因。出：未派发的拒绝结果（#55 纪律：拒绝也留
        机器侧痕迹，离线复算分得清「会话没查」与「查了被门弹回」）。"""
        self._store.append_event(
            "caller_scan_refused",
            {"reason": reason, "used": self._used, "budget": self._budget},
            phase=self._phase,
            round_no=self._round_no,
        )
        return {
            "ok": False,
            "status": "refused",
            "tool": "caller_scan",
            "task_id": "",
            "artifacts": [],
            "error": error,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _self_error(self, exc: Exception) -> dict[str, Any]:
        """触发通道自身故障的兜底返回（工具契约：不抛）。"""
        return {
            "ok": False,
            "status": "error",
            "tool": "caller_scan",
            "task_id": "",
            "artifacts": [],
            "error": f"触发通道自身故障（{type(exc).__name__}: {exc}）",
            "hint": "这不是反查失败——可重试一次；仍如此则检查 get_state 的事实",
            "used": self._used,
            "budget": self._budget,
        }
