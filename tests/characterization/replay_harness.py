"""replay 面板：真机事件流的离线复算 + 终态事实 + 结构不变式。

**断言面是什么**（开发计划 §4.1 收口门 ②，用户 11-04 已裁过的口径）：
判定序列＋终态＋产物链——**不是**逐字节 `predicate_inputs` 比对。理由：运行
期事实（时间戳、pid、文件 mtime）会合法漂移；characterization 要守住的是
「同样的冻结事实进、同样的判定结论出」。

三层：

1. **replay**：`events.jsonl` 里每条 `phase_decision` / `op_decision` 事件
   自带判定入参（`predicate_inputs` / `op_inputs`——两级键名不同，是历史
   事实），喂回纯函数 `decide_next_phase` / `decide_next_op_state` 复算，
   与事件里记录的 to/reason 对比。**漂移**（复算 ≠ 记录）不直接红——run A
   在跑的半路上装过刀（code_change 事件在流里），历史轮的结论本来就该与
   新代码不同；漂移连同最近的 code_change 锚一起**钉进 golden**，其后的
   新增漂移才是重构的事故信号（收口门 ⑤ 的审查物）。
2. **terminal**：`state/phase.json` 的终态事实（phase/round/stop_reason/
   history 尾）直接进 golden。
3. **invariants**：不进 golden、直接断言的结构不变式（迁移合法性、轮号
   单调与唯二增位、⑥e 申报一致性……）——它们是机器语义的底线，重构后
   必须仍成立，不存在「声明变化后改 golden」的豁免路。

语料装载容错：在飞 run 的快照可能停在半行（torn tail）——丢弃残缺尾行，
`load_events` 返回 ``(events, truncated)``，截断事实进 golden 供人核。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases.op_machine import decide_next_op_state
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase

__all__ = [
    "load_events",
    "replay_phase_decisions",
    "replay_op_decisions",
    "terminal_facts",
    "structural_invariants",
    "PHASE_DECISION_EVENT",
    "OP_DECISION_EVENT",
    "CODE_CHANGE_EVENT",
]

PHASE_DECISION_EVENT = "phase_decision"
OP_DECISION_EVENT = "op_decision"
CODE_CHANGE_EVENT = "code_change"


def load_events(run_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """入：语料目录。出：``(事件列表, 尾行是否残缺截断)``。

    只认 ``events/events.jsonl``（SQLite 镜像不读——两处同写同源，jsonl 才是
    可移交的档案面）。残缺尾行＝在飞快照的 torn write，丢弃并如实上报。
    """
    path = Path(run_dir) / "events" / "events.jsonl"
    events: list[dict[str, Any]] = []
    truncated = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                truncated = True
                break
            if isinstance(item, dict):
                events.append(item)
    return events, truncated


def _nearest_code_change(
    events: list[dict[str, Any]], index: int
) -> dict[str, Any] | None:
    """``events[:index]`` 里最近的 code_change 事件（漂移归因锚）。"""
    for item in reversed(events[:index]):
        if item.get("type") == CODE_CHANGE_EVENT:
            return {
                "seq": item.get("seq"),
                "ts": item.get("ts"),
                "payload": item.get("payload"),
            }
    return None


def _drift_note(
    events: list[dict[str, Any]],
    index: int,
    recorded: Any,
    replayed: Any,
) -> dict[str, Any]:
    return {
        "recorded": recorded,
        "replayed": replayed,
        "code_change_before_seq": _nearest_code_change(events, index),
    }


def replay_phase_decisions(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """出：每个 phase_decision 事件的复算行（含漂移注记）。

    行形状：``{"seq", "from", "to", "reason", "replay"}``；复算 ≠ 记录时
    追加 ``"drift"``（见模块注记——漂移本身钉进 golden，不直接红）。
    入参缺失保护：仅复算带判定入参的事件（任何在 freeze 落地前写出的老事件
    照实记录 ``"replay": None``，不猜）。
    """
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(events):
        if item.get("type") != PHASE_DECISION_EVENT:
            continue
        payload = item.get("payload") or {}
        inputs = payload.get("predicate_inputs")
        row: dict[str, Any] = {
            "seq": item.get("seq"),
            "from": payload.get("from"),
            "to": payload.get("to"),
            "reason": payload.get("reason"),
            "replay": None,
        }
        if isinstance(inputs, dict) and inputs:
            decision = decide_next_phase(inputs)
            replayed = (
                {"to": decision.target, "reason": decision.reason}
                if decision is not None
                else None
            )
            row["replay"] = replayed
            if replayed is not None and (
                replayed["to"] != row["to"] or replayed["reason"] != row["reason"]
            ):
                row["drift"] = _drift_note(
                    events, index, row["to"], replayed["to"]
                )
        rows.append(row)
    return rows


def replay_op_decisions(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """出：每个 op_decision 事件的复算行（入参键＝``op_inputs``，与阶段级
    的 ``predicate_inputs`` 分键——两级各记各的账，是历史事实不是缺陷）。"""
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(events):
        if item.get("type") != OP_DECISION_EVENT:
            continue
        payload = item.get("payload") or {}
        inputs = payload.get("op_inputs")
        row: dict[str, Any] = {
            "seq": item.get("seq"),
            "from": payload.get("from"),
            "to": payload.get("to"),
            "reason": payload.get("reason"),
            "replay": None,
        }
        if isinstance(inputs, dict) and inputs:
            decision = decide_next_op_state(inputs)
            replayed = (
                {"to": decision.target, "reason": decision.reason}
                if decision is not None
                else None
            )
            row["replay"] = replayed
            if replayed is not None and (
                replayed["to"] != row["to"] or replayed["reason"] != row["reason"]
            ):
                row["drift"] = _drift_note(
                    events, index, row["to"], replayed["to"]
                )
        rows.append(row)
    return rows


def terminal_facts(run_dir: Path) -> dict[str, Any]:
    """出：``state/phase.json`` 的终态事实（golden 的终态段）。

    逐项带缺席保护：语料裁剪过的档（或残缺快照）缺件照实记 ``None``/缺席，
    不让装载面炸——事实是什么就记什么。
    """
    run_dir = Path(run_dir)
    facts: dict[str, Any] = {}
    phase_json = run_dir / "state" / "phase.json"
    if phase_json.is_file():
        try:
            data = json.loads(phase_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            history = data.get("history") or []
            facts["phase"] = data.get("phase")
            facts["round_no"] = data.get("round_no")
            facts["stop_reason"] = data.get("stop_reason")
            facts["history_len"] = len(history)
            tail = history[-1] if history else None
            facts["history_tail"] = (
                {
                    "from": tail.get("from"),
                    "to": tail.get("to"),
                    "reason": tail.get("reason"),
                    "round_no": tail.get("round_no"),
                }
                if isinstance(tail, dict)
                else tail
            )
    facts["final_report_present"] = (run_dir / "final_report.md").is_file()
    return facts


# --------------------------------------------------------------- 结构不变式
#
# 直接断言（不进 golden）：机器语义的底线，任何阶段收口都必须仍然成立。
# 每条返回 ``(名字, 描述, 是否成立)``——violations 列表为空＝全绿。


def structural_invariants(
    run_dir: Path, events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """出：不变式核查行 ``[{"name", "detail", "ok"}]``（ok=False 即违规）。"""
    results: list[dict[str, Any]] = []

    def check(name: str, detail: str, ok: bool) -> None:
        results.append({"name": name, "detail": detail, "ok": bool(ok)})

    run_dir = Path(run_dir)
    # 事件流类型面（缺件语料不硬炸——按缺席记不成立，事实面留给 golden）
    check(
        "events_present",
        "events/events.jsonl 存在且至少一条事件",
        bool(events),
    )

    # 1. seq 严格递增
    seqs = [item.get("seq") for item in events if isinstance(item.get("seq"), int)]
    strictly_increasing = all(a < b for a, b in zip(seqs, seqs[1:]))
    check("seq_strictly_increasing", "事件 seq 严格递增", strictly_increasing)

    # 2. phase_decision 迁移合法性（历史全量）
    phase_rows = [
        item.get("payload") or {}
        for item in events
        if item.get("type") == PHASE_DECISION_EVENT
    ]
    illegal = [
        (row.get("from"), row.get("to"))
        for row in phase_rows
        if row.get("from") is not None
        and row.get("to") is not None
        and not pm.is_legal_transition(row["from"], row["to"])
    ]
    check(
        "phase_transitions_legal",
        f"phase_decision 迁移全部在 TRANSITIONS 表内（非法 {illegal[:3]}）",
        not illegal,
    )

    # 3. op_decision 迁移合法性
    op_rows = [
        item.get("payload") or {}
        for item in events
        if item.get("type") == OP_DECISION_EVENT
    ]
    op_illegal = [
        (row.get("from"), row.get("to"))
        for row in op_rows
        if row.get("from") is not None
        and row.get("to") is not None
        and not om.is_legal_op_transition(row["from"], row["to"])
    ]
    check(
        "op_transitions_legal",
        f"op_decision 迁移全部在 OP_TRANSITIONS 表内（非法 {op_illegal[:3]}）",
        not op_illegal,
    )

    # 4. 轮号唯二增位 + 单调：从 phase.json history（machine.advance 的唯一
    #    写出面，含轮号语义的权威事实）核对——增轮只发生在 DECIDE→PROFILE
    #    与 OPERATOR_TUNING→ATTRIBUTION 两条边（machine.py:227-235 的语义）
    phase_json = run_dir / "state" / "phase.json"
    history: list[dict[str, Any]] = []
    if phase_json.is_file():
        try:
            data = json.loads(phase_json.read_text(encoding="utf-8"))
            history = (data or {}).get("history") or []
        except (OSError, json.JSONDecodeError):
            history = []
    round_increments: list[int] = []
    for prev, curr in zip(history, history[1:]):
        prev_round = prev.get("round_no")
        curr_round = curr.get("round_no")
        if (
            isinstance(prev_round, int)
            and isinstance(curr_round, int)
            and curr_round == prev_round + 1
        ):
            round_increments.append(prev_round)
    # 迁移轮语义：history 里相邻条目的「to→from」应无缝衔接（机器单线程推进）
    seam_broken = [
        (prev.get("to"), curr.get("from"))
        for prev, curr in zip(history, history[1:])
        if prev.get("to") != curr.get("from")
    ]
    check(
        "history_seam_continuous",
        f"history 相邻条目 to/from 无缝衔接（断点 {seam_broken[:3]}）",
        not seam_broken,
    )
    monotonic = all(
        (a.get("round_no") or 0) <= (b.get("round_no") or 0)
        for a, b in zip(history, history[1:])
    )
    check(
        "round_monotonic",
        f"history 轮号单调不减（增位 {round_increments[:5]}）",
        monotonic,
    )
    # 增轮边合法性：每对相邻条目若有增轮，其 seam 边（prev.to）必属两条宏边
    legal_increment_edges = {
        (pm.DECIDE, pm.PROFILE),
        (pm.OPERATOR_TUNING, pm.ATTRIBUTION),
    }
    bad_increments = [
        (prev.get("round_no"), prev.get("from"), prev.get("to"))
        for prev, curr in zip(history, history[1:])
        if isinstance(prev.get("round_no"), int)
        and isinstance(curr.get("round_no"), int)
        and curr.get("round_no") == prev.get("round_no") + 1
        and (prev.get("from"), prev.get("to")) not in legal_increment_edges
    ]
    check(
        "round_increment_only_on_macro_edges",
        (
            "轮号 +1 只发生在 DECIDE→PROFILE 与 OPERATOR_TUNING→ATTRIBUTION"
            f"（越界 {bad_increments[:3]}）"
        ),
        not bad_increments,
    )

    # 5. ⑥e 申报一致性：每个 reject_declared_negative 的 op_decision 轮，
    #    盘上 tuning_result.json 必须带**当时的申报面**——准绳是「机器当时
    #    能不能从产物派生出这个出口」，按产物形态分流（era 分层：966d29b
    #    字段分家刀前后两代机器的申报面各判各的）：
    #    - ``declared_negative`` 键在场＝分家刀后产物（schema 必填键）：严格
    #      判 True——⑥e 唯一触发面，freeze 的 op_negative_result 派生自它
    #      （op_machine 的 ``tuning_result.get("declared_negative") is True``）。
    #    - 键缺席＝分家刀前产物（那代 schema 无此键）：申报面＝
    #      ``converged is False``（分家刀 diff 实锤的旧派生线
    #      ``tuning_result.get("converged") is False``——旧契约里诚实的
    #      converged=false 即申报负终局，一字两义正是刀的案由）。
    #      converged=true 的旧代产物派生不出 ⑥e，判弃即红——分流按申报面、
    #      不按 fixture 名单豁免；历史误杀定性（orch r5 +6.164%）在
    #      966d29b 机制测试与 golden 复算行里，不在此重审。
    #    取数走 glob：登记路径是标准形 ``round-N/tuning/tuning_result.json``，
    #    真实盘面可在 tuning/ 根或算子子目录（登记的尾对齐面 vs 落盘布局
    #    是两件事）
    declared_rounds = [
        (item.get("round_no"), item.get("seq"))
        for item in events
        if item.get("type") == OP_DECISION_EVENT
        and (item.get("payload") or {}).get("reason")
        == om.OpReason.REJECT_DECLARED_NEGATIVE
    ]
    mismatched: list[Any] = []
    for round_no, _seq in declared_rounds:
        if not isinstance(round_no, int):
            continue
        tuning_root = run_dir / f"round-{round_no}" / "tuning"
        candidates = list(tuning_root.glob("tuning_result.json")) + list(
            tuning_root.glob("*/tuning_result.json")
        )
        if not candidates:
            continue  # 裁剪过的语料：缺席不计（golden 的产物链段照实记录）
        try:
            result = json.loads(candidates[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mismatched.append((round_no, "unreadable"))
            continue
        if not isinstance(result, dict):
            mismatched.append((round_no, "not an object"))
            continue
        if "declared_negative" in result:
            backed = result.get("declared_negative") is True
        else:
            backed = result.get("converged") is False
        if not backed:
            mismatched.append((round_no, "declaration absent"))
    check(
        "declared_negative_backed_by_artifact",
        (
            "⑥e 判弃的轮，盘上 tuning_result.json 均带当时申报面"
            "（新形态 declared_negative=true / 旧形态 converged=false）"
            f"（不符 {mismatched[:3]}）"
        ),
        not mismatched,
    )

    # 6. REJECT 弧绕 E2E：每个 OPERATOR_TUNING 出口的 phase_decision，其
    #    目标要么 ATTRIBUTION（换候选）要么 BLOCKED——REJECT 弧不进 E2E 面
    #    （模型注记：回 ATTRIBUTION＝未达回灌门槛换候选、不经 E2E）
    reject_bypassed = [
        (row.get("reason"), row.get("to"))
        for row in phase_rows
        if str(row.get("reason") or "").startswith("reject_")
        and row.get("from") == pm.OPERATOR_TUNING
        and row.get("to") not in (pm.ATTRIBUTION, pm.BLOCKED)
    ]
    check(
        "reject_arc_bypasses_e2e",
        f"REJECT 出口全部转 ATTRIBUTION/BLOCKED，不进 E2E 面（越轨 {reject_bypassed[:3]}）",
        not reject_bypassed,
    )

    # 7. 终态一致：CLOSE 时 stop_reason 必在 STOP_REASONS 且与 history 尾对齐
    phase_json_state: dict[str, Any] = {}
    if phase_json.is_file():
        try:
            phase_json_state = json.loads(phase_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            phase_json_state = {}
    if isinstance(phase_json_state, dict) and phase_json_state.get("phase") == pm.CLOSE:
        stop_reason = phase_json_state.get("stop_reason")
        tail_reason = (history[-1] or {}).get("reason") if history else None
        check(
            "close_stop_reason_valid",
            f"CLOSE 终态 stop_reason={stop_reason!r} 属 STOP_REASONS 且与 history 尾一致",
            stop_reason in pm.STOP_REASONS and stop_reason == tail_reason,
        )
    else:
        check("close_stop_reason_valid", "非 CLOSE 终态（或在飞档）——不适用", True)

    return results
