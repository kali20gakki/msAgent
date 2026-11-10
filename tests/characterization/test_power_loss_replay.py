"""断电重放（kill -9 形态）测试件（v7 S1-7，开发计划 §S1「断电重放测试补齐」）。

谓词冻结规范（docs/tuner/predicate_freeze_spec.md 契约 C2/C3/C5/C6）的断电面
钉死：进程在持久化序列的任意一刀被杀后，盘上剩什么、哪些面仍自洽。全部走
真协调器⑥e 弧＋真事件流（借 smoke 套件机器），不另养假机器——kill -9 的
盘面残留只能从真写入序推，不能从假模型推。

落盘序（规范 C3）：①事件→SQLite（autocommit）→②事件→jsonl append→
③游标 phase.json。杀在任意一刀的三种残留各有对应用例：

* R1 撕裂尾行（杀在②中途）——丢弃＋上报，幸存者零漂移（两条用例）；
* R2 镜像差一条（杀在①②之间）——DB 有 jsonl 没有，两 face 各自自洽；
* R3 游标滞后（杀在②③之间）——事件面永远 ⊇ 游标面，「游标先行、判定
  缺席」不存在。

外加 C5 的最强形：run 树整体蒸发后，拿走事件流仍零漂移复算——「离线复算」
的离线是真的。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from replay_harness import (
    load_events,
    replay_op_decisions,
    replay_phase_decisions,
    structural_invariants,
)
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase

# 冒烟弧的播种件在 tests/skills/tuner-orchestrator（真协调器 + 真事件流），
# 与 test_replay_characterization.py 同一借用纪律
_SMOKE_DIR = Path(__file__).resolve().parents[1] / "skills" / "tuner-orchestrator"
if str(_SMOKE_DIR) not in sys.path:
    sys.path.insert(0, str(_SMOKE_DIR))

from test_coordinator import make_coordinator  # noqa: E402
from test_full_arc_smoke import (  # noqa: E402
    _drive,
    _seed_declared_negative_session,
)
from msagent.tuner_orchestrator.phases import model as pm  # noqa: E402
from msagent.tuner_orchestrator.phases import op_machine as om  # noqa: E402


def _killed_arc(tmp_path: Path):
    """出：跑完⑥e 弧后**未做任何收尾清理**的 run 目录形态（进程横死前的盘面）。

    _drive 到 ATTRIBUTION round-2 本就是弧的中途态（无 CLOSE、无 stop_reason），
    与被 kill -9 的在飞 run 同形。
    """
    coordinator = make_coordinator(tmp_path)
    _seed_declared_negative_session(coordinator, op_state=om.CANDIDATE_EDIT)
    _drive(coordinator, pm.ATTRIBUTION)
    run_dir = coordinator.run_dir
    db_rows = coordinator.store.events(event_type="phase_decision")
    coordinator.close()
    return run_dir, db_rows


# ------------------------------------------------------------- R1 撕裂尾行


def test_torn_tail_is_dropped_and_survivors_replay_zero_drift(tmp_path):
    """R1（杀在 jsonl append 中途）：撕裂行丢弃＋如实上报，committed 前缀的
    判定复算逐条吻合、结构不变式在前缀上仍全绿——机器语义的底线不因断电
    悬空。"""
    run_dir, _ = _killed_arc(tmp_path)
    events_path = run_dir / "events" / "events.jsonl"
    committed_lines = events_path.read_text(encoding="utf-8").splitlines()
    assert committed_lines, "⑥e 弧至少落过事件"

    # 断电模拟：下一笔事件写了一半（撕裂的 seq＝末条 +1，写实）
    torn = json.loads(committed_lines[-1])
    fragment = json.dumps({"seq": torn["seq"] + 1, "type": "phase_decision"})
    events_path.write_text(
        events_path.read_text(encoding="utf-8") + fragment[:-6],
        encoding="utf-8",
    )

    events, truncated = load_events(run_dir)
    assert truncated, "撕裂尾行必须被上报（进 golden 供人核），不是静默吞掉"
    assert len(events) == len(committed_lines), "丢弃的只能是那条写坏的字节"

    rows = replay_phase_decisions(events)
    assert rows and all("drift" not in row for row in rows)
    op_rows = replay_op_decisions(events)
    assert op_rows and all("drift" not in row for row in op_rows)
    violations = [
        row for row in structural_invariants(run_dir, events) if not row["ok"]
    ]
    assert violations == [], "committed 前缀上不变式必须全绿（无 CLOSE 的在飞档亦然）"


def test_no_jsonl_prefix_ever_parses_as_a_complete_event(tmp_path):
    """R1 的安全前提（规范 C3 注记）：jsonl 每行是单次 write 的完整 JSON 对象，
    任何**真前缀**必然括号不闭合、解析必炸——撕裂行只能被丢弃，不可能被
    误读成一条缺字段的假事件（后者比丢一条危险得多：假 seq/假 payload 会
    污染整条审计链）。经验钉：对真实判定行取多档切割位逐个验。"""
    run_dir, _ = _killed_arc(tmp_path)
    events_path = run_dir / "events" / "events.jsonl"
    lines = [ln for ln in events_path.read_text(encoding="utf-8").splitlines() if ln]
    decision_line = next(
        ln for ln in lines if '"phase_decision"' in ln
    )
    # 完整行（去换行）必须是合法 JSON——单次 write 写完只差换行＝完整事件
    assert isinstance(json.loads(decision_line), dict)
    # 真前缀逐档切割：全部解析失败
    for cut in (0.25, 0.5, 0.75, 0.95):
        prefix = decision_line[: max(1, int(len(decision_line) * cut))]
        try:
            json.loads(prefix)
        except json.JSONDecodeError:
            continue
        raise AssertionError(
            f"真前缀在 {cut} 切割位解析成功＝撕裂行可能伪装成完整事件：{prefix!r}"
        )


# ------------------------------------------------- R2 镜像差一条（DB ⊇ jsonl）


def test_kill_between_the_two_writes_leaves_both_faces_self_consistent(tmp_path):
    """R2（杀在 SQLite commit 之后、jsonl append 之前）：DB 比 jsonl 多至多
    一条事件。两 face 各自自洽：jsonl 幸存者零漂移；DB-only 那条带完整
    predicate_inputs、复算同结论——「决策落了账没有输入」的形态不存在
    （契约 C2）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_declared_negative_session(coordinator, op_state=om.REJECT)
        _drive(coordinator, pm.ATTRIBUTION)
        run_dir = coordinator.run_dir
        last = coordinator.store.events(event_type="phase_decision")[-1]
        before_jsonl = sum(
            1
            for ln in (run_dir / "events" / "events.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if ln and json.loads(ln).get("type") == "phase_decision"
        )
        # 重放刚发生的真实判定（真实 payload 含完整冻结输入）——复刻「下一次
        # 写入走到 SQLite、没走到 jsonl」的窗口
        coordinator.store.append_event(
            "phase_decision",
            last["payload"],
            phase=last["phase"],
            round_no=last["round_no"],
        )
        db_rows = coordinator.store.events(event_type="phase_decision")
    finally:
        coordinator.close()
    assert len(db_rows) == before_jsonl + 1

    # 断电吃掉 jsonl 里那半笔（append 的最后一行）
    events_path = run_dir / "events" / "events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert lines
    events_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    # jsonl face：少一条，但幸存者零漂移
    events, truncated = load_events(run_dir)
    assert not truncated
    jsonl_decisions = [e for e in events if e.get("type") == "phase_decision"]
    assert len(jsonl_decisions) == len(db_rows) - 1
    assert all("drift" not in row for row in replay_phase_decisions(events))

    # DB-only 那条：自载完整冻结输入、复算同结论（CLI replay 读的就是这个面）
    inputs = last["payload"].get("predicate_inputs")
    assert isinstance(inputs, dict) and inputs, "决策事件不带输入＝审计链断点"
    replayed = decide_next_phase(inputs)
    assert replayed is not None
    assert replayed.target == last["payload"]["to"]
    assert replayed.reason == last["payload"]["reason"]


# ------------------------------------------- R3 游标滞后（事件面 ⊇ 游标面）


def test_the_cursor_face_never_leads_the_event_face(tmp_path):
    """R3（杀在 jsonl append 之后、phase.json 落盘之前）：游标滞后至多一条。
    不变量钉死方向性——phase.json history 里的每条迁移，其判定事件（含冻结
    输入）必已在事件流里；反向（游标先行、判定缺席）不存在。干净弧上两
    face 逐条对齐。"""
    run_dir, _ = _killed_arc(tmp_path)
    phase_state = json.loads(
        (run_dir / "state" / "phase.json").read_text(encoding="utf-8")
    )
    history = phase_state.get("history") or []
    assert history, "⑥e 弧至少一次迁移"

    events, _ = load_events(run_dir)
    decision_payloads = [
        (e.get("payload") or {})
        for e in events
        if e.get("type") == "phase_decision"
    ]
    # 事件面 ⊇ 游标面（断电残留只多不少）；逐条 from/to/reason 对齐
    assert len(decision_payloads) >= len(history)
    for entry, payload in zip(history, decision_payloads):
        assert entry["from"] == payload["from"]
        assert entry["to"] == payload["to"]
        assert entry["reason"] == payload["reason"]
        # 契约 C2：能对上的判定必自载冻结输入
        assert isinstance(payload.get("predicate_inputs"), dict)


# ------------------------------------------------- C5 离线是真的离线


def test_replay_survives_total_run_tree_loss(tmp_path):
    """C5 最强形：进程死了、run 树整个没了——被抢救出来的事件流（移交档案面
    的本义）单独仍零漂移复算。规范 C1 的推论在此验尸：谓词层对 inputs 之外
    的盘面零依赖，若有任何回读 run_dir 的暗道，树一删这条就红。"""
    run_dir, _ = _killed_arc(tmp_path)
    events, truncated = load_events(run_dir)
    assert not truncated and events

    # 树蒸发（只剩内存里抢救出的事件流）
    shutil.rmtree(run_dir)
    assert not run_dir.exists()

    phase_rows = replay_phase_decisions(events)
    assert phase_rows and all("drift" not in row for row in phase_rows)
    op_rows = replay_op_decisions(events)
    assert op_rows and all("drift" not in row for row in op_rows)
