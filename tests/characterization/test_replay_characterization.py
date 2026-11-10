"""fixture 语料的 characterization 对账（v7 S0-2，开发计划 §4.1 收口门 ②）。

两层用例：

1. **面板自校**（不依赖语料，现在就跑）：真协调器 tick 推出一条⑥e 短弧后，
   replay 面板对这条**本代码写就**的事件流复算——recorded == replayed 零漂移、
   终态事实对上、结构不变式全绿。语料入库前先证明面板自身不是常返绿的空转
   （空语料 + 坏面板＝双重自欺，什么都守不住）。
2. **golden 对账**（``fixture_dir`` 参数化＝active 语料）：判定复算行＋终态
   事实 vs ``golden/<name>.json``。golden 由当前代码生成一次
   （``CHARZ_UPDATE_GOLDEN=1``）后随语料 commit；其后代码演进改变判定结论时
   此处当场红——golden 更新＝显式声明变化面（收口门 ⑤ 的审查物），永不
   静默。已知漂移（run A 半路装刀、代码演进）连 code_change 锚一起**钉在
   golden 里**，是基线的一部分而非失败。

结构不变式（迁移合法性/轮号唯二增位/⑥e 申报一致性/REJECT 绕 E2E）不进
golden、直接断言——机器语义的底线不存在「改 golden 豁免」的路。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import corpus_registry
from replay_harness import (
    load_events,
    replay_op_decisions,
    replay_phase_decisions,
    structural_invariants,
    terminal_facts,
)

# 冒烟弧的播种件在 tests/skills/tuner-orchestrator（真协调器 + 真事件流），
# 面板自校借它的机器，不在 characterization 里另养一台假机器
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


# ---------------------------------------------------------------- 面板自校


def _recorded_ids(store):
    return [row["seq"] for row in store.events()]


def test_harness_selfcheck_on_fresh_arc(tmp_path):
    """面板自校：真机器⑥e 弧上零漂移、终态对上、不变式全绿。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_declared_negative_session(coordinator, op_state=om.CANDIDATE_EDIT)
        _drive(coordinator, pm.ATTRIBUTION)
        assert coordinator.machine.phase == pm.ATTRIBUTION
        assert coordinator.machine.round_no == 2
        run_dir = coordinator.run_dir

        events, truncated = load_events(run_dir)
        assert not truncated, "干净收尾的 run 不该有残缺尾行"
        types = {item["type"] for item in events}
        assert "op_decision" in types
        assert "phase_decision" in types
        assert "candidates_carried" in types

        # 本代码写就的事件流：复算必须逐条吻合（零漂移）
        phase_rows = replay_phase_decisions(events)
        assert phase_rows, "至少一条 phase_decision"
        assert all("drift" not in row for row in phase_rows), [
            row.get("drift") for row in phase_rows
        ]
        op_rows = replay_op_decisions(events)
        assert op_rows, "⑥e 弧至少一条 op_decision"
        assert all("drift" not in row for row in op_rows)

        # 终态事实
        facts = terminal_facts(run_dir)
        assert facts["phase"] == pm.ATTRIBUTION
        assert facts["round_no"] == 2
        assert facts["history_tail"]["to"] == pm.ATTRIBUTION
        assert facts["history_tail"]["reason"] == (
            pm.ExitReason.REJECT_DECLARED_NEGATIVE
        )

        # 结构不变式全绿
        violations = [
            row for row in structural_invariants(run_dir, events) if not row["ok"]
        ]
        assert violations == []
    finally:
        coordinator.close()


def test_harness_selfcheck_flags_injected_drift(tmp_path):
    """漂移检测面自证：抽走一条判定入参里的关键事实后，复算应给出**不同
    结论**（若面板把任何输入都复算成历史结论，漂移检测就是摆设）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        _seed_declared_negative_session(coordinator, op_state=om.REJECT)
        _drive(coordinator, pm.ATTRIBUTION)
        events, _ = load_events(coordinator.run_dir)
        rows = replay_phase_decisions(events)
        reject_row = next(
            row
            for row in rows
            if row["reason"] == pm.ExitReason.REJECT_DECLARED_NEGATIVE
        )
        # 篡改该判定的冻结输入：判弃申报被抹掉 → 复算应不再是判弃收口
        assert isinstance(reject_row["replay"], dict)
        decision_event = next(
            item
            for item in events
            if item.get("type") == "phase_decision"
            and (item.get("payload") or {}).get("reason")
            == pm.ExitReason.REJECT_DECLARED_NEGATIVE
        )
        decision_event["payload"]["predicate_inputs"]["op_state"] = (
            om.CANDIDATE_EDIT
        )
        tampered_rows = replay_phase_decisions(events)
        tampered_row = next(
            row for row in tampered_rows if row["seq"] == reject_row["seq"]
        )
        assert (
            tampered_row["replay"] is None
            or tampered_row["replay"]["reason"]
            != pm.ExitReason.REJECT_DECLARED_NEGATIVE
        ), "抹掉 op 终态后复算仍判弃＝面板没有真的在复算"
    finally:
        coordinator.close()


# ---------------------------------------------------------------- golden 对账

_UPDATE_GOLDEN = os.environ.get("CHARZ_UPDATE_GOLDEN") == "1"


def _golden_path(fixture_dir: Path) -> Path:
    return corpus_registry.GOLDEN_DIR / f"{fixture_dir.name}.json"


def test_corpus_registry_has_active_fixture():
    """语料在场性（收口门 ② 的前置）：active 语料数 = 0 时红——空语料的
    characterization 绿毫无意义（门脚本同口径，此处让 pytest 面也看得见）。"""
    active = corpus_registry.active_fixtures()
    assert active, (
        "characterization 语料库为空：登记表 "
        f"{corpus_registry.CORPUS_DIR / 'README.md'} 无 active 行或语料未拷入"
    )


def test_golden_replay_and_terminal(fixture_dir):
    """active 语料的 golden 对账（漂移注记含在 golden 里，见模块 docstring）。"""
    events, truncated = load_events(fixture_dir)
    doc = {
        "fixture": fixture_dir.name,
        "truncated_tail": truncated,
        "phase_replay": replay_phase_decisions(events),
        "op_replay": replay_op_decisions(events),
        "terminal": terminal_facts(fixture_dir),
    }
    golden_path = _golden_path(fixture_dir)
    if _UPDATE_GOLDEN:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        pytest.fail(
            f"golden 已生成：{golden_path.name}——人核 diff（这就是声明变化面的"
            "审查物）后随语料一起 commit"
        )
    assert golden_path.is_file(), (
        f"golden 缺席：{golden_path}——先 CHARZ_UPDATE_GOLDEN=1 生成并人核"
    )
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert doc == golden, (
        "判定复算/终态与 golden 不符：确认这是阶段内的显式行为变化（收口门 ⑤），"
        "人核后以 CHARZ_UPDATE_GOLDEN=1 重生成并 commit——不是静默更新"
    )


def test_golden_structural_invariants_held(fixture_dir):
    """结构不变式（不进 golden、直接断言）：迁移合法性、轮号唯二增位、⑥e
    申报一致性、REJECT 弧绕 E2E——重构后必须仍成立，无「声明变化」豁免路。"""
    events, _truncated = load_events(fixture_dir)
    violations = [
        row for row in structural_invariants(fixture_dir, events) if not row["ok"]
    ]
    assert violations == []


# ---------------------------------------------------------------- ⑥e era 单钉


def _mini_6e_events() -> list[dict]:
    """最小 ⑥e 事件流：单条 op_decision 判弃（orch round-1 的最小形）。"""
    return [
        {
            "seq": 1,
            "type": "op_decision",
            "round_no": 1,
            "payload": {
                "from": om.CANDIDATE_EDIT,
                "to": om.REJECT,
                "reason": om.OpReason.REJECT_DECLARED_NEGATIVE,
            },
        }
    ]


def _write_round1_result(run_dir: Path, payload: dict) -> None:
    tuning = run_dir / "round-1" / "tuning"
    tuning.mkdir(parents=True)
    (tuning / "tuning_result.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _invariant_row(run_dir: Path, name: str) -> dict:
    rows = structural_invariants(run_dir, _mini_6e_events())
    return next(row for row in rows if row["name"] == name)


@pytest.mark.parametrize(
    ("result_payload", "expected_ok"),
    [
        # 新形态（966d29b 分家刀后，schema 必填键）：只认 true——run A
        # round-1/2 的 ⑥e 即此形
        pytest.param(
            {"declared_negative": True, "converged": True}, True, id="new-declared"
        ),
        pytest.param(
            {"declared_negative": False, "converged": True},
            False,
            id="new-false-red",
        ),
        # 旧形态（键缺席＝分家刀前产物）：申报面＝converged is False
        # （旧派生线「converged is False 即申报」）——orch r1/r2/r3/r5 的
        # ⑥e 即此形（r5 的「诚实 false 被当申报」误杀由分家刀定谳，不在此重审）
        pytest.param({"converged": False}, True, id="old-converged-false"),
        # 旧代产物 converged=true 派生不出 ⑥e——判弃即红（不按代豁免、按申报面）
        pytest.param({"converged": True}, False, id="old-converged-true-red"),
    ],
)
def test_6e_backing_era_rule(tmp_path, result_payload, expected_ok):
    """⑥e 申报一致性不变式的 era 分层单钉（不依赖语料）：两代申报面各判
    各的——新形态只认 declared_negative=true，旧形态（键缺席＝966d29b 分家
    刀前产物）只认 converged=false；任何一代的「无申报判弃」都红。钉死
    分层规则本身，防未来重构把旧形态豁免悄悄放宽成按代豁免。"""
    _write_round1_result(tmp_path, result_payload)
    row = _invariant_row(tmp_path, "declared_negative_backed_by_artifact")
    assert row["ok"] is expected_ok, row["detail"]
