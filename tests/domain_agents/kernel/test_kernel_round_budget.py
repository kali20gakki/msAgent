"""kernel.round_budget：states/ 状态链轮次验账（Phase 2 新版）。

取代旧 checkpoint 台账：completed_rounds 由状态链重算（defer 轮 + 紧随
ready_for_verify 的 verify 轮），claimed 与链上实算不符即被外层判伪。
"""

from __future__ import annotations

import json
import time

import pytest

from domain_agents.kernel.contracts import ContractError
from domain_agents.kernel.round_budget import STATE_REF, state, usage, verify_usage
from test_state_machine import (A_V2, B_V2, SRC_A, SRC_B, do_implement, do_plan,
                                do_setup, do_verify, make_ws)


def _brief(brief_path):
    return json.loads(brief_path.read_text())


def _defer_chain(capsys, tmp_path, *, assigned=5, deadline=None, cap=False):
    """setup → r1 defer → r2 ready+verify(keep)：completed_rounds == 2。"""
    ws, brief_path = make_ws(tmp_path, assigned=assigned, deadline=deadline)
    if cap:
        brief = _brief(brief_path)
        brief["process"]["round_budget"].update(semantics="cap", assigned_rounds=None)
        brief_path.write_text(json.dumps(brief))
    do_setup(capsys, ws, brief_path)
    do_plan(capsys, ws, brief_path, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief_path, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief_path, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_matching_verified_best")
    do_implement(capsys, ws, brief_path, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    do_verify(capsys, ws, brief_path, "r02_verify.json", outcome="keep",
              opp_ids=("op1", "op2"))
    return ws, brief_path


def test_verify_usage_recounts_rounds_from_state_chain(capsys, tmp_path):
    ws, brief_path = _defer_chain(capsys, tmp_path)
    brief = _brief(brief_path)
    value = verify_usage(brief, tmp_path)
    assert value == {"allocation_id": "a1", "assigned_rounds": 5, "completed_rounds": 2,
                     "quota_status": "unfulfilled", "shortfall_reason": "execution_failed",
                     "state_ref": STATE_REF}
    # claimed 与链上实算一致则原样返回
    assert verify_usage(brief, tmp_path, {**value, "shortfall_reason": "candidates_exhausted"})[
        "completed_rounds"] == 2


def test_verify_usage_rejects_foreign_state_ref_and_missing_chain(capsys, tmp_path):
    ws, brief_path = _defer_chain(capsys, tmp_path)
    brief = _brief(brief_path)
    claimed = verify_usage(brief, tmp_path)
    with pytest.raises(ContractError, match="state reference"):
        verify_usage(brief, tmp_path, {**claimed, "state_ref": ".kernel-checkpoints/latest.json"})
    empty_ws, empty_brief_path = make_ws(tmp_path, tag=9)
    with pytest.raises(ContractError, match="missing state chain"):
        verify_usage(_brief(empty_brief_path), tmp_path, claimed)


def test_fulfilled_quota_after_last_verify(capsys, tmp_path):
    ws, brief_path = make_ws(tmp_path, assigned=1)
    do_setup(capsys, ws, brief_path)
    do_plan(capsys, ws, brief_path, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief_path, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief_path, "r01_verify.json", outcome="keep",
              stop_reason="max_rounds")
    value = verify_usage(_brief(brief_path), tmp_path)
    assert value["completed_rounds"] == 1
    assert value["quota_status"] == "fulfilled"
    assert value["shortfall_reason"] is None


def _ready_chain(capsys, tmp_path, *, assigned=5, deadline=None, tag=0):
    """setup → r1 ready+verify(keep)：completed_rounds == 1（无 defer 轮）。"""
    ws, brief_path = make_ws(tmp_path, assigned=assigned, deadline=deadline, tag=tag)
    do_setup(capsys, ws, brief_path)
    do_plan(capsys, ws, brief_path, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief_path, "r01_implement.json", opp_id="op1",
                 outcome="ready_for_verify", changes={SRC_A: A_V2}, next_state="verify")
    do_verify(capsys, ws, brief_path, "r01_verify.json", outcome="keep")
    return ws, brief_path


def test_cap_semantics_running_then_finished(capsys, tmp_path):
    ws, brief_path = _defer_chain(capsys, tmp_path, cap=True)
    brief = _brief(brief_path)
    running = verify_usage(brief, tmp_path)
    assert running["quota_status"] == "running" and running["shortfall_reason"] is None
    assert running["assigned_rounds"] is None and running["completed_rounds"] == 2
    finished = verify_usage(brief, tmp_path, {**running, "quota_status": "finished",
                                              "shortfall_reason": "candidates_exhausted"})
    assert finished["quota_status"] == "finished"


def test_state_progress_view_counts_failed_attempts(capsys, tmp_path):
    ws, brief_path = make_ws(tmp_path, assigned=5)
    do_setup(capsys, ws, brief_path)
    do_plan(capsys, ws, brief_path, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief_path, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief_path, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_matching_verified_best")
    do_implement(capsys, ws, brief_path, "r02_implement.json", opp_id="op2",
                 outcome="local_failed_rollback", changes=None, next_state="plan")

    class _Context:
        workspace = ws
        brief = _brief(brief_path)

    progress = state(_Context())
    assert progress["completed_rounds"] == 1  # 失败回退轮不计入
    assert progress["attempts_started"] == 1
    assert progress["active_attempt"] is None
    assert set(progress) == {"allocation_id", "assigned_rounds", "completed_rounds",
                             "attempts_started", "active_attempt", "turns_used"}


def test_state_progress_view_reports_cumulative_turns(capsys, tmp_path):
    from domain_agents.kernel.turn_usage import record_turns

    ws, brief_path = _ready_chain(capsys, tmp_path)
    record_turns(ws, 4)

    class _Context:
        workspace = ws
        brief = _brief(brief_path)

    assert state(_Context())["turns_used"] == 4


def test_tampered_chain_fails_closed(capsys, tmp_path):
    ws, brief_path = _defer_chain(capsys, tmp_path)
    path = ws / "states" / "r01_implement.json"
    data = json.loads(path.read_text())
    data["decision"]["outcome"] = "local_failed_rollback"  # 抹掉已计轮次
    path.write_text(json.dumps(data))
    with pytest.raises(ContractError, match="state chain"):
        verify_usage(_brief(brief_path), tmp_path)


def test_forged_time_exhaustion_is_rejected(capsys, tmp_path):
    # 距截止 1 小时的链：申报 time_exhausted 系伪造，拒收
    ws, brief_path = _ready_chain(capsys, tmp_path, deadline=time.time() + 3600)
    brief = _brief(brief_path)
    forged = {**verify_usage(brief, tmp_path), "shortfall_reason": "time_exhausted"}
    with pytest.raises(ContractError, match="deadline"):
        verify_usage(brief, tmp_path, forged)
    # 收尾窗口内的链（deadline 已在 e2e_reserve_s 内）：申报属实，接受
    ws2, brief_path2 = _ready_chain(capsys, tmp_path, deadline=time.time() + 600, tag=2)
    brief2 = _brief(brief_path2)
    forged2 = {**verify_usage(brief2, tmp_path), "shortfall_reason": "time_exhausted"}
    assert verify_usage(brief2, tmp_path, forged2)["shortfall_reason"] == "time_exhausted"


def test_usage_shape_is_validated(capsys, tmp_path):
    ws, brief_path = _defer_chain(capsys, tmp_path)

    class _Context:
        workspace = ws
        brief = _brief(brief_path)

    value = usage(_Context())
    assert set(value) == {"allocation_id", "assigned_rounds", "completed_rounds",
                          "quota_status", "shortfall_reason", "state_ref"}
    assert value["state_ref"] == "states/"
