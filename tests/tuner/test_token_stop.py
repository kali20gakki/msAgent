"""token 停牌契约(P2,token_budget_design.md §4.4):判定 fail-open、标记锚定、
看门狗读取、宽限窗常量。"""

import json
import time
from pathlib import Path

from tuner import token_budget, token_meter, token_stop


def _budget_face(run: Path, effective: int | None, spent: int, *, error: str | None = None) -> None:
    state = run / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "token-usage.json").write_text(json.dumps({
        "version": 1, "meter_error": error,
        "budget": {"effective_tokens": effective, "spent_tokens": spent,
                    "remaining_tokens": None, "exhausted": spent >= (effective or 0),
                    "metric": "total"},
        "sessions": {}, "files": {}, "per_role": {},
    }), encoding="utf-8")


def test_should_stop_only_when_exhausted_and_face_present(tmp_path):
    _budget_face(tmp_path, 1000, 1500)
    verdict = token_stop.should_stop(tmp_path)
    assert verdict and verdict["exhausted"] is True

    _budget_face(tmp_path, 1000, 500)
    assert token_stop.should_stop(tmp_path) is False

    # 无预算/账面缺场:不点火
    _budget_face(tmp_path, None, 999999)
    assert token_stop.should_stop(tmp_path) is False
    empty = tmp_path / "empty"
    empty.mkdir()
    assert token_stop.should_stop(empty) is False


def test_should_stop_blind_meter_never_fires(tmp_path):
    """计量失明不点火——探针故障≠世界故障(宁可不杀,不可错杀)。"""
    _budget_face(tmp_path, 1000, 999999, error="invocations 不可读")
    assert token_stop.should_stop(tmp_path) is False


def test_mark_stop_idempotent_and_anchored(tmp_path):
    mark = token_stop.mark_stop(tmp_path, tmp_path, "mark-1", "kernel", now=100)
    assert mark == {"source": "token_budget", "reap_mark": "mark-1",
                     "slot": "kernel", "ts": 100}
    # 幂等:已存在不重写
    again = token_stop.mark_stop(tmp_path, tmp_path, "mark-1", "kernel", now=200)
    assert again["ts"] == 100

    # 锚定:换 reap_mark 的读不到旧标记
    assert token_stop.read_stop(tmp_path, "mark-2") is None
    assert token_stop.read_stop(tmp_path, "mark-1") == mark
    assert token_stop.read_stop(tmp_path / "nope", "mark-1") is None


def test_clear_stop_removes_marker(tmp_path):
    token_stop.mark_stop(tmp_path, tmp_path, "mark-1", "kernel")
    token_stop.clear_stop(tmp_path)
    assert token_stop.read_stop(tmp_path, "mark-1") is None


def test_budget_face_reads_meter_ledger(tmp_path):
    """判定面吃 meter 的真账面——含在飞派生值(spent_tokens 是活账)。"""
    token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 100}}, {}, now=1)
    trace = tmp_path / token_meter.INVOCATIONS / "d1" / "events.jsonl"
    trace.parent.mkdir(parents=True)
    row = {"time": "t", "type": "AssistantMessage",
           "value": {"session_id": "s1", "message_id": "m1",
                     "usage": {"input_tokens": 200}, "content": []}}
    trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
    token_meter.refresh(tmp_path, now=1000)  # 在飞派生值 200 已入 spent
    verdict = token_stop.should_stop(tmp_path)
    assert verdict and verdict["spent_tokens"] == 200


def test_grace_constant_aligned_with_stop_budget():
    """宽限窗 60s:覆盖看门狗轮询(2.5s)+ interrupt 生效 + 收尾,对齐
    CLOSE_AGENT_GRACE_S(40s)与 --grace(40s)的品格。"""
    assert token_stop.TOKEN_STOP_GRACE_S >= 40.0
    assert token_stop.STOP_SOURCE == "token_budget"


def test_domain_machine_token_gate_parks_run():
    """域机 token 门:超限且未失明 → CLOSE(STOP_BUDGET);失明/缺键/未超不点火。"""
    from tuner.phases import model as pm
    from tuner.phases.domain_machine import decide_next_domain_state

    base = {"domain_state": "DOMAIN_COLLECT", "remaining_budget_s": 3600.0,
            "min_run_window_s": 60.0, "chain_outcomes": {}, "needs_input": None}

    exhausted = dict(base, token_exhausted=True, token_meter_error=None,
                     token_budget_set=True, token_spent=2100000)
    decision = decide_next_domain_state(exhausted)
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET
    assert decision.gate_results.get("token_budget") is True

    # 计量失明:不点火(宁可不杀,不可错杀)
    blind = dict(base, token_exhausted=True, token_meter_error="invocations 不可读")
    decision = decide_next_domain_state(blind)
    assert decision is None or decision.gate_results.get("token_budget") is not True

    # 未超限/键缺席(老 run):门 inert
    fine = dict(base, token_exhausted=False, token_meter_error=None)
    decision = decide_next_domain_state(fine)
    assert decision is None or decision.gate_results.get("token_budget") is not True
    legacy = dict(base)
    decision = decide_next_domain_state(legacy)
    assert decision is None or decision.gate_results.get("token_budget") is not True
