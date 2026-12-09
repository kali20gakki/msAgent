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
    # P3 修正:停泊(BLOCKED)而非收口(CLOSE)——改预算 resume 续跑的起跳板
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_TOKEN_BUDGET"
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


def test_spawn_gate_refuses_when_token_exhausted(tmp_path, monkeypatch):
    """发车闸:token 超限时拒发新车(停牌豁免不等于无限重试)。

    12090420 验收轮实锤的收口缺口:豁免让停牌死不占发车预算,但预算耗尽
    时重试形成死循环——拒发闸在源头掐断,拒发面 fail-open(判定故障不拦)。
    """
    import argparse

    from tuner.executors import domain as domain_mod

    _budget_face(tmp_path, 1000, 1500)  # 超限态
    captured = {}

    class _Deps:
        run_dir = tmp_path

    class _Ctx:
        task = argparse.Namespace(params={"slot": "quant", "macro_cycle": 0, "round_no": 1})

    real_spawn = domain_mod._spawn

    def _spy(ctx, deps):
        captured["spawned"] = True
        return real_spawn(ctx, deps)

    monkeypatch.setattr(domain_mod, "_spawn", _spy)
    result = domain_mod.spawn(_Ctx(), _Deps())
    assert captured.get("spawned") is not True  # 拒发:没到 _spawn
    assert result.ok is False
    assert result.metrics.get("token_budget_exhausted") is True

    # 未超限:放行(走锁,无 previous 记录 → _spawn 真跑,assert 不在拒发位)
    _budget_face(tmp_path, 1000, 500)
    result = domain_mod.spawn(_Ctx(), _Deps())
    assert result.metrics.get("token_budget_exhausted") is None


def test_control_decision_token_blocked_wins_over_time_budget():
    """判序修正(12091707 实锤):时间预算门与 token 门同开时,BLOCKED 优先
    于 CLOSE——时间门先判会把 run CLOSE 收走,改预算后 resume 无活可续。"""
    from tuner.phases import model as pm
    from tuner.phases.domain_machine import control_decision

    base = {"round_outcome": "retry", "result_status": None,
            "cycle_gain_pct": None, "macro_cycle": 0, "round_no": 2,
            "max_rounds": None, "search_space_remaining": True,
            "next_domain_phase": "DOMAIN_KERNEL",
            "remaining_budget_s": 1781.0, "min_run_window_s": 3600,
            "env_blocking": []}

    # 时间门单开(无 token 超限):照旧 CLOSE(STOP_BUDGET)——时间墙语义不变
    decision = control_decision(dict(base))
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_BUDGET

    # 两门同开:token BLOCKED 优先——停泊等修订,不是收口
    both = dict(base, token_exhausted=True, token_meter_error=None,
                token_budget_set=True)
    decision = control_decision(both)
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_TOKEN_BUDGET"

    # 计量失明:token 门不点火,时间门照旧
    blind = dict(base, token_exhausted=True, token_meter_error="失明")
    decision = control_decision(blind)
    assert decision.target == pm.CLOSE
