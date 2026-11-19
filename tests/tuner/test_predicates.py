"""出口谓词测试：纯函数性、门禁编号、可重放。

覆盖 `phases/predicates.py` 的 `freeze_predicate_inputs`（唯一 IO 点）与
`decide_next_phase`（纯函数判定）。

谓词为纯函数，只接受冻结后的 dict，故用例无需准备产物目录——直接构造输入断言
Decision。这同时验证了可重放契约：把历史事件中的 `predicate_inputs` 重新喂入，
即可复算出当时的结论。
"""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from tuner.phases import model as pm
from tuner.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)


def _inputs(phase: str, **kw) -> dict:
    """构造谓词输入。

    入：``phase`` 当前阶段、``kw`` 覆盖或追加的输入项。
    出：含必备公共字段（阶段、轮号、run 目录存在）的输入字典。各用例只需写出
    与本次断言相关的字段，其余由本函数补齐。
    """
    base = {"phase": phase, "round_no": 1, "run_dir_exists": True}
    base.update(kw)
    return base


# ---------------------------------------------------------------- 纯函数性


def test_decide_performs_no_io(monkeypatch):
    """CONTROL 出口的相位判定不读取磁盘（control_decision 纯函数）。"""
    def _boom(*args, **kwargs):
        raise AssertionError("decide_next_phase 不得执行任何 IO")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(Path, "read_text", _boom)
    monkeypatch.setattr(Path, "is_dir", _boom)
    decision = decide_next_phase(_inputs(
        pm.E_PRIME_REPROFILE,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="completed",
        round_outcome="delivered",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
        cycle_gain_pct=None,
        remaining_budget_s=20_000.0,
        min_run_window_s=3600,
        max_rounds=None,
        search_space_remaining=True,
        next_domain_phase=None,
    ))
    assert decision is not None and decision.target == pm.CLOSE


def test_decide_is_deterministic():
    """同输入必同输出（含 gate_results 与 predicate_inputs）。"""
    inputs = _inputs(
        pm.PROFILE,
        profile_window_seconds=60,
        profile_loads={"d": True, "p": True},
        profile_loads_ok=2,
        profile_manifest_present=True,
        profile_code_state_matches=True,
    )
    first, second = decide_next_phase(inputs), decide_next_phase(inputs)
    assert first == second


def test_replay_from_event_payload_reproduces_decision():
    """用事件里的 predicate_inputs 重算，结论一致——tuner replay 的核心。"""
    inputs = _inputs(
        pm.BASELINE,
        service_healthy=True,
        serve_pid_present=True,
        baseline_golden_present=True,
        baseline_perf_rounds=3,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        baseline_golden_consistency=0.97,
        service_lease_registered=True,
    )
    original = decide_next_phase(inputs)
    assert original is not None
    payload = original.as_event_payload(pm.BASELINE)
    replayed = decide_next_phase(payload["predicate_inputs"])
    assert replayed is not None
    assert (replayed.target, replayed.reason) == (original.target, original.reason)


def test_unknown_phase_returns_none():
    """CLOSE（终态）与 BLOCKED（等外部解除）无出口谓词。"""
    assert decide_next_phase(_inputs(pm.CLOSE)) is None
    assert decide_next_phase(_inputs(pm.BLOCKED)) is None


# ---------------------------------------------------------------- 各阶段出口


def test_init_requires_all_gates():
    """INIT 出口须 IN-1 至 IN-4 全部通过：缺任一项则停留原阶段（返回 None），
    四项齐备后才迁往 PREFLIGHT，且 gate_results 须逐项记录通过情况。"""
    assert decide_next_phase(_inputs(pm.INIT, intent_present=True)) is None
    decision = decide_next_phase(
        _inputs(
            pm.INIT,
            intent_present=True,
            intent_mode="full_loop",
            intent_has_goal=True,
            user_goal_resolved=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.PREFLIGHT
    assert decision.gate_results == {
        "IN-1": True,
        "IN-2": True,
        "IN-3": True,
        "IN-4": True,
    }


def test_init_blocks_when_input_unavailable():
    """向用户索取必要输入的次数用尽后进入 BLOCKED，而非以默认值继续——
    目标与口径不明确时产出的结论无法采信。"""
    decision = decide_next_phase(_inputs(pm.INIT, input_request_exhausted=True))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"


def test_preflight_blocks_on_env_failure():
    """环境校验任一项不通过即进入 BLOCKED，且 detail 须指明未通过的门禁编号
    （本例为模型路径不存在，对应 PF-2），便于直接定位待修项。"""
    decision = decide_next_phase(
        _inputs(
            pm.PREFLIGHT,
            resolved_present=True,
            resolved_has_serve_command=True,
            preflight_checked=True,
            aisbench_env_ok=True,
            dataset_present=True,
            model_path_exists=False,
            tools_available=True,
            resolved_npu_devices="0,1",
            port_available=True,
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-2" in decision.detail


def test_baseline_requires_three_perf_rounds():
    """BL-3：perf 必须 ≥3 轮（判定口径硬要求，中位数才有意义）。"""
    common = dict(
        service_healthy=True,
        serve_pid_present=True,
        # baseline.json 已组装，表示本阶段工作已结束；缺它则按"度量尚未跑完"停留
        baseline_present=True,
        baseline_golden_present=True,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        baseline_golden_consistency=0.97,
        service_lease_registered=True,
    )
    two = decide_next_phase(_inputs(pm.BASELINE, baseline_perf_rounds=2, **common))
    assert two is not None and two.target == pm.BLOCKED
    three = decide_next_phase(_inputs(pm.BASELINE, baseline_perf_rounds=3, **common))
    assert three is not None and three.target == pm.PROFILE


def test_baseline_retries_on_preemption_then_blocks():
    """卡被抢占：换卡重试 ≤2 次，超限 BLOCKED。"""
    args = dict(service_preempted=True, service_healthy=False)
    retry = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=1, **args))
    assert retry is not None and retry.target == pm.BASELINE
    assert retry.reason == pm.ExitReason.PREEMPTED_RETRY
    exhausted = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=2, **args))
    assert exhausted is not None
    assert exhausted.blocked_reason == "BLOCKED_SERVICE_PREEMPTED"


@pytest.mark.parametrize(
    "window,expect_block",
    [(20, False), (30, False), (120, False), (200, False), (301, True)],
)
def test_profile_window_hard_cap(window, expect_block):
    """PR-1：窗口 30–120s 合法；>300s 一律拒绝（硬上限）。"""
    decision = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=window,
            profile_loads={"d": True, "p": True},
            profile_loads_ok=2,
            profile_manifest_present=True,
            profile_code_state_matches=True,
        )
    )
    assert decision is not None
    if expect_block:
        assert decision.blocked_reason == "BLOCKED_PROFILE_PLAN"
        assert "硬上限" in decision.detail
    else:
        # 窗口不在 30–120 内时 PR-1 不过，但不是硬上限拒绝
        assert decision.blocked_reason != "BLOCKED_PROFILE_PLAN"


def test_profile_requires_two_loads():
    """PR-2：≥2 类负载（decode 型 / prefill 型）。"""
    one = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=60,
            profile_loads={"decode": True},
            profile_loads_ok=1,
            profile_manifest_present=True,
            profile_code_state_matches=True,
            profile_retry_count=0,
        )
    )
    assert one is not None and one.target == pm.PROFILE  # 自环重采
    assert one.reason == pm.ExitReason.RECOLLECT


def test_profile_code_state_must_match():
    """PR-5：采集前代码态须与生效态一致——防对错误代码态采集。"""
    decision = decide_next_phase(
        _inputs(
            pm.PROFILE,
            profile_window_seconds=60,
            profile_loads={"d": True, "p": True},
            profile_loads_ok=2,
            profile_manifest_present=True,
            profile_code_state_matches=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PR-5" in decision.detail


def test_kernel_agent_needs_input_blocks_with_recovery_instruction():
    decision = decide_next_phase(_inputs(
        pm.E_PRIME_REPROFILE,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="needs_input",
        round_outcome="needs_input",
        status_detail="缺输入",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
    ))
    assert decision is not None and decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_KERNEL_NEEDS_INPUT"
    assert "resume --unblock" in decision.detail


def test_kernel_agent_partial_without_measurement_closes_as_no_gain():
    """缺乏实测增益时衰减闸关闭，不凭 agent 的 partial 声明无限重启。"""
    decision = decide_next_phase(_inputs(
        pm.E_PRIME_REPROFILE,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="partial",
        round_outcome="delivered",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
        cycle_gain_pct=None,
        remaining_budget_s=20_000.0,
        min_run_window_s=3600,
        max_rounds=None,
        search_space_remaining=True,
        next_domain_phase=None,
    ))
    assert decision is not None and decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN


# ---------------------------------------------------------------- 冻结输入


def test_freeze_reads_products(tmp_path):
    """freeze 是唯一 IO 点：把产物状态收集成纯数据。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline" / "e2e" / "perf").mkdir(parents=True)
    (run / "baseline" / "e2e" / "accuracy").mkdir(parents=True)
    (run / "state").mkdir()
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {"seed": 0},
                "golden_baseline_consistency": 0.97,
            }
        ),
        encoding="utf-8",
    )
    for i in range(3):
        (run / "baseline" / "e2e" / "perf" / f"r{i}.json").write_text(
            "{}", encoding="utf-8"
        )
    (run / "baseline" / "e2e" / "accuracy" / "golden.json").write_text(
        "{}", encoding="utf-8"
    )
    (run / "baseline" / "serve.pid").write_text("1234", encoding="utf-8")

    inputs = freeze_predicate_inputs(run, pm.BASELINE, 1)
    assert inputs["baseline_present"] is True
    assert inputs["baseline_schema_ok"] is True
    assert inputs["baseline_perf_rounds"] == 3
    assert inputs["baseline_golden_present"] is True
    assert inputs["serve_pid_present"] is True


def test_freeze_accepts_extra_runtime_facts(tmp_path):
    """运行期事实（重试次数、审批状态等）无法从产物推导，由 handler 注入。"""
    run = tmp_path / "tuner-demo"
    run.mkdir()
    inputs = freeze_predicate_inputs(
        run, pm.BASELINE, 1, extra={"service_healthy": True, "baseline_retry_count": 1}
    )
    assert inputs["service_healthy"] is True
    assert inputs["baseline_retry_count"] == 1


def test_freeze_marks_missing_products(tmp_path):
    """空 run 目录下 freeze 须给出"产物不存在"的确定结论（布尔 False、计数 0），
    而非抛错或留空——谓词据此判定门禁不通过，无需再做存在性判断。"""
    run = tmp_path / "empty"
    run.mkdir()
    inputs = freeze_predicate_inputs(run, pm.INIT, 1)
    assert inputs["intent_present"] is False
    assert inputs["baseline_present"] is False
    assert inputs["baseline_perf_rounds"] == 0
