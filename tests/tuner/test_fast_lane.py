"""objective 快速通道已随 ``--goal`` 下线（11-25 D5）——本文件是"拆雷"回归钉。

原文件钉的是"目标达标 → tick 头快速收口"，整套机制（CLI ``--goal``、intent 目标段、
baseline ``user_goal.goal_throughput_pct``、``decision.objective_attained``、
coordinator 的 tick 头快通道、域弧 ``goal_reached`` 分支）已整段删除。

保留两条面向历史的只读契约：

* ``stop_goal_reached`` / ``target_reached`` 两个**词表字符串**仍在
  ``phases.model`` 里——旧 run 的事件流、终报与 ``replay`` 要能读它们；
* ``decision.declared_latency_slo`` 双读 ``latency_slo``（新）与 ``user_goal``
  （存量 run），延迟两轴语义不变。
"""

from __future__ import annotations

import inspect

from tuner.coordinator import Coordinator
from tuner.phases import model as pm
from tuner.state import decision as sd


def test_the_goal_fast_lane_is_gone():
    """agent 侧入口全部消失：没有 objective_attained、没有 _goal_reached。"""
    assert not hasattr(sd, "objective_attained")
    assert not hasattr(sd, "declared_goal_pct")
    assert not hasattr(Coordinator, "_goal_reached")


def test_the_goal_vocabulary_survives_for_history_only():
    """词表字符串保留（旧 run 只读），但仍登记为停止类 reason。"""
    assert pm.ExitReason.STOP_GOAL_REACHED in pm.STOP_REASONS
    assert pm.ExitReason.TARGET_REACHED in pm.STOP_REASONS
    assert pm.ExitReason.TARGET_REACHED in pm.SUCCESS_STOP_REASONS


def test_chain_completion_is_a_normal_stop_reason():
    """D6：链尽收口是正常停止类，可镜像进 run.stop_reason。"""
    assert pm.ExitReason.STOP_CHAIN_COMPLETED in pm.STOP_REASONS
    assert pm.ExitReason.STOP_CHAIN_COMPLETED in pm.NORMAL_STOP_REASONS
    assert pm.is_stop_reason(pm.ExitReason.STOP_CHAIN_COMPLETED)


def test_latency_slo_reads_the_new_segment_and_the_legacy_one():
    """D3 改名双读：新段优先，存量 ``user_goal`` 段作回退。"""
    assert sd.declared_latency_slo({}) == {}
    assert sd.declared_latency_slo(
        {"latency_slo": {"ttft_limit_ms": 2500, "tpot_limit_ms": 90.5}}
    ) == {"ttft": 2500.0, "tpot": 90.5}
    # 存量 run：段名还是 user_goal
    assert sd.declared_latency_slo(
        {"user_goal": {"ttft_limit_ms": 1200}}
    ) == {"ttft": 1200.0}
    # 两段同键：新段说了算
    assert sd.declared_latency_slo(
        {
            "latency_slo": {"ttft_limit_ms": 1000},
            "user_goal": {"ttft_limit_ms": 2000},
        }
    ) == {"ttft": 1000.0}
    for bad in (True, "abc", -1):
        assert sd.declared_latency_slo(
            {"latency_slo": {"ttft_limit_ms": bad}}
        ) == {}
    assert sd.declared_latency_slo({"latency_slo": 5}) == {}


def test_the_verdict_keeps_no_goal_input_from_the_orchestrator():
    """判卷函数的 goal 能力只留给 skill 线：``evaluate`` 的入参没有 goal 通道，
    goal 只能经 ``cli_params`` 的键（编排器从不传）进入。"""
    params = inspect.signature(sd.evaluate).parameters
    assert "goal_pct" not in params
    assert "goal_throughput_pct" not in params
