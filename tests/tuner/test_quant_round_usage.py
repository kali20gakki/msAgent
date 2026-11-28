"""quant 域的业务轮申报：轮账推导、脊柱侧核验与登记表能力声明。"""

import json

import pytest

from domain_agents.common.round_budget import PROTOCOL, validate_usage
from domain_agents.quant import round_usage
from tuner.domains.registry import builtin_registry


def _brief(assigned=3, *, grant=True):
    process = {"workspace_dir": ""}
    if grant:
        process["round_budget"] = {
            "plan_id": "rb-test",
            "plan_sha256": "0" * 64,
            "allocation_id": "rb-test:quant",
            "unit": round_usage.UNIT,
            "assigned_rounds": assigned,
        }
    return {"brief_id": "brief-quant-c0-r1", "domain": "quant", "process": process}


def _round(workspace, number, *, score=54.2, state_failure=None, manifest=None, evaluated=True):
    directory = workspace / "work" / f"round_{number}"
    directory.mkdir(parents=True, exist_ok=True)
    if evaluated:
        payload = {"datasets": {"gpqa": {"score": score}}}
        if state_failure is not None:
            payload["state_failure"] = state_failure
        (directory / "eval_result.json").write_text(json.dumps(payload), encoding="utf-8")
    (directory / "quant_manifest.json").write_text(
        json.dumps(manifest if manifest is not None else {"quantized_path": f"round_{number}/quantized"}),
        encoding="utf-8",
    )
    return directory


def _workspace(tmp_path, brief):
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    brief["process"]["workspace_dir"] = str(workspace)
    return workspace


def test_measured_rounds_requires_a_completed_measurement(tmp_path):
    workspace = tmp_path / "ws"
    _round(workspace, 1, score=54.2)
    _round(workspace, 2, score=41.0, state_failure="strategy_no_solution")
    _round(workspace, 3, evaluated=False)
    assert round_usage.measured_rounds(workspace) == 1


def test_fulfilled_when_assigned_rounds_were_measured(tmp_path):
    brief = _brief(2)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    _round(workspace, 2)

    usage = round_usage.derive(brief, workspace, "completed")
    # v2 cap 语义：终局交卷＝finished + 停止理由（跑满配额也一样：这次调用结束了）
    assert usage == {
        "allocation_id": "rb-test:quant",
        "assigned_rounds": 2,
        "completed_rounds": 2,
        "quota_status": "finished",
        "shortfall_reason": "candidates_exhausted",
        "state_ref": round_usage.STATE_REF,
    }
    assert validate_usage(usage) is usage
    assert round_usage.verify_usage(brief, tmp_path, usage) == usage


def test_truncated_run_reports_time_exhausted(tmp_path):
    brief = _brief(3)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    _round(workspace, 2, evaluated=False)  # 截点：评测没跑完

    usage = round_usage.derive(brief, workspace, "partial")
    assert usage["completed_rounds"] == 1
    assert usage["quota_status"] == "finished"
    assert usage["shortfall_reason"] == "time_exhausted"
    assert round_usage.verify_usage(brief, tmp_path, usage) == usage


def test_early_stop_reports_candidates_exhausted(tmp_path):
    brief = _brief(3)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    _round(workspace, 2, manifest={"quantized_path": "round_2/quantized", "exploration_complete": False})

    usage = round_usage.derive(brief, workspace, "completed", exploration_complete=False)
    assert usage["completed_rounds"] == 2
    assert usage["shortfall_reason"] == "candidates_exhausted"
    assert round_usage.verify_usage(brief, tmp_path, usage) == usage


def test_failure_without_candidate_reports_execution_failed(tmp_path):
    brief = _brief(2)
    workspace = _workspace(tmp_path, brief)

    usage = round_usage.derive(brief, workspace, "failed")
    assert usage["completed_rounds"] == 0
    assert usage["shortfall_reason"] == "execution_failed"
    assert round_usage.verify_usage(brief, tmp_path, usage) == usage


def test_verify_rejects_claimed_rounds_that_are_not_measured(tmp_path):
    brief = _brief(3)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    claimed = round_usage.derive(brief, workspace, "partial")

    assert round_usage.verify_usage(brief, tmp_path, claimed)["completed_rounds"] == 1
    with pytest.raises(ValueError, match="only 1 are measured"):
        round_usage.verify_usage(brief, tmp_path, {**claimed, "completed_rounds": 3})


def test_verify_rejects_unbacked_shortfall_reason(tmp_path):
    brief = _brief(2)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    claimed = round_usage.derive(brief, workspace, "partial")

    with pytest.raises(ValueError, match="time_exhausted"):
        round_usage.verify_usage(brief, tmp_path, {**claimed, "shortfall_reason": "time_exhausted"})


def test_verify_rejects_shortfall_on_fulfilled_quota(tmp_path):
    """老口径 fulfilled 不许带理由；v2 的 finished 才允许（并要有盘上凭据）。"""
    brief = _brief(1)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    claimed = round_usage.derive(brief, workspace, "completed")

    with pytest.raises(ValueError, match="cannot report a shortfall"):
        round_usage.verify_usage(
            brief, tmp_path,
            {**claimed, "quota_status": "fulfilled", "shortfall_reason": "candidates_exhausted"},
        )


def test_without_grant_the_domain_stays_out_of_round_budget(tmp_path):
    brief = _brief(grant=False)
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)

    assert round_usage.allocation(brief) is None
    assert round_usage.derive(brief, workspace, "completed") is None
    assert round_usage.verify_usage(brief, tmp_path, None) is None
    with pytest.raises(ValueError, match="without a frozen allocation"):
        round_usage.verify_usage(brief, tmp_path, {"completed_rounds": 1})


def test_tuner_verifies_the_derived_usage_through_the_registry_validator(tmp_path):
    from tuner.budget import control
    from tuner.round_budget import ensure_plan, grant, verify_usage

    run_root = tmp_path
    # 用权重分配（share 语义）而不是 exact（cap 语义）：cap 要求交卷时 quota 已
    # finished 且带停止理由，与本用例要验的"derive→validator 回环"无关。
    ensure_plan(run_root, {"total_rounds": 10, "weights": {"quant": 0.2}}, builtin_registry())
    brief = _brief(2)
    brief["process"]["round_budget"] = grant(run_root, "quant")
    # v2 计划要求 invocation 冻结的预算时钟随 brief 走：缺它＝"budget clock differs"
    brief["process"]["budget_control"] = control(run_root, "quant", start=True)
    workspace = _workspace(run_root, brief)
    _round(workspace, 1)
    _round(workspace, 2)
    result = {
        "brief_id": brief["brief_id"],
        "status": "completed",
        "round_usage": round_usage.derive(brief, workspace, "completed"),
        "budget_control": brief["process"]["budget_control"],
    }

    assert verify_usage(run_root, brief, result) == result["round_usage"]


def test_registry_declares_the_quant_round_capability():
    entry = builtin_registry().entry_for("quant")
    assert entry is not None
    assert entry.round_protocol == PROTOCOL
    assert entry.round_unit == round_usage.UNIT
    module, name = entry.round_validator.split(":")
    assert (module, name) == ("domain_agents.quant.round_usage", "verify_usage")

def test_unlimited_allocation_does_not_crash_or_require_filling(tmp_path):
    """不设预算（assigned_rounds=None）时：derive/verify 不崩、按实测轮数报账。"""
    brief = _brief(grant=True)
    brief["process"]["round_budget"] = {
        "plan_id": "p", "plan_sha256": "s", "allocation_id": "a:quant",
        "unit": "quant_strategy_iteration/v1", "assigned_rounds": None,
        "semantics": "cap", "attempt_limit": None,
    }
    brief["process"]["workspace_dir"] = str(tmp_path / "ws")
    workspace = _workspace(tmp_path, brief)
    _round(workspace, 1)
    _round(workspace, 2)

    usage = round_usage.derive(brief, workspace, "completed")
    assert usage["assigned_rounds"] is None
    assert usage["completed_rounds"] == 2
    assert usage["quota_status"] == "finished"
    assert round_usage.verify_usage(brief, tmp_path, usage) == usage
