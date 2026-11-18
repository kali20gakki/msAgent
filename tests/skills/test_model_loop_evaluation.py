import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / (
    "src/domain_agents/common/skills/tuner/tuner-workflow-controller/scripts/tuner_workflow_eval.py")
spec = importlib.util.spec_from_file_location("model_loop_eval", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def brief():
    return {"baseline_reference": {"metrics": {"throughput_qps": 100, "tpot_ms": 10},
                                   "noise_band_pct": 1},
            "measurement_protocol": {"judge": {"metric": "throughput_qps", "op": ">", "value": 108}},
            "objective": {"constraints": {"latency_slo": {"tpot": 11},
                                            "no_regression_axes": ["tpot"]}}}


def record(n, throughput, **overrides):
    return {"round": n, "metrics": {"throughput_qps": throughput, "tpot_ms": 10},
            "precision_pass": True, "service_stable": True, "comparable": True,
            "load_verified": True, "candidates_remaining": 3, "budget_exhausted": False,
            **overrides}


def test_cumulative_goal_replayed_and_numeric_round_order(brief):
    history = [record(n, 100 + 2 * n) for n in range(1, 11)]
    verdict = module.evaluate(brief, list(reversed(history)))
    assert verdict["action"] == "stop"
    assert verdict["stop_reason"] == "goal_reached"
    assert verdict["best_round"] == 10
    assert verdict["cumulative_gain_pct"] == pytest.approx(20)


@pytest.mark.parametrize("change", [
    {"precision_pass": False}, {"service_stable": False},
    {"metrics": {"throughput_qps": 120, "tpot_ms": 11.1}},
    {"metrics": {"throughput_qps": 120, "tpot_ms": 10.6}},
])
def test_bad_fast_candidate_cannot_achieve_goal_or_erase_prior_best(brief, change):
    verdict = module.evaluate(brief, [record(1, 104), record(2, 120, **change)])
    assert verdict["action"] == "continue"
    assert verdict["directive"] == "rollback"
    assert verdict["best_round"] == 1
    assert verdict["best_metric"] == 104


def test_small_gains_only_promoted_when_combination_exceeds_noise(brief):
    assert module.evaluate(brief, [record(1, 101)])["directive"] == "tentative"
    verdict = module.evaluate(brief, [record(1, 100.4), record(2, 100.8)])
    assert verdict["best_round"] == 0
    assert verdict["directive"] == "tentative"
    verdict = module.evaluate(brief, [record(1, 100.4), record(2, 101.5)])
    assert verdict["best_round"] == 2
    assert verdict["directive"] == "keep"


def test_budget_stop_restores_verified_best(brief):
    verdict = module.evaluate(brief, [record(1, 104), record(2, 104.1, budget_exhausted=True)])
    assert verdict["directive"] == "restore_best"
    assert verdict["best_round"] == 1
    assert verdict["stop_reason"] == "budget"


def test_precision_failure_does_not_require_performance_measurements(brief):
    verdict = module.evaluate(brief, [record(1, 104), record(2, 0, precision_pass=False, metrics={})])
    assert verdict["directive"] == "rollback"
    assert verdict["best_round"] == 1


@pytest.mark.parametrize("change", [
    {"comparable": False}, {"load_verified": False}, {"precision_pass": None},
    {"metrics": {"throughput_qps": float("nan"), "tpot_ms": 10}},
    {"metrics": {"throughput_qps": 120}}, {"round": 2},
    {"candidates_remaining": -1},
])
def test_missing_or_invalid_evidence_blocks(brief, change):
    assert module.evaluate(brief, [record(1, 120, **change)])["action"] == "blocked"


def test_explicit_loop_limits_and_no_implicit_limits(brief):
    history = [record(n, 100) for n in range(1, 12)]
    assert module.evaluate(brief, history)["action"] == "continue"
    assert module.evaluate(brief, history, {"max_rounds": 10})["stop_reason"] == "max_rounds"
    assert module.evaluate(brief, history, {"no_gain_rounds": 3})["stop_reason"] == "no_gain"
    assert module.evaluate(brief, [record(1, 100, candidates_remaining=0)])["stop_reason"] == "candidates_exhausted"


@pytest.mark.parametrize("remaining,budget,reason", [
    (0, False, "candidates_exhausted"), (2, True, "budget"), (2, False, None),
])
def test_checkpoint_before_first_measurement_is_programmatically_decided(brief, remaining, budget, reason):
    verdict = module.evaluate(brief, [], checkpoint={"candidates_remaining": remaining,
                                                   "budget_exhausted": budget})
    assert verdict["action"] == ("stop" if reason else "continue")
    assert verdict["stop_reason"] == reason
    assert verdict["best_round"] == 0
    assert verdict["rounds"] == []


def test_checkpoint_preserves_best_without_inventing_measurement(brief):
    verdict = module.evaluate(brief, [record(1, 104)], checkpoint={
        "candidates_remaining": 0, "budget_exhausted": False})
    assert verdict["action"] == "stop"
    assert verdict["best_round"] == 1
    assert len(verdict["rounds"]) == 1
    assert verdict["directive"] == "restore_best"


@pytest.mark.parametrize("checkpoint", [{}, {"candidates_remaining": -1, "budget_exhausted": False},
                                         {"candidates_remaining": 0, "budget_exhausted": "false"}])
def test_invalid_checkpoint_does_not_authorize_normal_stop(brief, checkpoint):
    assert module.evaluate(brief, [], checkpoint=checkpoint)["action"] == "blocked"


def test_lower_metric_and_strict_target(brief):
    brief = copy.deepcopy(brief)
    brief["measurement_protocol"]["judge"] = {"metric": "tpot_ms", "op": "<", "value": 9}
    assert module.evaluate(brief, [record(1, 100, metrics={"tpot_ms": 9})])["action"] == "continue"
    assert module.evaluate(brief, [record(1, 100, metrics={"tpot_ms": 8})])["stop_reason"] == "goal_reached"


@pytest.mark.parametrize("payload,expected", [(120, 0), (float("nan"), 2)])
def test_cli_works_without_framework_imports(brief, tmp_path, payload, expected):
    brief_path = tmp_path / "brief.json"
    history_path = tmp_path / "history.json"
    output = tmp_path / "verdict.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    history_path.write_text(json.dumps([record(1, payload)]), encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", str(SCRIPT), "--brief", str(brief_path),
                             "--history", str(history_path), "--output", str(output)],
                            capture_output=True, text=True, encoding="utf-8", timeout=10,
                            env={**os.environ, "PYTHONUTF8": "1"}, cwd=tmp_path)
    assert result.returncode == expected, result.stderr
    assert json.loads(result.stdout) == json.loads(output.read_text(encoding="utf-8"))
