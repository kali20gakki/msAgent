"""schema 校验、开关、纯函数性与 CLI 兼容。"""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import SHELL_SCRIPT, make_baseline, make_round, run_shell

from msagent.tuner_orchestrator.state import decision, schema

# ----------------------------------------------------------------- schema


def test_bool_is_not_accepted_as_number():
    """bool 是 int 子类，但 True 不得当成数值通过校验。"""
    payload = make_round(1)
    payload["e2e"]["throughput_median"] = True
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "e2e.throughput_median" for err in errors)


def test_round_number_must_match_directory():
    payload = make_round(2)
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any("不一致" in err.message for err in errors)


def test_status_vocabulary_enforced():
    payload = make_round(1, status="done")
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "status" for err in errors)


def test_action_vocabulary_allows_null_and_three_values():
    for action in (None, "keep", "rollback", "needs_review"):
        payload = make_round(1, action=action)
        errors, _ = schema.validate_round(
            payload, path="round-1/round-1.json", round_no=1
        )
        assert not errors, f"action={action!r} 应合法"
    payload = make_round(1, action="merge")
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "action" for err in errors)


def test_comparable_must_be_bool_when_present():
    payload = make_round(1)
    payload["e2e"]["comparable"] = "yes"
    errors, _ = schema.validate_round(payload, path="round-1/round-1.json", round_no=1)
    assert any(err.field == "e2e.comparable" for err in errors)


def test_normalize_candidates_remaining():
    assert schema.normalize_candidates_remaining(3) == (3, None)
    value, warning = schema.normalize_candidates_remaining(["a", "b"])
    assert value == 2 and warning is not None
    assert schema.normalize_candidates_remaining("3")[0] is None
    assert schema.normalize_candidates_remaining(True)[0] is None  # bool 不是计数


def test_baseline_requires_throughput_and_bench_lock():
    errors = schema.validate_baseline({}, path="baseline/baseline.json")
    fields = {err.field for err in errors}
    assert {"throughput_median", "bench_lock"} <= fields


# ----------------------------------------------------------------- 开关


def test_default_mode_is_fixed_and_matches_legacy_threshold(make_run):
    """默认 fixed：阈值为 no_gain_pct（2%），行为与现网一致。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.5, gain_baseline=1.5, action="keep"),
            2: make_round(2, gain_last=1.5, gain_baseline=3.0, action="keep"),
            3: make_round(3, gain_last=1.5, gain_baseline=4.5, action=None),
        }
    )
    verdict = decision.evaluate_from_root(root, {})
    # 1.5% ≤ 2% 连续 3 轮 → stop_no_gain
    assert verdict.action == "stop_no_gain"
    assert "keep_threshold_mode" not in verdict.derived_state


def test_decaying_mode_lowers_threshold_in_late_rounds(make_run):
    """decaying：第 3 轮阈值 0.4%，1.5% 的增量不再算"无进展"。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.5, gain_baseline=1.5, action="keep"),
            2: make_round(2, gain_last=1.5, gain_baseline=3.0, action="keep"),
            3: make_round(3, gain_last=1.5, gain_baseline=4.5, action=None),
        }
    )
    verdict = decision.evaluate_from_root(root, {"keep_threshold_mode": "decaying"})
    assert verdict.action == "continue"
    assert verdict.derived_state["keep_threshold_mode"] == "decaying"


def test_decaying_threshold_values():
    assert decision.decaying_keep_threshold_pct(1) == pytest.approx(1.0)
    assert decision.decaying_keep_threshold_pct(2) == pytest.approx(0.55)
    assert decision.decaying_keep_threshold_pct(3) == pytest.approx(0.4)
    assert decision.decaying_keep_threshold_pct(10) == pytest.approx(0.19)


def test_incomparable_round_is_fail_closed(make_run):
    """comparable=false：不计入收益，默认按 rollback 处置（fail-closed）。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None, comparable=False)})
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.round_directive["directive"] == "rollback"
    assert verdict.derived_state["comparable"] is False


def test_needs_review_policy_keep(make_run):
    """needs_review_policy=keep：保留但记录不可比。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None, comparable=False)})
    verdict = decision.evaluate_from_root(root, {"needs_review_policy": "keep"})
    assert verdict.round_directive["directive"] == "keep"
    assert verdict.derived_state["comparable"] is False


def test_switches_from_user_goal(make_run):
    """开关同样支持从 baseline.json 的 user_goal 读取（三层解析第二层）。"""
    root = make_run(
        {1: make_round(1, gain_last=3.0, action=None, comparable=False)},
        baseline=make_baseline(user_goal={"needs_review_policy": "keep"}),
    )
    verdict = decision.evaluate_from_root(root, {})
    assert verdict.round_directive["directive"] == "keep"


def test_cli_overrides_user_goal(make_run):
    """CLI 显式参数覆盖 user_goal（三层解析第一层）。"""
    root = make_run(
        {
            1: make_round(1, gain_last=1.0, gain_baseline=1.0, action="keep"),
            2: make_round(2, gain_last=1.0, gain_baseline=2.0, action=None),
        },
        baseline=make_baseline(user_goal={"no_gain_rounds": 2}),
    )
    assert decision.evaluate_from_root(root, {}).action == "stop_no_gain"
    assert decision.evaluate_from_root(root, {"no_gain_rounds": 5}).action == "continue"


def test_invalid_switch_value_falls_back_to_default(make_run):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    verdict = decision.evaluate_from_root(root, {"keep_threshold_mode": "bogus"})
    assert verdict.action == "continue"  # 回落 fixed，不崩溃


# ----------------------------------------------------- 纯函数性 / 幂等


def test_evaluate_performs_no_io(make_run, monkeypatch):
    """evaluate() 必须无 IO——这是 P1"迁移可重放"契约的地基。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})

    def _boom(*args, **kwargs):  # pragma: no cover - 只为断言不被调用
        raise AssertionError("evaluate() 不得执行任何 IO")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(Path, "read_text", _boom)
    verdict = decision.evaluate(inputs)
    assert verdict.action == "continue"


def test_evaluate_is_idempotent(make_run):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})
    assert decision.evaluate(inputs).as_dict() == decision.evaluate(inputs).as_dict()


def test_eval_inputs_are_frozen(make_run):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    inputs = decision.collect(root, {})
    with pytest.raises(AttributeError):
        inputs.baseline = {}  # type: ignore[misc]


# ----------------------------------------------------------------- CLI 兼容


def test_cli_accepts_all_legacy_flags(make_run):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    rc, payload = run_shell(
        root,
        "--max-rounds",
        "20",
        "--goal-throughput-pct",
        "8",
        "--no-gain-pct",
        "1",
        "--no-gain-rounds",
        "4",
    )
    assert rc == 0
    assert payload["derived_state"]["max_rounds"] == 20
    assert payload["derived_state"]["user_goal_pct"] == 8


def test_cli_output_file_matches_stdout(make_run, tmp_path):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    out = tmp_path / "verdict.json"
    rc, payload = run_shell(root, "--output", str(out))
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8")) == payload


def test_cli_exit_code_zero_for_non_blocked(make_run):
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    rc, _ = run_shell(root)
    assert rc == 0


def test_cli_runs_from_arbitrary_cwd(make_run, tmp_path):
    """壳子不依赖 cwd：以绝对路径在任意目录执行均可正常判定。

    壳子以标准方式 ``from msagent.tuner_orchestrator... import``（与 ``tests/ut``
    下各测试一致），msagent 可导入即可运行——无 ``sys.path`` 自举逻辑。
    """
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    env_cwd = tmp_path / "elsewhere"
    env_cwd.mkdir()
    rc, payload = run_shell(root, cwd=env_cwd)
    assert rc == 0
    assert payload["action"] == "continue"


def test_cli_reports_clear_error_when_package_missing(make_run, tmp_path):
    """msagent 不可导入时给出明确的安装指引，而非 ModuleNotFoundError 堆栈。"""
    root = make_run({1: make_round(1, gain_last=3.0, action=None)})
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_path)  # 覆盖掉 src，使 msagent 不可导入
    proc = subprocess.run(
        [sys.executable, str(SHELL_SCRIPT), "--root", str(root)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "pip install -e ." in proc.stderr
