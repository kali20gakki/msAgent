"""token 预算的配置/检查接线:CLI 旗标、ensure 语义、world_checks 查6、谓词冻结键。"""

import argparse
import json
from pathlib import Path

import pytest

from tuner import token_budget, token_meter
from tuner.state import checks


@pytest.fixture
def cards_unprobed(monkeypatch):
    """钉卡面＝探不到（开发机形态,同 test_world_checks 的同名 fixture）。"""
    monkeypatch.setattr(
        checks, "probe_cards",
        lambda runner=None: {"available": False, "reason": "unprobed",
                             "devices": [], "count": 0},
    )


def _args(**extra) -> argparse.Namespace:
    base = dict(mode="full_loop", ttft_limit_ms=None, tpot_limit_ms=None,
                budget_minutes=None, config="e2e_config.yaml", dataset=None,
                npu_devices=None, port=None, max_rounds=None, total_rounds=None,
                token_budget=None, skip_domains=None, model="m",
                max_ticks=1000, agent_max_turns=None, as_json=False, run_dir=None)
    base.update(extra)
    return argparse.Namespace(**base)


def test_cli_flag_into_intent_and_params():
    from tuner.cli import _build_params

    params = _build_params(_args(token_budget=500000))
    assert params["intent"]["token_budget"] == 500000
    assert params["token_budget"] == 500000
    # 缺省 None 也持久化(resume 展开拿到与首跑一致的参数面)
    params = _build_params(_args())
    assert params["token_budget"] is None


def test_cli_rejects_non_positive_token_budget():
    from tuner.cli import _build_params

    with pytest.raises(ValueError):
        _build_params(_args(token_budget=0))


def test_detach_child_argv_carries_token_budget():
    from tuner.cli import _run_child_argv

    argv = _run_child_argv(_args(token_budget=123), Path("d"))
    assert "--token-budget" in argv and "123" in argv
    argv = _run_child_argv(_args(), Path("d"))
    assert "--token-budget" not in argv


def test_ensure_semantics_idempotent_and_cli_overrides_yaml(tmp_path):
    # CLI 覆盖 YAML
    budget = token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 50}}, {"token_budget": 80})
    assert budget["effective_tokens"] == 80
    # 幂等:已存在以盘上为准(P1 不开修订门——resume 沿用原预算)
    again = token_budget.ensure(tmp_path, {"token_budget": {"total_tokens": 999}}, {})
    assert again["effective_tokens"] == 80
    # YAML null = 显式不设,不落文件
    empty = tmp_path / "empty"
    empty.mkdir()
    assert token_budget.ensure(empty, {"token_budget": None}, {}) is None
    assert not (empty / token_budget.BUDGET).is_file()


def test_ensure_rejects_invalid_shape():
    with pytest.raises(ValueError):
        token_budget.ensure(Path("x"), {"token_budget": {"total_tokens": -5}}, {})
    with pytest.raises(ValueError):
        token_budget.effective_total({}, {"token_budget": "big"})


def test_env_executor_passes_token_budget_flag():
    """resolver 参数透传回归钉:env.py → resolve_e2e_config.py 的 argv 拼接段含
    token_budget(拼参面在 env 执行器的私有装配段里,此处钉源防回退)。"""
    import inspect

    from tuner.executors import env as env_mod

    source = inspect.getsource(env_mod)
    assert '"--token-budget", str(params["token_budget"])' in source


def test_world_checks_token_face_and_freeze_keys(tmp_path, cards_unprobed):
    """查6:token 面=P1 纯观察;无 trace/预算时键齐、值空。"""
    run = tmp_path / "run"
    token_budget.ensure(run, {"token_budget": {"total_tokens": 1000}}, {})
    _trace = _write_min_trace(run)
    world = checks.run_world_checks(run, intent_mode="full_loop")
    assert world["token"]["effective_tokens"] == 1000
    assert world["token"]["spent_tokens"] == 100  # 由 meter 刷新(查6 顺带跑)
    assert world["token"]["exhausted"] is False
    assert world["token"]["remaining_tokens"] == 900
    assert world["token"]["meter_error"] is None


def test_world_checks_token_face_old_run_inert(tmp_path, cards_unprobed):
    """老 run(无 trace 无预算):token 面键在、值空——展示零打扰。"""
    run = tmp_path / "run"
    world = checks.run_world_checks(run, intent_mode="full_loop")
    assert world["token"]["spent_tokens"] == 0
    assert world["token"]["effective_tokens"] is None
    assert world["token"]["exhausted"] is False


def _write_min_trace(run: Path) -> Path:
    path = run / token_meter.INVOCATIONS / "d1" / "events.jsonl"
    path.parent.mkdir(parents=True)
    row = {"time": "t", "type": "AssistantMessage",
           "value": {"session_id": "s1", "message_id": "m1",
                     "usage": {"input_tokens": 100}, "content": []}}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path
