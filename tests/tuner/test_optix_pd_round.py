import json
import time

import pytest

from domain_agents.optix import pd_round


def test_concurrency_search_is_opt_in_and_request_rate_stays_frozen():
    expected = {"models": "m", "others": "--datasets d", "frozen_concurrency": 4, "frozen_request_rate": 0}
    field = {"name": "CONCURRENCY", "min": 2, "value": 4, "max": 8}
    config = {
        "ais_bench": {"command": {"models": "m", "mode": "perf", "others": "--datasets d"}, "target_field": [field]}
    }
    with pytest.raises(ValueError, match="not frozen"):
        pd_round.validate_benchmark_document(config, expected)
    pd_round.validate_benchmark_document(config, expected, allow_concurrency=True)
    config["ais_bench"]["target_field"].append({"name": "REQUESTRATE", "min": 0, "value": 0, "max": 1})
    with pytest.raises(ValueError, match="not frozen"):
        pd_round.validate_benchmark_document(config, expected, allow_concurrency=True)


def test_search_budget_is_not_applied_to_independent_verification():
    config = {"agent_optimizer": {"max_trials": 3}}
    settings = {"search_trials": 6}
    with pytest.raises(ValueError, match="search budget"):
        pd_round.validate_search_budget(config, settings, "search")
    pd_round.validate_search_budget(config, settings, "verification_winner")
    pd_round.validate_search_budget({"agent_optimizer": {"max_trials": 6}}, settings, "search")


def setup_round(tmp_path, monkeypatch, script):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_dir = workspace / "run"
    run_dir.mkdir()
    brief = workspace / "brief.json"
    brief.write_text(
        json.dumps(
            {
                "domain": "hyperparam",
                "process": {"workspace_dir": str(workspace)},
                "resource_grant": {"nodes": [], "service_ports": {}},
            }
        ),
        encoding="utf-8",
    )
    folder = tmp_path / "modeling" / ".agents" / "skills" / "optix-assistant" / "scripts"
    folder.mkdir(parents=True)
    (folder / "run_pd_round.py").write_text(script, encoding="utf-8")
    monkeypatch.setenv("MSMODELING_ROOT", str(tmp_path / "modeling"))
    monkeypatch.setenv("TUNER_OPTIX_DEADLINE_EPOCH", str(time.time() + 3600))
    monkeypatch.setattr(pd_round, "validate_domain_brief", lambda *args, **kwargs: [])
    monkeypatch.setattr(pd_round, "load_pd_baseline", lambda *args: {"mechanism": "pd_disaggregated"})
    monkeypatch.setattr(
        pd_round, "optix_settings", lambda *_: {"allow_concurrency_search": False, "search_trials": None}
    )
    return brief, run_dir


def test_real_optix_launch_is_replaced_with_lease_guard(tmp_path, monkeypatch):
    script = """def execute_round(root, number, attempt, purpose, prepare_only, runner):
    runner(['python', '-m', 'optix', '-e', 'vllm_pd', '-b', 'ais_bench', '-c', str(root / 'round.toml')], check=True)
    return 'execution.json'
"""
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    (run_dir / "round.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(pd_round, "prepare_benchmark", lambda _: {})
    monkeypatch.setattr(pd_round, "validate_benchmark_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_round, "validate_slo_document", lambda *args: None)
    calls = []
    monkeypatch.setattr(pd_round.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    assert pd_round.run_round(brief, run_dir, 1) == "execution.json"
    command = calls[0][0]
    assert command[:3] == ["python", "-m", "domain_agents.optix.pd_guard"]
    assert command[3:5] == ["--grant", str(run_dir / "tuner-resource-grant.json")]
    assert command[5] == "--grant-sha256"
    assert len(command[6]) == 64
    assert command[7:] == ["-e", "vllm_pd", "-b", "ais_bench", "-c", str(run_dir / "round.toml")]
    assert not (run_dir / "tuner-pd-inflight.json").exists()
    assert str(pd_round.Path(pd_round.__file__).resolve().parents[2]) in calls[0][1]["env"]["PYTHONPATH"]


def test_crashed_optix_launch_leaves_marker_for_tuner_collect(tmp_path, monkeypatch):
    from domain_agents.optix.pd_guard import require_native_pd_cleanup

    script = """def execute_round(root, number, attempt, purpose, prepare_only, runner):
    runner(['python', '-m', 'optix', '-e', 'vllm_pd', '-b', 'ais_bench', '-c', str(root / 'round.toml')], check=True)
"""
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    (run_dir / "round.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(pd_round, "prepare_benchmark", lambda _: {})
    monkeypatch.setattr(pd_round, "validate_benchmark_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_round, "validate_slo_document", lambda *args: None)

    def crash(*args, **kwargs):
        raise RuntimeError("controller interrupted")

    monkeypatch.setattr(pd_round.subprocess, "run", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        pd_round.run_round(brief, run_dir, 1)
    with pytest.raises(ValueError, match="cleanup remains unconfirmed"):
        require_native_pd_cleanup(brief.parent)


def test_round_without_guarded_launch_is_rejected(tmp_path, monkeypatch):
    script = "def execute_round(root, number, attempt, purpose, prepare_only, runner): return 'missing'\n"
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    with pytest.raises(ValueError, match="did not invoke"):
        pd_round.run_round(brief, run_dir, 1)
    assert pd_round.run_round(brief, run_dir, 1, prepare_only=True) == "missing"


def test_wrong_optix_interpreter_is_rejected(tmp_path, monkeypatch):
    brief, run_dir = setup_round(tmp_path, monkeypatch, "")
    other = tmp_path / "other-python"
    other.write_text("", encoding="utf-8")
    monkeypatch.setenv("OPTIX_PYTHON", str(other))
    with pytest.raises(ValueError, match="must run with OPTIX_PYTHON"):
        pd_round.run_round(brief, run_dir, 1)


def test_legacy_expired_lease_does_not_reject_launch(tmp_path, monkeypatch):
    script = "def execute_round(root, number, attempt, purpose, prepare_only, runner): return 'prepared'\n"
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    monkeypatch.setenv("TUNER_OPTIX_DEADLINE_EPOCH", str(time.time() - 100))
    assert pd_round.run_round(brief, run_dir, 1, prepare_only=True) == "prepared"


def test_benchmark_config_rejects_changed_workload(tmp_path):
    config = tmp_path / "round.toml"
    expected = {
        "models": "frozen",
        "others": "--datasets frozen --num-prompts 48",
        "frozen_concurrency": 2,
        "frozen_request_rate": 0,
    }
    config.write_text(
        '[ais_bench.command]\nmodels="frozen"\nmode="perf"\nothers="--datasets frozen --num-prompts 48"\n',
        encoding="utf-8",
    )
    pd_round.validate_benchmark_config(config, expected)
    config.write_text(config.read_text().replace("48", "10"), encoding="utf-8")
    with pytest.raises(ValueError, match="arguments differ"):
        pd_round.validate_benchmark_config(config, expected)


def test_slo_converts_tuner_milliseconds_and_rejects_disabled_penalty():
    brief = {"objective": {"constraints": {"latency_slo": {"ttft": 2000, "tpot": 50}}}}
    config = {"ttft_slo": 2, "tpot_slo": 0.05, "ttft_penalty": 1, "tpot_penalty": 1}
    pd_round.validate_slo_document(config, brief)
    config["tpot_penalty"] = 0
    with pytest.raises(ValueError, match="tpot SLO or penalty"):
        pd_round.validate_slo_document(config, brief)


def test_undeclared_slo_stays_silent_regardless_of_env_and_config():
    """12040946 根因刀：未声明轴不再回退 env——env 缺省值与 config 残留值都不产生约束。"""
    brief = {"objective": {"constraints": {"latency_slo": {}}}}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("TUNER_OPTIX_TPOT_SLO", "0.05")
    try:
        pd_round.validate_slo_document({}, brief)
        pd_round.validate_slo_document({"tpot_slo": 0.05, "tpot_penalty": 1}, brief)
        pd_round.validate_slo_document({"tpot_slo": "garbage", "tpot_penalty": 0}, brief)
    finally:
        monkeypatch.undo()


def test_declared_slo_is_enforced_without_env_fallback():
    """声明轴必须与 config 一致；config 缺值＝拒（缺省值冒充声明是死锁根源）。"""
    brief = {"objective": {"constraints": {"latency_slo": {"tpot": 50}}}}
    pd_round.validate_slo_document({"tpot_slo": 0.05, "tpot_penalty": 1}, brief)
    with pytest.raises(ValueError, match="tpot SLO or penalty"):
        pd_round.validate_slo_document({}, brief)
    with pytest.raises(ValueError, match="tpot SLO or penalty"):
        pd_round.validate_slo_document({"tpot_slo": 0.08, "tpot_penalty": 1}, brief)


def test_inflight_round_can_finish_after_deadline(tmp_path, monkeypatch):
    script = """def execute_round(root, number, attempt, purpose, prepare_only, runner):
    runner(['python', '-m', 'optix', '-e', 'vllm_pd', '-b', 'ais_bench', '-c', str(root / 'round.toml')], check=True)
    return 'finished'
"""
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    (run_dir / "round.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(pd_round, "prepare_benchmark", lambda _: {})
    monkeypatch.setattr(pd_round, "validate_benchmark_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_round, "validate_slo_document", lambda *args: None)
    clock = [100.0]
    monkeypatch.setattr(pd_round.time, "time", lambda: clock[0])
    value = json.loads(brief.read_text(encoding="utf-8"))
    value["process"]["budget_control"] = {"deadline_epoch": 1000}
    brief.write_text(json.dumps(value), encoding="utf-8")

    def run(*args, **kwargs):
        # The in-flight round may outlive the deadline; only the next start is refused.
        clock[0] = 1001

    monkeypatch.setattr(pd_round.subprocess, "run", run)
    assert pd_round.run_round(brief, run_dir, 1) == "finished"
    with pytest.raises(ValueError, match="search deadline reached"):
        pd_round.run_round(brief, run_dir, 2)


def test_expired_deadline_blocks_new_round(tmp_path, monkeypatch):
    script = """def execute_round(root, number, attempt, purpose, prepare_only, runner):
    runner(['python', '-m', 'optix', '-e', 'vllm_pd', '-b', 'ais_bench', '-c', str(root / 'round.toml')], check=True)
    return 'finished'
"""
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    (run_dir / "round.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(pd_round, "prepare_benchmark", lambda _: {})
    monkeypatch.setattr(pd_round, "validate_benchmark_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_round, "validate_slo_document", lambda *args: None)
    value = json.loads(brief.read_text(encoding="utf-8"))
    value["process"]["budget_control"] = {"deadline_epoch": time.time() - 1}
    brief.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="deadline"):
        pd_round.run_round(brief, run_dir, 1)


@pytest.mark.parametrize("purpose", ["verification_baseline", "verification_winner"])
def test_verification_allowed_after_search_deadline(tmp_path, monkeypatch, purpose):
    script = """def execute_round(root, number, attempt, purpose, prepare_only, runner):
    runner(['python', '-m', 'optix', '-e', 'vllm_pd', '-b', 'ais_bench', '-c', str(root / 'round.toml')], check=True)
    return 'finished'
"""
    brief, run_dir = setup_round(tmp_path, monkeypatch, script)
    (run_dir / "round.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(pd_round, "prepare_benchmark", lambda _: {})
    monkeypatch.setattr(pd_round, "validate_benchmark_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(pd_round, "validate_slo_document", lambda *args: None)
    monkeypatch.setattr(pd_round.subprocess, "run", lambda *args, **kwargs: None)
    value = json.loads(brief.read_text(encoding="utf-8"))
    value["process"]["budget_control"] = {"deadline_epoch": time.time() - 1}
    brief.write_text(json.dumps(value), encoding="utf-8")
    assert pd_round.run_round(brief, run_dir, 1, purpose=purpose) == "finished"
