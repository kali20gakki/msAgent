"""Stage inputs reach the shared lifecycle and benchmark without hidden rewrites."""

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from domain_agents.common.model_service.inputs import bind_model, from_brief
from domain_agents.common.model_service.plan import from_resolved, validate_plan
from tuner.execution import freeze_recipe
from tuner.domains.brief import build_domain_brief, lease_from_resolved
from tuner.executors import benchmark, service
from tuner.executors.base import ExecutorDeps
from tuner.resources.service import ServiceManager
from tests.tuner.test_multi_node_deployment import pd_plan, manager, Transport
from tests.tuner.test_domain_brief_and_verify import _sources, RESOLVED
from tests.tuner.test_executors import make_context


@pytest.mark.parametrize("argv", [
    ["vllm", "serve", "/models/fp", "--tokenizer", "/models/fp", "--quantization", "fp8"],
    ["python", "-m", "vllm.entrypoints.openai.api_server", "--model=/models/fp",
     "--tokenizer=/models/fp", "--quantization=fp8", "--quantization", "gptq"],
])
def test_model_binding_preserves_tokenizer_and_replaces_conflicting_flags(argv):
    resolved = {"model_path": "/models/fp", "serve_command": argv,
                "aisbench_args": {"model_path": "/controller/tokenizer"}}
    before = copy.deepcopy(resolved)
    out = bind_model(resolved, {"model_path": "/models/quant", "quantization": "awq"})
    assert resolved == before
    cmd = out["serve_command"]
    assert cmd.count("--quantization") == 1
    assert cmd[cmd.index("--quantization") + 1] == "awq"
    assert "fp8" not in cmd and "gptq" not in cmd
    assert any(x in cmd for x in ("/models/quant", "--model=/models/quant"))
    assert any(x in cmd for x in ("/models/fp", "--tokenizer=/models/fp"))
    assert out["aisbench_args"]["model_path"] == "/controller/tokenizer"
    assert bind_model(out, {"model_path": "/models/quant", "quantization": "awq"}) == out


def test_pd_stage_recipe_is_shared_by_kernel_optix_and_measurement(tmp_path):
    from domain_agents.optix.pd_baseline import load_pd_baseline
    resolved = {**copy.deepcopy(RESOLVED), "model_path": "/models/model", "deployment": pd_plan()}
    resolved["serve_command"] = resolved["deployment"]["services"][0]["argv"]
    model = {"model_path": "/delivered/quant", "quantization": "awq", "nodes": {
        "decode-node": {"model_path": "/decode/quant", "tokenizer_path": "/decode/tokenizer"}}}
    effective, recipe = freeze_recipe(tmp_path, resolved, model)
    brief = build_domain_brief(_sources(run_dir=str(tmp_path), slot="hyperparam", resolved=resolved,
        model_base=model, recipe_ref=str(recipe), grant=lease_from_resolved(resolved)))
    assert json.loads(recipe.read_text(encoding="utf-8")) == effective
    assert from_brief(effective, brief)["deployment"] == effective["deployment"]
    assert load_pd_baseline(brief) == effective["deployment"]
    assert effective["deployment"]["services"][-1]["argv"] == pd_plan()["services"][-1]["argv"]
    assert "/decode/quant" in effective["deployment"]["services"][1]["argv"]
    assert "/decode/tokenizer" in effective["deployment"]["services"][1]["argv"]
    lifecycle = manager(tmp_path / "service", Transport())
    services = ServiceManager(tmp_path)
    deps = ExecutorDeps(run_dir=tmp_path, services=services)
    with patch.object(ServiceManager, "deployment_manager", property(lambda _: lifecycle)):
        result = service.start(make_context("service.start", {"resolved": effective}), deps)
        assert result.ok, result.error
        assert benchmark._deployment_snapshot(deps, effective)["session_id"] == result.metrics["session_id"]
        services.stop()
    assert resolved["model_path"] == "/models/model"


def test_explicit_service_input_wins_over_an_unrelated_delivery_record(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state/delivered-model.json").write_text(json.dumps({"model_path": "/wrong"}))
    lifecycle = manager(tmp_path / "service", Transport())
    services = ServiceManager(tmp_path)
    resolved = {**copy.deepcopy(RESOLVED), "deployment": pd_plan()}
    with patch.object(ServiceManager, "deployment_manager", property(lambda _: lifecycle)):
        deps = ExecutorDeps(run_dir=tmp_path, services=services)
        assert service.start(make_context("service.start", {"resolved": resolved}), deps).ok
        assert lifecycle.read()["deployment"]["nodes"][0]["model_path"] == "/models/model"
        services.stop()


def test_single_service_uses_shared_lifecycle_and_restarts_on_changed_arguments(tmp_path):
    lifecycle = manager(tmp_path / "service", Transport())
    services = ServiceManager(tmp_path)
    resolved = copy.deepcopy(RESOLVED)
    with patch.object(ServiceManager, "deployment_manager", property(lambda _: lifecycle)):
        first = services.start_resolved(resolved)
        second = services.start_resolved(resolved)
        assert second["session_id"] == first["session_id"] and second["reused"]
        changed = bind_model(resolved, {"model_path": "/models/new", "quantization": "gptq"})
        third = services.start_resolved(changed)
        assert third["session_id"] != first["session_id"]
        state = lifecycle.read()
        assert "gptq" in state["deployment"]["services"][0]["argv"]
        assert state["deadline_epoch"] is None
        services.stop()


def test_readiness_wait_allows_stop_and_cannot_stop_a_replacement(tmp_path):
    import concurrent.futures
    import threading
    from domain_agents.common.model_service.plan import PlanError

    entered, release = threading.Event(), threading.Event()
    transport = Transport()
    lifecycle = manager(tmp_path / "service", transport)
    controller = manager(tmp_path / "service", transport)
    wait = lifecycle._await_ready

    def blocked(state):
        entered.set()
        assert release.wait(5), "readiness test did not release the startup thread"
        wait(state)

    lifecycle._await_ready = blocked
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(lifecycle.start, pd_plan())
        try:
            assert entered.wait(5)
            assert controller.stop()["state"] == "stopped"
            replacement = controller.start(pd_plan())
        finally:
            release.set()
        with pytest.raises(PlanError, match="stopped or replaced"):
            pending.result(timeout=5)
    assert controller.read()["session_id"] == replacement["session_id"]
    assert controller.read()["state"] == "ready"
    controller.stop()


def test_readiness_timeout_still_cleans_up_without_a_service_lease(tmp_path):
    from domain_agents.common.model_service.plan import PlanError

    transport = Transport()
    clock = [0]

    def unready(node, request):
        receipt = transport(node, request)
        if request["action"] == "health":
            receipt["ready"] = False
        return receipt

    lifecycle = manager(tmp_path / "service", unready)
    lifecycle.clock = lambda: clock[0]
    lifecycle.sleep = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    with pytest.raises(PlanError, match="readiness failed or timed out"):
        lifecycle.start(pd_plan())
    assert clock[0] == 5
    assert lifecycle.read()["deadline_epoch"] is None
    assert lifecycle.read()["state"] == "stopped"
    assert not transport.started


def test_kernel_cli_consumes_explicit_brief_argv_and_env(tmp_path, capsys):
    from domain_agents.common.model_service.__main__ import main
    recipe = tmp_path / "baseline/resolved.json"
    recipe.parent.mkdir()
    resolved = copy.deepcopy(RESOLVED)
    recipe.write_text(json.dumps(resolved), encoding="utf-8")
    effective = bind_model(resolved, {"model_path": "/models/new", "quantization": "awq"})
    effective["serve_command"] += ["--max-model-len", "16384"]
    effective["env"]["CUSTOM_ENV"] = "provided"
    brief = build_domain_brief(_sources(run_dir=str(tmp_path), slot="kernel", resolved=effective,
                                        grant=lease_from_resolved(resolved)))
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    workspace = Path(brief["process"]["workspace_dir"])
    # A POSIX target workspace is used by this offline Windows fixture.
    with patch("domain_agents.common.model_service.__main__.from_resolved",
               side_effect=lambda value, **kw: from_resolved(value, host=kw["host"], workspace="/target/run/service")):
        assert main(["validate", "--resolved", str(recipe), "--brief", str(brief_path),
                     "--run-root", str(tmp_path), "--state-dir", str(workspace / "evidence/model-service")]) == 0
    plan = json.loads(capsys.readouterr().out)["deployment"]
    assert plan["services"][0]["argv"] == effective["serve_command"]
    assert plan["nodes"][0]["env"]["CUSTOM_ENV"] == "provided"
    assert plan["lease_seconds"] is None


def test_parent_environment_does_not_reintroduce_a_deadline():
    from tuner.executors.domain import spawn_env_table
    result = spawn_env_table(self_stop_s=None, reap_mark="test", component="test",
        base={"PATH": "keep", "TUNER_DOMAIN_E2E_TIMEOUT_S": "10", "TUNER_OPTIX_DEADLINE_EPOCH": "1"})
    assert result["PATH"] == "keep"
    assert "TUNER_DOMAIN_E2E_TIMEOUT_S" not in result
    assert "TUNER_OPTIX_DEADLINE_EPOCH" not in result


def test_service_plan_has_no_default_or_legacy_lease():
    assert from_resolved(RESOLVED)["lease_seconds"] is None
    assert validate_plan(pd_plan())["lease_seconds"] is None


def test_kernel_benchmark_consumes_recipe_tokenizer_endpoint_and_workload(tmp_path):
    import os
    import subprocess
    import sys
    tokenizer = tmp_path / "controller-tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text("{}")
    resolved = copy.deepcopy(RESOLVED)
    resolved["aisbench_args"]["model_path"] = str(tokenizer)
    resolved["aisbench_args"]["perf"]["seed"] = 17
    recipe = tmp_path / "baseline/resolved.json"
    recipe.parent.mkdir()
    recipe.write_text(json.dumps(resolved), encoding="utf-8")
    brief = build_domain_brief(_sources(run_dir=str(tmp_path), slot="kernel", resolved=resolved))
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    work = Path(brief["process"]["workspace_dir"]) / "evidence/benchmark"
    script = Path(__file__).resolve().parents[2] / "src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts/gen_aisbench_cmd.py"
    command = [sys.executable, str(script), "--mode", "perf", "--brief", str(brief_path),
               "--run-root", str(tmp_path), "--work-dir", str(work)]
    env = {**os.environ, "PYTHONPATH": str(script.parents[6]), "PYTHONUTF8": "1"}
    result = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    generated = (work / "aisbench_perf_config.py").read_text(encoding="utf-8")
    assert repr(str(tokenizer)) in generated
    assert 'models[0]["host_port"] = 8008' in generated
    assert "seed=17" in generated
    assert 'models[0]["batch_size"] = 32' in generated
    rejected = subprocess.run([*command, "--port", "9999"], env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert rejected.returncode != 0
    assert "differs from frozen" in rejected.stderr


def test_quant_input_budget_ignores_legacy_lease_env(monkeypatch):
    from domain_agents.quant.mapping import _budget_seconds
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "1")
    assert _budget_seconds({"process": {}}) is None
    brief = {"process": {"time_budget": {"remaining_disposable_s": 600}}}
    assert _budget_seconds(brief) == 480


def test_single_deployment_consumes_launch_env_and_args():
    resolved = copy.deepcopy(RESOLVED)
    resolved["deployment"] = from_resolved(resolved)
    brief = {"baseline_reference": {"launch": {
        "argv": ["vllm", "serve", "/models/next", "--max-model-len", "8192"],
        "env": {"CUSTOM_ENV": "next"}}}, "identity": {"model": {"path": "/models/next"}}}
    effective = from_brief(resolved, brief)
    assert effective["deployment"]["services"][0]["argv"] == brief["baseline_reference"]["launch"]["argv"]
    assert effective["deployment"]["services"][0]["env"]["CUSTOM_ENV"] == "next"
    assert effective["deployment"]["nodes"][0]["model_path"] == "/models/next"
    assert resolved["deployment"]["nodes"][0]["model_path"] != "/models/next"


def test_explicit_tokenizer_override_replaces_the_existing_argument():
    resolved = {"model_path": "/models/fp", "serve_command": [
        "vllm", "serve", "/models/fp", "--tokenizer=/old/tokenizer"]}
    effective = bind_model(resolved, {"model_path": "/models/new", "tokenizer_path": "/new/tokenizer"})
    assert effective["serve_command"][-2:] == ["--tokenizer", "/new/tokenizer"]
    assert "--tokenizer=/old/tokenizer" not in effective["serve_command"]


def test_benchmark_rejects_service_started_with_a_different_model(tmp_path):
    lifecycle = manager(tmp_path / "baseline/deployment", Transport())
    services = ServiceManager(tmp_path)
    with patch.object(ServiceManager, "deployment_manager", property(lambda _: lifecycle)):
        services.start_resolved(RESOLVED)
        changed = bind_model(RESOLVED, {"model_path": "/models/next"})
        with pytest.raises(ValueError, match="differs from registered"):
            benchmark._deployment_snapshot(ExecutorDeps(run_dir=tmp_path, services=services), changed)
        services.stop()


def test_stage_freezing_leaves_original_baseline_untouched(tmp_path):
    path = tmp_path / "baseline/resolved.json"
    path.parent.mkdir()
    path.write_text(json.dumps(RESOLVED), encoding="utf-8")
    before = path.read_bytes()
    effective, recipe = freeze_recipe(tmp_path, RESOLVED,
                                       {"model_path": "/models/next", "quantization": "gptq"})
    assert path.read_bytes() == before
    assert recipe != path
    assert from_resolved(effective)["services"][0]["argv"] == effective["serve_command"]
    assert freeze_recipe(tmp_path, RESOLVED,
                         {"model_path": "/models/next", "quantization": "gptq"})[1] == recipe


@pytest.mark.parametrize("phase,expected", [("BASELINE", RESOLVED["model_path"]),
                                               ("DOMAIN_KERNEL", "/models/delivered")])
@pytest.mark.parametrize("kind", ["service.start", "bench.perf"])
def test_planner_supplies_the_same_explicit_model_to_service_and_benchmark(tmp_path, phase, expected, kind):
    from types import SimpleNamespace
    from tuner.phases.handlers import PlanContext
    context = PlanContext(SimpleNamespace(run_dir=tmp_path, next_task_seq=lambda _: 1),
                          phase=phase, round_no=1, inputs={}, resolved=RESOLVED)
    with patch("tuner.phases.handlers._model_base",
               return_value={"model_path": "/models/delivered", "quantization": "awq"}):
        task = context.task(kind, {"resolved": RESOLVED})
    assert task.params["resolved"]["model_path"] == expected
    assert from_resolved(task.params["resolved"])["services"][0]["argv"] == task.params["resolved"]["serve_command"]
    assert RESOLVED["model_path"] != "/models/delivered"
