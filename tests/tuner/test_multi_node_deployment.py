"""Offline model lifecycle integration: resolver → brief → both deployment callers."""

import copy
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from domain_agents.common.model_service import DeploymentManager, PlanError, validate_plan, worker
from domain_agents.common.model_service.manager import host_command
from domain_agents.common.model_service.plan import candidate_overlay, resources
from tuner.domains.brief import build_domain_brief, lease_from_resolved
from tuner.domains.handoff import validate_domain_brief
from tuner.executors import env, service
from tuner.executors import benchmark
from tuner.executors.base import ExecutorDeps
from tuner.resources.service import ServiceManager


def pd_plan():
    return {
        "schema_version": "model-service-v1", "mechanism": "pd_disaggregated",
        "lease_seconds": 120, "health_timeout_seconds": 5,
        "nodes": [{"id": "prefill-node", "host": "compute-a", "transport": "ssh",
                   "ssh": {"destination": "user@compute-a"}, "python": "/opt/python/bin/python3",
                   "workspace": "/work/tuner/run-a", "container": {"id": "a" * 64},
                   "cards": [4], "runtime_device_ids": [0], "ports": [8100, 8200], "model_path": "/models/model"},
                  {"id": "decode-node", "host": "compute-b", "transport": "ssh",
                   "python": "/usr/bin/python3", "workspace": "/work/tuner/run-b",
                   "container": {"id": "b" * 64}, "cards": [7], "runtime_device_ids": [1],
                   "ports": [8101], "model_path": "/models/model"}],
        "services": [{"id": "prefill", "node": "prefill-node", "role": "prefill",
                      "argv": ["vllm", "serve", "/models/model", "--port", "8100"], "ports": [8100],
                      "readiness": {"kind": "http", "url": "http://127.0.0.1:8100/v1/models", "model": "model"}},
                     {"id": "decode", "node": "decode-node", "role": "decode",
                      "argv": ["vllm", "serve", "/models/model", "--port", "8101"], "ports": [8101],
                      "readiness": {"kind": "http", "url": "http://127.0.0.1:8101/v1/models"}},
                     {"id": "router", "node": "prefill-node", "role": "router", "cards": [],
                      "argv": ["python3", "router.py", "--port", "8200"], "ports": [8200],
                      "depends_on": ["prefill", "decode"],
                      "readiness": {"kind": "http", "url": "http://127.0.0.1:8200/health"}}],
        "endpoint": {"service": "router", "host": "compute-a", "port": 8200, "model": "model"}}


class Transport:
    def __init__(self, fail_start=None, fail_stop=None):
        self.calls = []
        self.started = set()
        self.fail_start, self.fail_stop = fail_start, fail_stop

    def __call__(self, node, request):
        action = request["action"]
        key = request.get("token", "probe").split(":")[-1]
        self.calls.append((node["id"], action, key, request))
        if action == "probe":
            return {"hostname": node["id"], "python": node["python"],
                    "versions": {"vllm_version": "test", "vllm_ascend_version": "test", "torch_npu_version": "test", "cann_version": "test"},
                    "model_path_exists": True, "tools_missing": [], "ports": {str(p): True for p in node["ports"]},
                    "torch_npu_available": True, "npu_smi": "", "pid_namespace": "pid:[123]"}
        if action == "start":
            self.started.add(key)
            if key == self.fail_start:
                raise PlanError("connection lost after remote start")
        if action == "stop":
            if key == self.fail_stop:
                raise PlanError("connection unavailable")
            self.started.discard(key)
        return {"state": "running" if key in self.started else "stopped", "ready": key in self.started,
                "pid": 100, "pgid": 100, "start": "start-token"}


def manager(tmp_path, transport):
    result = DeploymentManager(tmp_path, transport=transport, sleep=lambda _: None)
    result.bind = lambda value, grant=None: validate_plan(value, grant)
    return result


def grant(plan):
    nodes, ports = resources(validate_plan(plan))
    return {"nodes": nodes, "service_ports": ports, "lease_window_s": plan["lease_seconds"]}


def test_start_stop_dependency_order_and_namespace_devices(tmp_path):
    transport = Transport()
    lifecycle = manager(tmp_path, transport)
    state = lifecycle.start(pd_plan())
    assert state["state"] == "ready"
    starts = [key for _, action, key, _ in transport.calls if action == "start"]
    assert starts[-1] == "router"
    assert set(starts[:2]) == {"prefill", "decode"}
    for _, action, key, request in transport.calls:
        if action == "start" and key == "decode":
            assert request["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "1"
            assert request["env"]["NPU_VISIBLE_DEVICES"] == "7"
            assert request["spec"]["deadline"] == state["deadline_epoch"]
    # Crash/restart a controller: cleanup reads the durable session and target IDs.
    recovered = manager(tmp_path, transport)
    assert recovered.stop()["state"] == "stopped"
    stops = [key for _, action, key, _ in transport.calls if action == "stop"]
    assert stops[0] == "router"
    assert not transport.started


def test_partial_start_compensates_every_attempt_including_unknown_outcome(tmp_path):
    transport = Transport(fail_start="decode")
    lifecycle = manager(tmp_path, transport)
    with pytest.raises(PlanError):
        lifecycle.start(pd_plan())
    assert lifecycle.read()["state"] == "stopped"
    assert not transport.started
    assert {key for _, action, key, _ in transport.calls if action == "stop"} == {"prefill", "decode"}
    assert not any(action == "start" and key == "router" for _, action, key, _ in transport.calls)


def test_partial_stop_stays_unknown_blocks_new_plan_and_can_retry(tmp_path):
    transport = Transport(fail_stop="decode")
    lifecycle = manager(tmp_path, transport)
    lifecycle.start(pd_plan())
    with pytest.raises(PlanError, match="partial service cleanup"):
        lifecycle.stop()
    assert lifecycle.read()["state"] == "unknown"
    changed = pd_plan()
    changed["services"][0]["argv"].append("--enforce-eager")
    with pytest.raises(PlanError, match="another deployment"):
        lifecycle.start(changed)
    transport.fail_stop = None
    assert lifecycle.stop()["state"] == "stopped"


def test_same_plan_reuse_validates_every_service_and_new_session_after_stop(tmp_path):
    transport = Transport()
    lifecycle = manager(tmp_path, transport)
    original = lifecycle.start(pd_plan())
    assert lifecycle.start(pd_plan())["session_id"] == original["session_id"]
    lifecycle.stop()
    assert lifecycle.start(pd_plan())["session_id"] != original["session_id"]


def test_legacy_service_lease_cannot_stop_unbounded_execution(tmp_path):
    transport = Transport()
    lifecycle = manager(tmp_path, transport)
    plan = pd_plan()
    plan["lease_seconds"] = 1
    state = lifecycle.start(plan)
    assert state["deadline_epoch"] is None
    lifecycle.clock = lambda: state["started_epoch"] + 86400
    assert lifecycle.start(plan)["session_id"] == state["session_id"]
    for _, action, _, request in transport.calls:
        if action == "start":
            assert request["remaining_seconds"] is None
            assert request["spec"]["deadline"] is None
    lifecycle.stop()


@pytest.mark.parametrize("mutate", [
    lambda p: p["services"][0].update(cards=[99]),
    lambda p: p["services"][1].update(depends_on=["router"]),
    lambda p: p["nodes"][0]["ssh"].update(destination="user@other-host"),
    lambda p: p["services"][2].update(ports=[8100]),
    lambda p: p["nodes"][0].update(workspace="/"),
    lambda p: p["services"][0].update(env={"NPU_VISIBLE_DEVICES": "99"}),
    lambda p: p["services"][0].update(role="wrong"),
])
def test_plan_rejects_ambiguous_or_unsafe_topology(mutate):
    plan = pd_plan()
    mutate(plan)
    with pytest.raises(PlanError):
        validate_plan(plan)


def test_grant_checks_hosts_cards_ports_and_lease():
    plan = pd_plan()
    validate_plan(plan, grant(plan))
    for key, value in (("service_ports", {"compute-a": [8100]}),
                       ("nodes", [{"host": "compute-a", "cards": [4]}])):
        allocation = grant(plan)
        allocation[key] = value
        with pytest.raises(PlanError):
            validate_plan(plan, allocation)


def test_container_name_resolves_full_id_and_network_scope(tmp_path):
    plan = pd_plan()
    plan["nodes"][0]["container"] = {"name": "existing-container"}
    seen = []

    def inspect(argv, **kwargs):
        seen.append(argv)
        container_id = "a" * 64 if "existing-container" in argv[-1] else "b" * 64
        return json.dumps([{"Id": container_id, "State": {"Running": True},
                           "Config": {"Image": "example:tag"}, "HostConfig": {"NetworkMode": "host"}}])

    with patch("domain_agents.common.model_service.manager.run", side_effect=inspect):
        bound = DeploymentManager(tmp_path).bind(plan)
    assert bound["nodes"][0]["container"]["id"] == "a" * 64
    assert seen[0][:2] == ["ssh", "-T"]
    assert "user@compute-a" in seen[0]
    assert "docker inspect" in seen[0][-1]
    assert "-o" in seen[0] and "BatchMode=yes" in seen[0]


def test_transport_uploads_worker_through_stdin_and_enters_frozen_container(tmp_path):
    node = pd_plan()["nodes"][0]

    def execute(argv, **kwargs):
        assert "docker exec -i " + "a" * 64 in argv[-1]
        payload = json.loads(kwargs["payload"])
        assert "def supervise" in payload["worker"]
        assert payload["request"]["action"] == "status"
        return 'MODEL_SERVICE_RPC {"ok":true,"result":{"state":"stopped"}}\n'

    with patch("domain_agents.common.model_service.manager.run", side_effect=execute):
        assert DeploymentManager(tmp_path)._rpc(node, {"action": "status"})["state"] == "stopped"
    quoted = host_command({**node, "container": None}, ["/python with space", "-c", "print('safe')"])
    assert "'/python with space'" in quoted[-1]


def test_candidate_overlay_allows_only_isolated_code_loading_paths():
    original = pd_plan()
    candidate = copy.deepcopy(original)
    candidate["services"][0].update(env={"PYTHONPATH": "/work/tuner/run-a/candidate/python"}, cwd="/work/tuner/run-a/candidate")
    assert candidate_overlay(original, candidate)
    for mutate in (lambda p: p["services"][0]["env"].update(PYTHONPATH="/usr/lib/python"),
                   lambda p: p["services"][0]["argv"].append("--changed"),
                   lambda p: p["services"][1].update(env={"HCCL_IF_IP": "other"})):
        changed = copy.deepcopy(candidate)
        mutate(changed)
        with pytest.raises(PlanError):
            candidate_overlay(original, changed)


def test_resolver_remote_model_endpoint_and_multi_node_brief(monkeypatch, tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[2] / "src/domain_agents/common/skills/tuner/vllm-model-service/scripts/resolve_e2e_config.py"
    spec = importlib.util.spec_from_file_location("multi_node_resolver", script)
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    raw = {"model_path": "/remote-only/model", "deployment": pd_plan(),
           "aisbench": {"model_path": str(tmp_path / "tokenizer")}}
    config, output = tmp_path / "input.json", tmp_path / "resolved.json"
    config.write_text(json.dumps(raw))  # JSON is valid YAML.
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config), "--output", str(output)])
    monkeypatch.setattr(resolver, "detect_free_cards", lambda *a: pytest.fail("remote config must not select controller cards"))
    assert resolver.main() == 0
    resolved = json.loads(output.read_text())
    assert resolved["port"] == 8200
    assert resolved["aisbench_args"]["host"] == "compute-a"
    assert resolved["aisbench_args"]["model_path"] == str(tmp_path / "tokenizer")
    from test_domain_brief_and_verify import _sources
    brief = build_domain_brief(_sources(resolved=resolved, grant=lease_from_resolved(resolved, 120)))
    assert not validate_domain_brief(brief, path="handoff_brief.json")
    assert resolved["model_path"] == "/remote-only/model"
    assert brief["identity"]["hardware"]["topology"] == "multi_node"
    assert {n["host"] for n in brief["resource_grant"]["nodes"]} == {"compute-a", "compute-b"}
    assert brief["resource_grant"]["service_ports"] == {"compute-a": [8100, 8200], "compute-b": [8101]}
    assert brief["baseline_reference"]["launch"]["multi_node"]["mechanism"] == "pd_disaggregated"
    assert brief["baseline_reference"]["launch"]["multi_node"]["workers"] == resolved["deployment"]["services"]


def test_coordinator_uses_shared_lifecycle_and_never_writes_remote_pid_locally(tmp_path):
    transport = Transport()
    lifecycle = manager(tmp_path / "baseline/deployment", transport)
    services = ServiceManager(tmp_path)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        result = services.start_deployment(pd_plan())
        assert result["state"] == "ready"
        assert services.is_running()
        assert not services.pid_path.exists()
        lease = json.loads(services.lease_path.read_text())
        assert lease["session_id"] == result["session_id"]
        assert "pid" not in lease
        assert services.stop()
        assert not services.is_running()


def test_lifecycle_registry_cannot_be_modified_by_two_controllers(tmp_path):
    first = manager(tmp_path, Transport())
    second = manager(tmp_path, Transport())
    with first._lock():
        with pytest.raises(PlanError, match="busy"):
            second.start(pd_plan())
    assert second.start(pd_plan())["state"] == "ready"
    second.stop()


def test_target_preflight_and_versions_keep_controller_interpreter_separate(tmp_path):
    from test_executors import make_context
    lifecycle = manager(tmp_path / "baseline/deployment", Transport())
    deps = ExecutorDeps(run_dir=tmp_path)
    resolved = {"deployment": pd_plan(), "serve_command": ["vllm", "--profiler-config", "{}"]}
    with patch("domain_agents.common.model_service.DeploymentManager", return_value=lifecycle), \
         patch("tuner.executors.env.torch_npu_candidates", return_value=["controller-python"]), \
         patch("tuner.executors.env.probe_torch_npu", return_value=False):
        assert env.preflight_check(make_context("env.preflight_check", {"resolved": resolved}), deps).ok
    report = json.loads((tmp_path / "baseline/preflight_report.json").read_text())
    assert report["target_torch_npu_available"]
    assert report["torch_npu_available"]
    assert report["torch_npu_python"] is None
    assert report["torch_npu_probed"] == []
    assert set(report["nodes"]) == {"prefill-node", "decode-node"}
    assert env.versions(make_context("env.versions"), deps).ok
    versions = json.loads((tmp_path / "baseline/env_versions.json").read_text())
    assert versions["values"]["vllm_version"] == "test"
    assert len(versions["nodes"]) == 2
    probes = [request for _, action, _, request in lifecycle.transport.calls if action == "probe"]
    assert {p["env"]["ASCEND_RT_VISIBLE_DEVICES"] for p in probes} == {"0", "1"}
    snapshot = {"deployment": validate_plan(pd_plan()), "nodes": report["nodes"]}
    snapshot["nodes"]["decode-node"]["torch_npu_available"] = False
    with patch("domain_agents.common.model_service.DeploymentManager.probe", return_value=snapshot):
        result = env.preflight_check(make_context("env.preflight_check", {"resolved": resolved, "probe_torch_npu": False}), deps)
    assert result.ok  # facts go to the preflight gates, not an executor exception
    assert not result.metrics["tools_available"]
    assert "decode-node:torch_npu" in result.metrics["tools_missing"]


def test_preflight_reports_missing_peer_model_for_multi_node_pd(tmp_path):
    from test_executors import make_context
    deps = ExecutorDeps(run_dir=tmp_path)
    deployment = validate_plan(pd_plan())
    nodes = {}
    for node in deployment["nodes"]:
        nodes[node["id"]] = {"id": node["id"], "cards": node["cards"],
                             "model_path_exists": node["id"] != "decode-node",
                             "tools_missing": [], "hostname": node["id"],
                             "ports": {str(port): True for port in node["ports"]},
                             "torch_npu_available": True}
    snapshot = {"deployment": deployment, "nodes": nodes}

    def report_for(sync):
        resolved = {"deployment": pd_plan(), "serve_command": ["vllm"]}
        if sync is not None:
            resolved["aisbench_args"] = {"model_sync": sync}
        with patch("domain_agents.common.model_service.DeploymentManager.probe",
                   return_value=snapshot):
            result = env.preflight_check(
                make_context("env.preflight_check", {"resolved": resolved}), deps)
        assert result.ok
        return result.metrics

    # 目标路径是否由 AISBench 准备与 tuner 无关；多机 PD 一律只记录、不阻断。
    for sync in (None, {"mode": "auto"}, {"mode": "off"}):
        report = report_for(sync)
        assert report["model_path_exists"] is True
        assert report["model_path_pending"] is True


def test_world_card_snapshot_uses_target_namespaces_and_physical_card_mapping(tmp_path):
    from tuner.state.checks import _check_cards
    plan = validate_plan(pd_plan())
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/resolved.json").write_text(json.dumps({"deployment": plan}))
    # Inject parsed rows so the test addresses host/device mapping, independently
    # of npu-smi table syntax (covered by the existing health parser tests).
    snapshot = {"deployment": plan, "nodes": {n["id"]: {"npu_smi": n["id"]} for n in plan["nodes"]}}
    def parsed(raw):
        return [{"id": 0 if raw == "prefill-node" else 1, "health": "OK"}]
    with patch("domain_agents.common.model_service.DeploymentManager.probe", return_value=snapshot), \
         patch("tuner.state.health.parse_npu_smi", side_effect=parsed):
        result = _check_cards(lambda _: pytest.fail("must not probe controller"), tmp_path)
    assert result["available"]
    assert {(d["host"], d["id"]) for d in result["devices"]} == {("compute-a", 4), ("compute-b", 7)}


def test_legacy_registry_deadline_does_not_control_reuse(tmp_path):
    lifecycle = manager(tmp_path, Transport())
    original = lifecycle.start(pd_plan())
    state = lifecycle.read()
    state["deadline_epoch"] = 1
    from domain_agents.common.model_service.manager import save
    save(lifecycle.state_path, state)
    assert lifecycle.start(pd_plan())["session_id"] == original["session_id"]
    lifecycle.stop()


def test_service_executor_restarts_whole_deployment_when_requested(tmp_path):
    from test_executors import make_context
    lifecycle = manager(tmp_path / "baseline/deployment", Transport())
    services = ServiceManager(tmp_path)
    deps = ExecutorDeps(run_dir=tmp_path, services=services)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        params = {"resolved": {"deployment": pd_plan()}}
        first = service.start(make_context("service.start", params), deps)
        assert first.ok
        second = service.start(make_context("service.start", {**params, "reuse_running": False}), deps)
        assert second.ok
        assert first.metrics["session_id"] != second.metrics["session_id"]
        services.stop()


def test_kernel_cli_candidate_preserves_frozen_plan_without_lease(monkeypatch, tmp_path, capsys):
    from domain_agents.common.model_service.__main__ import main
    from test_domain_brief_and_verify import _sources
    root = tmp_path.resolve()
    plan = pd_plan()
    resolved = {"deployment": plan, "serve_command": plan["services"][0]["argv"],
                "npu_devices": "4", "port": 8200, "model_path": "/models/model", "served_model_name": "model"}
    (root / "baseline").mkdir()
    recipe = root / "baseline/resolved.json"
    recipe.write_text(json.dumps(resolved))
    brief = build_domain_brief(_sources(run_dir=str(root), slot="kernel", resolved=resolved,
                                        grant=lease_from_resolved(resolved, 60)))
    brief_path = root / "brief.json"
    brief_path.write_text(json.dumps(brief))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    candidate = copy.deepcopy(resolved)
    candidate["deployment"]["services"][0]["env"] = {"PYTHONPATH": "/work/tuner/run-a/candidate/python"}
    candidate_path = workspace / "candidate.json"
    candidate_path.write_text(json.dumps(candidate))
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "60")
    args = ["validate", "--resolved", str(recipe), "--brief", str(brief_path), "--run-root", str(root),
            "--state-dir", str(workspace / "evidence/model-service"), "--candidate-resolved", str(candidate_path)]
    assert main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["deployment"]["lease_seconds"] is None
    assert output["deployment"]["services"][0]["env"] == candidate["deployment"]["services"][0]["env"]
    args[args.index("--state-dir") + 1] = str(workspace / "elsewhere")
    assert main(args) == 1
    assert "guaranteed cleanup" in capsys.readouterr().out
    args[args.index("--state-dir") + 1] = str(workspace / "evidence/model-service")
    candidate["deployment"]["services"][0]["argv"].append("--changed")
    candidate_path.write_text(json.dumps(candidate))
    assert main(args) == 1
    assert "frozen deployment" in capsys.readouterr().out


def test_cleanup_reaps_local_children_even_when_remote_cleanup_fails(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from domain_agents.kernel.kernel_agent_entry import kernel_cleanup
    with patch.dict("os.environ", {"TUNER_DOMAIN_REAP_MARK": "own-mark"}), \
         patch("domain_agents.common.model_service.manager.cleanup_workspace", side_effect=PlanError("offline")), \
         patch("tuner.executors.domain.reap_by_mark") as reap:
        with pytest.raises(PlanError):
            asyncio.run(kernel_cleanup(SimpleNamespace(workspace=tmp_path, run_root=tmp_path)))
        reap.assert_called_once_with("own-mark")


def test_malformed_kernel_result_still_stops_registered_deployment(tmp_path):
    from tuner.executors.domain import _collect_result
    result_path = tmp_path / "result.json"
    result_path.write_text("{partial")
    brief = {"domain": "kernel", "process": {"workspace_dir": str(tmp_path)}}
    with patch("domain_agents.common.model_service.manager.cleanup_workspace") as cleanup, \
         patch("tuner.executors.domain.reap_by_mark", return_value=[]):
        result = _collect_result(brief, result_path, pid=123, record={}, deps=ExecutorDeps(run_dir=tmp_path))
    assert not result.ok
    assert result.metrics["result_unparseable"]
    cleanup.assert_called_once_with(tmp_path, tmp_path)


def test_pd_template_validates_and_independent_cpu_host_is_rejected_by_handoff():
    import yaml
    template = Path(__file__).resolve().parents[2] / "src/domain_agents/common/skills/tuner/vllm-model-service/assets/e2e_config.multi-node.example.yaml"
    resolved = yaml.safe_load(template.read_text(encoding="utf-8"))
    assert validate_plan(resolved["deployment"])["mechanism"] == "pd_disaggregated"
    plan = pd_plan()
    plan["nodes"].append({"id": "cpu", "host": "router-host", "transport": "ssh", "python": "/usr/bin/python3",
                          "workspace": "/work/tuner/router", "cards": [], "ports": [8200]})
    plan["services"][-1]["node"] = "cpu"
    validate_plan(plan)
    with pytest.raises(ValueError, match="CPU-only router"):
        lease_from_resolved({"deployment": plan}, 120)


def benchmark_fixture(tmp_path, *, during=None):
    from test_executors import FakeScripts
    transport = Transport()
    lifecycle = manager(tmp_path / "baseline/deployment", transport)
    lifecycle.start(pd_plan())
    calls = []

    def generate(args, output):
        calls.append(args)
        raw = Path(args[args.index("--work-dir") + 1])
        produced = raw / f"result-{len(calls)}"
        (produced / "predictions/model").mkdir(parents=True)
        (produced / "predictions/model/result.jsonl").write_text('{"answer":"ok"}\n')
        if during:
            during(lifecycle, transport)
        return 0, "", ""

    def parse(args, output):
        output.write_text(json.dumps({"output_throughput": 100, "stable_sample_count": 30,
            "median_ttft_ms": 2, "median_tpot_ms": 1, "median_itl_ms": 1}))
        return 0, "", ""

    scripts = FakeScripts({"gen_aisbench_cmd.py": generate, "parse_aisbench_result.py": parse})
    deps = ExecutorDeps(run_dir=tmp_path, scripts=scripts)
    resolved = {"deployment": pd_plan(), "port": 8200, "aisbench_args": {
        # Even stale scalar connection fields cannot redirect a deployment test.
        "host": "127.0.0.1", "port": 1, "model_name": "stale",
        "model_path": "/controller/tokenizer", "perf": {"batch_size": 4, "num_prompts": 30}}}
    return lifecycle, transport, deps, resolved, calls


@pytest.mark.parametrize("mode", ["perf", "golden"])
def test_multinode_measurement_targets_public_api_and_validates_all_roles(tmp_path, mode):
    from test_executors import make_context
    lifecycle, transport, deps, resolved, calls = benchmark_fixture(tmp_path)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        params = {"resolved": resolved, "custom_dataset_path": "/controller/dataset.jsonl"}
        result = getattr(benchmark, mode)(make_context("bench." + mode, params), deps)
    assert result.ok, result.error
    args = calls[0]
    for key, value in (("host", "compute-a"), ("port", "8200"), ("model-name", "model"),
                       ("model-path", "/controller/tokenizer")):
        assert args[args.index("--" + key) + 1] == value
    health = [key for _, action, key, _ in transport.calls if action == "health"]
    assert all(health.count(key) >= 3 for key in ("prefill", "decode", "router"))
    receipt = json.loads((tmp_path / result.artifacts[0]["path"]).read_text())
    assert set(receipt["model_deployment"]["services"]) == {"prefill", "decode", "router"}
    if mode == "perf":
        assert receipt["serving_session"]["deployment_session_id"] == lifecycle.read()["session_id"]
        assert "host_load" not in receipt


@pytest.mark.parametrize("change", ["worker_failure", "session_restart", "pid_change"])
def test_multinode_measurement_rejects_unhealthy_or_changed_graph(tmp_path, change):
    from test_executors import make_context
    def during(lifecycle, transport):
        if change == "worker_failure":
            transport.started.discard("decode")
        elif change == "session_restart":
            lifecycle.stop()
            lifecycle.start(pd_plan())
        else:
            original = lifecycle.transport
            def replaced(node, request):
                receipt = original(node, request)
                if request.get("token", "").endswith(":decode"):
                    receipt["start"] = "new-process-start"
                return receipt
            lifecycle.transport = replaced
    lifecycle, _, deps, resolved, _ = benchmark_fixture(tmp_path, during=during)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        result = benchmark.perf(make_context("bench.perf", {"resolved": resolved}), deps)
    assert not result.ok
    assert result.error_class == "environment"
    assert not (tmp_path / "baseline/e2e/perf/r1.json").exists()


def test_multinode_measurement_refuses_endpoint_override_before_benchmark(tmp_path):
    from test_executors import make_context
    lifecycle, _, deps, resolved, calls = benchmark_fixture(tmp_path)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        result = benchmark.perf(make_context("bench.perf", {"resolved": resolved, "host": "elsewhere"}), deps)
    assert not result.ok and "endpoint" in result.error
    assert not calls


def test_multinode_round_aggregation_detects_deployment_restart(tmp_path):
    from test_executors import make_context
    lifecycle, _, deps, resolved, _ = benchmark_fixture(tmp_path)
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        for repeat in (1, 2, 3):
            if repeat == 3:
                lifecycle.stop()
                lifecycle.start(pd_plan())
            assert benchmark.perf(make_context("bench.perf", {"resolved": resolved, "repeat": repeat}), deps).ok
        assert benchmark.aggregate(make_context("bench.aggregate"), deps).ok
    summary = json.loads((tmp_path / "baseline/e2e/perf_summary.json").read_text(encoding="utf-8"))
    assert summary["restart_detected"] is True
    assert len(summary["serving_sessions"]) == 2
    assert all(set(s) == {"deployment_session_id"} for s in summary["serving_sessions"])
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in
                (tmp_path / "baseline/e2e/perf/raw").glob("*/deployment-before.json")]
    assert len(receipts) == 3
    assert len({r["session_id"] for r in receipts}) == 2


@pytest.mark.parametrize("mismatch", ["unhealthy", "recipe"])
def test_multinode_measurement_rejects_invalid_graph_before_requests(tmp_path, mismatch):
    from test_executors import make_context
    lifecycle, transport, deps, resolved, calls = benchmark_fixture(tmp_path)
    if mismatch == "unhealthy":
        transport.started.discard("decode")
    else:
        resolved["deployment"]["services"][0]["argv"].append("--changed")
    with patch.object(ServiceManager, "deployment_manager", new_callable=lambda: property(lambda _: lifecycle)):
        result = benchmark.perf(make_context("bench.perf", {"resolved": resolved}), deps)
    assert not result.ok and result.error_class == "environment"
    assert not calls


def test_multinode_card_snapshot_maps_runtime_phy_ids_to_granted_cards(tmp_path):
    from tuner.state.checks import _check_cards
    from test_health import NPU_SMI_MULTICHIP_OUT
    plan = pd_plan()
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/resolved.json").write_text(json.dumps({"deployment": plan}))
    snapshot = {"deployment": plan, "nodes": {n["id"]: {"npu_smi": NPU_SMI_MULTICHIP_OUT} for n in plan["nodes"]}}
    with patch("domain_agents.common.model_service.DeploymentManager.probe", return_value=snapshot):
        observed = _check_cards(None, tmp_path)
    assert observed["available"]
    for node in plan["nodes"]:
        devices = observed["nodes"][node["id"]]["devices"]
        assert [d["id"] for d in devices] == node["cards"]
        assert [d["phy_id"] for d in devices] == node["runtime_device_ids"]


def test_multinode_environment_comparison_uses_target_metrics(tmp_path):
    from test_executors import make_context
    from tuner.state.envsnap import compare
    (tmp_path / "baseline").mkdir()
    (tmp_path / "state").mkdir()
    (tmp_path / "baseline/resolved.json").write_text(json.dumps({"deployment": pd_plan()}))
    world = {"cards": {"nodes": {key: {"devices": [{"temp_c": temp, "hbm_used_mb": 10}]} for key, temp in
             (("prefill-node", 40), ("decode-node", 50))}}}
    path = tmp_path / "state/world_checks.json"
    path.write_text(json.dumps(world))
    deps = ExecutorDeps(run_dir=tmp_path)
    assert env.env_snapshot(make_context("env.snapshot", {"scope": "baseline"}), deps).ok
    before = json.loads((tmp_path / "baseline/env_snapshot.json").read_text())
    assert before["values"] == {}
    assert before["nodes"]["decode-node"]["values"]["npu_temp_max_c"] == 50
    after = copy.deepcopy(before)
    after["nodes"]["decode-node"]["values"]["npu_temp_max_c"] = 80
    result = compare(before, after)
    assert not result.comparable
    assert any("decode-node" in reason for reason in result.reasons)
    assert any("decode-node" in reason for reason in result.unknown)


@pytest.mark.skipif(sys.platform != "linux", reason="real supervisor uses Linux /proc and process groups")
def test_real_supervisor_survives_legacy_lease_and_releases_on_stop(tmp_path):
    # Real Linux CPU process fixture; no model/NPU/SSH required.
    node = {"id": "local", "host": "localhost", "transport": "local", "python": sys.executable,
            "workspace": str(tmp_path), "cards": [], "runtime_device_ids": [], "ports": [32821], "tools": []}
    plan = {"schema_version": "model-service-v1", "mechanism": "single", "lease_seconds": 2,
            "nodes": [node], "services": [{"id": "process", "role": "fixture", "node": "local", "ports": [32821],
            "argv": [sys.executable, "-c", "import time; time.sleep(60)"], "readiness": {"kind": "process"}}],
            "endpoint": {"service": "process", "host": "localhost", "port": 32821, "model": "fixture"}}
    lifecycle = DeploymentManager(tmp_path / "controller")
    try:
        assert lifecycle.start(plan)["state"] == "ready"
        time.sleep(3)
        assert lifecycle.status(health=True)["state"] == "ready"
        assert lifecycle.stop()["state"] == "stopped"
    finally:
        lifecycle.stop()


def test_probe_passes_peer_targets_and_preflight_records_connectivity(tmp_path, monkeypatch):
    plan = pd_plan()
    captured = []

    class ConnectivityTransport(Transport):
        def __call__(self, node, request):
            if request["action"] == "probe":
                captured.append((node["id"], request.get("peers")))
                result = super().__call__(node, request)
                result["peer_connectivity"] = {
                    peer["id"]: {"host": peer["host"], "reachable": node["id"] != "prefill-node", "method": "ping", "error": "Destination Host Unreachable"}
                    for peer in (request.get("peers") or [])
                }
                return result
            return super().__call__(node, request)

    transport = ConnectivityTransport()
    lifecycle = manager(tmp_path / "mgr", transport)
    snapshot = lifecycle.probe(plan)
    assert dict(captured) == {
        "prefill-node": [{"id": "decode-node", "host": "compute-b", "port": 22}],
        "decode-node": [{"id": "prefill-node", "host": "compute-a", "port": 22}],
    }
    assert snapshot["nodes"]["prefill-node"]["peer_connectivity"]["decode-node"]["reachable"] is False

    run_dir = tmp_path / "run"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "resolved.json").write_text(json.dumps({"deployment": plan}), encoding="utf-8")

    monkeypatch.setattr("domain_agents.common.model_service.DeploymentManager.probe", lambda self, value: snapshot)
    from test_executors import make_context
    deps = ExecutorDeps(run_dir=run_dir)
    res = env.preflight_check(make_context("env.preflight_check", {"resolved": {"deployment": plan}}), deps)
    assert res.ok
    report = json.loads((run_dir / "baseline" / "preflight_report.json").read_text(encoding="utf-8"))
    assert report["node_connectivity_ok"] is False
    assert len(report["node_connectivity_failures"]) == 1
    assert report["node_connectivity_failures"][0]["from"] == "prefill-node"
    assert report["node_connectivity_failures"][0]["to"] == "decode-node"


def test_peer_targets_skips_loopback_and_handles_none_ssh():
    nodes = [
        {"id": "remote-a", "host": "10.0.0.1", "transport": "ssh", "ssh": None},
        {"id": "local-ctl", "host": "127.0.0.1", "transport": "local"},
        {"id": "remote-b", "host": "10.0.0.2", "transport": "ssh", "ssh": {"port": 2222}},
    ]
    assert DeploymentManager._peer_targets(nodes[0], nodes) == [
        {"id": "remote-b", "host": "10.0.0.2", "port": 2222},
    ]
    assert DeploymentManager._peer_targets(nodes[2], nodes) == [
        {"id": "remote-a", "host": "10.0.0.1", "port": 22},
    ]


def test_probe_peer_ping_fallback_and_edge_cases(monkeypatch):
    assert worker._probe_peer({"host": "  "}, "/bin/ping") == {
        "host": "", "reachable": False, "method": "none", "error": "empty host",
    }
    assert worker._probe_peer({"host": "10.0.0.2"}, None) == {
        "host": "10.0.0.2", "reachable": None, "method": "none",
        "error": "ping not installed and no probe port",
    }

    # ping succeeds
    class OkProc:
        returncode = 0
        stderr = ""
        stdout = ""

    monkeypatch.setattr(worker.subprocess, "run", lambda *a, **kw: OkProc())
    assert worker._probe_peer({"host": "10.0.0.2", "port": 22}, "/bin/ping") == {
        "host": "10.0.0.2", "reachable": True, "method": "ping",
    }

    # ping fails (e.g. ICMP blocked in container), falls back to TCP and succeeds
    class FailProc:
        returncode = 1
        stderr = "ping: socket: Operation not permitted"
        stdout = ""

    class DummySocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(worker.subprocess, "run", lambda *a, **kw: FailProc())
    monkeypatch.setattr(worker.socket, "create_connection", lambda *a, **kw: DummySocket())
    assert worker._probe_peer({"host": "10.0.0.2", "port": 22}, "/bin/ping") == {
        "host": "10.0.0.2", "reachable": True, "method": "tcp",
    }

    # ConnectionRefusedError on TCP also proves host IP reachability
    def raise_refused(*a, **kw):
        raise ConnectionRefusedError("Connection refused")

    monkeypatch.setattr(worker.socket, "create_connection", raise_refused)
    assert worker._probe_peer({"host": "10.0.0.2", "port": 22}, None) == {
        "host": "10.0.0.2", "reachable": True, "method": "tcp",
    }

    # ping fails AND TCP fails -> reports both errors
    def raise_timeout(*a, **kw):
        raise TimeoutError("timed out")

    monkeypatch.setattr(worker.socket, "create_connection", raise_timeout)
    res = worker._probe_peer({"host": "10.0.0.2", "port": 22}, "/bin/ping")
    assert res["reachable"] is False
    assert res["method"] == "tcp"
    assert "Operation not permitted" in res["error"]
    assert "timed out" in res["error"]

    # ping fails with no port -> reports ping failure
    res_no_port = worker._probe_peer({"host": "10.0.0.2"}, "/bin/ping")
    assert res_no_port == {
        "host": "10.0.0.2", "reachable": False, "method": "ping",
        "error": "ping: socket: Operation not permitted",
    }
