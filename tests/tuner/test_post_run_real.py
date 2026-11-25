"""Real verifier contracts exercised with an SDK double and native result artifacts."""
import hashlib
from types import SimpleNamespace

import pytest

from tuner.executors import post_run_aisbench as ais, post_run_target as target, post_run_verifier as verifier
from tuner.state.artifacts import atomic_write_json
from tuner.tasks.model import RunnerContext, Task


def _candidate(root):
    workspace = root / "agent"
    recipe = root / "baseline/resolved.json"
    from domain_agents.common.model_service.plan import from_resolved

    atomic_write_json(recipe, {"npu_devices": "0,1", "port": 8000, "served_model_name": "model",
                               "model_path": "/models/model", "serve_args": {"max_model_len": 4096},
                               "serve_command": ["vllm", "serve", "/models/model", "--port", "8000",
                                                 "--max-num-seqs", "8"], "env": {},
                               "aisbench_args": {"host": "127.0.0.1", "port": 8000, "model_name": "model"}})
    config = target.document(root, "baseline/resolved.json")
    config["deployment"] = from_resolved(config, host="test", workspace="/work/test/verify")
    atomic_write_json(recipe, config)
    atomic_write_json(root / "bench_spec.json", {"perf": {"concurrency": 4}})
    brief = workspace / "handoff_brief.json"
    atomic_write_json(brief, {"baseline_reference": {"launch": {"recipe_ref": str(recipe)},
        "effective_config": {"serving_flags": {"port": 8000, "max-num-seqs": 8}, "env": {}}},
        "measurement_protocol": {},
        "resource_grant": {"nodes": [{"host": "test", "cards": [0, 1]}], "service_ports": {"test": [8000]}}})
    proposal = workspace / "winner.json"
    atomic_write_json(proposal, {"id": "optimized", "kind": "config_snapshot", "change": {
        "serving_flags": {"port": 8000, "max-num-seqs": 16}, "env": {"EXAMPLE": "on"}, "files": []}})
    result = workspace / "result.json"
    atomic_write_json(result, {"status": "completed", "proposals": ["winner.json"]})
    return target.freeze(root, brief, result), proposal


def test_config_snapshot_applies_candidate_without_mutating_recipe(tmp_path):
    frozen, proposal = _candidate(tmp_path)
    resolved, grant, candidate, _, _ = target.load(tmp_path, tmp_path / "verify" / "work", frozen, 6000)
    service = resolved["deployment"]["services"][0]
    assert candidate == "optimized" and service["argv"][-1] == "--max-num-seqs=16"
    assert service["env"] == {"EXAMPLE": "on"}
    assert grant["lease_window_s"] == 6000
    assert target.document(tmp_path, frozen["recipe"])["serve_command"][-1] == "8"
    atomic_write_json(proposal, {})
    with pytest.raises(ValueError, match="Accepted delivery input changed"):
        target.load(tmp_path, tmp_path / "verify" / "work", frozen, 6000)


def test_post_run_checks_installed_kernel_fingerprints(tmp_path, monkeypatch):
    from domain_agents.kernel import runtime_install
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.contracts import ContractError

    context = SimpleNamespace(brief={}, evidence=tmp_path)
    result = {"status": "completed"}
    files = {"vllm_ascend/op.py": "a" * 64}
    proposal = {"change": {"files": [{"path": f"carrier/{name}", "sha256": sha}
                                     for name, sha in files.items()]}}
    installed = {"root": "/runtime/vllm_ascend", "files": files, "backup": "/receipt"}
    atomic_write_json(tmp_path / "workflow/runtime-install.json", {
        "brief_sha256": digest(context.brief), "result_sha256": digest(result),
        "proposal_sha256": digest(proposal), "state": "installed", "nodes": {"model": installed},
    })
    observation = dict(installed)

    def capture(_, node, request):
        assert node["id"] == "model"
        assert request == {"action": "capture", "files": files, "backup": "/receipt"}
        return observation

    monkeypatch.setattr(runtime_install, "_plan", lambda _: [{"id": "model"}])
    monkeypatch.setattr(runtime_install, "_rpc", capture)
    target._verify_installed_delivery(context, result, proposal)
    observation["files"] = {"vllm_ascend/op.py": "b" * 64}
    with pytest.raises(ContractError, match="installed candidate fingerprint changed"):
        target._verify_installed_delivery(context, result, proposal)


class FakeDeployment:
    starts = stops = 0
    active = None

    def __init__(self, directory):
        pass

    def read(self):
        return self.active

    def probe(self, plan):
        return {"deployment": plan, "nodes": {n["id"]: {
            "ports": {str(p): True for p in n["ports"]}, "npu_smi": ""} for n in plan["nodes"]}}

    def start(self, plan, *, grant, deadline_epoch):
        if not self.active or self.active["state"] == "stopped":
            type(self).starts += 1
            type(self).active = {"state": "ready", "session_id": f"candidate-{self.starts}"}
        return self.active

    def status(self, *, health):
        return self.active

    def stop(self):
        if self.active and self.active["state"] != "stopped":
            type(self).stops += 1
        type(self).active = {"state": "stopped"}
        return self.active


@pytest.fixture
def deployed(tmp_path, monkeypatch):
    from domain_agents.common.model_service import manager

    class Lifecycle(FakeDeployment):
        pass

    monkeypatch.setattr(manager, "DeploymentManager", Lifecycle)
    frozen, _ = _candidate(tmp_path)
    book = {"invocation_id": "first", "run_id": "test", "enabled": ["accuracy", "performance"],
            "target": frozen, "protocol": verifier.PROTOCOL}
    calls = []
    cleanups = []

    def prepare(root, workspace, book, item, resolved, state, deadline):
        mode = "acc" if item == "accuracy" else "perf"
        request = {"task": {"id": item, "eval_mode": mode},
                   "nodes": {"control": {"allowed_root": str(root / "a")}}}
        atomic_write_json(workspace / mode / "top_input.json", request)
        return request, workspace / "envelope", workspace / f"raw-{item}.json"

    async def invoke(workspace, root, book, invocation, timeout, request, envelope):
        item = request["task"]["id"]
        calls.append(item)
        atomic_write_json(workspace / f"raw-{item}.json", {"status": {"cleanup": "VERIFIED"}})
        return SimpleNamespace(status="completed")

    monkeypatch.setattr(ais, "prepare", prepare)
    monkeypatch.setattr(verifier, "_run_aisbench", invoke)
    monkeypatch.setattr(ais, "collect", lambda *_: {"status": "succeeded", "native": True})
    monkeypatch.setattr(ais, "cleanup", lambda root, request: cleanups.append(request["task"]["id"]))

    def execute(item):
        task = Task(f"task-{item}", verifier.KIND, "DOMAIN_KERNEL", 1, {"book": book, "item": item})
        return verifier.execute(RunnerContext(task, tmp_path), SimpleNamespace(run_dir=tmp_path))

    return Lifecycle, book, calls, cleanups, execute


@pytest.mark.parametrize("accuracy_error", [None, "timeout", "unverified"])
def test_real_steps_share_candidate_deployment(deployed, monkeypatch, accuracy_error):
    lifecycle, _, calls, cleanups, execute = deployed
    if accuracy_error:
        original = ais.collect

        def collect(root, request, path):
            if request["task"]["eval_mode"] == "acc":
                raise (TimeoutError if accuracy_error == "timeout" else ValueError)(accuracy_error)
            return original(root, request, path)

        monkeypatch.setattr(ais, "collect", collect)
    acc = execute("accuracy")
    assert acc.ok is (accuracy_error is None)
    assert lifecycle.stops == 0
    assert execute("performance").ok
    assert lifecycle.starts == lifecycle.stops == 1
    assert cleanups == ["accuracy", "performance"]
    assert calls == ["accuracy", "performance"]
    assert "session_id" not in acc.metrics
    execute("accuracy")
    assert len(calls) == 2


def test_cleanup_recovery_does_not_resubmit_completed_item(deployed, monkeypatch):
    lifecycle, _, calls, _, execute = deployed
    original = ais.cleanup
    monkeypatch.setattr(ais, "cleanup", lambda *_: (_ for _ in ()).throw(ValueError("still running")))
    assert execute("accuracy").status == "blocked"
    monkeypatch.setattr(ais, "cleanup", original)
    assert execute("accuracy").ok
    assert execute("performance").ok
    assert lifecycle.starts == lifecycle.stops == 1 and len(calls) == 2


def test_no_candidate_does_not_start_service_or_sdk(deployed):
    lifecycle, book, calls, _, execute = deployed
    del book["target"]
    assert execute("accuracy").metrics["status"] == "skipped_no_candidate"
    assert execute("performance").metrics["status"] == "skipped_no_candidate"
    assert lifecycle.starts == lifecycle.stops == 0 and not calls


@pytest.mark.parametrize("stage,baseline_stage", [("stable", "stable"), ("total", "total"), ("total", "stable")])
def test_collect_checks_native_completion_hash_and_comparable_baseline(tmp_path, stage, baseline_stage):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal

    params = {"steady_state": stage == "stable", "formal_requests": 10, "timeout_seconds": 60}
    request = {"task": {"id": "vp1", "eval_mode": "perf"},
               "nodes": {"control": {"allowed_root": str(tmp_path / "a")}},
               "evaluation": {"service": {"service_id": "sid", "model": "m", "endpoint": "http://h:9"},
                              "params": params}}
    atomic_write_json(tmp_path / ais.ais.PERF_PATH, {"baseline_protocol": ais.ais.PROTOCOL,
        "metric_stage": baseline_stage, "throughput_median": 80})
    atomic_write_json(tmp_path / "baseline/aisbench/perf/top_input.json", {"evaluation": {"params": {
        **params, "steady_state": baseline_stage == "stable", "timeout_seconds": 120}}})
    runtime = ais.runtime_path(tmp_path, request)
    stage_path = runtime / "results/op/stage-result.json"
    normal = tmp_path / "delivery/norm.json"
    report = normal.parent / "aisbench-report.json"
    data = {"performance_validity": "VERIFIED", "actual_load": {"planned": params},
            "task_id": "vp1", "service_id": "sid", "case_id": "perf", "evaluation_type": "perf",
            "performance": {"groups": [{"stage": stage, "status": "VERIFIED", "requests": 10}]}}
    atomic_write_json(stage_path, data)
    atomic_write_json(normal, {"metric_stage": stage, "output_throughput": 100})
    atomic_write_json(report, {"task_id": "vp1", "eval_mode": "perf", "status": {
        "execution": "SUCCEEDED", "evidence": "COMPLETE", "validity": "VERIFIED", "cleanup": "VERIFIED"},
        "service": {**request["evaluation"]["service"], "healthy_after": True},
        "perf": [{"case_id": "perf", "result": str(stage_path), "normalized": str(normal),
                  "metric_stage": stage, "performance_validity": "VERIFIED"}]})
    journal = Journal(runtime, "vp1")
    journal.append("command.accepted", "op", 1, "RUNNING", {"kind": "eval",
        "request_id": "eval-1", "request_hash": "a" * 64, "operation_id": "op", "after_seq": 0})
    journal.append("evaluation.completed", "op", 2, "EVALUATED", {"service_id": "sid", "case_id": "perf",
        "result_ref": "results/op/stage-result.json", "result_sha256": target.sha(stage_path),
        "execution_status": "SUCCEEDED", "performance_validity": "VERIFIED"})
    metrics = ais.collect(tmp_path, request, report)
    assert metrics["throughput_median"] == 100
    if stage == baseline_stage:
        assert metrics["throughput_delta_pct"] == pytest.approx(25)
    else:
        assert "throughput_delta_pct" not in metrics
    atomic_write_json(stage_path, {**data, "changed": True})
    with pytest.raises(ValueError, match="terminal journal receipt"):
        ais.collect(tmp_path, request, report)


def test_optix_pd_replay_preserves_archived_launch_and_grant(tmp_path):
    from test_multi_node_deployment import grant, pd_plan
    from domain_agents.common.model_service.plan import validate_plan

    plan = pd_plan()
    plan["nodes"][1]["ssh"] = {"destination": "user@compute-b"}
    parameters = {"MAX_NUM_SEQS_prefill": 16}
    text = '[vllm]\n'
    checksum = hashlib.sha256(text.encode()).hexdigest()
    ident = {"archive_id": "winner-1", "layout": {"P": 1, "D": 1}, "config_sha256": checksum}
    rows = [("p.sh", "prefill", "compute-a", "a", 8100, [0]),
            ("d.sh", "decode", "compute-b", "b", 8101, [1]),
            ("r.sh", "proxy", "compute-a", "a", 8200, [])]
    nodes = [{"script": script, "role": role, "ssh_ip": host, "ssh_user": "user", "ssh_port": 22,
              "docker_container_id": cid * 64, "port": port, "node_config": {"gpu_ids": cards}}
             for script, role, host, cid, port, cards in rows]
    payloads = {name: f"# frozen {name}\n" for name in
                ("p.sh", "d.sh", "r.sh", "load_balance_proxy_server_example.py",
                 "load_balance_proxy_layerwise_server_example.py")}
    for name, role, _, _, port, cards in rows:
        prefix = f"ASCEND_RT_VISIBLE_DEVICES={cards[0]} " if cards else ""
        payloads[name] = f"{prefix}start --port {port}\n"
    archive = {**ident, "config_toml": text, "purpose": "search", "outcome": "measured",
               "cleanup_confirmed": True, "candidate_id": "win", "nodes": nodes, "files": payloads}
    records = {
        "best.json": {"candidate_id": "win", "params": parameters, "source_ref": "results.round-1.json#trials[0]"},
        "trials.json": {"trials": [{"candidate_id": "win", "params": parameters, "metadata": {"launch_plan": ident}}]},
        "summary.json": {"verification": {"status": "verified", "winner_params": parameters,
                                         "winner_config_sha256": checksum}},
        "archive.json": archive,
    }
    for name, value in records.items():
        atomic_write_json(tmp_path / name, value)
    proposal = {"change": {"pd_parameter_delta": {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}}}}
    original_grant = grant(plan)
    staged = target._pd_plan(tmp_path, records, plan, proposal)
    accepted = validate_plan(plan, original_grant)
    assert staged["pd-0"] == {"p.sh": payloads["p.sh"]}
    assert accepted["services"][-1]["depends_on"] == ["pd-0", "pd-1"]
    assert accepted["endpoint"]["service"] == "router"
    payloads["p.sh"] += "export ASCEND_BASE_PORT=9999\n"
    atomic_write_json(tmp_path / "archive.json", archive)
    unattached = pd_plan()
    unattached["nodes"][1]["ssh"] = {"destination": "user@compute-b"}
    with pytest.raises(ValueError, match="Ascend port range"):
        target._pd_plan(tmp_path, records, unattached, proposal)
    nodes[0]["port"] = 9999
    atomic_write_json(tmp_path / "archive.json", archive)
    with pytest.raises(ValueError, match="frozen topology"):
        target._pd_plan(tmp_path, records, pd_plan(), proposal)


def test_dispatch_holds_routing_on_unconfirmed_cleanup(tmp_path):
    from test_coordinator import make_coordinator
    from tuner.coordinator import TickOutcome
    from tuner.executors.base import blocked, succeeded

    coordinator = make_coordinator(tmp_path)
    coordinator.machine.state.phase = "DOMAIN_KERNEL"
    round_no = coordinator.machine.round_no
    task = Task("delivery", "domain.collect", "DOMAIN_KERNEL", round_no)
    coordinator.dispatcher.submit(task)
    book = {"invocation_id": "a", "enabled": ["accuracy", "performance"], "protocol": verifier.PROTOCOL}
    coordinator.dispatcher._commit(task, succeeded(metrics={"post_run_book": book}))
    result = blocked("AISBench still active")
    result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
    coordinator.dispatcher.registry.register(verifier.KIND, lambda _: result)
    outcome = TickOutcome("DOMAIN_KERNEL", round_no)
    assert coordinator._post_run_pending(outcome)
    assert outcome.stop_reason == "blocked"
    queued = coordinator.store.tasks_by_state("queued")
    assert [row["kind"] for row in queued] == [verifier.KIND]
    coordinator.dispatcher.registry.register(verifier.KIND, lambda _: succeeded())
    assert coordinator._post_run_pending(TickOutcome("DOMAIN_KERNEL", round_no))
    assert coordinator._post_run_pending(TickOutcome("DOMAIN_KERNEL", round_no))
    assert not coordinator._post_run_pending()
    coordinator.store.close()


def test_recovery_reuses_native_report_if_interrupted_before_receipt(deployed, monkeypatch):
    lifecycle, _, calls, _, execute = deployed
    collect = ais.collect

    def interrupted(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(ais, "collect", interrupted)
    with pytest.raises(KeyboardInterrupt):
        execute("accuracy")
    assert len(calls) == 1 and lifecycle.starts == 1
    monkeypatch.setattr(ais, "collect", collect)
    assert execute("accuracy").ok
    assert len(calls) == 1
    assert execute("performance").ok
    assert lifecycle.starts == lifecycle.stops == 1


def test_interrupted_item_without_report_is_not_resubmitted(deployed, monkeypatch):
    lifecycle, _, calls, cleanups, execute = deployed
    invoke = verifier._run_aisbench

    async def interrupted(workspace, root, book, invocation, timeout, request, envelope):
        calls.append(request["task"]["id"])
        raise KeyboardInterrupt

    monkeypatch.setattr(verifier, "_run_aisbench", interrupted)
    with pytest.raises(KeyboardInterrupt):
        execute("accuracy")
    monkeypatch.setattr(verifier, "_run_aisbench", invoke)

    result = execute("accuracy")
    assert not result.ok and result.metrics["cleanup_confirmed"]
    assert execute("performance").ok
    assert calls == cleanups == ["accuracy", "performance"]
    assert lifecycle.starts == lifecycle.stops == 1


def test_cleanup_waits_for_owned_native_operation(tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import launcher, remote_client

    request = {"task": {"id": "va1"}, "nodes": {"control": {"allowed_root": str(tmp_path / "a")}}}
    runtime = ais.runtime_path(tmp_path, request)
    atomic_write_json(runtime / ".runtime/launch-identity.json", {"task_id": "va1", "task_root": str(runtime)})
    atomic_write_json(runtime / ".runtime/process.json", {"pid": 123, "session": 123})
    monkeypatch.setattr(launcher, "process_identity", lambda _: {"pid": 123, "session": 123})
    commands = []

    def relay(_, command):
        commands.append(command["kind"])
        return {"status": "EVENTS", "operation_id": "inflight", "task_state": "RUNNING"}

    monkeypatch.setattr(remote_client, "relay", relay)
    with pytest.raises(ValueError, match="still active"):
        ais.cleanup(tmp_path, request)
    assert commands == ["get-status"]
