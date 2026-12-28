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
    assert grant["lease_window_s"] is None
    assert target.document(tmp_path, frozen["recipe"])["serve_command"][-1] == "8"
    atomic_write_json(proposal, {})
    with pytest.raises(ValueError, match="Accepted delivery input changed"):
        target.load(tmp_path, tmp_path / "verify" / "work", frozen, 6000)


@pytest.mark.parametrize("echo", [{}, {"serving_flags": {"max-model-len": "unknown"}}])
def test_installed_kernel_uses_frozen_launch_for_sparse_proposal(tmp_path, monkeypatch, echo):
    from domain_agents.kernel.context import KernelContext
    from domain_agents.common.model_service.plan import fingerprint

    _, path = _candidate(tmp_path)
    ws = path.parent
    brief = target.document(ws, "handoff_brief.json")
    brief.update(domain="kernel", process={"evidence_dir": str(ws / "evidence")})
    atomic_write_json(ws / "handoff_brief.json", brief)
    atomic_write_json(ws / "evidence/workflow/runtime-install.json", {"state": "installed"})
    proposal = {"kind": "config_snapshot", "change": {"files": [{"path": "op.py"}], **echo}}
    atomic_write_json(path, proposal)
    result = {"status": "completed", "proposals": ["gone.json", path.name, path.name]}
    atomic_write_json(ws / "result.json", result)
    monkeypatch.setattr(KernelContext, "from_brief", lambda *_: None)
    seen = []
    monkeypatch.setattr(target, "_verify_installed_delivery", lambda _, r, p: seen.append((r, p)))
    frozen = target.freeze(tmp_path, ws / "handoff_brief.json", ws / "result.json", rejected=["gone.json"])
    atomic_write_json(ws / "evidence/workflow/runtime-install.json", {"state": "installed", "note": "updated"})
    resolved, _, name, digest, _ = target.load(tmp_path, tmp_path / "verify", frozen, 6000)
    assert name == path.stem and digest == fingerprint(proposal)
    assert resolved["serve_args"]["max_model_len"] == 4096
    assert seen == [(result, proposal)]


def test_post_run_uses_remaining_flags_when_echo_is_invalid(tmp_path):
    _, path = _candidate(tmp_path)
    proposal = target.document(path.parent, path.name)
    proposal["change"].update(env=None, serving_flags={
        "port": 9, "max-model-len": "?", "1.bad-flag": "ignored", "max-num-seqs": 16,
    })
    (tmp_path / "bench_spec.json").unlink()
    atomic_write_json(path, proposal)
    frozen = target.freeze(tmp_path, path.parent / "handoff_brief.json", path.parent / "result.json")
    resolved, *_ = target.load(tmp_path, tmp_path / "verify", frozen, 120)
    assert resolved["deployment"]["services"][0]["argv"][-3:] == ["--port", "8000", "--max-num-seqs=16"]
    assert resolved["serve_args"]["max_model_len"] == 4096


def test_bad_optional_timeouts_do_not_disable_verification():
    settings = ais.limits({"post_run_accuracy_timeout_seconds": "60", "post_run_performance_timeout_seconds": -1})
    assert settings == {**ais.DEFAULT_LIMITS, "accuracy": 60}


def test_snapshot_keeps_device_and_network_bindings_while_tuning(caplog):
    node = {"id": "local", "env": {"HCCL_IF_IP": "192.0.2.1"}}
    service = {"node": "local", "argv": ["vllm", "serve", "/model"], "env": {"NPU_VISIBLE_DEVICES": "0"}}
    base = {"serving_flags": {}, "env": {**node["env"], **service["env"]}}
    candidate = {"serving_flags": {}, "env": {"HCCL_IF_IP": "192.0.2.2", "NPU_VISIBLE_DEVICES": "1",
                                               "HCCL_BUFFSIZE": "512"}}
    target._snapshot_plan({"nodes": [node], "services": [service], "endpoint": {"port": 8000}},
                          {"baseline_reference": {"effective_config": base}}, candidate)
    assert node["env"] == {"HCCL_IF_IP": "192.0.2.1"}
    assert service["env"] == {"NPU_VISIBLE_DEVICES": "0", "HCCL_BUFFSIZE": "512"}
    assert "HCCL_IF_IP" in caplog.text and "NPU_VISIBLE_DEVICES" in caplog.text


@pytest.mark.parametrize("backup", ["/receipt", None])
def test_post_run_checks_installed_kernel_fingerprints(tmp_path, monkeypatch, backup):
    from domain_agents.kernel import runtime_install
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.contracts import ContractError

    context = SimpleNamespace(brief={}, evidence=tmp_path)
    result = {"status": "completed"}
    files = {"vllm_ascend/op.py": "a" * 64}
    proposal = {"change": {"files": [{"path": f"carrier/{name}", "sha256": sha}
                                     for name, sha in files.items()]}}
    installed = {"root": "/runtime/vllm_ascend", "files": files}
    if backup:
        installed["backup"] = backup
    atomic_write_json(tmp_path / "workflow/runtime-install.json", {
        "brief_sha256": digest(context.brief), "result_sha256": digest(result),
        "proposal_sha256": digest(proposal), "state": "installed", "nodes": {"model": installed},
    })
    observation = dict(installed)

    def capture(_, node, request):
        assert node["id"] == "model"
        assert request == {"action": "capture", "files": files, "backup": backup or "/work"}
        return observation

    monkeypatch.setattr(runtime_install, "_plan", lambda _: [{"id": "model", "workspace": "/work"}])
    monkeypatch.setattr(runtime_install, "_rpc", capture)
    target._verify_installed_delivery(context, result, proposal)
    observation["files"] = {"vllm_ascend/op.py": "b" * 64}
    with pytest.raises(ContractError, match="installed candidate fingerprint changed"):
        target._verify_installed_delivery(context, result, proposal)


class FakeDeployment:
    starts = stops = 0
    active = None

    def __init__(self, root, workspace, book):
        pass

    def ready(self, resolved, payloads, connector, *, deadline_epoch, existing):
        if self.active is None:
            assert not existing
            type(self).starts += 1
            type(self).active = {"session_id": f"candidate-{self.starts}"}
        return self.active

    def stop(self):
        if self.active:
            type(self).stops += 1
            type(self).active = None


@pytest.fixture
def deployed(tmp_path, monkeypatch):
    from tuner.executors import post_run_deployment

    class Lifecycle(FakeDeployment):
        pass

    monkeypatch.setattr(post_run_deployment, "CandidateDeployment", Lifecycle)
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
        return request, workspace / mode / "top_input.json", workspace / f"raw-{item}.json", workspace / "prepared"

    async def invoke(workspace, root, book, invocation, timeout, top, config, prepared):
        item = ais.ais.read(top)["task"]["id"]
        calls.append(item)
        atomic_write_json(config, {"status": "succeeded", "native": True})
        return SimpleNamespace(status="completed")

    monkeypatch.setattr(ais, "prepare", prepare)
    monkeypatch.setattr(verifier, "_run_aisbench", invoke)
    def collect(root, request, config):
        result = ais.ais.read(config)
        if result is None:
            raise ValueError("No native result")
        return result

    monkeypatch.setattr(ais, "collect", collect)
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
    result = execute("accuracy")
    assert result.ok and result.metrics["cleanup_confirmed"] is False
    assert "still running" in str(result.metrics["warnings"])
    monkeypatch.setattr(ais, "cleanup", original)
    assert execute("accuracy").ok
    assert execute("performance").ok
    assert lifecycle.starts == lifecycle.stops == 1 and len(calls) == 2


def test_last_verifier_cleanup_warning_keeps_measurement_and_stops_owned_deployment(deployed, monkeypatch):
    lifecycle, _, calls, _, execute = deployed
    assert execute("accuracy").ok
    monkeypatch.setattr(ais, "cleanup", lambda *_: (_ for _ in ()).throw(ValueError("unconfirmed")))
    result = execute("performance")
    assert result.ok and result.metrics["cleanup_confirmed"] is False
    assert result.metrics["deployment_cleanup"] == "verified"
    assert lifecycle.stops == 1 and calls == ["accuracy", "performance"]


def test_recovery_ignores_display_changes_and_bad_evidence_list(deployed, monkeypatch):
    lifecycle, book, calls, _, execute = deployed
    monkeypatch.setattr(ais, "collect", lambda *_: {"status": "succeeded", "evidence_refs": [{"bad": True}]})
    assert execute("accuracy").ok
    book["delivery_refs"] = ["additional-summary"]
    assert execute("performance").ok
    assert lifecycle.stops == 1 and calls == ["accuracy", "performance"]


def test_no_candidate_does_not_start_service_or_sdk(deployed):
    lifecycle, book, calls, _, execute = deployed
    del book["target"]
    assert execute("accuracy").metrics["status"] == "skipped_no_candidate"
    assert execute("performance").metrics["status"] == "skipped_no_candidate"
    assert lifecycle.starts == lifecycle.stops == 0 and not calls


def _native_request(root, task_id, mode):
    return {"task": {"id": task_id, "eval_mode": mode},
            "nodes": {"control": {"host": "worker", "python": "/bin/python3", "allowed_root": str(root / "a")}},
            "deliverables": {"local_dir": str(root / "delivery")}}


@pytest.mark.parametrize("stage,baseline_stage", [("stable", "stable"), ("total", "total"), ("total", "stable")])
def test_collect_checks_native_completion_hash_and_comparable_baseline(tmp_path, monkeypatch, stage, baseline_stage):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.durable import atomic_json
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.task_summary import summarize

    params = {"steady_state": stage == "stable", "formal_requests": 10, "timeout_seconds": 60}
    request = _native_request(tmp_path, "vp1", "perf")
    request["evaluation"] = {"service": {"service_id": "sid", "model": "m", "endpoint": "http://h:9"},
                             "params": params}
    atomic_write_json(tmp_path / ais.ais.PERF_PATH, {"baseline_protocol": ais.ais.PROTOCOL,
        "metric_stage": baseline_stage, "throughput_median": 80})
    atomic_write_json(tmp_path / "baseline/aisbench/perf/top_input.json", {"evaluation": {"params": {
        **params, "steady_state": baseline_stage == "stable", "timeout_seconds": 120}}})
    runtime = ais.runtime_path(tmp_path, request)
    config = ais._control(tmp_path, request, create=True)
    binding = ais.ais.read(config)["tasks"]["vp1"]
    ref = "results/op/stage-result.json"
    stage_path = runtime / ref
    evidence = stage_path.parent / "benchmark/performance-evidence.json"
    groups = [{"stage": stage, "status": "VERIFIED", "requests": 10, "summary_ref": "outputs/summary.json"}]
    atomic_json(evidence, {"groups": groups})
    atomic_json(evidence.parent / groups[0]["summary_ref"], {"Output Token Throughput": {stage: "100 token/s"}})
    data = {"performance_validity": "VERIFIED", "actual_load": {"planned": params},
            "execution_status": "SUCCEEDED", "evidence_status": "COMPLETE",
            "task_id": "vp1", "operation_id": "op", "service_id": "sid", "case_id": "perf",
            "evaluation_type": "perf", "performance": {"groups": groups}, "performance_evidence": {"path": str(evidence)}}
    atomic_json(stage_path, data)
    checksum = target.sha(stage_path)
    atomic_json(config.parent / ref, {**data, "artifact_ref": ref, "node_root": str(runtime), "sha256": checksum})
    journal = Journal(runtime, "vp1")
    journal.append("command.accepted", "op", 1, "RUNNING", {"kind": "eval",
        "request_id": "eval-1", "request_hash": "a" * 64, "operation_id": "op", "after_seq": 0})
    journal.append("evaluation.completed", "op", 2, "EVALUATED", {"service_id": "sid", "case_id": "perf",
        "result_ref": ref, "result_sha256": checksum, "execution_status": "SUCCEEDED", "performance_validity": "VERIFIED"})
    summary = summarize(binding, "vp1", status={"task_state": "EVALUATED"})
    if stage == "total":
        summary["summary"].pop("operations", None)
    monkeypatch.setattr(ais.aisbench_baseline_result, "_cli", lambda *_: summary)
    metrics = ais.collect(tmp_path, request, config)
    assert metrics["aisbench_operation_id"] == "op"
    assert metrics["throughput_median"] == 100
    if stage == baseline_stage:
        assert metrics["throughput_delta_pct"] == pytest.approx(25)
    else:
        assert "throughput_delta_pct" not in metrics
    atomic_json(stage_path, {**data, "changed": True})
    with pytest.raises(ValueError, match="does not match its native receipt"):
        ais.collect(tmp_path, request, config)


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


def test_dispatch_advances_on_unconfirmed_cleanup(tmp_path):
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
    assert not outcome.stop_reason
    assert not coordinator.store.tasks_by_state("queued")
    assert [row["kind"] for row in coordinator.store.tasks_by_state("failed")] == [verifier.KIND]
    coordinator.dispatcher.registry.register(verifier.KIND, lambda _: succeeded())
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

    async def interrupted(workspace, root, book, invocation, timeout, top, config, prepared):
        calls.append(ais.ais.read(top)["task"]["id"])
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


@pytest.mark.parametrize("behavior", ["active", "cancel_pending", "unverified", "verified", "offline_unverified"])
def test_cleanup_uses_only_native_task_result(tmp_path, monkeypatch, behavior):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.event_journal import Journal

    request = _native_request(tmp_path, "va1", "acc")
    runtime = ais.runtime_path(tmp_path, request)
    config = ais._control(tmp_path, request, create=True)
    atomic_write_json(runtime / ".runtime/launch-identity.json", {
        "task_id": "va1", "node_root": str(runtime), "nonce": "n" * 64,
    })
    atomic_write_json(runtime / ".runtime/process.json", {"pid": 123, "session": 123})
    journal = Journal(runtime, "va1")
    journal.append("command.accepted", "eval", 1, "RUNNING", {"kind": "eval",
        "request_id": "eval-1", "request_hash": "a" * 64, "operation_id": "eval", "after_seq": 0})
    commands = []

    def cli(bound, _, action, *args):
        assert bound == config
        commands.append(action)
        if action == "get-status":
            assert args == ("--task-ref", "va1")
            return {"task_id": "va1", "task_state": "EVALUATED", "task_version": 2,
                    "operation_id": "eval" if behavior == "active" else None,
                    "offline": behavior == "offline_unverified", "runtime": "STOPPED"}
        data = ais.ais.read(config.parent / ("cancel-evaluation.json" if action == "cancel"
                                            else "stop-evaluation-runtime.json"))
        assert data["task_ref"] == "va1"
        if action == "cancel":
            assert data["request_id"] == "post-run-cleanup"
            if behavior != "cancel_pending":
                journal.append("operation.cancelled", "cancel", 3, "CANCELLED", {
                    "cleanup_status": "VERIFIED" if behavior == "verified" else "UNVERIFIED",
                    "evidence_ref": "results/terminal/cancel.json",
                })
            return {}
        assert data["nonce"] == "n" * 64
        return {"runtime_stopped": True}

    monkeypatch.setattr(ais, "_cli", cli)
    if behavior == "verified":
        ais.cleanup(tmp_path, request)
        assert commands == ["get-status", "cancel", "stop-runtime"]
    else:
        with pytest.raises(ValueError, match="still active|not been confirmed|verified cleanup receipt"):
            ais.cleanup(tmp_path, request)
        assert commands == (["get-status", "cancel"] if behavior in {"cancel_pending", "unverified"} else ["get-status"])

@pytest.mark.parametrize("inline", [False, True])
def test_registered_delivery_adapter_isolated_and_replays_joint_candidate(tmp_path, inline):
    import copy

    from domain_agents.common.model_service.plan import from_resolved
    from domain_agents.optix import REPLAY_REF, delivery
    from domain_agents.optix.trial import apply_changes
    from domain_agents.optix.workload import RECOMMENDATION, recommend
    from tuner.executors.final_workload import recommendation_for
    from tuner.domains.registry import builtin_registry
    from tuner.final_compose import compose_final_resolved

    _, proposal_path = _candidate(tmp_path)
    workspace = proposal_path.parent
    brief_path = workspace / "handoff_brief.json"
    result_path = workspace / "result.json"
    recipe_path = tmp_path / "baseline/resolved.json"
    recipe = target.document(tmp_path, "baseline/resolved.json")
    brief = target.document(workspace, "handoff_brief.json")
    spec_path = (workspace if inline else tmp_path) / "bench_spec.json"
    if inline:
        (tmp_path / "bench_spec.json").write_bytes(b"{broken")
    case = {"concurrency": 4, "formal_requests": 32}
    atomic_write_json(spec_path, {"perf": case})
    brief.update(domain="hyperparam", brief_id="joint", objective={"constraints": {}},
                 process={"read_only_paths": [str(recipe_path)], "workspace_dir": str(workspace)},
                 measurement_protocol={"bench_protocol": {"spec_file": {
                     "path": str(spec_path), "sha256": target.sha(spec_path)}}})
    atomic_write_json(brief_path, brief)
    result = target.document(workspace, "result.json")
    result["brief_id"] = brief["brief_id"]
    atomic_write_json(result_path, result)
    baseline = from_resolved(recipe)
    changes = {"model": {"flags": {"max-num-seqs": {"op": "set", "value": 16}}}}
    parameters = {"model": {"max-num-seqs": "value"}}
    candidate = apply_changes(baseline, changes, parameters, brief)
    kind, change = delivery._change(baseline, candidate, brief)
    atomic_write_json(workspace / REPLAY_REF, {"changes": changes, "parameters": parameters, "pd_nodes": None})
    proposal = {
        "id": "optimized", "kind": kind, "priority": 1, "title": "joint candidate", "change": change,
        "rationale": "measured", "evidence_refs": [], "artifacts": [REPLAY_REF],
        "expected_effect": {"metric": "output_tokens_per_second", "delta_pct": 5.0,
                            "confidence": "medium", "conditions": "verified"},
        "internal_validation": {"self_tested": True, "protocol": "AISBench",
                                "observed": {"candidate_concurrency": 8}},
        "reversible": True,
    }
    atomic_write_json(proposal_path, proposal)
    registry = builtin_registry()
    assert registry.delivery_adapter_for("hyperparam", proposal) is delivery
    assert registry.delivery_adapter_for("kernel", proposal) is None
    assert registry.delivery_adapter_for("quant", proposal) is None
    assert registry.delivery_adapter_for("hyperparam", {"artifacts": []}) is None

    frozen = target.freeze(tmp_path, brief_path, result_path)
    assert (workspace / REPLAY_REF).relative_to(tmp_path).as_posix() in frozen["files"]
    resolved, _, _, _, _ = target.load(tmp_path, tmp_path / "verify/work", frozen, 6000)
    assert "--max-num-seqs=16" in resolved["deployment"]["services"][0]["argv"]
    assert resolved["verification_concurrency"] == 8

    winner = {"id": "joint", "concurrency": 8,
              "metrics": {"throughput_median": 100, "latency": {}}}
    atomic_write_json(workspace / RECOMMENDATION,
                      recommend(winner, case, {}, brief, proposal_sha256=target.sha(proposal_path)))
    receipt = registry.result_validator_for("hyperparam")(brief, result, tmp_path)
    accepted = {"hyperparam": {"path": result_path.relative_to(tmp_path).as_posix(), "workload": receipt}}
    final, composition = compose_final_resolved(tmp_path, copy.deepcopy(recipe), accepted=accepted)
    atomic_write_json(tmp_path / "final_bench/composition.json", composition)
    assert recommendation_for(tmp_path)[1]["concurrency"] == 8
    accepted["hyperparam"]["rejected"] = [proposal_path.name]
    _, rejected = compose_final_resolved(tmp_path, copy.deepcopy(recipe), accepted=accepted)
    assert "workload" not in rejected["roles"]["hyperparam"]
    assert composition["roles"]["hyperparam"]["status"] == "applied"
    assert "--max-num-seqs=16" in final["deployment"]["services"][0]["argv"]

    # Description drift cannot discard a replayable launch change.
    from domain_agents.optix import LEGACY_REPLAY_REF
    proposal["artifacts"] = [{"path": " ./" + REPLAY_REF + " "}, LEGACY_REPLAY_REF, "optional-summary-missing.json"]
    change.pop("baseline_flags")
    change.pop("changed_keys")
    proposal.pop("internal_validation")
    atomic_write_json(proposal_path, proposal)
    frozen = target.freeze(tmp_path, brief_path, result_path)
    verified, *_ = target.load(tmp_path, tmp_path / "verify/work", frozen, 6000)
    assert "--max-num-seqs=16" in verified["deployment"]["services"][0]["argv"]
    assert "verification_concurrency" not in verified
    accepted["hyperparam"] = {"path": result_path.relative_to(tmp_path).as_posix()}
    final, composition = compose_final_resolved(tmp_path, copy.deepcopy(recipe), accepted=accepted)
    assert composition["roles"]["hyperparam"]["status"] == "applied"
    assert "--max-num-seqs=16" in final["deployment"]["services"][0]["argv"]

    # A different registered domain must not interpret private OptiX artifacts.
    brief["domain"] = "kernel"
    atomic_write_json(brief_path, brief)
    standard = target.freeze(tmp_path, brief_path, result_path)
    assert (workspace / REPLAY_REF).relative_to(tmp_path).as_posix() not in standard["files"]
