"""PD search integration with real lifecycle state and a fake AISBench boundary."""

import copy
import hashlib
import json
import time
from pathlib import Path

import pytest

from domain_agents.common.model_service.manager import save
from domain_agents.common.model_service.plan import PlanError, validate_plan
from domain_agents.optix.pd_search import PDSearch, candidate_plan, prepare_pd, validate_metrics
from tests.tuner.test_multi_node_deployment import Transport, grant, manager, pd_plan
from tests.tuner.test_optix_benchmark_spec import _input, _make


def setup(tmp_path, monkeypatch, *, golden=False, prepare_context=True):
    plan = pd_plan()
    plan["lease_seconds"] = 3600
    for service in plan["services"][:2]:
        service["argv"] += ["--max-num-seqs", "16", "--max-num-batched-tokens", "4096"]
    plan = validate_plan(plan)
    brief, raw = _make(_input())
    spec = json.loads(raw)
    if golden:
        dataset = tmp_path / "golden.jsonl"
        dataset.write_text('{"question":"hello","answer":"hi"}\n', encoding="utf-8")
        spec["golden"] = {
            "mode": "golden", "dataset": {"path": str(dataset), "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest()},
            "max_out_tokens": 8, "batch": 1, "request_rate": 0, "model_task": "vllm_api_general",
            "temperature": 0, "seed": 0,
        }
    spec_path = tmp_path / "bench_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    brief["measurement_protocol"]["bench_protocol"]["spec_file"] = {
        "path": str(spec_path), "sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest()}
    brief["measurement_protocol"].update(measure_runs=3, warmup_runs=1, golden_check=golden)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text("{}")
    recipe = tmp_path / "resolved.json"
    save(recipe, {"deployment": plan, "serve_command": plan["services"][0]["argv"],
                  "aisbench_args": {"model_path": str(tokenizer)}})
    brief.update({
        "domain": "hyperparam",
        "objective": {"maximize": "throughput_qps", "constraints": {
            "forbidden_changes": ["tp_degree"], "no_regression_axes": [],
            "latency_slo": {"ttft": 150, "tpot": 50}, "golden_pass_required": golden}},
        "baseline_reference": {"launch": {"recipe_ref": str(recipe),
            "multi_node": {"mechanism": plan["mechanism"], "workers": plan["services"]}}, "noise_band_pct": 1},
        "resource_grant": grant(plan),
        "process": {"workspace_dir": str(tmp_path), "read_only_paths": [str(recipe), str(spec_path)]},
    })
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "3600")
    monkeypatch.delenv("TUNER_OPTIX_DEADLINE_EPOCH", raising=False)
    monkeypatch.delenv("TUNER_OPTIX_TTFT_SLO", raising=False)
    monkeypatch.delenv("TUNER_OPTIX_TPOT_SLO", raising=False)
    monkeypatch.setenv("TUNER_OPTIX_MAX_ROUNDS", "2")
    if not prepare_context:
        return brief
    prepare_pd(brief)
    transport = Transport()
    lifecycle = manager(tmp_path / "evidence/model-service", transport)
    benchmark = Bench()
    search = PDSearch(brief, manager=lifecycle, benchmark=benchmark)
    return search, transport, benchmark


class Bench:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.latency = 100
        self.prediction = "hi"
        self.on_perf = lambda: None
        self.metrics_override = {}

    def perf(self, plan, directory, timeout):
        self.calls.append((plan, directory, timeout))
        self.on_perf()
        if self.fail:
            raise ValueError("benchmark failure")
        changed = any("32" in s["argv"] for s in plan["services"][:2])
        return {"output_throughput": 120 if changed else 100,
                "median_ttft_ms": self.latency if changed else 100, "median_tpot_ms": 20,
                "metric_stage": "stable", "stable_confidence_ok": True,
                "stable_sample_count": 20, "failed_requests": 0, **self.metrics_override}

    def golden(self, plan, directory, timeout):
        changed = any("32" in s["argv"] for s in plan["services"][:2])
        return [self.prediction if changed else "hi"]


CANDIDATE = {"services": {"prefill": {"max-num-seqs": 32}, "decode": {"max-num-seqs": 32}}}


def test_pair_measures_whole_graph_and_exports_winning_snapshot(tmp_path, monkeypatch):
    search, transport, bench = setup(tmp_path, monkeypatch, golden=True)
    result = search.trial(CANDIDATE)
    assert result["eligible"] and result["golden_pass"]
    assert result["effect"]["delta_pct"] == pytest.approx(20)
    assert set(result["delta"]) == {"prefill", "decode"}
    assert len(bench.calls) == 8  # warmup + three repeats, for each side
    assert not transport.started
    assert {key for _, action, key, _ in transport.calls if action == "start"} == {"prefill", "decode", "router"}
    assert search.export() == {"proposal": "proposals/optix-best.json", "candidate": "optix-pd-best"}
    proposal = json.loads((tmp_path / "proposals/optix-best.json").read_text(encoding="utf-8"))
    file = proposal["change"]["files"][0]
    assert hashlib.sha256(file["content"].encode()).hexdigest() == file["sha256"]
    winner = json.loads(file["content"])
    assert winner["deployment"] == result["deployment"]
    assert winner["deployment"]["services"][2] == search.context["baseline"]["services"][2]
    assert winner["deployment"]["nodes"] == search.context["baseline"]["nodes"]
    assert winner["serve_command"] == result["deployment"]["services"][0]["argv"]


@pytest.mark.parametrize("candidate", [
    {"services": {"router": {"max-num-seqs": 32}}},
    {"services": {"missing": {"max-num-seqs": 32}}},
    {"services": {"prefill": {"tensor-parallel-size": 2}}},
    {"services": {"prefill": {"port": 8102}}},
    {"services": {"prefill": {"max-num-seqs": True}}},
    {"services": {"prefill": {"max-num-seqs": 0}}},
    {"services": {"prefill": {"max-num-seqs": "32"}}},
    {"services": {}, "env": {"EVIL": "1"}},
])
def test_unsafe_candidates_have_no_remote_side_effects(tmp_path, monkeypatch, candidate):
    search, transport, _ = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        search.trial(candidate)
    assert not transport.calls


def test_forbidden_batching_and_original_plan_are_preserved(tmp_path, monkeypatch):
    search, _, _ = setup(tmp_path, monkeypatch)
    original = copy.deepcopy(search.context["baseline"])
    with pytest.raises(ValueError, match="forbidden"):
        candidate_plan(original, CANDIDATE, {"forbidden_changes": ["max-num-seqs"]})
    assert search.context["baseline"] == original


@pytest.mark.parametrize("failure", ["benchmark", "start", "drift", "expired"])
def test_failures_cleanup_all_attempted_services(tmp_path, monkeypatch, failure):
    search, transport, bench = setup(tmp_path, monkeypatch)
    if failure == "benchmark":
        bench.fail = True
    elif failure == "start":
        transport.fail_start = "decode"
    elif failure == "drift":
        real = search.manager.transport
        changed = [False]
        bench.on_perf = lambda: changed.__setitem__(0, True)

        def drift(node, request):
            result = real(node, request)
            if changed[0] and request["action"] == "health":
                result["start"] = "replacement-process"
            return result

        search.manager.transport = drift
    else:
        search.context["deadline_epoch"] = time.time() - 1
    with pytest.raises(ValueError):
        search.trial(CANDIDATE)
    assert not transport.started
    with pytest.raises(ValueError, match="no measured"):
        search.export()


def test_unknown_cleanup_blocks_next_trial_and_export(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch)
    transport.fail_stop = "decode"
    with pytest.raises(PlanError, match="cleanup"):
        search.trial(CANDIDATE)
    assert search.manager.read()["state"] == "unknown"
    with pytest.raises(ValueError, match="cleanup"):
        search.trial({"services": {"prefill": {"max-num-seqs": 48}}})
    with pytest.raises(ValueError, match="stopped"):
        search.export()


@pytest.mark.parametrize("kind", ["slo", "regression", "golden", "noise"])
def test_constraint_failures_never_deliver_a_winner(tmp_path, monkeypatch, kind):
    search, _, bench = setup(tmp_path, monkeypatch, golden=kind == "golden")
    if kind == "slo":
        bench.latency = 160
    elif kind == "regression":
        search.brief["objective"]["constraints"]["no_regression_axes"] = ["ttft"]
        bench.latency = 110
    elif kind == "golden":
        bench.prediction = "different"
    else:
        search.brief["baseline_reference"]["noise_band_pct"] = 25
    result = search.trial(CANDIDATE)
    assert not result["eligible"] and result["rejection_reasons"]
    with pytest.raises(ValueError, match="no measured"):
        search.export()


@pytest.mark.parametrize("metrics", [
    {"metric_stage": "total"}, {"failed_requests": 1}, {"stable_confidence_ok": False},
    {"stable_sample_count": 2}, {"output_throughput": float("nan")}, {"median_tpot_ms": None},
])
def test_invalid_measurements_are_rejected_and_cleaned(tmp_path, monkeypatch, metrics):
    search, transport, bench = setup(tmp_path, monkeypatch)
    bench.metrics_override = metrics
    with pytest.raises(ValueError):
        search.trial(CANDIDATE)
    assert not transport.started


@pytest.mark.parametrize("tamper", ["deployment", "cleanup", "sample", "identity", "golden"])
def test_export_rejects_changed_measurement_evidence(tmp_path, monkeypatch, tamper):
    search, _, _ = setup(tmp_path, monkeypatch, golden=True)
    search.trial(CANDIDATE)
    path = next(search.directory.glob("trial-*/trial.json"))
    record = json.loads(path.read_text())
    if tamper == "deployment":
        record["deployment"]["services"][0]["argv"].append("--evil")
        save(path, record)
    elif tamper == "cleanup":
        save(path.parent / "candidate/cleanup.json", {"state": "unknown"})
    elif tamper == "sample":
        save(path.parent / "candidate/perf-1/metrics.json", {"output_throughput": 999})
    elif tamper == "identity":
        receipt = path.parent / "candidate/perf-1/deployment-after.json"
        data = json.loads(receipt.read_text())
        data["receipts"]["decode"]["start"] = "other-process"
        save(receipt, data)
    else:
        save(path.parent / "candidate/golden/predictions.json", ["fabricated"])
    with pytest.raises(ValueError):
        search.export()


def test_prepare_cannot_reset_absolute_lease_or_reuse_trials(tmp_path, monkeypatch):
    search, _, _ = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="existing"):
        prepare_pd(search.brief)
    with pytest.raises(ValueError, match="another brief"):
        PDSearch({**search.brief, "extra": True})


def test_duplicate_and_trial_limit_do_not_launch_again(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch)
    search.trial(CANDIDATE)
    count = len(transport.calls)
    with pytest.raises(ValueError, match="already attempted"):
        search.trial(CANDIDATE)
    search.context["max_trials"] = 1
    with pytest.raises(ValueError, match="budget"):
        search.trial({"services": {"prefill": {"max-num-seqs": 48}}})
    assert len(transport.calls) == count


def test_real_benchmark_adapter_maps_router_frozen_workload_and_parses_results(tmp_path, monkeypatch):
    from domain_agents.optix import pd_benchmark

    search, _, _ = setup(tmp_path, monkeypatch, golden=True)
    calls = []
    real_run = pd_benchmark.run

    def fake_backend(argv, directory, timeout, **kwargs):
        calls.append(argv)
        if "parse_aisbench_result.py" in argv[1]:
            return real_run(argv, directory, timeout, **kwargs)
        if "gen_aisbench_cmd.py" not in argv[1]:
            assert "ais-bench-benchmark" in argv[2]
            return
        work = Path(argv[argv.index("--work-dir") + 1])
        if argv[argv.index("--mode") + 1] == "perf":
            folder = work / "fresh/performances/model"
            save(folder / "data.json", {"stable": {"Output Token Throughput": "120 token/s",
                 "Failed Requests": 0, "Benchmark Duration": "60 s"}})
            (folder / "data.csv").write_text(
                "Metric,Average,Median,Max,N\nTTFT,100,100,100,20\nTPOT,20,20,20,20\nE2EL,1000,1000,1000,20\n",
                encoding="utf-8")
        else:
            save(work / "fresh/predictions/model/data.json", [{"prediction": "hi"}])

    monkeypatch.setattr(pd_benchmark, "run", fake_backend)
    adapter = pd_benchmark.AISBench(search.context)
    folder = tmp_path / "actual-perf"
    sample = adapter.perf(search.context["baseline"], folder, 60)
    assert sample["output_throughput"] == 120
    assert sample["stable_confidence_ok"] is True
    assert sample["median_ttft_ms"] == 100
    validate_metrics(sample)
    assert adapter.golden(search.context["baseline"], tmp_path / "actual-golden", 60) == ["hi"]
    command = next(a for a in calls if "gen_aisbench_cmd.py" in a[1])
    assert command[command.index("--host") + 1] == "compute-a"
    assert command[command.index("--port") + 1] == "8200"  # router, not prefill
    assert command[command.index("--batch-size") + 1] == "4"
    assert command[command.index("--num-prompts") + 1] == "48"
    assert command[command.index("--model-path") + 1] == search.context["recipe"]["aisbench_args"]["model_path"]


def test_prepare_production_entry_routes_multi_node_before_single_node_rejection(tmp_path, monkeypatch):
    from domain_agents.optix import prepare
    from tuner.domains.brief import build_domain_brief, lease_from_resolved
    from test_domain_brief_and_verify import _sources

    # Use the real brief builder and schema validator for the production dispatch.
    run = tmp_path / "run"
    resolved = {"deployment": pd_plan(), "serve_command": pd_plan()["services"][0]["argv"],
                "model_path": "/models/model", "served_model_name": "model", "port": 8200,
                "npu_devices": "4", "env": {}, "aisbench_args": {
                    "model_path": str(tmp_path), "perf": {"batch_size": 4, "input_len": 128, "output_len": 32}}}
    brief = build_domain_brief(_sources(run_dir=str(run), slot="hyperparam", resolved=resolved,
                                      grant=lease_from_resolved(resolved, 3600)))
    path = Path(brief["process"]["workspace_dir"]) / "handoff_brief.json"
    save(path, brief)
    sentinel = {"mode": "pd_disaggregated"}
    import domain_agents.optix.pd_search as module

    monkeypatch.setattr(module, "prepare_pd", lambda b: sentinel if b == brief else None)
    assert prepare.prepare(path) == sentinel


def test_collect_cleanup_includes_hyperparam_and_reports_unknown(tmp_path, monkeypatch):
    from tuner.executors.domain import _cleanup_model_services
    from domain_agents.common.model_service import manager as module

    seen = []
    monkeypatch.setattr(module, "cleanup_workspace", lambda p: seen.append(p))
    brief = {"domain": "hyperparam", "process": {"workspace_dir": str(tmp_path)}}
    assert _cleanup_model_services(brief, tmp_path) is None
    assert seen == [tmp_path]

    def fail(_):
        raise PlanError("remote stop unknown")

    monkeypatch.setattr(module, "cleanup_workspace", fail)
    result = _cleanup_model_services(brief, tmp_path)
    assert result.status == "failed"


def test_production_cli_prepare_trial_export_with_real_brief(tmp_path, monkeypatch):
    from domain_agents.optix import pd_benchmark, prepare
    from domain_agents.common.model_service.plan import validate_plan
    from tuner.domains.brief import build_domain_brief, lease_from_resolved
    from tuner.domains.bench_spec import freeze
    from test_domain_brief_and_verify import _sources

    run = tmp_path / "run"
    tokenizer = tmp_path / "model"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text("{}")
    plan = validate_plan(pd_plan())
    plan["lease_seconds"] = 3600
    resolved = {"deployment": plan, "serve_command": plan["services"][0]["argv"],
                "model_path": "/models/model", "served_model_name": "model", "port": 8200,
                "npu_devices": "4", "env": {}, "aisbench_args": {
                    "model_path": str(tokenizer), "perf": {"batch_size": 4, "input_len": 128,
                                                           "output_len": 32, "num_prompts": 48}}}
    save(run / "baseline/resolved.json", resolved)
    freeze(resolved, run, "3.1")
    brief = build_domain_brief(_sources(run_dir=str(run), slot="hyperparam", resolved=resolved,
                                      grant=lease_from_resolved(resolved, 3600), golden_check=False))
    workspace = Path(brief["process"]["workspace_dir"])
    path = workspace / "handoff_brief.json"
    save(path, brief)
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "3600")
    assert prepare.main(["--brief", str(path)]) == 0
    transport = Transport()
    lifecycle = manager(workspace / "evidence/model-service", transport)
    import domain_agents.optix.pd_search as module

    monkeypatch.setattr(module, "DeploymentManager", lambda _: lifecycle)
    monkeypatch.setattr(pd_benchmark, "AISBench", lambda _: Bench())
    candidate = workspace / "candidate.json"
    save(candidate, CANDIDATE)
    assert module.main(["trial", "--brief", str(path), "--candidate", str(candidate)]) == 0
    assert not transport.started
    assert module.main(["export", "--brief", str(path)]) == 0
    assert (workspace / "proposals/optix-best.json").is_file()


@pytest.mark.parametrize("raise_role", [False, True])
def test_sdk_hyperparam_finally_cleans_services(tmp_path, monkeypatch, raise_role):
    from tuner.domains import sdk_entry
    from test_sdk_entry import _brief_payload, _FakeResult
    from domain_agents.common.model_service import manager as service_module

    brief = _brief_payload(tmp_path)
    brief["domain"] = "hyperparam"
    workspace = Path(brief["process"]["workspace_dir"])
    path = workspace / "handoff_brief.json"
    save(path, brief)
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "test")
    seen = []
    monkeypatch.setattr(service_module, "cleanup_workspace", lambda p: seen.append(p))

    def invoke(**kwargs):
        if raise_role:
            raise RuntimeError("role interrupted")
        return _FakeResult(status="failed", data=None)

    monkeypatch.setattr(sdk_entry, "_invoke_role", invoke)
    if raise_role:
        with pytest.raises(RuntimeError, match="interrupted"):
            sdk_entry.main(["--role", "optix", str(path)])
    else:
        assert sdk_entry.main(["--role", "optix", str(path)]) == 1
    assert seen == [workspace]


@pytest.mark.parametrize("missing", ["golden", "tokenizer", "budget", "workload", "topology"])
def test_prepare_missing_inputs_fail_before_service_start(tmp_path, monkeypatch, missing):
    brief = setup(tmp_path, monkeypatch, prepare_context=False)
    if missing == "golden":
        brief["objective"]["constraints"]["golden_pass_required"] = True
    elif missing == "tokenizer":
        recipe_path = Path(brief["baseline_reference"]["launch"]["recipe_ref"])
        recipe = json.loads(recipe_path.read_text())
        recipe["aisbench_args"]["model_path"] = str(tmp_path / "absent")
        save(recipe_path, recipe)
    elif missing == "budget":
        monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "200")
    elif missing == "workload":
        brief["workload"]["conc"] = 999
    else:
        brief["baseline_reference"]["launch"]["multi_node"]["mechanism"] = "distributed"
    with pytest.raises(ValueError):
        prepare_pd(brief)
    assert not (tmp_path / "evidence/model-service/service.json").exists()


def test_container_change_between_baseline_and_candidate_invalidates_pair(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch)
    real_bind = search.manager.bind
    count = [0]

    def bind(value, grant=None):
        plan = real_bind(value, grant)
        count[0] += 1
        if count[0] > 1:
            plan["nodes"][0]["container"]["id"] = "c" * 64
        return plan

    search.manager.bind = bind
    with pytest.raises(ValueError, match="bindings changed"):
        search.trial(CANDIDATE)
    assert not transport.started
    with pytest.raises(ValueError, match="no measured"):
        search.export()


def test_trial_excludes_another_controller_for_entire_pair(tmp_path, monkeypatch):
    search, transport, _ = setup(tmp_path, monkeypatch)
    other = manager(search.manager.directory, Transport())
    with other.exclusive():
        with pytest.raises(PlanError, match="busy"):
            search.trial(CANDIDATE)
    assert not transport.calls
