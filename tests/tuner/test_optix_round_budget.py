import json

import pytest

from domain_agents.optix.trial import search_trial_limit


@pytest.mark.parametrize(("options", "expected"), [
    ({}, 20),
    ({"search_trials": None}, 20),
    ({"search_trials": 6}, 6),
])
def test_search_budget_reads_frozen_recipe(tmp_path, options, expected):
    recipe = tmp_path / "resolved.json"
    recipe.write_text(json.dumps({"optix": options}), encoding="utf-8")
    brief = {
        "process": {"read_only_paths": [str(recipe)]},
        "baseline_reference": {"launch": {"recipe_ref": str(recipe)}},
    }
    assert search_trial_limit(brief) == expected

def test_search_requires_configured_attempts_unless_deadline_passed():
    from domain_agents.optix.trial import Tuning

    tuning = object.__new__(Tuning)
    tuning.limit = 15
    with pytest.raises(ValueError, match="5/15"):
        tuning._require_search_finished(5, False)
    tuning._require_search_finished(15, False)
    tuning._require_search_finished(5, True)


@pytest.mark.parametrize("phase", ["baseline", "search", "verify_baseline", "verify_winner"])
def test_trial_delegates_each_phase_to_aisbench(tmp_path, monkeypatch, phase):
    from domain_agents.optix import trial, aisbench

    folder = tmp_path / "trials" / phase
    folder.mkdir(parents=True)
    tuning = object.__new__(trial.Tuning)
    tuning.workspace = tuning.run_root = tmp_path
    tuning.brief = {"process": {}}
    tuning.baseline = {"mechanism": "single"}
    tuning.grant = {}
    tuning.limit = 1
    tuning.inputs = {"parameters": {}}
    tuning.settings = {"metrics_enabled": False, "allow_concurrency_search": True}
    tuning.latency_limits = {}
    tuning.plan = {"cases": [{"case_id": "perf", "concurrency": 16, "formal_requests": 80}]}
    rows = [{"id": "base", "phase": "baseline", "status": "measured", "started": True, "digest": "baseline"}]
    if phase.startswith("verify"):
        rows.append({"id": "winner", "phase": "search", "status": "measured", "started": True,
                     "cleanup": "stopped", "changes": {}, "concurrency": 20})
    candidate = {"phase": phase, "changes": {}, "source_id": "winner"}
    if phase == "search":
        candidate["concurrency"] = 20
    calls = []
    def dispatch(owner, deployment, target, case):
        assert owner is tuning and deployment == tuning.baseline and target == folder
        calls.append(case["concurrency"])
        return {"prompt": "delegate", "dispatch_sha256": "test"}
    monkeypatch.setattr(trial, "apply_changes", lambda *_: tuning.baseline)
    monkeypatch.setattr(trial, "normalize_external_plan", lambda plan: (plan, []))
    monkeypatch.setattr(trial, "cleanup_workspace", lambda *_: None)
    monkeypatch.setattr(aisbench, "dispatch_trial", dispatch)
    record = {}
    tuning._dispatch(candidate, rows, folder, record)
    assert record["status"] == "dispatched" and record["cleanup"] == "unconfirmed"
    assert calls == [20 if phase in {"search", "verify_winner"} else 16]


def test_joint_summary_does_not_select_mismatched_verification(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from domain_agents.optix.trial import Tuning

    tuning = object.__new__(Tuning)
    tuning.brief = {"process": {}}
    tuning.baseline = {"mechanism": "single"}
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    tuning.workspace = tuning.run_root = tmp_path
    monkeypatch.setattr("domain_agents.optix.trial.cleanup_workspace", lambda *_: None)
    tuning.binding = "bound"
    tuning.limit = 2
    tuning.output = tmp_path
    changes = {"model": {"flags": {"max-num-batched-tokens": {"op": "set", "value": 8192}}}}

    def row(identity, phase, concurrency, throughput, edits, **extra):
        return {"id": identity, "phase": phase, "concurrency": concurrency, "changes": edits,
                "started": True, "binding": "bound", "status": "measured", "cleanup": "stopped",
                "meets_slo": True, "metrics": {"throughput_median": throughput, "latency": {}}, **extra}

    tuning.rows = lambda: [
        row("joint", "search", 20, 739, changes),
        row("other", "search", 22, 750, changes),
        row("base-repeat", "verify_baseline", 16, 638, {}, meets_slo=False),
        row("joint-repeat", "verify_winner", 20, 739, changes, source_id="joint"),
        row("mismatch-repeat", "verify_winner", 16, 999, changes, source_id="other"),
    ]
    summary = tuning.summarize("search target reached", for_delivery=True)
    assert summary["status"] == "improved"
    assert summary["baseline"]["id"] == "base-repeat"
    assert summary["candidate"]["id"] == "joint-repeat"
    assert summary["candidate"]["changes"] == changes
    assert summary["candidate"]["concurrency"] == 20


def test_final_workload_requires_applied_joint_proposal(tmp_path):
    from hashlib import sha256
    from domain_agents.optix.workload import recommend, validate_delivery
    from tuner.executors.final_workload import recommendation_for

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return sha256(path.read_bytes()).hexdigest()

    root = tmp_path
    workspace = root / "domains/hyperparam/c0-r1"
    case = {"concurrency": 16, "formal_requests": 960}
    digest = write(root / "bench_spec.json", {"perf": case})
    brief = {"brief_id": "brief", "process": {"workspace_dir": str(workspace)}, "measurement_protocol": {
        "bench_protocol": {"spec_file": {"sha256": digest}}}}
    write(workspace / "handoff_brief.json", brief)
    proposal = {"internal_validation": {"observed": {"candidate_concurrency": 20}}}
    proposal_hash = write(workspace / "proposals/optix-best.json", proposal)
    result_path = workspace / "result.json"
    result = {"brief_id": "brief", "status": "completed", "proposals": ["proposals/optix-best.json"]}
    write(result_path, result)
    winner = {"id": "joint-repeat", "concurrency": 20,
              "metrics": {"throughput_median": 739, "latency": {"tpot_median_ms": 20.4}}}
    write(workspace / "workload-recommendation.json",
          recommend(winner, case, {"tpot": 21}, brief, proposal_sha256=proposal_hash))
    assert recommendation_for(root) is None
    receipt = validate_delivery(brief, result, root)
    recommendation_path = workspace / "workload-recommendation.json"
    recommendation_text = recommendation_path.read_text(encoding="utf-8")
    recommendation_path.unlink()
    with pytest.raises(ValueError, match="changed candidate concurrency"):
        validate_delivery(brief, result, root)
    proposal["internal_validation"]["observed"] = {"candidate_concurrency": 16}
    write(workspace / "proposals/optix-best.json", proposal)
    assert validate_delivery(brief, result, root) is None
    proposal["internal_validation"]["observed"] = "+5%"
    changed_hash = write(workspace / "proposals/optix-best.json", proposal)
    # Scalar observations are permitted for service-only proposals, but not joint workload delivery.
    assert validate_delivery(brief, result, root) is None
    recommendation = json.loads(recommendation_text)
    recommendation["proposal_sha256"] = changed_hash
    write(recommendation_path, recommendation)
    with pytest.raises(ValueError, match="does not match the service proposal"):
        validate_delivery(brief, result, root)
    write(root / "final_bench/composition.json", {"roles": {"hyperparam": {
        "status": "applied", "result": result_path.relative_to(root).as_posix()}}})
    assert recommendation_for(root) is None
    write(root / "final_bench/composition.json", {"roles": {"hyperparam": {
        "status": "applied", "result": result_path.relative_to(root).as_posix(), "workload": receipt}}})
    assert recommendation_for(root)[1]["concurrency"] == 20

def test_concurrency_only_delivery_is_valid_negative_result_and_reaches_final_bench(tmp_path):
    from hashlib import sha256
    from pathlib import Path
    from types import SimpleNamespace

    from domain_agents.optix.delivery import export
    from domain_agents.optix.workload import validate_delivery
    from tests.tuner.test_domain_brief_and_verify import _sources, _result_from_brief
    from tuner.domains.brief import build_domain_brief
    from tuner.domains.result import validate_domain_result
    from tuner.executors.final_workload import recommendation_for
    from tuner.final_compose import compose_final_resolved

    root = tmp_path
    case = {"concurrency": 16, "formal_requests": 960}
    brief = build_domain_brief(_sources(run_dir=root, slot="hyperparam"))
    bench = root / "bench_spec.json"
    bench.write_text(json.dumps({"perf": case}), encoding="utf-8")
    brief["measurement_protocol"]["bench_protocol"]["spec_file"] = {
        "sha256": sha256(bench.read_bytes()).hexdigest()}
    brief["objective"]["constraints"] = {"latency_slo": {"tpot": 21}}
    brief["baseline_reference"]["noise_band_pct"] = 2
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "handoff_brief.json").write_text(json.dumps(brief), encoding="utf-8")
    winner = {"id": "verify-win", "concurrency": 20, "changes": {},
              "metrics": {"throughput_median": 739, "latency": {"tpot_median_ms": 20.4}}}
    baseline = {"concurrency": 16, "metrics": {"throughput_median": 638, "latency": {}}}
    tuning = SimpleNamespace(workspace=workspace, case=case, brief=brief, latency_limits={"tpot": 21},
                             summarize=lambda *_args, **_kwargs: {
                                 "status": "improved", "candidate": winner, "baseline": baseline})
    delivery = export(tuning, "search target reached")
    assert delivery["status"] == "exhausted"
    assert delivery["proposals"] == []
    assert delivery["workload_selected"] is True
    assert delivery["proposal"] is None

    result = _result_from_brief(brief, status=delivery["status"])
    result.update(proposals=delivery["proposals"], status_detail=delivery["status_detail"])
    result["claimed_summary"].update(best_proposal_id=None, claimed_e2e_delta_pct=None)
    assert validate_domain_result(result, path="result.json") == []
    result_path = workspace / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    assert recommendation_for(root) is None
    assert validate_delivery(brief, {**result, "status": "failed"}, root) is None
    from tuner.domains.registry import builtin_registry

    receipt = builtin_registry().result_validator_for("hyperparam")(brief, result, root)
    _, composition = compose_final_resolved(
        root.resolve(), {"serve_command": ["vllm", "serve", "model"]},
        accepted={"hyperparam": {"workload_result": result_path.relative_to(root).as_posix(),
                                 "workload": receipt}},
    )
    composition_path = root / "final_bench/composition.json"
    composition_path.parent.mkdir()
    composition_path.write_text(json.dumps(composition), encoding="utf-8")
    assert composition["roles"]["hyperparam"]["status"] == "skipped"
    assert recommendation_for(root.resolve())[1]["concurrency"] == 20

    winner["metrics"]["throughput_median"] = 639
    rejected = export(tuning, "search target reached")
    assert rejected["status"] == "exhausted"
    assert rejected["proposals"] == []
    assert rejected["workload_selected"] is False
    assert validate_delivery(brief, result, root) is None
    # The prior accepted composition remains frozen even after the domain reruns.
    assert recommendation_for(root.resolve())[1]["concurrency"] == 20


def test_final_workload_resume_uses_frozen_load(tmp_path):
    from tuner.executors.final_workload import performance_spec_for

    (tmp_path / "bench_spec.json").write_text(json.dumps({"perf": {"concurrency": 16, "formal_requests": 80}}))
    top = tmp_path / "final_bench/aisbench/perf/top_input.json"
    top.parent.mkdir(parents=True)
    top.write_text(json.dumps({"evaluation": {"params": {"concurrency": 20, "formal_requests": 80}}}))
    # Even an unreadable or changed recommendation cannot change a dispatched workload.
    (tmp_path / "final_bench/composition.json").write_text("invalid JSON")
    assert performance_spec_for(tmp_path) == (None, {"concurrency": 20, "formal_requests": 80})


@pytest.mark.parametrize("reverse", [False, True])
def test_summary_does_not_use_partial_latency_repeats(reverse):
    from domain_agents.optix.trial import _summarize_side

    rows = [
        {"id": "one", "metrics": {"throughput_median": 100, "latency": {"ttft_median_ms": 25, "tpot_median_ms": 10}}},
        {"id": "two", "metrics": {"throughput_median": 120, "latency": {"tpot_median_ms": 14}}},
    ]
    if reverse:
        rows.reverse()
    summary = _summarize_side(rows)
    assert summary["metrics"]["throughput_median"] == 110
    assert summary["metrics"]["latency"] == {"tpot_median_ms": 12}


def test_trial_cleanup_failure_keeps_measurement_ineligible(tmp_path, monkeypatch):
    from domain_agents.optix import aisbench, trial

    tuning = object.__new__(trial.Tuning)
    tuning.workspace = tuning.run_root = tmp_path
    tuning.baseline = {"mechanism": "single"}
    tuning.brief = {"process": {}}
    tuning.inputs = {"parameters": {}}
    tuning.limit = 1
    tuning.grant = {}
    tuning.settings = {"metrics_enabled": False}
    tuning.latency_limits = {}
    tuning.plan = {"cases": [{"concurrency": 16}]}
    monkeypatch.setattr(trial, "apply_changes", lambda *_: tuning.baseline)
    monkeypatch.setattr(trial, "normalize_external_plan", lambda plan: (plan, []))
    from contextlib import nullcontext
    from types import SimpleNamespace
    tuning.output = tmp_path
    tuning.binding = "bound"
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    folder = tmp_path / "baseline"
    folder.mkdir()
    trial.save(folder / "trial.json", {"binding": "bound", "status": "dispatched"})
    monkeypatch.setattr(aisbench, "collect_trial", lambda *_: ("owned", {"latency": {}, "throughput_median": 100}, []))
    def fail_cleanup(*_):
        raise ValueError("release unconfirmed")
    monkeypatch.setattr(trial, "cleanup_workspace", fail_cleanup)
    with pytest.raises(ValueError, match="release unconfirmed"):
        tuning.collect("baseline")
    assert trial.read(folder / "trial.json")["cleanup"] == "unconfirmed"



@pytest.mark.parametrize("mechanism,repeats", [("single", 1), ("pd_disaggregated", 2)])
def test_tuning_closed_loop_with_aisbench_trials(tmp_path, monkeypatch, mechanism, repeats):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from domain_agents.optix import aisbench, trial

    tuning = object.__new__(trial.Tuning)
    tuning.workspace = tuning.run_root = tmp_path
    tuning.output = tmp_path / "trials"
    tuning.binding = "bound"
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    tuning.baseline = {"mechanism": mechanism}
    tuning.brief = {"process": {}}
    tuning.inputs = {"parameters": {}, "pd_nodes": {}}
    tuning.limit = 1
    tuning.grant = {}
    tuning.settings = {"metrics_enabled": False, "allow_concurrency_search": True}
    tuning.latency_limits = {}
    tuning.plan = {"cases": [{"concurrency": 16, "formal_requests": 80}]}
    monkeypatch.setattr(trial, "apply_changes", lambda base, edits, *_: {**base, "edits": edits})
    monkeypatch.setattr(trial, "pd_execution_plan", lambda deployment, *_: deployment)
    monkeypatch.setattr(trial, "normalize_external_plan", lambda plan: (plan, []))
    monkeypatch.setattr(trial, "cleanup_workspace", lambda *_: None)
    calls = []
    def dispatch(owner, deployment, folder, case):
        calls.append((folder.name, case["concurrency"]))
        return {"prompt": "delegate", "dispatch_sha256": "test"}
    def collect(owner, folder, record):
        throughput = 120 if trial.read(folder / "deployment.json")["edits"] else 100
        return folder.name, {"throughput_median": throughput, "latency": {}}, []
    monkeypatch.setattr(aisbench, "dispatch_trial", dispatch)
    monkeypatch.setattr(aisbench, "collect_trial", collect)
    def measure(candidate):
        tuning.dispatch(candidate)
        return tuning.collect(candidate["id"])
    changes = {"model": {"flags": {"max-num-seqs": {"op": "set", "value": 32}}}}
    assert measure({"id": "base", "phase": "baseline", "changes": {}})["cleanup"] == "stopped"
    assert measure({"id": "winner", "phase": "search", "changes": changes,
                           "concurrency": 20, "reason": "test", "method_cards": ["method.md"]})["cleanup"] == "stopped"
    for i in range(repeats):
        measure({"id": f"base-{i}", "phase": "verify_baseline", "changes": {}})
        measure({"id": f"winner-{i}", "phase": "verify_winner", "changes": changes, "source_id": "winner"})
    summary = tuning.summarize("search target reached", for_delivery=True)
    assert summary["status"] == "improved"
    assert summary["candidate"]["concurrency"] == 20
    assert summary["output_token_gain_pct"] == pytest.approx(20)
    assert len(calls) == 2 + 2 * repeats
    assert all(row["cleanup"] == "stopped" for row in tuning.rows())


def test_dispatched_trial_must_be_collected_or_aborted(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from domain_agents.optix import trial

    tuning = object.__new__(trial.Tuning)
    tuning.workspace = tuning.run_root = tmp_path
    tuning.output = tmp_path / "trials"
    tuning.binding = "bound"
    tuning.inputs = {}
    tuning.trial_lock = SimpleNamespace(exclusive=nullcontext)
    folder = tuning.output / "pending"
    folder.mkdir(parents=True)
    trial.save(folder / "trial.json", {"id": "pending", "binding": "bound", "status": "dispatched",
                                      "phase": "baseline", "started": True, "cleanup": "unconfirmed"})
    monkeypatch.setattr(tuning, "_cleanup", lambda: None)
    with pytest.raises(ValueError, match="outstanding trial"):
        tuning.dispatch({"id": "another", "phase": "baseline", "changes": {}})
    with pytest.raises(ValueError, match="outstanding trial"):
        tuning.summarize("done")
    result = tuning.collect("pending", abort=True)
    assert result["status"] == "failed" and result["cleanup"] == "stopped"
