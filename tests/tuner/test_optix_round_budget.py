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


def test_trial_passes_fresh_directory_to_aisbench(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import evaluate
    from domain_agents.optix import trial

    folder = tmp_path / "trials" / "base"
    folder.mkdir(parents=True)
    (folder / "candidate.json").write_text("{}", encoding="utf-8")
    tuning = object.__new__(trial.Tuning)
    tuning.brief = {"process": {}}
    tuning.baseline = {"mechanism": "single"}
    tuning.grant = {}
    tuning.inputs = {"parameters": {}}
    tuning.latency_limits = {}
    tuning.plan = {"unresolved": [], "test_binding": "tester", "service": {"model": "model"},
                   "cases": [{"case_id": "perf", "concurrency": 16, "dataset_id": "synthetic"}]}
    tuning.tester = {"host": "local", "model_path": str(tmp_path), "datasets": {}, "aisbench": "ais_bench"}
    tuning.bindings = {"testers": {"tester": tuning.tester}}
    tuning.manager = SimpleNamespace(start=lambda *_args, **_kwargs: {"state": "ready", "session_id": "s"},
                                     stop=lambda: {"state": "stopped"})
    monkeypatch.setattr(trial, "apply_changes", lambda *_: tuning.baseline)
    monkeypatch.setattr(trial, "normalize_external_plan", lambda plan: (plan, []))
    monkeypatch.setattr(evaluate, "normalize_external_plan", trial.normalize_external_plan)
    monkeypatch.setattr(evaluate, "validate_eval_bindings", lambda *_: None)
    monkeypatch.setattr(evaluate.aisbench_cli, "write_config", lambda *args, **kwargs: "config")
    monkeypatch.setattr(evaluate.aisbench_cli, "commands", lambda *_: [("perf", [])])

    def execute(plan, bindings, case_id, target, *_args, **_kwargs):
        evaluate.prepare_case(plan, bindings, case_id, target, check_files=False)
        (target / "result.json").write_text("{}", encoding="utf-8")
        return {"performance_validity": "VERIFIED"}

    def perf(_result, path, _case):
        assert path == folder / "benchmark" / "result.json"
        assert path.is_file()
        return {"latency": {}}, [path]

    monkeypatch.setattr(trial, "execute_external_case", execute)
    monkeypatch.setattr(trial, "_perf", perf)
    record = {}
    tuning._measure({"phase": "baseline", "changes": {}}, [], folder, record)
    assert record["status"] == "measured"
    assert record["cleanup"] == "stopped"
    assert record["evidence"] == [str(folder / "benchmark" / "result.json")]
