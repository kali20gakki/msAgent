import json

from domain_agents.optix import prepare as mod


def test_single_service_prepares_facts_without_pinning_search_space(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    recipe = tmp_path / "resolved.json"
    options = {"search_trials": 6, "allow_concurrency_search": False, "forbidden_changes": []}
    recipe.write_text(json.dumps({"optix": options}), encoding="utf-8")
    spec = tmp_path / "bench_spec.json"
    spec.write_text(
        json.dumps({"perf": {"input_tokens": 128, "output_tokens": 32, "concurrency": 2, "formal_requests": 48}}),
        encoding="utf-8",
    )
    argv = [
        "vllm",
        "serve",
        "/model",
        "--host",
        "127.0.0.1",
        "--port",
        "18004",
        "--tensor-parallel-size",
        "2",
        "--max-num-batched-tokens",
        "4096",
        "--max-num-seqs",
        "8",
    ]
    brief = {
        "domain": "hyperparam",
        "process": {"workspace_dir": str(workspace), "read_only_paths": [str(spec), str(recipe)]},
        "resource_grant": {"nodes": [{"host": "local", "cards": [8, 9]}], "service_ports": {"local": [18004]}},
        "baseline_reference": {"launch": {"argv": argv, "env": {}, "recipe_ref": str(recipe)}},
        "identity": {"model": {"path": "/model", "name": "model"}},
        "measurement_protocol": {"bench_protocol": {"spec_file": {"path": str(spec)}}},
        "objective": {"constraints": {"forbidden_changes": [], "no_regression_axes": ["ttft"]}},
    }
    path = workspace / "handoff_brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    monkeypatch.setattr(mod, "validate_domain_brief", lambda *a, **k: [])
    benchmark_calls = []

    def install(*args, **kwargs):
        benchmark_calls.append(kwargs)
        return {"models": "frozen"}

    monkeypatch.setattr(mod, "install_named_configs", install)
    result = mod.prepare(path)
    assert result["mode"] == "optix_agent_single_inputs"
    assert result["baseline_flags"]["tensor-parallel-size"] == "2"
    assert result["optix"] == options
    assert result["constraints"]["no_regression_axes"] == ["ttft"]
    assert not (workspace / "optix-config.toml").exists()
    assert benchmark_calls == [{"allow_concurrency": False}]
    options["allow_concurrency_search"] = True
    recipe.write_text(json.dumps({"optix": options}), encoding="utf-8")
    assert mod.prepare(path)["optix"]["allow_concurrency_search"] is True
    assert benchmark_calls[-1] == {"allow_concurrency": True}
