import json

import pytest

from domain_agents.optix import pd_inputs as pd_benchmark_config
from tests.tuner.test_optix_benchmark_spec import _input, _make


def test_pd_uses_frozen_workload_and_proxy_endpoint(tmp_path, monkeypatch):
    brief, raw = _make(_input())
    spec = tmp_path / "bench.json"
    spec.write_bytes(raw)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    recipe = tmp_path / "resolved.json"
    recipe.write_text(json.dumps({"aisbench_args": {"model_path": str(tokenizer)}}), encoding="utf-8")
    brief["identity"] = {"model": {"name": "model", "path": "/remote/model"}}
    brief["process"] = {"workspace_dir": str(tmp_path), "read_only_paths": [str(spec), str(recipe)]}
    brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"] = str(spec)
    brief["baseline_reference"] = {"launch": {"recipe_ref": str(recipe)}, "effective_config": {"serving_flags": {}}}
    monkeypatch.setattr(
        pd_benchmark_config,
        "load_pd_baseline",
        lambda _: {"endpoint": {"host": "router-host", "port": 8200, "model": "served-model"}},
    )
    result = pd_benchmark_config.prepare_benchmark(brief)
    folder = tmp_path / "optix-pd-aisbench"
    model = (folder / "models" / (result["models"] + ".py")).read_text(encoding="utf-8")
    dataset = (folder / "datasets" / (result["models"] + ".py")).read_text(encoding="utf-8")
    assert "host_ip='router-host', host_port=8200" in model
    assert '"RequestCount": 48' in dataset
    assert '"MinValue": 128, "MaxValue": 128' in dataset
    assert '"MinValue": 32, "MaxValue": 32' in dataset
    assert brief["identity"]["model"]["path"] == "/remote/model"
    spec.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="sha256"):
        pd_benchmark_config.prepare_benchmark(brief)
