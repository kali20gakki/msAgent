import hashlib
import json

import pytest
from domain_agents.optix.benchmark_spec import perf_args


def _input():
    perf = {
        "mode": "perf",
        "input_tokens": 128,
        "output_tokens": 32,
        "shared_prefix_ratio": 0.0,
        "concurrency": 4,
        "formal_requests": 48,
        "request_rate": 0.0,
        "num_warmups": None,
        "steady_state": True,
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
        "reset_cache": False,
    }
    return perf


def _make(perf):
    raw = json.dumps({"schema_version": "1.0", "tool": "aisbench", "tool_version": "3.1", "perf": perf}).encode()
    brief = {
        "workload": {"isl": 128, "osl": 32, "conc": 4},
        "measurement_protocol": {
            "bench_protocol": {
                "tool": "aisbench",
                "tool_version": "3.1",
                "spec_file": {"sha256": hashlib.sha256(raw).hexdigest()},
            }
        },
    }
    return brief, raw


def test_frozen_values_map_to_generator_arguments():
    b, raw = _make(_input())
    args = perf_args(b, raw)
    assert args == [
        "--input-len",
        "128",
        "--output-len",
        "32",
        "--batch-size",
        "4",
        "--num-prompts",
        "48",
        "--request-rate",
        "0.0",
        "--temperature",
        "0.0",
        "--seed",
        "0",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"shared_prefix_ratio": 0.5},
        {"reset_cache": True},
        {"steady_state": False},
        {"new_field": 1},
        {"timeout_seconds": 60},
    ],
)
def test_unsupported_semantics_are_rejected(change):
    p = _input()
    p.update(change)
    with pytest.raises(ValueError):
        perf_args(*_make(p))


def test_hash_and_workload_mismatch_are_rejected():
    b, raw = _make(_input())
    with pytest.raises(ValueError, match="sha256"):
        perf_args(b, raw + b" ")
    b["workload"]["conc"] = 8
    with pytest.raises(ValueError, match="mismatched"):
        perf_args(b, raw)


def test_named_configs_preserve_frozen_values_and_model():
    from domain_agents.optix.benchmark_spec import render_named_configs

    b, raw = _make(_input())
    b["identity"] = {"model": {"name": "qwen", "path": "/models/qwen"}}
    b["baseline_reference"] = {"effective_config": {"serving_flags": {"host": "127.0.0.1", "port": 8004}}}
    cfg = render_named_configs(b, raw)
    assert "batch_size = 4," in cfg["model"]
    assert "request_rate = 0.0," in cfg["model"]
    assert "temperature=0.0, seed=0, ignore_eos=True" in cfg["model"]
    assert '"RequestCount": 48' in cfg["dataset"]
    assert '"MinValue": 128, "MaxValue": 128' in cfg["dataset"]
    assert '"MinValue": 32, "MaxValue": 32' in cfg["dataset"]


def test_install_configs_idempotent_and_collision_safe(tmp_path):
    from domain_agents.optix.benchmark_spec import install_named_configs

    for name in ("models", "datasets"):
        (tmp_path / name).mkdir()
    b, raw = _make(_input())
    b["identity"] = {"model": {"name": "qwen", "path": "/models/qwen"}}
    b["baseline_reference"] = {"effective_config": {"serving_flags": {"host": "127.0.0.1", "port": 8004}}}
    result = install_named_configs(b, raw, tmp_path)
    assert "--summarizer stable_stage --num-prompts 48" in result["others"]
    assert install_named_configs(b, raw, tmp_path) == result
    (tmp_path / "models" / (result["models"] + ".py")).write_text("changed")
    with pytest.raises(ValueError, match="existing config differs"):
        install_named_configs(b, raw, tmp_path)


def test_cli_checks_read_authorization_before_writing(tmp_path, capsys):
    from domain_agents.optix.benchmark_spec import main

    b, raw = _make(_input())
    spec = tmp_path / "spec.json"
    spec.write_bytes(raw)
    b["domain"] = "hyperparam"
    b["identity"] = {"model": {"name": "qwen", "path": "/models/qwen"}}
    b["baseline_reference"] = {"effective_config": {"serving_flags": {"host": "127.0.0.1", "port": 8004}}}
    b["measurement_protocol"]["bench_protocol"]["spec_file"]["path"] = str(spec)
    b["process"] = {"read_only_paths": []}
    brief = tmp_path / "brief.json"
    brief.write_text(json.dumps(b), encoding="utf8")
    for name in ("models", "datasets"):
        (tmp_path / name).mkdir()
    assert main(["--brief", str(brief), "--config-root", str(tmp_path)]) == 2
    assert not list((tmp_path / "models").iterdir())
    b["process"]["read_only_paths"] = [str(spec)]
    brief.write_text(json.dumps(b), encoding="utf8")
    assert main(["--brief", str(brief), "--config-root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["frozen_concurrency"] == 4
