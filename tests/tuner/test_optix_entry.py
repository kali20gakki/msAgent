"""OptiX entry wiring and safe input inspection."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from domain_agents.optix import entry
from domain_agents.optix.input_inspection import inspect_inputs
from tuner.domains.registry import builtin_registry


def test_registry_and_entry_config(monkeypatch):
    item = builtin_registry().entry_for("hyperparam")
    assert item.invocation == ("{python}", "-m", "domain_agents.optix.entry", "{brief}")
    captured = []
    monkeypatch.delenv("TUNER_DOMAIN_AGENT_CONFIG", raising=False)
    monkeypatch.setattr(entry.sdk_entry, "main", lambda args, **kwargs: captured.extend(args) or 0)
    assert entry.main(["/run/brief.json"]) == 0
    assert captured[0] == "--config"
    assert Path(captured[1]).is_file()
    assert captured[2:] == ["--role", "optix", "/run/brief.json"]


def test_config_override(monkeypatch):
    captured = []
    monkeypatch.setenv("TUNER_DOMAIN_AGENT_CONFIG", "/custom/config.yaml")
    monkeypatch.setattr(entry.sdk_entry, "main", lambda args, **kwargs: captured.extend(args) or 0)
    entry.main(["/run/brief.json"])
    assert captured[1] == "/custom/config.yaml"


def test_role_receives_fixed_deadline_and_tuner_python(monkeypatch):
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "600")
    monkeypatch.setenv("TUNER_OPTIX_DEADLINE_EPOCH", "old")
    monkeypatch.setenv("TUNER_PYTHON", "old-python")
    monkeypatch.setattr(entry.time, "time", lambda: 1000)

    def invoke(args, **kwargs):
        assert kwargs['cooperative_budget'] is True
        assert float(os.environ["TUNER_OPTIX_DEADLINE_EPOCH"]) == 1600
        assert kwargs["hard_deadline_epoch"] == 1600 + entry.HARD_STOP_GRACE_S
        assert os.environ["TUNER_PYTHON"] == sys.executable
        return 0

    monkeypatch.setattr(entry.sdk_entry, "main", invoke)
    assert entry.main(["brief.json"]) == 0
    assert os.environ["TUNER_OPTIX_DEADLINE_EPOCH"] == "old"
    assert os.environ["TUNER_PYTHON"] == "old-python"


def test_inspection_validates_hash_and_workload(tmp_path):
    spec = {"perf": {"input_tokens": 128, "output_tokens": 32, "concurrency": 4}}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    brief = {
        "domain": "kernel",
        "identity": {"model": {"name": "example"}},
        "objective": {},
        "workload": {"isl": 128, "osl": 32, "conc": 4},
        "measurement_protocol": {
            "bench_protocol": {"spec_file": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
        },
    }
    result = inspect_inputs(brief, path)
    assert result["benchmark_sha256_verified"] and not result["ready"]
    assert any("hyperparam" in message for message in result["missing"])
    brief["workload"]["conc"] = 8
    with pytest.raises(ValueError, match="benchmark mismatch"):
        inspect_inputs(brief, path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        inspect_inputs(brief, path)
