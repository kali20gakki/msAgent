"""OptiX entry wiring and safe input inspection."""

import os
import sys
from pathlib import Path

import pytest
from domain_agents.optix import entry, prepare, trial
from tuner.domains.registry import builtin_registry


@pytest.fixture(autouse=True)
def prepared_inputs(monkeypatch):
    monkeypatch.setenv("TUNER_OPTIX_PARAMETERS", "parameters.json")
    monkeypatch.setattr(prepare, "missing_environment", lambda: [])
    monkeypatch.setattr(prepare, "prepare", lambda *_: None)
    monkeypatch.setattr(trial, "read", lambda *_: {})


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


def test_role_does_not_infer_deadline_and_receives_tuner_python(monkeypatch):
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "600")
    monkeypatch.setenv("TUNER_OPTIX_DEADLINE_EPOCH", "old")
    monkeypatch.setenv("TUNER_PYTHON", "old-python")

    def invoke(args, **kwargs):
        assert kwargs['cooperative_budget'] is True
        assert os.environ["TUNER_OPTIX_DEADLINE_EPOCH"] == "old"
        assert os.environ["TUNER_PYTHON"] == sys.executable
        return 0

    monkeypatch.setattr(entry.sdk_entry, "main", invoke)
    assert entry.main(["brief.json"]) == 0
    assert os.environ["TUNER_OPTIX_DEADLINE_EPOCH"] == "old"
    assert os.environ["TUNER_PYTHON"] == "old-python"
