"""Soft trust_remote_code resolution shared by AISBench and its callers."""

import json

from domain_agents.common.model_service.trust_remote import (
    normalize_trust_remote_code,
    probe_trust_remote_code,
    resolve_trust_remote_code,
    serve_commands_from_resolved,
)


def test_explicit_values_win():
    assert normalize_trust_remote_code(True) is True
    assert normalize_trust_remote_code("true") is True
    assert normalize_trust_remote_code("0") is False
    assert normalize_trust_remote_code(None) is None
    result = resolve_trust_remote_code(False, model_path="/nonexistent", serve_command=["--trust-remote-code"])
    assert result["trust_remote_code"] is False
    assert result["source"] == "explicit"


def test_service_flag_supplies_auto_value(tmp_path):
    result = resolve_trust_remote_code("auto", model_path=str(tmp_path),
                                       serve_command=["vllm", "serve", "--trust-remote-code"])
    assert result["trust_remote_code"] is True
    assert result["source"] == "serve_args"


def test_tokenizer_auto_map_supplies_auto_value(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_chatglm.ChatGLM4Tokenizer", None]}}),
        encoding="utf-8",
    )
    assert probe_trust_remote_code(tmp_path) is True
    result = resolve_trust_remote_code("auto", model_path=str(tmp_path))
    assert result["trust_remote_code"] is True
    assert result["source"] == "tokenizer_auto_map"


def test_missing_or_broken_metadata_falls_back_without_raising(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{", encoding="utf-8")
    assert probe_trust_remote_code(tmp_path) is None
    result = resolve_trust_remote_code("auto", model_path=str(tmp_path))
    assert result["trust_remote_code"] is False
    assert result["warnings"] == []
    unknown = resolve_trust_remote_code("maybe", model_path=str(tmp_path))
    assert unknown["trust_remote_code"] is False
    assert unknown["warnings"]


def test_resolved_deployment_commands_are_checked():
    resolved = {
        "deployment": {"services": [
            {"argv": ["vllm", "serve", "/models/x"]},
            {"argv": ["vllm", "serve", "/models/x", "--trust-remote-code"]},
        ]},
    }
    assert resolve_trust_remote_code(
        "auto", model_path="/nonexistent", serve_command=serve_commands_from_resolved(resolved)
    )["trust_remote_code"] is True
