"""FINAL_BENCH 交付栈合成测试。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tuner.final_compose import (
    FinalComposeError,
    _flags_from_command,
    compose_final_resolved,
)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _baseline(tmp_path: Path) -> dict:
    model = tmp_path / "base-model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"weights")
    return {
        "model_path": str(model),
        "tokenizer": str(model),
        "serve_command": [
            "vllm",
            "serve",
            str(model),
            "--served-model-name",
            "gpt-oss-120b-bf16",
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--tensor-parallel-size",
            "8",
            "--max-model-len",
            "32768",
            "--max-num-batched-tokens",
            "8192",
            "--max-num-seqs",
            "32",
            "--dtype",
            "bfloat16",
            "--compilation-config",
            '{"cudagraph_mode":"PIECEWISE"}',
        ],
        "serve_args": {
            "max_model_len": 32768,
            "max_num_batched_tokens": 8192,
            "max_num_seqs": 32,
            "dtype": "bfloat16",
            "tensor_parallel_size": 8,
        },
        "environment": {"TIKTOKEN_ENCODINGS_BASE": "/models/tiktoken_encodings"},
        "aisbench_args": {
            "model_path": str(model),
            "host": "127.0.0.1",
            "port": 18080,
            "model_name": "gpt-oss-120b-bf16",
        },
    }


def _quant(run: Path, tmp_path: Path) -> Path:
    model = tmp_path / "quant-model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "model-00001.safetensors").write_bytes(b"quant")
    _write(
        run / "state" / "delivered-model.json",
        {
            "schema_version": 1,
            "model_path": str(model),
            "model_path_rel": "../quant-model",
            "quantization": "ascend",
            "quant_config": None,
            "tokenizer_included": False,
            "files_sha256": {},
        },
    )
    return model


def _proposal() -> dict:
    return {
        "id": "optix-best",
        "priority": 1,
        "title": "OptiX best",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": {
                "max-num-batched-tokens": "4096",
                "compilation-config": '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
                "async-scheduling": True,
            },
            "env": {"HCCL_OP_EXPANSION_MODE": "AIV"},
            "files": [],
            "changed_keys": [
                "max-num-batched-tokens",
                "compilation-config",
                "async-scheduling",
            ],
        },
        "rationale": "test",
        "evidence_refs": [],
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 1.0,
            "confidence": "medium",
            "conditions": "",
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,
        "artifacts": [],
    }


def _hyper(run: Path, baseline: dict, proposal: dict | None = None) -> None:
    workspace = run / "domains" / "hyperparam" / "c0-r1"
    _write(
        workspace / "handoff_brief.json",
        {
            "baseline_reference": {
                "effective_config": {
                    "serving_flags": {
                        "max-num-batched-tokens": "8192",
                        "compilation-config": '{"cudagraph_mode":"PIECEWISE"}',
                    },
                    "env": {"HCCL_OP_EXPANSION_MODE": "AIV"},
                }
            }
        },
    )
    proposal = proposal or _proposal()
    _write(workspace / "proposals" / "optix-best.json", proposal)
    _write(
        workspace / "result.json",
        {
            "schema_version": "1.3",
            "brief_id": "b",
            "status": "completed",
            "proposals": ["proposals/optix-best.json"],
        },
    )


def test_no_roles_is_identical(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    resolved, composition = compose_final_resolved(run, baseline)
    assert resolved == baseline
    assert {k: v["status"] for k, v in composition["roles"].items()} == {
        "quant": "skipped",
        "kernel": "skipped",
        "hyperparam": "skipped",
    }


def test_quant_applies_model_and_keeps_tokenizer(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    model = _quant(run, tmp_path)
    resolved, composition = compose_final_resolved(run, baseline)
    assert resolved["model_path"] == str(model)
    assert resolved["aisbench_args"]["model_path"] == str(model)
    flags = _flags_from_command(resolved["serve_command"])
    assert flags["quantization"] == "ascend"
    assert flags["tokenizer"] == str(tmp_path / "base-model")
    assert composition["roles"]["quant"]["status"] == "applied"
    # 不改原对象
    assert baseline["model_path"] != str(model)


def test_hyperparam_applies_delta_but_keeps_other_flags(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _hyper(run, baseline)
    resolved, composition = compose_final_resolved(run, baseline)
    flags = _flags_from_command(resolved["serve_command"])
    assert flags["max-num-batched-tokens"] == "4096"
    assert flags["compilation-config"] == '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    assert flags["async-scheduling"] is True
    assert resolved["serve_args"]["max_num_batched_tokens"] == 4096
    assert composition["roles"]["hyperparam"]["status"] == "applied"


def test_quant_and_hyperparam_merge_keeps_quant_flags(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _quant(run, tmp_path)
    _hyper(run, baseline)
    resolved, composition = compose_final_resolved(run, baseline)
    flags = _flags_from_command(resolved["serve_command"])
    assert flags["quantization"] == "ascend"
    assert flags["max-num-batched-tokens"] == "4096"
    assert flags["async-scheduling"] is True
    assert composition["roles"]["quant"]["status"] == "applied"
    assert composition["roles"]["hyperparam"]["status"] == "applied"


def test_hyperparam_protected_key_rejected(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    proposal = _proposal()
    proposal["change"]["serving_flags"]["port"] = "18081"
    proposal["change"]["changed_keys"].append("port")
    _hyper(run, baseline, proposal)
    with pytest.raises(FinalComposeError, match="frozen launch flag"):
        compose_final_resolved(run, baseline)


def test_hyperparam_partial_is_applied(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _hyper(run, baseline)
    result = run / "domains" / "hyperparam" / "c0-r1" / "result.json"
    data = json.loads(result.read_text(encoding="utf-8"))
    data["status"] = "partial"
    result.write_text(json.dumps(data), encoding="utf-8")
    _, composition = compose_final_resolved(run, baseline)
    assert composition["roles"]["hyperparam"]["status"] == "partial"


def test_hyperparam_same_protected_env_is_ignored(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _hyper(run, baseline)
    brief_path = run / "domains" / "hyperparam" / "c0-r1" / "handoff_brief.json"
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    brief["baseline_reference"]["effective_config"]["env"][
        "ASCEND_RT_VISIBLE_DEVICES"
    ] = "0,1,2,3,4,5,6,7"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    proposal_path = run / "domains" / "hyperparam" / "c0-r1" / "proposals" / "optix-best.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    proposal["change"]["env"]["ASCEND_RT_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
    proposal_path.write_text(json.dumps(proposal), encoding="utf-8")
    _, composition = compose_final_resolved(run, baseline)
    assert composition["roles"]["hyperparam"]["status"] == "applied"


def test_quant_result_without_delivery_fails_closed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _write(
        run / "domains" / "quant" / "c0-r1" / "result.json",
        {"schema_version": "1.3", "brief_id": "b", "status": "completed", "proposals": []},
    )
    with pytest.raises(FinalComposeError, match="delivered-model"):
        compose_final_resolved(run, baseline)


def test_kernel_receipt_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    root = tmp_path / "vllm-ascend" / "vllm_ascend"
    target = root / "attention" / "attention_v1.py"
    target.parent.mkdir(parents=True)
    target.write_text("x", encoding="utf-8")
    _write(
        run / "kernel" / "c0-r1" / "evidence" / "workflow" / "runtime-install.json",
        {
            "state": "installed",
            "nodes": {
                "local": {
                    "root": str(root),
                    "files": {
                        "vllm_ascend/attention/attention_v1.py": _sha(target),
                    },
                }
            },
        },
    )
    _, composition = compose_final_resolved(run, baseline)
    assert composition["roles"]["kernel"]["status"] == "applied"

    _write(
        run / "kernel" / "c0-r1" / "evidence" / "workflow" / "runtime-install.json",
        {
            "state": "installed",
            "nodes": {
                "local": {
                    "root": str(root),
                    "files": {
                        "vllm_ascend/attention/attention_v1.py": "0" * 64,
                    },
                }
            },
        },
    )
    with pytest.raises(FinalComposeError, match="hash mismatch"):
        compose_final_resolved(run, baseline)
