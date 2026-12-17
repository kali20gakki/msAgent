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
    assert resolved["aisbench_args"]["model_path"] == baseline["tokenizer"]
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


@pytest.mark.parametrize("quant", [False, True])
def test_final_delivery_reaches_compiled_aisbench_launch(tmp_path, quant):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import (
        compile_bound_deployment,
    )
    from tuner.executors import aisbench_deploy

    run = tmp_path / "run"
    base = _baseline(tmp_path)
    base.update(
        port=18080, served_model_name="gpt-oss-120b-bf16",
        tensor_parallel_size=8, npu_devices="0,1,2,3,4,5,6,7",
        extra_serve_args=base["serve_command"][-2:],
    )
    base["serve_command"] += ["--trust-remote-code", "--reasoning-parser", "openai_gptoss"]
    model = _quant(run, tmp_path) if quant else Path(base["model_path"])
    # A legacy brief omitted the network values present in the OptiX snapshot.
    old_site = dict(ip="192.0.2.1", interface="eth1", cli_runtime_python="/bin/python3",
                    aisbench_python="/bin/python3", work_root="/work", guard_root="/guard",
                    machine_id="a" * 32, deliverables_dir="/delivery")
    original = {**base, "model_path": "/models/base"}
    request = aisbench_deploy.translate(original, task_id="base", site=old_site)
    baseline_plan, _ = aisbench_deploy.to_plan(request, old_site)
    _write(run / "baseline/aisbench/perf/deploy-plan.json", baseline_plan)
    bindings_env = baseline_plan["deployment"]["instances"][0]["launch"]["env"]
    proposal = _proposal()
    proposal["change"]["env"].update(bindings_env, HCCL_BUFFSIZE="1024", NPU_VISIBLE_DEVICES=base["npu_devices"])
    _hyper(run, base, proposal)
    workspace = run / "domains/hyperparam/c0-r1"
    brief = json.loads((workspace / "handoff_brief.json").read_text())
    brief["baseline_reference"]["effective_config"]["env"] = {}
    _write(workspace / "handoff_brief.json", brief)
    result = json.loads((workspace / "result.json").read_text())
    _write(workspace / "result.json", {**result, "status": "partial"})

    resolved, composition = compose_final_resolved(run, base)
    assert composition["warnings"] == []
    assert set(composition["roles"]["hyperparam"]["env_keys"]) == {"HCCL_OP_EXPANSION_MODE", "HCCL_BUFFSIZE"}
    assert bindings_env.keys().isdisjoint(resolved["env"])
    assert bindings_env.keys().isdisjoint(resolved["serving_env_delta"])
    site = dict(old_site, ip="192.0.2.10", interface="eth0",
                serving_env_delta=resolved["serving_env_delta"])
    # The compiler expects POSIX paths even on a Windows test host.
    resolved["model_path"] = "/models/" + model.name
    request = aisbench_deploy.translate(resolved, task_id="fb", site=site)
    plan, bindings = aisbench_deploy.to_plan(request, site)
    compiled = compile_bound_deployment(plan, bindings)
    command = compiled["groups"]["control/model"]["commands"][0]
    flags = _flags_from_command(command["argv"])
    assert command["argv"][2] == resolved["model_path"]
    assert flags["max-num-batched-tokens"] == "4096"
    assert flags["async-scheduling"] is True
    assert json.loads(flags["compilation-config"])["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert flags["trust-remote-code"] is True
    assert flags["reasoning-parser"] == "openai_gptoss"
    assert command["env"]["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert command["env"]["HCCL_BUFFSIZE"] == "1024"
    assert command["env"]["HCCL_IF_IP"] == command["env"]["VLLM_HOST_IP"] == site["ip"]
    assert command["env"]["HCCL_SOCKET_IFNAME"] == site["interface"]
    if quant:
        assert flags["quantization"] == "ascend"
        assert flags["tokenizer"] == base["tokenizer"]


def test_remove_switch_preserves_following_flag_and_drops_stale_extra(tmp_path):
    base = _baseline(tmp_path)
    base["extra_serve_args"] = ["--async-scheduling", "--reasoning-parser", "openai_gptoss"]
    base["serve_command"].extend(base["extra_serve_args"])
    proposal = _proposal()
    del proposal["change"]["serving_flags"]["async-scheduling"]
    run = tmp_path / "run"
    _hyper(run, base, proposal)
    path = run / "domains/hyperparam/c0-r1/handoff_brief.json"
    brief = json.loads(path.read_text())
    brief["baseline_reference"]["effective_config"]["serving_flags"]["async-scheduling"] = True
    _write(path, brief)
    resolved, _ = compose_final_resolved(run, base)
    for field in ("serve_command", "extra_serve_args"):
        flags = _flags_from_command(resolved[field])
        assert "async-scheduling" not in flags
        assert flags["reasoning-parser"] == "openai_gptoss"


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


@pytest.mark.parametrize("key,original,changed", [
    ("HCCL_IF_BASE_PORT", "64023", "64024"),
    ("HCCL_SOCKET_IFNAME", "eth0", "eth1"),
    ("VLLM_HOST_IP", "192.0.2.1", "192.0.2.2"),
    ("ASCEND_RT_VISIBLE_DEVICES", "0,1", "2,3"),
])
def test_protected_change_warns_and_keeps_tuning(tmp_path, key, original, changed, caplog):
    from types import SimpleNamespace
    from tuner.executors.final_compose import run
    from tuner.executors.report import _final_compose_lines

    base = _baseline(tmp_path)
    base["env"] = {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}
    instance = {"role": "mixed", "launch": {"env": {key: original}}}
    _write(tmp_path / "baseline/aisbench/perf/deploy-plan.json",
           {"deployment": {"topology": "colocated", "instances": [instance]}})
    proposal = _proposal()
    proposal["change"]["env"] = {key: changed, "HCCL_BUFFSIZE": "1024"}
    _hyper(tmp_path, base, proposal)
    _write(tmp_path / "domains/hyperparam/c0-r1/handoff_brief.json",
           {"baseline_reference": {"launch": {"env": {key: changed}}}})
    task = SimpleNamespace(params={"resolved": base})
    result = run(SimpleNamespace(task=task), SimpleNamespace(run_dir=tmp_path))
    assert result.ok
    warning, = result.metrics["warnings"]
    assert key in warning and "与基线不一致" in warning and warning in caplog.text
    assert warning in "\n".join(_final_compose_lines(tmp_path))
    resolved = json.loads((tmp_path / "final_bench/resolved.json").read_text(encoding="utf-8"))
    assert resolved["serving_env_delta"] == {"HCCL_BUFFSIZE": "1024"}
    assert resolved["env"].get(key) == base["env"].get(key)
    assert resolved["serve_args"]["max_num_batched_tokens"] == 4096


def test_missing_or_ambiguous_network_evidence_never_uses_shell(tmp_path, monkeypatch):
    base = _baseline(tmp_path)
    monkeypatch.setenv("HCCL_IF_IP", "192.0.2.1")
    proposal = _proposal()
    proposal["change"]["env"] = {"HCCL_IF_IP": "192.0.2.1"}
    _hyper(tmp_path, base, proposal)
    path = tmp_path / "baseline/aisbench/perf/deploy-plan.json"
    instance = {"role": "mixed", "launch": {"env": proposal["change"]["env"]}}
    for instances in (None, [instance, instance]):
        if instances:
            _write(path, {"deployment": {"topology": "colocated", "instances": instances}})
        resolved, composition = compose_final_resolved(tmp_path, base)
        warning, = composition["warnings"]
        assert "缺少基线记录" in warning and "HCCL_IF_IP" in warning
        assert "serving_env_delta" not in resolved
    # A legacy run with only launch.env is still verifiable.
    _write(tmp_path / "domains/hyperparam/c0-r1/handoff_brief.json",
           {"baseline_reference": {"launch": {"env": proposal["change"]["env"]}}})
    resolved, composition = compose_final_resolved(tmp_path, base)
    assert composition["warnings"] == []
    assert "serving_env_delta" not in resolved


def test_quant_result_without_delivery_fails_closed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    _write(
        run / "domains" / "quant" / "c0-r1" / "result.json",
        {"schema_version": "1.3", "brief_id": "b", "status": "completed", "proposals": []},
    )
    with pytest.raises(FinalComposeError, match="delivered-model"):
        compose_final_resolved(run, baseline)


def test_kernel_receipt_verified_on_each_serving_node(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from domain_agents.kernel import runtime_install
    from domain_agents.kernel.context import KernelContext, digest

    run = tmp_path / "run"
    baseline = _baseline(tmp_path)
    workspace = run / "kernel/c0-r1"
    ctx = SimpleNamespace(brief={}, evidence=workspace / "evidence")
    result = {"status": "partial", "proposals": ["proposal.json"]}
    proposal = _proposal()
    files = {"vllm_ascend/op.py": "a" * 64}
    proposal["change"]["files"] = [{"path": name, "sha256": sha} for name, sha in files.items()]
    _write(workspace / "proposal.json", proposal)
    _write(workspace / "kernel_result.json", result)
    node = {"root": "/runtime/vllm_ascend", "files": files, "backup": "/backup"}
    _write(ctx.evidence / "workflow/runtime-install.json", {
        "state": "installed", "nodes": {"first": node, "second": node},
        "brief_sha256": digest(ctx.brief), "result_sha256": digest(result),
        "proposal_sha256": digest(proposal),
    })
    monkeypatch.setattr(KernelContext, "load", lambda *_: ctx)
    monkeypatch.setattr(runtime_install, "_plan", lambda _: [{"id": "first"}, {"id": "second"}])
    observed = {"first": node, "second": node}

    def capture(_, target, request):
        assert request["action"] == "capture"
        return observed[target["id"]]

    monkeypatch.setattr(runtime_install, "_rpc", capture)
    _, composition = compose_final_resolved(run, baseline)
    assert composition["roles"]["kernel"]["nodes"] == ["first", "second"]
    observed["second"] = {**node, "files": {}}
    with pytest.raises(ValueError, match="fingerprint changed"):
        compose_final_resolved(run, baseline)


def test_only_collected_result_can_change_final_launch(tmp_path):
    run = tmp_path / "run"
    base = _baseline(tmp_path)
    _hyper(run, base)
    path = run / "domains/hyperparam/c0-r1/result.json"
    accepted = {"hyperparam": {"path": str(path.relative_to(run)), "sha256": _sha(path)}}
    _write(run / "domains/hyperparam/c1-r2/result.json", {"status": "failed"})
    resolved, _ = compose_final_resolved(run, base, accepted=accepted)
    assert resolved["serve_args"]["max_num_batched_tokens"] == 4096
    assert compose_final_resolved(run, base, accepted={})[0] == base
    _write(path, {"status": "failed"})
    with pytest.raises(FinalComposeError, match="missing or changed"):
        compose_final_resolved(run, base, accepted=accepted)
