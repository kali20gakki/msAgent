"""基准口径 spec（bench_spec.json）的测试：冻结翻译、引用装配与两形校验。

钉四件事——上游名翻译与请求总数缺省规则在冻结层单点；引用形
bench_protocol 的指针与指纹配套（spec 同步进读侧白名单）；workload↔spec
同源对账（双源漂移装配期拒，不带一口径两说法的 brief 出去）；冻结件
缺席＝内联形回退（存量 run resume 按现行 resolved 面走，不回改不补冻）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tuner.domains import bench_spec
from tuner.domains.brief import (
    DomainBriefSources,
    LeaseGrant,
    build_domain_brief,
)
from tuner.domains.handoff import validate_domain_brief
from test_executors import FakeScripts, make_context, make_deps

_PERF = {
    "num_prompts": 512,
    "batch_size": 32,
    "input_len": 8192,
    "output_len": 1024,
    "request_rate": 0,
    "seed": 42,
    "temperature": 0,
}


def _resolved(**overrides: Any) -> dict[str, Any]:
    resolved: dict[str, Any] = {
        "serve_command": ["vllm", "serve", "/models/demo", "--port", "8008"],
        "port": 8008,
        "npu_devices": "4,5,6,7",
        "model_path": "/models/demo",
        "served_model_name": "demo",
        "env": {},
        "aisbench_args": {
            "host": "127.0.0.1",
            "port": 8008,
            "model_name": "demo",
            "model_path": "/models/demo",
            "perf": dict(_PERF),
        },
    }
    resolved.update(overrides)
    return resolved


def _sources(run_dir: Path | str, **overrides: Any) -> DomainBriefSources:
    """出：一份齐备的单源输入（租借凭证恒在场；覆盖项直传）。"""
    defaults: dict[str, Any] = dict(
        run_dir=str(run_dir),
        slot="hyperparam",
        macro_cycle=0,
        round_no=3,
        resolved=_resolved(),
        env_versions={
            "captured_at": "2026-11-14T00:00:00+00:00",
            "values": {
                "torch_npu_version": "2.5.1",
                "vllm_version": "0.10.1",
                "vllm_ascend_version": "0.10.1rc1",
                "cann_version": "8.2.RC1",
            },
            "unknown": [],
        },
        npu_type="Ascend910B4",
        baseline_metrics={"throughput_qps": 4012.3, "ttft_p99_ms": 214.5},
        noise_band_pct=0.76,
        deadline_wall_clock_s=7200,
        max_turns=80,
        code_id="ecf43482",
        host="115",
        grant=LeaseGrant(
            cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=7200
        ),
    )
    defaults.update(overrides)
    return DomainBriefSources(**defaults)


# ---------------------------------------------------------------- 冻结翻译


def test_perf_section_translates_to_upstream_names():
    """现行键 → 上游名逐键对上；锁定三键（稳态/ignore_eos/温度）不随配置漂。"""
    section = bench_spec.build_perf_section({"perf": dict(_PERF)})
    assert section["mode"] == "perf"
    assert section["formal_requests"] == 512
    assert section["input_tokens"] == 8192
    assert section["output_tokens"] == 1024
    assert section["concurrency"] == 32
    assert section["shared_prefix_ratio"] == 0.0
    assert section["steady_state"] is True
    assert section["ignore_eos"] is True
    assert section["reset_cache"] is False
    assert section["temperature"] == 0
    assert section["seed"] == 42


def test_formal_requests_defaults_to_fifteen_times_concurrency():
    """请求总数缺席＝并发 ×15（稳态口径的上游缺省规则）；显式给值则原样。"""
    perf = {k: v for k, v in _PERF.items() if k != "num_prompts"}
    section = bench_spec.build_perf_section({"perf": perf})
    assert section["formal_requests"] == 32 * 15
    explicit = bench_spec.build_perf_section(
        {"perf": {**perf, "num_prompts": 5}}
    )
    assert explicit["formal_requests"] == 5


def test_incomplete_perf_args_fail_closed():
    """并发/输入/输出长度任一缺失＝ValueError——不带残缺口径出去。"""
    with pytest.raises(ValueError, match="batch_size"):
        bench_spec.build_perf_section({"perf": {"input_len": 128, "output_len": 32}})
    with pytest.raises(ValueError, match="input_len"):
        bench_spec.build_perf_section({"perf": {"batch_size": 4, "output_len": 32}})


def test_golden_section_pins_the_dataset_and_defaults(tmp_path):
    """golden 段钉数据集指纹与锁定面（并发 1、确定性采样、与 perf 同种子）。"""
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text('{"question": "q", "answer": "a"}\n', encoding="utf-8")
    section = bench_spec.build_golden_section(
        {"golden": {"dataset": str(dataset)}}, seed=42
    )
    assert section["mode"] == "golden"
    assert section["dataset"] == {
        "path": str(dataset),
        "sha256": bench_spec.sha256_of(dataset),
    }
    assert section["batch"] == 1
    assert section["max_out_tokens"] == 512
    assert section["model_task"] == "vllm_api_general"
    assert section["temperature"] == 0
    assert section["seed"] == 42


def test_golden_section_without_a_dataset_stays_none():
    """golden 未配置＝dataset None（退 loss 级对比），不是缺件。"""
    assert bench_spec.build_golden_section({}, seed=7)["dataset"] is None


def test_a_configured_but_missing_dataset_fails_closed(tmp_path):
    """配了数据集而文件不在场＝拒绝冻结——引用面须可对账。"""
    with pytest.raises(ValueError, match="golden 数据集不在场"):
        bench_spec.build_golden_section(
            {"golden": {"dataset": str(tmp_path / "nope.jsonl")}}, seed=7
        )


def test_freeze_writes_the_run_level_spec_idempotently(tmp_path):
    """run 根落件、公共段齐备；同输入重冻＝逐字节同值（任务重试不漂移）。"""
    path = bench_spec.freeze(_resolved(), tmp_path, "3.1.20260630")
    assert path == tmp_path / "bench_spec.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["tool"] == "aisbench"
    assert data["tool_version"] == "3.1.20260630"
    assert data["aisbench_config"] is None
    assert data["perf"]["concurrency"] == 32
    before = path.read_bytes()
    bench_spec.freeze(_resolved(), tmp_path, "3.1.20260630")
    assert path.read_bytes() == before


def test_spec_reference_carries_the_fingerprint(tmp_path):
    """引用形＝tool/tool_version 取自 spec 本体＋spec_file{path, sha256}。"""
    path = bench_spec.freeze(_resolved(), tmp_path, "3.1.20260630")
    ref = bench_spec.spec_reference(path)
    assert ref["tool"] == "aisbench"
    assert ref["tool_version"] == "3.1.20260630"
    assert ref["spec_file"]["path"] == str(path)
    assert ref["spec_file"]["sha256"] == bench_spec.sha256_of(path)


# ---------------------------------------------------------------- brief 装配


def test_brief_uses_the_reference_form_when_the_spec_is_frozen(tmp_path):
    """冻结件在场：bench_protocol 只带引用、spec 进读侧白名单、往返过词表门。"""
    bench_spec.freeze(_resolved(), tmp_path, "3.1.20260630")
    brief = build_domain_brief(_sources(tmp_path))
    protocol = brief["measurement_protocol"]["bench_protocol"]
    assert set(protocol) == {"tool", "tool_version", "spec_file"}
    assert protocol["tool_version"] == "3.1.20260630"
    assert protocol["spec_file"]["path"] == str(tmp_path / "bench_spec.json")
    assert (
        protocol["spec_file"]["sha256"]
        == bench_spec.sha256_of(tmp_path / "bench_spec.json")
    )
    # 指针配套：spec 不进白名单＝死链（与 recipe 同一条装配期纪律）
    assert str(tmp_path / "bench_spec.json") in brief["process"]["read_only_paths"]
    assert validate_domain_brief(brief, path="domains/handoff_brief.json") == []


def test_brief_falls_back_to_the_inline_form_without_a_spec(tmp_path):
    """冻结件缺席（存量 run resume）：内联形照旧、白名单无 spec 位。"""
    brief = build_domain_brief(_sources(tmp_path))
    protocol = brief["measurement_protocol"]["bench_protocol"]
    assert protocol["tool"] == "aisbench"
    assert protocol["num_prompts"] == 512
    assert all(
        "bench_spec" not in entry for entry in brief["process"]["read_only_paths"]
    )
    assert validate_domain_brief(brief, path="domains/handoff_brief.json") == []


def test_optix_prepare_accepts_legacy_inline_brief(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from domain_agents.optix import prepare as native

    brief = build_domain_brief(_sources(tmp_path))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    path = workspace / "handoff_brief.json"
    path.write_text(json.dumps(brief), encoding="utf-8")
    recipe = Path(brief["baseline_reference"]["launch"]["recipe_ref"])
    recipe.parent.mkdir(exist_ok=True)
    recipe.write_text(json.dumps(_resolved()), encoding="utf-8")
    seen = []

    def request(*args, **kwargs):
        seen.append(kwargs["spec"])
        return {"task": {"id": "native-perf"}, "evaluation": {"params": {}, "service": {}, "tester": {}}}

    def stage(preparation):
        folder = Path(preparation["destination"])
        folder.mkdir(parents=True)
        for name in ("plan.json", "bindings.json"):
            (folder / name).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(native, "from_resolved", lambda *a, **kw: {
        "mechanism": "single", "endpoint": {"host": "127.0.0.1", "port": 8008, "model": "demo"},
    })
    monkeypatch.setattr(native, "validate_plan", lambda plan, grant: plan)
    monkeypatch.setattr(native, "_request", request)
    monkeypatch.setattr(native.environments, "tester_binding", lambda *_: {})
    monkeypatch.setattr(native.stage_inputs, "prepare", stage)
    monkeypatch.setattr(native, "discover", lambda *_: {})
    monkeypatch.setattr(native.DeploymentManager, "exclusive", lambda *_: nullcontext())
    monkeypatch.setattr(native, "refresh_history", lambda *a, **kw: None)
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", str(tmp_path))
    assert native.prepare(path).is_file()
    assert seen == [bench_spec.build_perf_section(_resolved()["aisbench_args"])]
    assert bench_spec.read_perf(tmp_path, _resolved()) == seen[0]

    # Resume with incidental metadata drift. Neither frozen input is replaced.
    trials = workspace / "trials"
    for name in ("prepare-inputs.json", "inputs.json"):
        file = trials / name
        file.write_text(json.dumps({**json.loads(file.read_bytes()), "note": "retained"}), encoding="utf-8")
    assert native.prepare(path).is_file()
    for name in ("prepare-inputs.json", "inputs.json"):
        assert json.loads((trials / name).read_bytes())["note"] == "retained"

    (trials / "prepare-inputs.json").write_bytes(b"{broken")
    (trials / "inputs.json").write_text('{"note":"retained"}', encoding="utf-8")
    restored = json.loads(native.prepare(path).read_bytes())
    assert restored["note"] == "retained" and restored["parameters"] == {}
    assert "plan" in restored and "bindings" in restored


def test_brief_uses_frozen_shape_when_resolved_has_drifted(tmp_path, caplog):
    bench_spec.freeze(_resolved(), tmp_path, "3.1.20260630")
    drifted = _resolved()
    drifted["aisbench_args"]["perf"]["input_len"] = 9999
    brief = build_domain_brief(_sources(tmp_path, resolved=drifted))
    assert brief["workload"]["isl"] == 8192
    assert "采用冻结值" in caplog.text


# ---------------------------------------------------------------- 预检冻结钩


def _check_ok(throughput_version: str = "3.1.20260630") -> Any:
    return lambda a, o: (
        0,
        json.dumps({"package_version": throughput_version, "problems": []}),
        "",
    )


def test_check_aisbench_freezes_the_spec_on_success(tmp_path):
    """环境核对通过＝spec 落 run 根＋产物登记＋版本进指标（引用面的产出方）。"""
    from tuner.executors import env

    deps = make_deps(
        tmp_path, FakeScripts({"check_aisbench_env.py": _check_ok()})
    )
    result = env.check_aisbench(
        make_context("env.check_aisbench", {"resolved": _resolved()}), deps
    )
    assert result.ok, result.error
    spec = deps.run_dir / "bench_spec.json"
    assert spec.is_file()
    data = json.loads(spec.read_text(encoding="utf-8"))
    assert data["tool_version"] == "3.1.20260630"
    assert data["perf"]["concurrency"] == 32
    assert result.metrics["bench_spec_version"] == "3.1.20260630"
    assert any(item["path"] == "bench_spec.json" for item in result.artifacts)


def test_check_aisbench_fails_closed_without_a_reported_version(tmp_path):
    """报告不带 package_version＝任务失败（spec 钉不住版本就不冻），具名指路。"""
    from tuner.executors import env

    deps = make_deps(
        tmp_path,
        FakeScripts({"check_aisbench_env.py": lambda a, o: (0, "", "")}),
    )
    result = env.check_aisbench(
        make_context("env.check_aisbench", {"resolved": _resolved()}), deps
    )
    assert result.status == "failed"
    assert "package_version" in result.error
    assert not (deps.run_dir / "bench_spec.json").exists()


def test_check_aisbench_failure_path_leaves_no_spec(tmp_path):
    """检查不过＝按成功落事实交 PF-7 门禁判，不冻结 spec。"""
    from tuner.executors import env

    deps = make_deps(
        tmp_path,
        FakeScripts({"check_aisbench_env.py": lambda a, o: (1, "", "缺少依赖")}),
    )
    result = env.check_aisbench(
        make_context("env.check_aisbench", {"resolved": _resolved()}), deps
    )
    assert result.ok, "检查执行成功，结论为不可用"
    assert result.metrics["aisbench_env_ok"] is False
    assert not (deps.run_dir / "bench_spec.json").exists()
