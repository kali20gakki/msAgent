"""Offline checks: domain exports hyperparam-resolved.json; tuner promotes it and FINAL_BENCH prefers it."""

import json
from types import SimpleNamespace

from domain_agents.optix import recipe_export as export
from tuner.executors import domain as domain_exec
from tuner.phases import handlers

_BASE_ENV = {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}


def _argv_full_decode():
    return '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]}'


def _baseline_argv():
    return [
        "vllm", "serve", "/models/model",
        "--served-model-name", "model", "--host", "127.0.0.1", "--port", "18080",
        "--dtype", "bfloat16", "--tensor-parallel-size", "2",
        "--gpu-memory-utilization", "0.9", "--max-model-len", "32768",
        "--max-num-batched-tokens", "8192", "--max-num-seqs", "32", "--block-size", "128",
        "--trust-remote-code", "--enable-expert-parallel", "--reasoning-parser", "openai_gptoss",
        "--model-loader-extra-config", '{"enable_multithread_load": true, "num_threads": 128}',
        "--compilation-config", '{"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32]}',
    ]


def _candidate_argv():
    argv = _baseline_argv()
    argv[argv.index("--max-num-batched-tokens") + 1] = "4096"
    argv[argv.index("--compilation-config") + 1] = _argv_full_decode()
    argv.append("--async-scheduling")
    return argv


def _fixture(tmp_path):
    root = tmp_path / "run"
    workspace = root / "domains" / "hyperparam" / "c0-r1"
    optix_run = workspace / ".agent_optimizer" / "runs" / "r1"
    optix_run.mkdir(parents=True)
    recipe_path = root / "baseline" / "resolved.json"
    recipe_path.parent.mkdir(parents=True)
    resolved = {
        "model_path": "/models/model", "port": 18080, "served_model_name": "model",
        "npu_devices": "0,1", "tensor_parallel_size": 2,
        "serve_args": {"gpu_memory_utilization": 0.9, "max_model_len": 32768,
                       "max_num_batched_tokens": 8192, "max_num_seqs": 32,
                       "block_size": 128, "dtype": "bfloat16"},
        "extra_serve_args": _baseline_argv()[12:],
        "serve_command": _baseline_argv(),
        "env": dict(_BASE_ENV),
        "aisbench_args": {"host": "127.0.0.1", "port": 18080, "model_name": "model"},
        "environment": {"profiles": {"aisbench_env": {"environment": {
            "HCCL_OP_EXPANSION_MODE": "AI_CPU", "OMP_NUM_THREADS": "1"}}}},
    }
    recipe_path.write_text(json.dumps(resolved), encoding="utf-8")
    (optix_run / "serve_command.json").write_text(json.dumps({
        "argv": _candidate_argv(), "env": dict(_BASE_ENV) | {"HCCL_OP_EXPANSION_MODE": "AIV"},
    }), encoding="utf-8")
    brief = {
        "baseline_reference": {
            "launch": {"recipe_ref": str(recipe_path)},
            "metrics": {"throughput_qps": 539.7996, "ttft_ms": 1323.9, "tpot_ms": 60.5},
            "noise_band_pct": 2.0,
        },
        "objective": {"maximize": "throughput_qps", "constraints": {
            "golden_pass_required": True, "no_regression_axes": ["tpot", "ttft"],
            "latency_slo": {"ttft": 800.0, "tpot": 48.0}, "forbidden_changes": []}},
    }
    proposal = {
        "id": "optix-best", "kind": "config_snapshot",
        "change": {
            "serving_flags": {
                "served-model-name": "model", "host": "127.0.0.1", "port": "18080",
                "compilation-config": _argv_full_decode(), "dtype": "bfloat16",
                "tensor-parallel-size": "2", "gpu-memory-utilization": "0.9",
                "max-model-len": "32768", "max-num-batched-tokens": "4096",
                "max-num-seqs": "32", "block-size": "128", "trust-remote-code": True,
                "enable-expert-parallel": True, "reasoning-parser": "openai_gptoss",
                "model-loader-extra-config": '{"enable_multithread_load": true, "num_threads": 128}',
                "async-scheduling": True,
            },
            "changed_keys": ["async-scheduling", "compilation-config", "max-num-batched-tokens"],
            "env": dict(_BASE_ENV) | {"HCCL_OP_EXPANSION_MODE": "AIV"},
            "files": [],
        },
        "internal_validation": {"observed": {"generate_speed": 649.6416, "time_to_first_token": 0.2647,
                                             "time_per_output_token": 0.048, "success_rate": 1.0}},
    }
    return SimpleNamespace(root=root, workspace=workspace, optix_run=optix_run,
                           recipe_path=recipe_path, brief=brief, proposal=proposal)


def test_build_effective_resolved_applies_winning_flags(tmp_path):
    case = _fixture(tmp_path)
    base_before = case.recipe_path.read_bytes()
    effective = export.build_effective_resolved(case.brief, case.proposal, case.optix_run)
    assert effective["serve_args"]["max_num_batched_tokens"] == 4096
    assert "--async-scheduling" in effective["extra_serve_args"]
    compilation = effective["extra_serve_args"][effective["extra_serve_args"].index("--compilation-config") + 1]
    assert json.loads(compilation)["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert "--max-num-batched-tokens" not in effective["extra_serve_args"]
    assert "--async-scheduling" in effective["serve_command"]
    assert effective["env"]["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert effective["environment"]["profiles"]["aisbench_env"]["environment"]["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert case.recipe_path.read_bytes() == base_before


def test_selection_decides_whether_effective_recipe_is_exported(tmp_path):
    case = _fixture(tmp_path)
    receipt = export.build_selection_receipt(case.brief, case.proposal, proposal_ref="p", proposal_sha256="a")
    assert receipt["selected"] is True
    slow = json.loads(json.dumps(case.proposal))
    slow["internal_validation"]["observed"]["time_per_output_token"] = 0.0519
    receipt = export.build_selection_receipt(case.brief, slow, proposal_ref="p", proposal_sha256="a")
    assert receipt["selected"] is False
    flat = json.loads(json.dumps(case.proposal))
    flat["internal_validation"]["observed"]["generate_speed"] = 545.0
    receipt = export.build_selection_receipt(case.brief, flat, proposal_ref="p", proposal_sha256="a")
    assert receipt["checks"]["throughput"] is False


def test_promote_effective_recipe_copies_into_state(tmp_path):
    run_dir = tmp_path / "run"
    workspace = run_dir / "domains" / "hyperparam" / "c0-r1"
    workspace.mkdir(parents=True)
    missing = domain_exec._promote_effective_recipe(workspace, run_dir)
    assert missing["promoted"] is False and not (run_dir / "state" / "hyperparam-resolved.json").exists()

    (workspace / "hyperparam-resolved.json").write_text(json.dumps({"serve_args": {"max_model_len": 32768}}), encoding="utf-8")
    assert domain_exec._promote_effective_recipe(workspace, run_dir) == {"promoted": True}
    assert json.loads((run_dir / "state" / "hyperparam-resolved.json").read_text(encoding="utf-8")) == {
        "serve_args": {"max_model_len": 32768}}

    (workspace / "hyperparam-resolved.json").write_text("not json", encoding="utf-8")
    failed = domain_exec._promote_effective_recipe(workspace, run_dir)
    assert failed["promoted"] is False


def test_pd_side_medians_use_paired_measurements():
    from domain_agents.optix.pd_delivery import _side_medians

    group = {"measurements": [
        {"performance": {"generate_speed": 600.0, "time_to_first_token": 0.25, "time_per_output_token": 0.050}},
        {"performance": {"generate_speed": 620.0, "time_to_first_token": 0.27, "time_per_output_token": 0.052}},
    ]}
    medians = _side_medians(group, ("generate_speed", "time_to_first_token", "time_per_output_token"))
    assert medians["generate_speed"] == 610.0
    assert abs(medians["time_to_first_token"] - 0.26) < 1e-9
    assert abs(medians["time_per_output_token"] - 0.051) < 1e-9
    assert _side_medians({"measurements": [{"performance": {"generate_speed": None}}]}, ("generate_speed",)) == {}


def test_final_bench_skips_archived_script_plan(tmp_path):
    state = tmp_path / "state"
    state.mkdir(parents=True)
    (state / "hyperparam-resolved.json").write_text(json.dumps(
        {"deployment": {"services": [{"argv": ["bash", "-l", "./p.sh"]}]}}), encoding="utf-8")
    assert handlers._effective_resolved(tmp_path) is None


def _ctx(run_dir, resolved):
    class Ctx:
        def __init__(self):
            self.store = SimpleNamespace(run_dir=run_dir)
            self.resolved = resolved
            self.params = {}

        def done(self, kind):
            return False

        def task(self, kind, params, **kwargs):
            return {"kind": kind, "params": params}

    return Ctx()


def test_final_bench_prefers_effective_recipe_and_baseline_stays_frozen(tmp_path):
    case = _fixture(tmp_path)
    frozen = json.loads(case.recipe_path.read_text(encoding="utf-8"))
    ctx = _ctx(case.root, frozen)
    assert handlers._final_bench(ctx)[0]["params"]["resolved"] == frozen

    effective = export.build_effective_resolved(case.brief, case.proposal, case.optix_run)
    (case.workspace / "hyperparam-resolved.json").write_text(json.dumps(effective), encoding="utf-8")
    assert domain_exec._promote_effective_recipe(case.workspace, case.root) == {"promoted": True}

    ctx = _ctx(case.root, frozen)
    task = handlers._final_bench(ctx)[0]
    assert task["params"]["scope"] == "final_bench"
    assert task["params"]["resolved"]["serve_args"]["max_num_batched_tokens"] == 4096
    assert handlers._baseline(ctx)[0]["params"]["resolved"] is frozen
