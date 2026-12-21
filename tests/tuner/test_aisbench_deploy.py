"""AISBench 部署适配器：resolved.json → deploy_and_eval 派单 → plan/bindings。

两层自证都借 AISBench 自己的实现做裁判，不靠我们这边「声称格式对」：

1. 派单过 AISBench 自带的 ``validate-top-input``（场景须识别为
   ``colocated-existing-deploy-eval-*``）；
2. plan/bindings 过 AISBench 的 schema 校验与 ``compile_bound_deployment`` 语义
   校验，且**编译出的 argv 与旧 ``build_serve_command`` 逐 flag 等价**——这是
   基线可比性的底线：起服换了实现，起出来的服务不能变。
"""

from __future__ import annotations

import json
import runpy
from importlib.resources import files
from pathlib import Path

import pytest

from tuner.executors import aisbench_deploy as deploy

SITE = {
    "container_id": "a" * 64, "ip": "192.168.1.10", "interface": "eth0",
    "cli_runtime_python": "/usr/bin/python3", "aisbench_python": "/usr/local/bin/python3",
    "work_root": "/tmp/de-eval", "guard_root": "/tmp/de-eval-guard",
    "machine_id": "0" * 32, "deliverables_dir": "/tmp/de-eval-delivery",
}
RESOLVED = {
    "model_path": "/models/Qwen--Qwen3.5-35B-A3B/snapshots/master",
    "port": 8000, "tensor_parallel_size": 2, "npu_devices": "2,3",
    "served_model_name": "Qwen3.5-35B-A3B",
    "serve_args": {"dtype": "auto", "gpu_memory_utilization": 0.85, "max_model_len": 5120,
                   "max_num_batched_tokens": 8192, "max_num_seqs": 8, "block_size": 16},
}
EVALUATION = {
    "tester": {"host": "local", "work_root": "/tmp/de-eval", "model_path": RESOLVED["model_path"],
               "machine_id": SITE["machine_id"], "container": {"id": SITE["container_id"]},
               "container_work_root": SITE["work_root"],
               "datasets": {"synthetic": {"type": "aisbench_synthetic"}}},
    "params": {"concurrency": 4},
}


def _request(resolved=None, **site):
    request = deploy.translate(resolved or RESOLVED, task_id="bd", site={**SITE, **site})
    request["task"]["eval_mode"] = "perf"
    request["evaluation"] = EVALUATION
    return request


def _native():
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import top_input
    return top_input


# ---------------------------------------------------------------- 契约：派单过 AISBench 校验


@pytest.mark.parametrize("mode", ["perf", "acc"])
def test_dispatch_passes_native_top_input_validation(mode):
    request = _request()
    request["task"]["eval_mode"] = mode
    if mode == "acc":
        request["evaluation"] = {
            **EVALUATION,
            "tester": {**EVALUATION["tester"],
                       "datasets": {"gpqa": {"type": "aisbench_task", "task": "gpqa_gen_0_shot_str",
                                             "path": "/data/gpqa"}}},
            "dataset": {"id": "gpqa", "split": "diamond", "scope": "full"},
        }
    report = deploy.validate(request)
    assert report["valid"], report["issues"]
    assert report["scenario"] == f"colocated-existing-deploy-eval-{mode}"


def test_generated_args_vocabulary_matches_native():
    """GENERATED_ARGS 与 AISBench 的同名词表一致——两处分叉就会一边放行一边拒。"""
    native = _native()
    assert deploy.GENERATED_ARGS == native.GENERATED_ARGS


def test_extra_serve_args_containing_generated_flags_is_refused_not_dropped():
    """extra_serve_args 里写 --port：拒绝翻译，不静默丢弃——用户写了却没生效比报错更糟。"""
    resolved = {**RESOLVED, "extra_serve_args": ["--port", "9000"]}
    with pytest.raises(deploy.TranslateError, match="由结构派生的旗标.*port"):
        deploy.translate(resolved, task_id="bd", site=SITE)


@pytest.mark.parametrize("field,value", [
    ("npu_devices", ""), ("served_model_name", ""), ("port", 0), ("model_path", None),
])
def test_missing_core_fields_are_refused(field, value):
    with pytest.raises(deploy.TranslateError):
        deploy.translate({**RESOLVED, field: value}, task_id="bd", site=SITE)


def test_tp_mismatch_with_devices_is_refused():
    """AISBench 按 len(devices) 派生 TP；配置的 tp 与卡数不一致时拒绝，不猜哪个对。"""
    with pytest.raises(deploy.TranslateError, match="tensor_parallel_size=4 .* 2"):
        deploy.translate({**RESOLVED, "tensor_parallel_size": 4}, task_id="bd", site=SITE)


def test_multi_target_deployment_form_is_out_of_scope():
    """多目标 deployment 形态本刀不走 AISBench 起服，明确拒而非误翻。"""
    with pytest.raises(deploy.TranslateError, match="不接收 deployment"):
        deploy.translate({**RESOLVED, "deployment": {"nodes": []}}, task_id="bd", site=SITE)


@pytest.mark.parametrize("key,bad", [("container_id", "abc"), ("machine_id", "Z" * 32), ("ip", "")])
def test_bad_site_facts_are_refused(key, bad):
    with pytest.raises(deploy.TranslateError):
        deploy.translate(RESOLVED, task_id="bd", site={**SITE, key: bad})


# ---------------------------------------------------------------- 参数翻译


def test_baseline_has_no_profiler_switch_dependency():
    args = deploy.translate(RESOLVED, task_id="bd", site=SITE)["deployment"]["instances"][0]["args"]
    assert "profiler-config" not in args


@pytest.mark.parametrize("extra,expected", [
    (["--enable-expert-parallel"], {"enable-expert-parallel": True}),
    (["--no-enable-prefix-caching"], {"enable-prefix-caching": False}),
    (["--seed", "7"], {"seed": 7}),
    (["--max-len=4096"], {"max-len": 4096}),
    (["--compilation-config", '{"cudagraph_mode":"FULL"}'], {"compilation-config": {"cudagraph_mode": "FULL"}}),
])
def test_extra_serve_args_forms(extra, expected):
    args = deploy.translate({**RESOLVED, "extra_serve_args": extra}, task_id="bd", site=SITE)[
        "deployment"]["instances"][0]["args"]
    assert {k: args[k] for k in expected} == expected


def test_legacy_argv_form_is_translated_when_no_structured_serve_args():
    """resolved 只有 serve_command（旧 run 形态）时从 argv 拆，四个派生旗标拆出去。"""
    argv = ["vllm", "serve", RESOLVED["model_path"], "--served-model-name", "Qwen3.5-35B-A3B",
            "--host", "127.0.0.1", "--port", "8000", "--dtype", "auto",
            "--tensor-parallel-size", "2", "--max-model-len", "5120"]
    request = deploy.translate({**RESOLVED, "serve_args": None, "serve_command": argv}, task_id="bd", site=SITE)
    args = request["deployment"]["instances"][0]["args"]
    assert args == {"dtype": "auto", "max-model-len": 5120}
    assert "host" not in args and "port" not in args and "served-model-name" not in args


# ---------------------------------------------------------------- 基线可比性：argv 逐 flag 对照


def _compile(request):
    plan, bindings = deploy.to_plan(request, SITE)
    from jsonschema import Draft202012Validator, FormatChecker

    schemas = Path(str(files("domain_agents.aisbench") / "ascend_llm_cli" / "src" / "deploy_eval_v2" / "schemas"))
    for name, doc in (("deploy-plan.schema.json", plan), ("deploy-bindings.schema.json", bindings)):
        errors = list(Draft202012Validator(
            json.loads((schemas / name).read_text(encoding="utf-8")), format_checker=FormatChecker()
        ).iter_errors(doc))
        assert not errors, [f"{list(e.absolute_path)}: {e.message}" for e in errors]
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment

    compiled = compile_bound_deployment(plan, bindings)
    return compiled["groups"]["control/model"]["commands"][0]


def _flag_pairs(argv):
    out, i = {}, 0
    while i < len(argv):
        item = argv[i]
        if item.startswith("--"):
            key = item[2:]
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[key] = argv[i + 1]
                i += 2
            else:
                out[key] = True
                i += 1
        else:
            i += 1
    return out


def _legacy_command():
    script = Path(str(files("domain_agents.common") / "skills" / "tuner" / "vllm-model-service"
                           / "scripts" / "resolve_e2e_config.py"))
    build = runpy.run_path(str(script))["build_serve_command"]
    cfg = {**RESOLVED, "with_profiler_config": False, "extra_serve_args": None,
           "serve_args": {k: str(v) for k, v in RESOLVED["serve_args"].items()},
           "bind_host": "127.0.0.1"}
    return build(cfg)


def test_compiled_argv_is_flag_equivalent_to_legacy_serve_command():
    """AISBench 编译出的 argv 与旧 build_serve_command 逐 flag 等价（唯一差异 --host）。

    起服换了实现，起出来的服务不能变——这是基线可比性的底线。``--host`` 由
    ``127.0.0.1`` 变成所有接口 是 AISBench preserve_reference 的硬约束（它要绑
    HCCL/socket 地址），评测客户端随之连容器 IP；此差异已知且已记入模块头。
    """
    command = _compile(_request())
    legacy = _flag_pairs(_legacy_command())
    native = _flag_pairs(command["argv"])

    assert command["argv"][:3] == _legacy_command()[:3], "model 路径与 vllm serve 前缀须一致"
    assert set(legacy) == set(native), f"旗标集不一致：{set(legacy) ^ set(native)}"
    differing = {k for k in legacy if str(legacy[k]) != str(native[k])}
    assert differing == {"host"}, f"除 --host 外不该有差异，实际：{differing}"
    assert legacy["host"] == "127.0.0.1" and native["host"] == "0.0.0.0"
    # 设备可见性走 env、不走 --device-ids（preserve_reference 下的等价形态）
    assert command["env"]["ASCEND_RT_VISIBLE_DEVICES"] == RESOLVED["npu_devices"]
    assert "device-ids" not in native
    # 不注入 VLLM_SERVER_DEV_MODE：旧起服没有它，保持环境逐项等价
    assert "VLLM_SERVER_DEV_MODE" not in command["env"]


def test_self_node_may_omit_container_id():
    """self 节点允许不带容器 ID：派单只保留 self=true，bindings 同样兼容。"""
    request = _request(container_id=None)
    control = request["nodes"]["control"]
    assert control["container"] == {"self": True}
    assert deploy.validate(request)["valid"]
    plan, bindings = deploy.to_plan(request, SITE)
    assert bindings["nodes"]["control"]["container"] == {"self": True}
    command = _compile(request)
    assert command["env"]["ASCEND_RT_VISIBLE_DEVICES"] == RESOLVED["npu_devices"]


def test_to_plan_derives_tp_from_devices_and_hccl_port_consistently():
    request = _request()
    plan, bindings = deploy.to_plan(request, SITE)
    instance = plan["deployment"]["instances"][0]
    assert instance["launch"]["args"]["tensor-parallel-size"] == 2
    env = instance["launch"]["env"]
    assert env["HCCL_IF_BASE_PORT"] == str(deploy.DEFAULT_HCCL_BASE_PORT)
    # preserve_reference 下编译器不补网络环境；派单方必须按节点 network 写全。
    assert env["HCCL_IF_IP"] == SITE["ip"] and env["VLLM_HOST_IP"] == SITE["ip"]
    for key in ("GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME"):
        assert env[key] == SITE["interface"]
    assert bindings["nodes"]["control"]["deployments"]["bd"]["ports"]["main"]["hccl"] == deploy.DEFAULT_HCCL_BASE_PORT


def test_two_envs_flow_into_top_input_bindings_and_scripts():
    """两个入口是唯一来源：top_input.envs → bindings → 生成脚本。"""
    request = deploy.translate(RESOLVED, task_id="bd", site=SITE)
    assert request["schema_version"] == "top-input/3"
    assert request["envs"]["cli_runtime"]["python"] == "/usr/bin/python3"
    assert request["envs"]["aisbench_env"]["python"] == "/usr/local/bin/python3"
    node = request["nodes"]["control"]
    assert "python" not in node and "serving_python" not in node
    plan, bindings = deploy.to_plan(request, SITE)
    assert bindings["nodes"]["control"]["python"] == "/usr/bin/python3"
    assert bindings["nodes"]["control"]["serving_python"] == "/usr/local/bin/python3"
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deploy_scripts import compile_service_scripts
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.deployment_compiler import compile_bound_deployment

    compiled = compile_bound_deployment(plan, bindings)
    dependency = next(s for s in compile_service_scripts(compiled)["control/model"]
                      if s["purpose"] == "dependency")
    assert "/usr/local/bin/python3 -c" in dependency["content"]
    assert "import torch_npu" in dependency["content"] and "import vllm" in dependency["content"]
    assert "exec python3 " not in dependency["content"]


def test_single_baseline_passes_native_freeze_and_readiness(tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import compiler, publication, readiness
    from tuner.executors.aisbench_baseline import _deployment_inputs

    order = _request()
    order["evaluation"] = {**EVALUATION, "params": {
        "steady_state": True, "formal_requests": 40, "concurrency": 4,
        "input_tokens": 128, "output_tokens": 32, "num_warmups": 1, "timeout_seconds": 120,
    }}
    plan, bindings = _deployment_inputs(order, SITE, None, health_timeout_sec=3600)
    assert plan["execution"]["startup_timeout_seconds"] == 3600
    archive = tmp_path / "runtime.zip"
    runtime_digest = publication.build_archive(Path(publication.__file__).parent, archive)["runtime_sha256"]
    review = {"schema_version": "1.0", "status": "APPROVED", "evidence_refs": ["offline-test"],
              "inputs": compiler.review_inputs(plan, bindings, runtime_digest), "unresolved": []}
    frozen = tmp_path / "frozen"
    digest = compiler.freeze_inputs(frozen, plan, bindings, review, runtime_digest)["sha256"]
    node = order["nodes"]["control"]
    config = {"tasks": {"bd": {"host": node["host"], "self": True, "root": node["allowed_root"] + "/bd",
                               "allowed_root": node["allowed_root"], "task_root": str(tmp_path / "delivery/bd"),
                               "python": order["envs"]["cli_runtime"]["python"]}}}
    monkeypatch.setattr(readiness, "control_is_posix", lambda: True)
    monkeypatch.setattr(readiness, "local_machine_id", lambda: SITE["machine_id"])
    monkeypatch.setattr(readiness, "read_local_chip_logic_map", lambda: None)
    result = readiness.check_ready({"task_ref": "bd", "runtime_archive": str(archive),
                                    "input_directory": str(frozen), "runtime_sha256": runtime_digest,
                                    "bundle_sha256": digest}, config)
    assert result["readiness"]["blockers"] == []
    assert result["readiness"]["publication_targets"] == 1
    assert plan["execution"]["enable_cache_reset_api"] is False
    assert plan["policy"]["on_idle"] == "keep_service"


@pytest.mark.parametrize("dp", [1, 2])
def test_mixed_tp_dp_candidate_keeps_active_rank_layout(tmp_path, dp):
    from domain_agents.optix.trial import apply_changes
    from domain_agents.optix.delivery import update_resolved
    from domain_agents.common.model_service.plan import from_resolved
    from tuner.final_compose import _sync_serve_args
    from copy import deepcopy

    recipe = deepcopy(RESOLVED)
    recipe["serve_command"] = ["vllm", "serve", recipe["model_path"], "--max-model-len", "5120",
                               "--tensor-parallel-size", "2"]
    baseline = from_resolved(recipe, host="local", workspace="/tmp/tuner/optix")
    launch = tmp_path / "recipe.json"
    launch.write_text(json.dumps(recipe), encoding="utf-8")
    brief = {"objective": {"constraints": {}}, "resource_grant": None,
             "process": {"read_only_paths": [str(launch)]},
             "baseline_reference": {"launch": {"recipe_ref": str(launch)}}}
    changes = {"model": {"flags": {"tensor-parallel-size": {"op": "set", "value": 1},
                                     "data-parallel-size": {"op": "set", "value": dp}}}}
    parameters = {"model": {"tensor-parallel-size": "value", "data-parallel-size": "value"}}
    candidate = apply_changes(baseline, changes, parameters, brief)
    assert candidate["nodes"][0]["cards"] == [2, 3]
    assert candidate["services"][0]["cards"] == [2, 3][:dp]
    original = deepcopy(recipe)
    update_resolved(recipe, baseline, candidate)
    _sync_serve_args(recipe, original, [])
    request = _request(recipe)
    plan, _ = deploy.to_plan(request, SITE)
    instance = plan["deployment"]["instances"][0]
    assert instance["placement"]["devices"] == [2, 3][:dp]
    assert instance["launch"]["args"]["tensor-parallel-size"] == 1
    assert instance["launch"]["args"]["data-parallel-size"] == dp
