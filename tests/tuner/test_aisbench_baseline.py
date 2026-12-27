import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tuner.executors import aisbench_baseline as baseline
from tuner.state.artifacts import atomic_write_json
from tuner.tasks.model import RunnerContext, Task


SERVICE = {"service_id": "original", "endpoint": "http://127.0.0.1:8000", "model": "model"}


def report(mode):
    return {"task_id": "case", "eval_mode": mode, "service": {**SERVICE, "healthy_after": True},
            "status": {"execution": "SUCCEEDED", "evidence": "COMPLETE", "validity": "VERIFIED",
                       "cleanup": "VERIFIED"}}


@pytest.mark.parametrize("steady,stage,count,validity,accepted", [
    (True, "stable", 10, "VERIFIED", True),
    (True, "stable", 2, "VERIFIED", False),
    (True, "stable", 48, "UNVERIFIED", False),
    (True, "total", 48, "VERIFIED", False),
    (False, "total", 48, "VERIFIED", True),
    (False, "total", 47, "VERIFIED", True),
    (False, "total", 48, "UNVERIFIED", False),
    (False, "stable", 48, "VERIFIED", False),
])
def test_perf_requires_verified_requested_window(tmp_path, steady, stage, count, validity, accepted):
    case, normalized = tmp_path / "stage-result.json", tmp_path / "normalized.json"
    params = {"steady_state": steady, "concurrency": 4, "formal_requests": 48}
    atomic_write_json(case, {"performance_validity": validity, "actual_load": {"planned": params},
                             "task_id": "case", "service_id": "original", "case_id": "perf", "evaluation_type": "perf",
                             "performance": {"groups": [{"stage": stage, "status": validity, "requests": count}]}})
    atomic_write_json(normalized, {"metric_stage": stage, "output_throughput": 20, "median_ttft_ms": 8})
    doc = report("perf")
    doc["perf"] = [{"case_id": "perf", "result": str(case), "normalized": str(normalized),
                    "performance_validity": validity, "metric_stage": stage}]
    if accepted:
        metrics = baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params)
        assert metrics["throughput_median"] == 20 and metrics["noise_band_pct"] is None
        assert metrics["metric_stage"] == stage
    else:
        with pytest.raises(ValueError, match="verified (stable|total) window"):
            baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params)


@pytest.mark.parametrize("cleanup,alive,accepted", [
    ("NOT_APPLICABLE", True, True), ("NOT_APPLICABLE", False, False), ("VERIFIED", True, False),
])
def test_deploy_and_eval_accepts_a_verified_result_with_retained_service(tmp_path, cleanup, alive, accepted):
    case, normalized = tmp_path / "stage-result.json", tmp_path / "normalized.json"
    params = {"steady_state": False, "formal_requests": 48}
    atomic_write_json(case, {"task_id": "case", "service_id": "original", "case_id": "perf",
                             "evaluation_type": "perf", "performance_validity": "VERIFIED",
                             "actual_load": {"planned": params}, "performance": {"groups": [
                                 {"stage": "total", "status": "VERIFIED", "requests": 48}]}})
    atomic_write_json(normalized, {"metric_stage": "total", "output_throughput": 20})
    doc = report("perf")
    doc["status"]["cleanup"] = cleanup
    doc["service"].update(deployed=True, retained=True, runtime_alive=alive)
    doc["perf"] = [{"case_id": "perf", "result": str(case), "normalized": str(normalized),
                    "performance_validity": "VERIFIED", "metric_stage": "total"}]
    if accepted:
        assert baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params, retain=True)["throughput_median"] == 20
    else:
        with pytest.raises(ValueError, match="retained|not verified"):
            baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params, retain=True)


@pytest.mark.parametrize("samples,validity,max_out_len,accepted", [
    (198, "VERIFIED", 3072, True),
    (197, "VERIFIED", 3072, False),
    (198, "UNVERIFIED", 3072, False),
    (198, "VERIFIED", 512, True),
])
def test_gpqa_accepts_only_verified_full_dataset_native_results(tmp_path, samples, validity, max_out_len, accepted):
    paths = [tmp_path / name for name in ("stage-result.json", "accuracy-evidence.json", "result.jsonl")]
    params = {"max_out_len": 3072}
    atomic_write_json(paths[0], {"accuracy_validity": validity, "actual_load": {"max_out_len": max_out_len},
                                 "task_id": "case", "service_id": "original", "case_id": "gpqa", "evaluation_type": "acc",
                                 "accuracy": {"value": 0.0, "unit": "percent", "dataset": "gpqa_diamond",
                                              "num_samples": samples}})
    for path in paths[1:]:
        path.write_text("{}\n", encoding="utf-8")
    doc = report("acc")
    doc["accuracy"] = {"case_id": "gpqa", "evidence": list(map(str, paths)), "validity": "VERIFIED"}
    if accepted:
        assert baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params) == {
            "dataset": "gpqa_diamond", "accuracy_pct": 0.0, "num_samples": 198, "max_out_len": max_out_len,
        }
    else:
        with pytest.raises(ValueError, match="full-dataset"):
            baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params)


@pytest.fixture
def dispatch_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(".")
    python = tmp_path / "tester-python"
    python.touch()
    python.with_name("ais_bench.exe" if os.name == "nt" else "ais_bench").touch()
    (tmp_path / "gpqa_diamond.csv").touch()
    original_read = Path.read_text
    original_exists = Path.exists

    def read_text(path, *args, **kwargs):
        if path == Path("/etc/machine-id"):
            return "0" * 32
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "exists", lambda path: path == Path("/.dockerenv") or original_exists(path))
    monkeypatch.delenv("HOSTNAME", raising=False)
    session = {"id": "original"}
    atomic_write_json(root / baseline.PERF_PATH, {"service_session": session, "throughput_median": 20})
    settings = {"host": "127.0.0.1", "port": 8000, "model_name": "model", "model_path": str(tmp_path),
                "gpqa_dataset_dir": str(tmp_path)}
    executable = python.with_name("ais_bench.exe" if os.name == "nt" else "ais_bench")
    resolved = {
        "aisbench_args": settings,
        "serve_args": {"max_model_len": 40960},
        "environment": {
            "schema_version": "environment/2",
            "source": "test",
            "profiles": {"cli_runtime": {"python": baseline.sys.executable},
                         "aisbench_env": {"python": str(python), "aisbench": str(executable)}},
            "unverified": [],
        },
    }
    return root, resolved, session


@pytest.mark.parametrize("mode,configured_stage", [("perf", None), ("perf", "total"), ("acc", "total")])
@pytest.mark.parametrize("candidate", [False, True])
def test_generated_eval_orders_pass_native_contract(dispatch_inputs, mode, configured_stage, candidate):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate

    root, resolved, session = dispatch_inputs
    if configured_stage is not None:
        resolved["aisbench_args"]["performance_metric_stage"] = configured_stage
    spec = {"concurrency": 4, "input_tokens": 128, "output_tokens": 32, "formal_requests": 40, "steady_state": True}
    request = baseline._request(root, mode, resolved, session, spec=spec,
                                service_prefix="candidate" if candidate else "baseline",
                                accuracy_load={"concurrency": 4, "max_out_len": 512} if candidate and mode == "acc" else None,
                                timeout_seconds=600 if candidate else None)
    params = request["evaluation"]["params"]
    if mode == "perf":
        assert params["steady_state"] is (configured_stage != "total")
    else:
        assert "steady_state" not in params
    # The native contract checks POSIX paths; translate only filesystem paths on the test host.
    tester = request["evaluation"]["tester"]
    control = request["nodes"]["control"]
    envs = request["envs"]
    assert tester["host"] == control["host"] == baseline.socket.gethostname()
    assert envs["cli_runtime"]["python"] == baseline.sys.executable
    assert envs["aisbench_env"]["python"] == resolved["environment"]["profiles"]["aisbench_env"]["python"]
    assert not {"python", "aisbench", "environment"} & tester.keys()
    assert not {"container", "container_work_root"} & tester.keys()
    assert request["evaluation"]["service"]["endpoint"] == SERVICE["endpoint"]
    for document, keys in ((control, ("allowed_root",)),
                           (tester, ("work_root", "model_path")),
                           (request["deliverables"], ("local_dir",))):
        for key in keys:
            if key in document:
                document[key] = os.path.splitdrive(Path(document[key]).resolve().as_posix())[1]
    for entry in envs.values():
        entry["python"] = os.path.splitdrive(Path(entry["python"]).resolve().as_posix())[1]
    checked = validate(request)
    assert checked["valid"], checked["issues"]


def test_aisbench_env_drives_the_tester(dispatch_inputs, tmp_path):
    """tester 环境只取 environment/2 的 aisbench_env。"""
    root, resolved, session = dispatch_inputs
    bench = tmp_path / "bench"
    bench.mkdir()
    python = bench / "python"
    python.touch()
    executable = bench / ("ais_bench.exe" if os.name == "nt" else "ais_bench")
    executable.touch()
    resolved["environment"] = {
        "schema_version": "environment/2",
        "source": "test",
        "profiles": {"cli_runtime": {"python": baseline.sys.executable},
                     "aisbench_env": {"python": str(python), "aisbench": str(executable),
                                       "environment": {"PATH": "/bench/bin"}}},
        "unverified": [],
    }
    request = baseline._request(root, "perf", resolved, session, spec={})
    env = request["envs"]["aisbench_env"]
    assert env["python"] == str(python.absolute())
    assert env["environment"] == {"PATH": "/bench/bin"}
    assert "python" not in request["evaluation"]["tester"]


def test_eval_order_requires_docker(dispatch_inputs, monkeypatch):
    root, resolved, session = dispatch_inputs
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path != Path("/.dockerenv") and original_exists(path))
    with pytest.raises(ValueError, match="inside the same Docker container"):
        baseline._request(root, "perf", resolved, session, spec={})


@pytest.mark.parametrize("configured_cap", [None, 8192, 65536])
def test_gpqa_dispatch_uses_configured_cap_and_preserves_baseline_cap_for_candidate(dispatch_inputs, configured_cap):
    root, resolved, session = dispatch_inputs
    settings = resolved["aisbench_args"]
    if configured_cap is not None:
        settings["accuracy_max_out_len"] = configured_cap
        resolved["serve_args"]["max_model_len"] = configured_cap + 8192
    spec = {"concurrency": 4}

    default = baseline._request(root, "acc", resolved, session, spec=spec)
    assert default["evaluation"]["dataset"]["scope"] == "full"
    frozen = default["evaluation"]["params"]
    assert frozen["max_out_len"] == (configured_cap or 512)

    settings["accuracy_max_out_len"] = 1024
    override = baseline._request(root, "acc", resolved, session, spec=spec)
    assert override["evaluation"]["params"]["max_out_len"] == 1024
    candidate = baseline._request(root, "acc", resolved, {"id": "candidate"}, spec=spec, accuracy_load=frozen)
    assert candidate["evaluation"]["params"]["max_out_len"] == (configured_cap or 512)
    for invalid in (True, 15, resolved["serve_args"]["max_model_len"] - 1024 + 1):
        settings["accuracy_max_out_len"] = invalid
        with pytest.raises(ValueError, match="aisbench.accuracy_max_out_len"):
            baseline._request(root, "acc", resolved, session, spec=spec)
    resolved["serve_args"]["max_model_len"] = 1400
    with pytest.raises(ValueError, match="frozen GPQA output limit"):
        baseline._request(root, "acc", resolved, {"id": "candidate"}, spec=spec, accuracy_load=frozen)


@pytest.mark.parametrize("summary", [None, {}, {"throughput_median": 0}, {"throughput_median": "unknown"}])
def test_gpqa_is_still_dispatched_when_perf_is_missing(dispatch_inputs, summary):
    root, resolved, session = dispatch_inputs
    path = root / baseline.PERF_PATH
    if summary is None:
        path.unlink()
    else:
        atomic_write_json(path, summary)
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    assert request["evaluation"]["params"]["timeout_seconds"] == 3600
    assert request["evaluation"]["dataset"]["scope"] == "full"


def test_gpqa_dispatch_rejects_missing_context_source(dispatch_inputs):
    root, resolved, session = dispatch_inputs
    resolved.pop("deployment", None)
    resolved["serve_args"].pop("max_model_len", None)
    with pytest.raises(ValueError, match="max-model-len or serve_args.max_model_len"):
        baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})


def test_gpqa_dispatch_defaults_to_greedy_and_merges_overrides(dispatch_inputs):
    """精度门默认 greedy（求稳定不摸高）；显式配置只覆盖同名键。"""
    root, resolved, session = dispatch_inputs
    settings = resolved["aisbench_args"]
    spec = {"concurrency": 4}

    default = baseline._request(root, "acc", resolved, session, spec=spec)
    assert default["evaluation"]["params"]["generation_kwargs"] == {
        "temperature": 0, "repetition_penalty": 1.1}

    settings["accuracy_generation_kwargs"] = {"temperature": 0.7}
    override = baseline._request(root, "acc", resolved, session, spec=spec)
    assert override["evaluation"]["params"]["generation_kwargs"] == {
        "temperature": 0.7, "repetition_penalty": 1.1}

    settings["accuracy_generation_kwargs"] = {"top_p": 0.8}
    merged = baseline._request(root, "acc", resolved, session, spec=spec)
    assert merged["evaluation"]["params"]["generation_kwargs"] == {
        "temperature": 0, "repetition_penalty": 1.1, "top_p": 0.8}

    settings["accuracy_generation_kwargs"] = {"repetition_penalty": 1.0}
    overridden = baseline._request(root, "acc", resolved, session, spec=spec)
    assert overridden["evaluation"]["params"]["generation_kwargs"] == {
        "temperature": 0, "repetition_penalty": 1.0}

    settings["accuracy_generation_kwargs"] = {"temperature": 1.0, "top_p": 0.95}
    explicit = baseline._request(root, "acc", resolved, session, spec=spec)
    assert explicit["evaluation"]["params"]["generation_kwargs"] == {
        "temperature": 1.0, "repetition_penalty": 1.1, "top_p": 0.95}

    settings["accuracy_generation_kwargs"] = "bad"
    with pytest.raises(ValueError, match="accuracy_generation_kwargs"):
        baseline._request(root, "acc", resolved, session, spec=spec)


def test_tester_freezes_trust_remote_code_from_service_or_tokenizer(dispatch_inputs):
    root, resolved, session = dispatch_inputs
    resolved["serve_command"] = ["vllm", "serve", "/models/model", "--trust-remote-code"]
    request = baseline._request(root, "perf", resolved, session, spec={
        "concurrency": 4, "input_tokens": 128, "output_tokens": 32,
        "formal_requests": 40, "steady_state": True,
    })
    assert request["evaluation"]["tester"]["trust_remote_code"] is True

    resolved.pop("serve_command")
    (Path.cwd() / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_chatglm.ChatGLM4Tokenizer", None]}}),
        encoding="utf-8")
    request = baseline._request(root, "perf", resolved, session, spec={
        "concurrency": 4, "input_tokens": 128, "output_tokens": 32,
        "formal_requests": 40, "steady_state": True,
    })
    assert request["evaluation"]["tester"]["trust_remote_code"] is True


def test_accuracy_api_mode_auto_selects_completion_without_chat_template(dispatch_inputs):
    root, resolved, session = dispatch_inputs
    settings = resolved["aisbench_args"]
    (Path.cwd() / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    dataset = request["evaluation"]["tester"]["datasets"]["gpqa"]
    assert dataset["task"] == "gpqa_gen_0_shot_str"
    assert dataset["api_mode"] == "completion"
    assert request["evaluation"]["dataset"] == {"id": "gpqa", "split": "diamond", "scope": "full"}


def test_accuracy_mode_completion_normalizes_chat_task(dispatch_inputs):
    root, resolved, session = dispatch_inputs
    settings = resolved["aisbench_args"]
    settings["accuracy_api_mode"] = "completion"
    settings["accuracy_task"] = "gpqa_gen_0_shot_cot_chat_prompt"
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    dataset = request["evaluation"]["tester"]["datasets"]["gpqa"]
    assert dataset["task"] == "gpqa_gen_0_shot_str"
    assert dataset["api_mode"] == "completion"


def test_capacity_reads_deployment_argv_not_stale_top_level_serve_args(dispatch_inputs):
    """deployment 模式下 GPQA 容量取 deployment argv 的 max-model-len，不吃顶层 serve_args。

    真机实锤（1.95 11301438/12010110）：PD 起服按 deployment argv --max-model-len
    8000 跑，顶层 serve_args.max_model_len=5120 是单机形态的残留值——旧算式
    min(顶层-1024, 32768)=4096 把 accuracy_max_out_len 顶死，真实容量 8000-1024=6976
    够不着。修法＝deployment 在场时容量只认 deployment argv（顶层值是它派生时的
    过期影子，不是权威面）。
    """
    root, resolved, session = dispatch_inputs
    resolved["deployment"] = {"schema_version": "model-service-v1", "mechanism": "single",
        "endpoint": {"service": "prefill", "host": "127.0.0.1", "port": 8100, "model": "model"},
        "nodes": [{"id": "n", "host": "h", "transport": "local", "python": "/usr/bin/python3",
                   "workspace": "/srv/tuner-work/services", "cards": [0], "runtime_device_ids": [0],
                   "ports": [8000, 8100, 8101]}],
        "services": [
        {"id": "prefill", "node": "n", "role": "model", "cards": [0], "ports": [8100],
         "readiness": {"kind": "http", "url": "http://127.0.0.1:8100/v1/models"},
         "argv": ["vllm", "serve", "--max-model-len", "8000"]},
        {"id": "decode", "node": "n", "role": "model", "cards": [0], "ports": [8101],
         "readiness": {"kind": "http", "url": "http://127.0.0.1:8101/v1/models"},
         "argv": ["vllm", "serve", "--max-model-len=8000"]},
    ]}
    resolved["serve_args"]["max_model_len"] = 5120  # 过期顶层残留（真实服务按 8000 跑）
    resolved["aisbench_args"]["accuracy_max_out_len"] = 6976
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    assert request["evaluation"]["params"]["max_out_len"] == 6976, (
        "deployment argv 8000 是权威面——6976=8000-1024 必须放行"
    )
    # 顶层残留值只兜底：deployment 不在场时仍按旧算式
    del resolved["deployment"]
    resolved["aisbench_args"]["accuracy_max_out_len"] = 4096
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    assert request["evaluation"]["params"]["max_out_len"] == 4096
    resolved["aisbench_args"]["accuracy_max_out_len"] = 4097
    with pytest.raises(ValueError, match="accuracy_max_out_len"):
        baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})


def test_restart_reconciles_only_service_identity(dispatch_inputs):
    """冻结单与现请求只差服务身份面＝重起可调和；workload 面变了照旧拒。

    真机实锤（1.95 11301438 resume --unblock）：服务释放后重起，会话身份哈希
    必变，冻结 gpqa 单里的 evaluation.service.service_id 对不上新会话——这不
    是评测口径漂移，是「同配置新进程」的服务面事实。endpoint/model 跟着登记
    漂移同面放行；params（workload）与 tester 面逐项等价才可调和。
    """
    root, resolved, session = dispatch_inputs
    request = baseline._request(root, "acc", resolved, session, spec={"concurrency": 4})
    request["constraints"] = []
    drifted = {**request, "evaluation": {**request["evaluation"], "service": {
        **request["evaluation"]["service"], "service_id": "baseline-oldsession",
        "endpoint": "http://127.0.0.1:8000", "model": "model"}}}
    assert baseline._restart_reconciles(drifted, request), (
        "只差 service/身份面：重起后的新会话必须能按原冻结单续派"
    )
    workload = {**request, "evaluation": {**request["evaluation"],
                "params": {**request["evaluation"]["params"], "concurrency": 8}}}
    assert not baseline._restart_reconciles(workload, request), (
        "workload 面被改过：重起救不了口径漂移，照旧拒"
    )
    tester = {**request, "evaluation": {**request["evaluation"],
              "tester": {**request["evaluation"]["tester"], "python": "/other/python"}}}
    assert not baseline._restart_reconciles(tester, request), (
        "tester 面被改过：同样拒"
    )
    draft = {k: v for k, v in request.items() if k != "constraints"}
    assert not baseline._restart_reconciles(draft, request), (
        "旧版未派单草稿（无 constraints 键）走 _undispatched 窄通道，不在此面误吞"
    )


def test_relaunch_accepts_single_machine_serve_command(dispatch_inputs):
    """重起守卫双向对照：冻结配方的受理面。

    真机实锤（1.95 验证 run 4 resume）：单机混部 run 的 resolved 无 deployment
    段（起服走 AISBench 派单），配方只冻结在 serve_command——守卫只认
    deployment 时 resume 死于 'Original service is not healthy'。修后
    serve_command 形态照常受理；两配方都缺时仍退回 None（无配方可重起）。
    """

    class _Manager:
        def __init__(self):
            self.calls = []

        def start_resolved(self, resolved, *, health_timeout_sec="recipe"):
            self.calls.append((bool(resolved.get("deployment")),
                               bool(resolved.get("serve_command")), health_timeout_sec))
            return {"session_id": "relaunched-s1"}

    root, resolved, _ = dispatch_inputs
    manager = _Manager()
    deps = SimpleNamespace(service_manager=lambda: manager, service_ok=lambda _port: True)
    resolved["serve_command"] = ["vllm", "serve", "model", "--port", "8000"]
    session = baseline._relaunch_service(deps, resolved)
    assert session == {"id": "relaunched-s1", "deployment": None, "relaunched": True}
    # 健康等窗走缺省 "recipe"＝不吃 900 秒缺省，按配方自身的 health_timeout_seconds
    assert manager.calls == [(False, True, "recipe")]
    # 双配方皆缺＝无冻结配方可重起，退回 None 且不触起服
    manager.calls.clear()
    assert baseline._relaunch_service(deps, {}) is None
    assert manager.calls == []
    # 服务没起健康＝重起失败，同样 None
    manager.calls.clear()
    assert baseline._relaunch_service(
        SimpleNamespace(service_manager=lambda: manager, service_ok=lambda _port: False),
        resolved) is None
    assert manager.calls == [(False, True, "recipe")]


def test_relaunch_service_applies_aisbench_launch_env(dispatch_inputs, monkeypatch):
    """重起服务必须复用首次 AISBench 派单的 HCCL/网络环境。"""
    from tuner.executors import aisbench_deploy

    root, resolved, _ = dispatch_inputs
    resolved["serve_command"] = ["vllm", "serve", "model", "--port", "8000"]
    resolved["env"] = {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3"}
    launch_env = {"HCCL_IF_BASE_PORT": "64023", "HCCL_IF_IP": "192.0.2.10",
                  "VLLM_HOST_IP": "192.0.2.10", "HCCL_SOCKET_IFNAME": "eth0"}
    monkeypatch.setattr(baseline, "_site", lambda _root, _resolved: {"site": True})
    monkeypatch.setattr(aisbench_deploy, "translate",
                        lambda _resolved, *, task_id, site: {"task_id": task_id})
    monkeypatch.setattr(aisbench_deploy, "to_plan",
                        lambda _request, _site: ({"deployment": {"instances": [
                            {"launch": {"env": launch_env}}]}}, {}))

    class _Manager:
        def __init__(self):
            self.seen = None

        def start_resolved(self, resolved, *, health_timeout_sec="recipe"):
            self.seen = resolved
            return {"session_id": "relaunched-env"}

    manager = _Manager()
    deps = SimpleNamespace(service_manager=lambda: manager, service_ok=lambda _port: True)
    session = baseline._relaunch_service(deps, resolved, root=root)
    assert session == {"id": "relaunched-env", "deployment": None, "relaunched": True}
    assert manager.seen["env"] == {**resolved["env"], **launch_env}


def test_service_session_checks_registry_with_aisbench_launch_env(dispatch_inputs, monkeypatch):
    """精度批次内复用重起服务时，登记配方比对也要并入 AISBench 派生 env。"""
    from tuner.executors import aisbench_deploy

    root, resolved, _ = dispatch_inputs
    resolved["serve_command"] = ["vllm", "serve", "model", "--port", "8000"]
    resolved["env"] = {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}
    launch_env = {"HCCL_IF_BASE_PORT": "64023", "HCCL_IF_IP": "192.0.2.10",
                  "VLLM_HOST_IP": "192.0.2.10", "HCCL_SOCKET_IFNAME": "eth0"}
    monkeypatch.setattr(baseline, "_site", lambda _root, _resolved: {"site": True})
    monkeypatch.setattr(aisbench_deploy, "translate",
                        lambda _resolved, *, task_id, site: {"task_id": task_id})
    monkeypatch.setattr(aisbench_deploy, "to_plan",
                        lambda _request, _site: ({"deployment": {"instances": [
                            {"launch": {"env": launch_env}}]}}, {}))
    seen = {}

    def fake_snapshot(_deps, use_resolved):
        seen["env"] = use_resolved.get("env")
        return {"session_id": "relaunched-env", "plan_sha256": "p", "receipts": {}}

    monkeypatch.setattr(baseline, "_deployment_snapshot", fake_snapshot)
    deps = SimpleNamespace(run_dir=root, service_ok=lambda _port: True)
    session = baseline._service_session(deps, resolved, root=root, relaunch=False)
    assert session == {"id": "relaunched-env", "deployment": {"session_id": "relaunched-env",
                                                               "plan_sha256": "p", "services": {}}}
    assert seen["env"] == {**resolved["env"], **launch_env}


@pytest.mark.parametrize("prior", [None, "draft", "envelope", "runtime", "delivery", "workload"])
def test_baseline_repairs_only_undispatched_draft_and_replays_result(tmp_path, monkeypatch, prior):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import top_input

    runtime = tmp_path / "a" / "case"
    delivery = tmp_path / "baseline/aisbench/delivery"
    top = tmp_path / "baseline/aisbench/perf/top_input.json"
    delivery.mkdir(parents=True)
    params = {"steady_state": True, "concurrency": 2}
    request = {"task": {"id": "case"}, "nodes": {"control": {"host": "tester", "python": "/usr/bin/python3",
                                                            "allowed_root": str(runtime.parent)}},
               "deliverables": {"local_dir": str(delivery)}, "constraints": [],
               "evaluation": {"service": SERVICE, "params": params, "tester": {}}}
    if prior:
        draft = {k: v for k, v in request.items() if k != "constraints"}
        draft["evaluation"] = {**request["evaluation"], "service": {**SERVICE, "service_id": "released"}}
        if prior == "workload":
            draft["evaluation"]["params"] = {**params, "concurrency": 8}
        atomic_write_json(top, draft)
        (delivery / "case").mkdir()
        if prior == "envelope":
            atomic_write_json(top.with_name("aisbench-task.json"), {})
        elif prior == "runtime":
            runtime.mkdir(parents=True)
        elif prior == "delivery":
            atomic_write_json(delivery / "case/aisbench-report.json", {})
    monkeypatch.setattr(top_input, "validate", lambda _: {"valid": True})
    monkeypatch.setattr(baseline, "_request", lambda *_, **__: request)
    monkeypatch.setattr(baseline, "_service_session", lambda *_, **__: {"id": "original"})
    calls = []

    async def invoke(_config, _root, folder, _prompt, task_id, _timeout):
        calls.append(task_id)
        assert "First dispatch" in _prompt
        assert str(top) in _prompt
        assert str(delivery / "case/control.json") in _prompt
        assert baseline.read(top) == request
        assert not (folder / "aisbench-task.json").exists()
        atomic_write_json(runtime / "finished.json", {"throughput_median": 20})

    monkeypatch.setattr(baseline, "_run_role", invoke)
    monkeypatch.setattr(baseline.aisbench_baseline_result, "collect", lambda *_a, **_kw: (
        {"schema_version": "task-summary/1"}, baseline.read(runtime / "finished.json"), [],
    ))
    # 本用例验的是「冻结派单的恢复语义」，与起服方式无关：走 eval_only 对已有
    # 服务评测（perf 缺省会走 deploy_and_eval，那需要容器现场）。
    context = RunnerContext(Task("perf", baseline.PERF, "BASELINE", 1, {"resolved": {}, "eval_only": True}), tmp_path)
    deps = SimpleNamespace(run_dir=tmp_path)
    first = baseline.execute(context, deps, "perf")
    if prior not in (None, "draft"):
        assert not first.ok and "Frozen baseline evaluation differs" in first.error
        assert baseline.read(top) == draft and not calls
        return
    assert first.ok, first.error
    (tmp_path / baseline.PERF_PATH).unlink()
    replayed = baseline.execute(context, deps, "perf")
    assert replayed.ok, replayed.error
    assert calls == ["case"]
    assert replayed.metrics == first.metrics


@pytest.mark.parametrize("item", ["performance", "accuracy"])
def test_post_run_eval_uses_native_inputs_and_registered_candidate(dispatch_inputs, item):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import stage_inputs, top_input
    from tuner.executors import post_run_aisbench

    root, resolved, _ = dispatch_inputs
    root = root.resolve()
    workspace = root / "verify"
    workspace.mkdir()
    mode = "perf" if item == "performance" else "acc"
    atomic_write_json(root / "bench_spec.json", {"perf": {"concurrency": 4, "input_tokens": 128,
        "output_tokens": 32, "formal_requests": 40}})
    service = {"service_id": "owned", "endpoint": "http://192.0.2.11:8100", "model": "candidate",
               "health_path": "/healthcheck", "ownership": "owned"}
    args = (root, workspace, {"invocation_id": "invoke"}, item, resolved,
            {"session_id": "owned", "service": service}, time.time() + 120)
    validate = top_input.validate

    def posix(path):
        return os.path.splitdrive(Path(path).resolve().as_posix())[1]

    def for_linux(document):
        from copy import deepcopy

        doc = deepcopy(document)
        for obj, keys in ((doc["nodes"]["control"], ("allowed_root",)),
                          (doc["deliverables"], ("local_dir",)),
                          (doc["evaluation"]["tester"], ("work_root", "model_path"))):
            for key in keys:
                obj[key] = posix(obj[key])
        for entry in doc["envs"].values():
            entry["python"] = posix(entry["python"])
        if mode == "acc":
            dataset = doc["evaluation"]["tester"]["datasets"]["gpqa"]
            dataset["path"] = posix(dataset["path"])
        return doc

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(top_input, "validate", lambda doc: validate(for_linux(doc)))
        request, top, control, prepared = post_run_aisbench.prepare(*args)
        assert post_run_aisbench.prepare(*args) == (request, top, control, prepared)
    assert request["task"]["action"] == "eval_only"
    assert request["evaluation"]["service"] == {k: v for k, v in service.items() if k != "ownership"}
    task_id = request["task"]["id"]
    assert control == workspace / task_id / "control.json"
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments

    native_input = baseline.read(prepared)
    assert Path(native_input["destination"]).parent == control.parent
    native_input["tester"] = environments.tester_binding(request["envs"], request["evaluation"]["tester"])
    native_input["tester"].update(work_root=posix(native_input["tester"]["work_root"]),
                                  model_path=posix(native_input["tester"]["model_path"]),
                                  python=posix(native_input["tester"]["python"]),
                                  aisbench=posix(native_input["tester"]["aisbench"]))
    if mode == "acc":
        dataset = native_input["tester"]["datasets"]["gpqa"]
        dataset["path"] = posix(dataset["path"])
    native = stage_inputs.prepare(native_input)
    plan = baseline.read(Path(native["plan"]))
    assert plan["service"]["service_id"] == "owned"
    assert plan["service"]["permissions"] == {"release": False, "restart": False, "reset_cache": False}
    case, = plan["cases"]
    if mode == "acc":
        assert case["dataset_id"] == "gpqa" and "num_prompts" not in case
    else:
        assert case["dataset_id"] == "synthetic" and case["reset_cache"] is False


def test_final_bench_isolates_task_id_delivery_and_service_record(dispatch_inputs, monkeypatch):
    from tuner.executors import aisbench_baseline as baseline
    from tuner.resources import service as svc_mod
    from tuner.state.artifacts import atomic_write_json

    root, resolved, _ = dispatch_inputs
    root = root.resolve()

    base_tid = svc_mod.baseline_task_id(root)
    fb_tid = svc_mod.baseline_task_id(root, scope="final_bench")
    assert fb_tid != base_tid and fb_tid.startswith("fb-")
    assert svc_mod.pd_task_id(root, scope="final_bench") != svc_mod.pd_task_id(root)

    # Simulate BASELINE service already released before FINAL_BENCH runs.
    base_rt = root / "a" / base_tid
    base_rt.mkdir(parents=True)
    atomic_write_json(base_rt / "service.json", {"ownership": "owned", "service_id": "base-svc"})
    atomic_write_json(base_rt / "tuner-release-confirmed.json", {"service_id": "base-svc", "task_state": "RELEASED"})
    assert svc_mod.aisbench_service_record(root) is None

    # Simulate FINAL_BENCH service deployed and owned.
    fb_rt = root / "a" / fb_tid
    fb_rt.mkdir(parents=True)
    fb_service = {
        "ownership": "owned",
        "service_id": "fb-owned-svc",
        "endpoint": "http://127.0.0.1:8000",
        "model": "qwen",
        "health_path": "/v1/models",
    }
    atomic_write_json(fb_rt / "service.json", fb_service)
    found = svc_mod.aisbench_service_record(root)
    assert found == (fb_rt, fb_service)

    # _site deliverables_dir points to final_bench/aisbench/delivery when provided.
    orig_read_text = Path.read_text
    monkeypatch.setattr(baseline, "_machine_id", lambda: "0" * 32)
    monkeypatch.setattr(baseline, "_container_address", lambda: ("127.0.0.1", "eth0"))
    monkeypatch.setattr(Path, "exists", lambda self: self == Path("/.dockerenv") or os.path.exists(self))
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: ("0::/docker/" + "a" * 64 + "\n") if self == Path("/proc/self/cgroup") else orig_read_text(self, *a, **kw),
    )
    # Model the container paths even when running the test on Windows.
    from copy import deepcopy

    container = deepcopy(resolved)
    profiles = container["environment"]["profiles"]
    profiles["cli_runtime"]["python"] = "/venv/bin/python"
    profiles["aisbench_env"]["python"] = "/aisbench/bin/python"
    monkeypatch.setattr(baseline, "_require_control_runtime", lambda _: None)
    container["serving_env_delta"] = {"HCCL_OP_EXPANSION_MODE": "AIV"}
    site = baseline._site(root, container, deliverables_dir=str(root / "final_bench/aisbench/delivery"))
    assert site["serving_env_delta"] == container["serving_env_delta"]
    assert "HCCL_OP_EXPANSION_MODE" not in site["aisbench_environment"]
    assert site["deliverables_dir"] == str(root / "final_bench/aisbench/delivery")

    # _request for final-bench GPQA reuses the deployed FINAL_BENCH service_id.
    atomic_write_json(root / "bench_spec.json", {"perf": {"concurrency": 4, "input_tokens": 128,
        "output_tokens": 32, "formal_requests": 40}})
    atomic_write_json(root / "final_bench/e2e/perf_summary.json", {
        "throughput_median": 100.0, "service_session": {"id": "fb-owned-svc"},
    })
    req = baseline._request(
        root,
        "acc",
        resolved,
        {"id": "fb-owned-svc"},
        task_id="fba",
        delivery=root / "final_bench/aisbench/delivery",
        service_prefix="final-bench",
        perf_path="final_bench/e2e/perf_summary.json",
    )
    assert req["evaluation"]["service"]["service_id"] == "fb-owned-svc"


def test_pd_deployment_capacity_ignores_unused_serve_args_default(dispatch_inputs, monkeypatch):
    root, resolved, session = dispatch_inputs
    resolved["serve_args"]["max_model_len"] = 5120
    resolved["deployment"] = {
        "services": [
            {"id": "prefill", "argv": ["vllm", "serve", "m", "--max-model-len", "8000"]},
            {"id": "decode", "argv": ["vllm", "serve", "m", "--max-model-len=8000"]},
        ]
    }
    resolved["aisbench_args"]["accuracy_max_out_len"] = 6000
    import domain_agents.common.model_service.inputs as ms_inputs
    monkeypatch.setattr(ms_inputs, "benchmark_inputs", lambda *_: {})
    order = baseline._request(root, "acc", resolved, session, spec={"concurrency": 16})
    assert order["evaluation"]["params"]["max_out_len"] == 6000


def test_python_prefix_reads_the_target_interpreter_environment():
    """_python_prefix 返回目标解释器自己的 venv 根，而不是基础解释器路径。"""
    assert Path(baseline._python_prefix(sys.executable)) == Path(sys.prefix)


def test_cli_runtime_accepts_another_entry_of_the_same_venv(monkeypatch):
    """同一 venv 的不同入口（python / python3）属于同一环境。"""
    monkeypatch.setattr(baseline, "_python_prefix", lambda _python: sys.prefix)
    baseline._require_control_runtime("/opt/msagent/.venv/bin/python3")


def test_cli_runtime_rejects_a_different_venv_even_with_the_same_base_python(monkeypatch):
    """不同 venv 即使解析到同一个基础解释器，也必须拒绝。"""
    monkeypatch.setattr(baseline, "_python_prefix", lambda _python: sys.prefix + "-other")
    with pytest.raises(ValueError, match="同一 venv"):
        baseline._require_control_runtime("/tmp/other-venv/bin/python")


def test_python_prefix_rejects_an_unrunnable_interpreter(tmp_path):
    with pytest.raises(ValueError, match="无法执行"):
        baseline._python_prefix(str(tmp_path / "missing-python"))


def test_baseline_session_identity_holds_on_deploy_path(monkeypatch, tmp_path):
    monkeypatch.setattr(
        baseline, "_deployed_identity",
        lambda *_: {"service_id": "svc-1", "endpoint": "http://h:1", "model": "m"},
    )
    current = baseline._current_session(None, {}, tmp_path, "bd-1", object())
    expected = baseline._session_of({"service_id": "svc-1"})
    assert baseline._same_session(current, expected)
    assert current["id"] == "svc-1"


def test_baseline_session_identity_holds_on_eval_only_path(monkeypatch, tmp_path):
    monkeypatch.setattr(baseline, "_service_session", lambda *_, **__: {"id": "original"})
    current = baseline._current_session(None, {}, tmp_path, "bp", None)
    assert baseline._same_session(current, {"id": "original"})


def test_baseline_session_identity_reports_real_change(monkeypatch, tmp_path):
    monkeypatch.setattr(baseline, "_deployed_identity", lambda *_: {"service_id": "svc-2"})
    current = baseline._current_session(None, {}, tmp_path, "bd-1", object())
    assert not baseline._same_session(current, baseline._session_of({"service_id": "svc-1"}))
