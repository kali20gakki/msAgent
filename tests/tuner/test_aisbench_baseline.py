import json
import os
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
    (False, "total", 47, "VERIFIED", False),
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
    (198, "VERIFIED", 512, False),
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
            "dataset": "gpqa_diamond", "accuracy_pct": 0.0, "num_samples": 198, "max_out_len": 3072,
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
                "python": str(python), "gpqa_dataset_dir": str(tmp_path)}
    resolved = {"aisbench_args": settings, "serve_args": {"max_model_len": 4096}}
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
    assert tester["host"] == control["host"] == "local"
    assert not {"container", "container_work_root"} & tester.keys()
    assert request["evaluation"]["service"]["endpoint"] == SERVICE["endpoint"]
    for document, keys in ((control, ("allowed_root", "python")),
                           (tester, ("work_root", "host_python", "model_path")),
                           (request["deliverables"], ("local_dir",))):
        for key in keys:
            if key in document:
                document[key] = os.path.splitdrive(Path(document[key]).resolve().as_posix())[1]
    checked = validate(request)
    assert checked["valid"], checked["issues"]


def test_eval_order_requires_docker(dispatch_inputs, monkeypatch):
    root, resolved, session = dispatch_inputs
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path != Path("/.dockerenv") and original_exists(path))
    with pytest.raises(ValueError, match="inside the same Docker container"):
        baseline._request(root, "perf", resolved, session, spec={})


def test_gpqa_dispatch_uses_configured_cap_and_preserves_baseline_cap_for_candidate(dispatch_inputs):
    root, resolved, session = dispatch_inputs
    settings = resolved["aisbench_args"]
    spec = {"concurrency": 4}

    default = baseline._request(root, "acc", resolved, session, spec=spec)
    assert default["evaluation"]["dataset"]["scope"] == "full"
    frozen = default["evaluation"]["params"]
    assert frozen["max_out_len"] == 512

    settings["accuracy_max_out_len"] = 1024
    override = baseline._request(root, "acc", resolved, session, spec=spec)
    assert override["evaluation"]["params"]["max_out_len"] == 1024
    candidate = baseline._request(root, "acc", resolved, {"id": "candidate"}, spec=spec, accuracy_load=frozen)
    assert candidate["evaluation"]["params"]["max_out_len"] == 512
    for invalid in (True, 15, 3073):
        settings["accuracy_max_out_len"] = invalid
        with pytest.raises(ValueError, match="aisbench.accuracy_max_out_len"):
            baseline._request(root, "acc", resolved, session, spec=spec)
    resolved["serve_args"]["max_model_len"] = 1400
    with pytest.raises(ValueError, match="frozen GPQA output limit"):
        baseline._request(root, "acc", resolved, {"id": "candidate"}, spec=spec, accuracy_load=frozen)


@pytest.mark.parametrize("prior", [None, "draft", "envelope", "runtime", "delivery", "workload"])
def test_baseline_repairs_only_undispatched_draft_and_replays_result(tmp_path, monkeypatch, prior):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import top_input

    runtime = tmp_path / "a" / "case"
    delivery = tmp_path / "baseline/aisbench/delivery"
    top = tmp_path / "baseline/aisbench/perf/top_input.json"
    delivery.mkdir(parents=True)
    params = {"steady_state": True, "concurrency": 2}
    request = {"task": {"id": "case"}, "nodes": {"control": {"allowed_root": str(runtime.parent)}},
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
        envelope = json.loads((folder / "aisbench-task.json").read_text(encoding="utf-8"))
        assert "First dispatch" in _prompt
        assert baseline.read(Path(envelope["top_input"])) == request
        case, normalized = runtime / "stage-result.json", runtime / "normalized.json"
        atomic_write_json(case, {"task_id": task_id, "service_id": "original", "case_id": "perf",
                                 "evaluation_type": "perf", "performance_validity": "VERIFIED",
                                 "actual_load": {"planned": params}, "performance": {"groups": [
                                     {"stage": "stable", "status": "VERIFIED", "requests": 10}]}})
        atomic_write_json(normalized, {"metric_stage": "stable", "output_throughput": 20})
        doc = report("perf")
        doc["perf"] = [{"case_id": "perf", "result": str(case), "normalized": str(normalized),
                        "performance_validity": "VERIFIED", "metric_stage": "stable"}]
        atomic_write_json(Path(envelope["output"]["report"]), doc)

    monkeypatch.setattr(baseline, "_run_role", invoke)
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
