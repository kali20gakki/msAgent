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


@pytest.mark.parametrize("stage,valid,count", [("stable", True, 10), ("total", False, 10), ("stable", False, 2)])
def test_perf_requires_verified_stable_window(tmp_path, stage, valid, count):
    case, normalized = tmp_path / "stage-result.json", tmp_path / "normalized.json"
    params = {"steady_state": True, "concurrency": 2}
    atomic_write_json(case, {"performance_validity": "VERIFIED", "actual_load": {"planned": params},
                             "task_id": "case", "service_id": "original", "case_id": "perf", "evaluation_type": "perf",
                             "performance": {"groups": [{"stage": stage, "status": "VERIFIED", "requests": count}]}})
    atomic_write_json(normalized, {"metric_stage": stage, "output_throughput": 20, "median_ttft_ms": 8})
    doc = report("perf")
    doc["perf"] = [{"case_id": "perf", "result": str(case), "normalized": str(normalized),
                    "performance_validity": "VERIFIED", "metric_stage": stage}]
    if valid:
        metrics = baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params)
        assert metrics["throughput_median"] == 20 and metrics["noise_band_pct"] is None
    else:
        with pytest.raises(ValueError, match="stable window"):
            baseline._normalize(doc, "perf", "case", tmp_path, SERVICE, params)


@pytest.mark.parametrize("samples,truncated,valid", [
    (198, 9, True), (198, 10, True), (198, 198, True),
    (197, 0, False), (198, None, False), (198, -1, False), (198, 199, False),
])
def test_gpqa_requires_full_dataset_but_records_high_truncation(tmp_path, samples, truncated, valid):
    paths = [tmp_path / name for name in ("stage-result.json", "truncation.json", "accuracy-evidence.json", "result.jsonl")]
    params = {"max_out_len": 3072}
    atomic_write_json(paths[0], {"accuracy_validity": "VERIFIED", "actual_load": params,
                                 "task_id": "case", "service_id": "original", "case_id": "gpqa", "evaluation_type": "acc",
                                 "accuracy": {"value": 0.0, "unit": "percent", "dataset": "gpqa_diamond",
                                              "num_samples": samples}})
    atomic_write_json(paths[1], {**params, "num_samples": samples, "truncated_samples": truncated})
    for path in paths[2:]:
        path.write_text("{}\n", encoding="utf-8")
    doc = report("acc")
    doc["accuracy"] = {"case_id": "gpqa", "evidence": list(map(str, paths)), "validity": "VERIFIED"}
    if valid:
        result = baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params)
        assert result["accuracy_pct"] == 0.0
        assert result["truncated_samples"] == truncated
    else:
        with pytest.raises(ValueError, match="full-dataset"):
            baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params)


def test_gpqa_dispatch_uses_configured_cap_and_preserves_baseline_cap_for_candidate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path(".")
    python = tmp_path / "tester-python"
    python.touch()
    python.with_name("ais_bench.exe" if os.name == "nt" else "ais_bench").touch()
    (tmp_path / "gpqa_diamond.csv").touch()
    original_read = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == Path("/etc/machine-id"):
            return "0" * 32
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    session = {"id": "original"}
    atomic_write_json(root / baseline.PERF_PATH, {"service_session": session, "throughput_median": 20})
    settings = {"host": "127.0.0.1", "port": 8000, "model_name": "model", "model_path": str(tmp_path),
                "python": str(python), "tester_host": "test", "tester_container_id": "0" * 64,
                "gpqa_dataset_dir": str(tmp_path)}
    resolved = {"aisbench_args": settings, "serve_args": {"max_model_len": 4096}}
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


def test_baseline_replays_receipt_without_second_sdk_call(tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import top_input

    runtime = tmp_path / "a" / "case"
    delivery = tmp_path / "baseline/aisbench/delivery"
    runtime.mkdir(parents=True)
    delivery.mkdir(parents=True)
    params = {"steady_state": True, "concurrency": 2}
    request = {"task": {"id": "case"}, "nodes": {"control": {"allowed_root": str(runtime.parent)}},
               "deliverables": {"local_dir": str(delivery)},
               "evaluation": {"service": SERVICE, "params": params, "tester": {}}}
    monkeypatch.setattr(top_input, "validate", lambda _: {"valid": True})
    monkeypatch.setattr(baseline, "_request", lambda *_: request)
    monkeypatch.setattr(baseline, "_service_session", lambda *_: {"id": "original"})
    calls = []

    async def invoke(_config, _root, folder, _prompt, task_id, _timeout):
        calls.append(task_id)
        envelope = json.loads((folder / "aisbench-task.json").read_text(encoding="utf-8"))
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
    context = RunnerContext(Task("perf", baseline.PERF, "BASELINE", 1, {"resolved": {}}), tmp_path)
    deps = SimpleNamespace(run_dir=tmp_path)
    first = baseline.execute(context, deps, "perf")
    assert first.ok, first.error
    (tmp_path / baseline.PERF_PATH).unlink()
    replayed = baseline.execute(context, deps, "perf")
    assert replayed.ok, replayed.error
    assert calls == ["case"]
    assert replayed.metrics == first.metrics
