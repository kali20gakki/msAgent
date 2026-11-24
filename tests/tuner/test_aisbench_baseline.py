import json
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


@pytest.mark.parametrize("samples,truncated", [(198, 9), (198, 10), (197, 0)])
def test_gpqa_full_dataset_and_truncation_limit(tmp_path, samples, truncated):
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
    if samples == 198 and truncated == 9:
        assert baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params)["accuracy_pct"] == 0.0
    else:
        with pytest.raises(ValueError, match="full-dataset"):
            baseline._normalize(doc, "acc", "case", tmp_path, SERVICE, params)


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
