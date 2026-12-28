"""BASELINE / FINAL_BENCH 多轮执行器的契约测试：轮件、镜像、会话锚与单轮执行。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tuner import measurement
from tuner.executors import aisbench_baseline as baseline
from tuner.executors import aisbench_rounds as rounds
from tuner.state.artifacts import atomic_write_json
from tuner.tasks.model import RunnerContext, Task


def test_mirror_keeps_the_first_measured_round_and_refreshes_only_its_own(tmp_path):
    """兼容镜像的槽位语义：首个计量轮占旧单轮路径；后轮不覆盖；同一轮重测才刷新。"""
    scope, mode = "baseline", "perf"
    root = tmp_path / scope / "aisbench" / mode
    r2, r3 = root / "r2", root / "r3"
    for folder, tag in ((r2, "r2"), (r3, "r3")):
        folder.mkdir(parents=True)
        atomic_write_json(folder / "top_input.json", {"evaluation": {"tag": tag}})
        atomic_write_json(folder / "task-summary.json", {"round": folder.name})
    names = ("top_input.json", "task-summary.json")

    rounds.mirror_legacy_paths(tmp_path, scope, mode, r2, names, slot="measured_round", round_no=2)
    legacy = root / "top_input.json"
    assert rounds.read(legacy)["evaluation"]["tag"] == "r2"
    assert rounds.read(root / "task-summary.json") == {"round": "r2"}

    rounds.mirror_legacy_paths(tmp_path, scope, mode, r3, names, slot="measured_round", round_no=3)
    assert rounds.read(legacy)["evaluation"]["tag"] == "r2"
    assert rounds.read(root / "mirror.json") == {"measured_round": 2}

    atomic_write_json(r2 / "top_input.json", {"evaluation": {"tag": "r2b"}})
    rounds.mirror_legacy_paths(tmp_path, scope, mode, r2, names, slot="measured_round", round_no=2)
    assert rounds.read(legacy)["evaluation"]["tag"] == "r2b"


def test_round_document_shapes():
    session = {"id": "svc-1"}
    perf = rounds.round_document(
        measurement.PERF, 2, measurement.MEASURED,
        {"throughput_median": 120.0, "metric_stage": "stable",
         "latency": {"ttft_median_ms": 10.0}},
        session, ["x"], "scope/e2e/perf/r2/top_input.json", relaunched=False, stage="total",
    )
    assert perf["round"] == 2 and perf["role"] == "measured"
    assert perf["output_throughput"] == 120.0 and perf["metric_stage"] == "stable"
    assert perf["median_ttft_ms"] == 10.0 and perf["service_session"] == {"id": "svc-1"}
    assert perf["baseline_protocol"] == baseline.PROTOCOL
    assert "median_tpot_ms" not in perf

    acc = rounds.round_document(
        measurement.ACCURACY, 1, measurement.MEASURED,
        {"dataset": "gpqa_diamond", "accuracy_pct": 70.0, "num_samples": 198,
         "max_out_len": 512, "truncation_ratio": 0.1},
        session, ["y"], "scope/e2e/accuracy/r1/top_input.json", relaunched=True, stage="stable",
    )
    assert acc["round"] == 1 and acc["accuracy_pct"] == 70.0
    assert acc["relaunched"] is True and acc["truncation_ratio"] == 0.1
    assert acc["dataset"] == "gpqa_diamond"


def test_anchored_session_perf_records_actual_session_after_change(tmp_path, monkeypatch, caplog):
    root = tmp_path
    atomic_write_json(measurement.paths(root, "baseline", measurement.PERF, 1), {
        "round": 1, "role": "measured", "output_throughput": 20, "metric_stage": "stable",
        "service_session": {"id": "svc-a"}, "baseline_protocol": baseline.PROTOCOL,
        "evidence_refs": [],
    })
    monkeypatch.setattr(baseline, "_service_session", lambda *_, **__: {"id": "svc-b"})
    session = rounds._anchored_session(SimpleNamespace(), {"aisbench_args": {"port": 8000}},
                                       root, "baseline", "perf", 2)
    assert session == {"id": "svc-b"} and "服务会话变化" in caplog.text


def test_anchored_session_accuracy_allows_single_relaunch_before_batch(tmp_path, monkeypatch):
    root = tmp_path
    atomic_write_json(measurement.paths(root, "baseline", measurement.PERF),
                      {"service_session": {"id": "svc-old"}})
    monkeypatch.setattr(baseline, "_service_session",
                        lambda *_, **__: {"id": "svc-new", "relaunched": True})
    session = rounds._anchored_session(SimpleNamespace(), {"aisbench_args": {"port": 8000}},
                                       root, "baseline", "acc", 1)
    assert session == {"id": "svc-new", "relaunched": True}

    # 批次内换服，记录实际会话，汇总不能混用读数。
    atomic_write_json(measurement.paths(root, "baseline", measurement.ACCURACY, 1), {
        "round": 1, "role": "measured", "dataset": "gpqa_diamond", "accuracy_pct": 70.0,
        "num_samples": 198, "max_out_len": 512, "service_session": {"id": "svc-new"},
        "baseline_protocol": baseline.PROTOCOL, "evidence_refs": [],
    })
    monkeypatch.setattr(baseline, "_service_session",
                        lambda *_, **__: {"id": "svc-other"})
    session = rounds._anchored_session(SimpleNamespace(), {"aisbench_args": {"port": 8000}},
                                       root, "baseline", "acc", 2)
    assert session == {"id": "svc-other"}


def _fake_request(root, scope, mode, task_id, delivery):
    return {
        "schema_version": "top-input/3",
        "task": {"id": task_id, "action": "eval_only", "eval_mode": mode, "control_node": "control"},
        "envs": {"cli_runtime": {"python": "/usr/bin/python3"},
                 "aisbench_env": {"python": "/usr/bin/python3"}},
        "nodes": {"control": {"host": "h1", "allowed_root": str(root / "a")}},
        "evaluation": {
            "service": {"service_id": "svc-1", "endpoint": "http://127.0.0.1:8000",
                        "model": "model", "health_path": "/v1/models"},
            "tester": {"host": "h1", "work_root": str(root / "a"),
                       "model_path": "/model", "machine_id": "0" * 32},
            "params": {"max_out_len": 512, "concurrency": 4, "timeout_seconds": 60},
        },
        "deliverables": {"local_dir": str(delivery)},
        "constraints": [],
    }


def test_execute_accuracy_round_writes_round_and_mirrors_legacy_path(tmp_path, monkeypatch):
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import environments, top_input

    root = tmp_path.resolve()
    scope, mode = "baseline", "acc"
    task_id = "ba-round-1"
    delivery = root / scope / "aisbench/delivery"
    request = _fake_request(root, scope, mode, task_id, delivery)
    folder = root / scope / "aisbench" / mode / "r1"
    folder.mkdir(parents=True)
    atomic_write_json(folder / "top_input.json", request)
    node = request["nodes"]["control"]
    control = {"host": "h1", "root": str(Path(node["allowed_root"]) / task_id),
               "allowed_root": node["allowed_root"], "python": "/usr/bin/python3",
               "self": True, "task_root": str(delivery / task_id)}
    atomic_write_json(delivery / task_id / "control.json", {"tasks": {task_id: control}})
    atomic_write_json(measurement.paths(root, scope, measurement.PERF),
                      {"service_session": {"id": "svc-1"}, "throughput_median": 20})

    monkeypatch.setattr(baseline, "_service_session", lambda *_, **__: {"id": "svc-1"})
    monkeypatch.setattr(top_input, "validate", lambda _: {"valid": True})
    monkeypatch.setattr(environments, "node_python", lambda *_, **__: "/usr/bin/python3")

    seen = {}

    def fake_request_call(*args, **kwargs):
        seen.update(kwargs)
        return request

    monkeypatch.setattr(baseline, "_request", fake_request_call)
    monkeypatch.setattr(rounds, "eval_task_id", lambda *_, **__: task_id)
    monkeypatch.setattr(baseline.aisbench_baseline_result, "collect", lambda *_a, **_kw: (
        {"schema_version": "task-summary/1"},
        {"dataset": "gpqa_diamond", "accuracy_pct": 70.0, "num_samples": 198,
         "max_out_len": 512}, []))
    context = RunnerContext(
        Task("t1", baseline.GPQA, "BASELINE", 1,
             {"resolved": {"aisbench_args": {"port": 8000}},
              "scope": "baseline", "round": 1, "role": "measured", "eval_only": True}),
        tmp_path,
    )
    result = rounds.execute(context, SimpleNamespace(run_dir=root), "acc")
    assert result.ok, result.error
    assert seen["perf_path"] == baseline.PERF_PATH
    assert seen["task_id"] == task_id
    document = json.loads(measurement.paths(root, scope, measurement.ACCURACY, 1).read_text(encoding="utf-8"))
    assert document["round"] == 1 and document["accuracy_pct"] == 70.0
    assert document["service_session"] == {"id": "svc-1"}
    assert (root / scope / "aisbench" / mode / "top_input.json").is_file()
    assert (root / scope / "aisbench" / mode / "task-summary.json").is_file()


def test_register_registers_both_baseline_kinds():
    class Registry:
        def __init__(self):
            self.kinds = []

        def register(self, kind, _runner):
            self.kinds.append(kind)

    registry = Registry()
    rounds.register(registry, SimpleNamespace())
    assert registry.kinds == [baseline.PERF, baseline.GPQA]
