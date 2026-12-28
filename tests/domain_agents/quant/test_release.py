"""交卷回执与异常退出时的 AISBench 释放。"""

import json
from pathlib import Path

from domain_agents.quant import release


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _dispatch(tmp_path: Path, *, action: str = "deploy_and_eval", state: str = "EVALUATED") -> tuple[Path, Path]:
    task_id = "q-acc-1"
    runtime = tmp_path / "a" / task_id
    delivery = tmp_path / "evidence" / "workflow" / "aisbench" / "deliverables" / task_id
    _write(delivery / "control.json", {"tasks": {task_id: {"host": "node-01.example"}}})
    _write(runtime / "service.json", {"service_id": "svc-1", "task_id": task_id})
    _write(runtime / "state.json", {"state": state, "task_id": task_id})
    _write(
        tmp_path / "evidence" / "workflow" / "aisbench" / "dispatch" / "001" / "top_input.json",
        {
            "task": {"id": task_id, "action": action, "control_node": "n1"},
            "nodes": {"n1": {"host": "node-01.example", "allowed_root": str(tmp_path / "a")}},
            "deliverables": {"local_dir": str(delivery.parent)},
        },
    )
    return runtime, delivery / "control.json"


def test_receipt_without_pid_passes_check_released(tmp_path):
    _write(
        tmp_path / "work" / "release.json",
        {
            "services": [
                {
                    "name": "q-acc-1",
                    "endpoint": "127.0.0.1:8007",
                    "state": "stopped",
                    "evidence": "deliverables/q-acc-1/task-summary.json",
                }
            ]
        },
    )
    assert release.check_released(tmp_path) == []


def test_release_stops_unreleased_deploy_and_eval_without_local_host(tmp_path, monkeypatch):
    runtime, config = _dispatch(tmp_path)
    calls = []

    def stop_owned(runtime_path, service, *, config=None):
        calls.append((runtime_path, service, config))

    monkeypatch.setattr("tuner.resources.aisbench_release.stop_owned", stop_owned)
    assert release.release_workspace(tmp_path) == []
    assert calls == [(runtime, {"service_id": "svc-1", "task_id": "q-acc-1"}, config)]


def test_released_service_is_left_alone(tmp_path, monkeypatch):
    _dispatch(tmp_path, state="RELEASED")
    calls = []
    monkeypatch.setattr(
        "tuner.resources.aisbench_release.stop_owned",
        lambda *args, **kwargs: calls.append(args),
    )
    assert release.release_workspace(tmp_path) == []
    assert calls == []


def test_eval_only_dispatch_is_not_a_deployment(tmp_path, monkeypatch):
    _dispatch(tmp_path, action="eval_only")
    calls = []
    monkeypatch.setattr(
        "tuner.resources.aisbench_release.stop_owned",
        lambda *args, **kwargs: calls.append(args),
    )
    assert release.release_workspace(tmp_path) == []
    assert calls == []


def test_model_service_registry_does_not_scan_aisbench(tmp_path, monkeypatch):
    _dispatch(tmp_path)
    (tmp_path / "evidence" / "model-service").mkdir()
    calls = []
    cleaned = []
    monkeypatch.setattr(
        "tuner.resources.aisbench_release.stop_owned",
        lambda *args, **kwargs: calls.append(args),
    )
    monkeypatch.setattr(
        "domain_agents.common.model_service.manager.cleanup_workspace",
        lambda workspace: cleaned.append(workspace),
    )
    assert release.release_workspace(tmp_path) == []
    assert calls == []
    assert cleaned == [tmp_path]
