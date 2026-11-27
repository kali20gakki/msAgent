"""Stopping a shared model service must confirm the whole process group."""
import errno
import json

import pytest

from domain_agents.common.model_service import worker
from domain_agents.common.model_service.manager import DeploymentManager


@pytest.mark.parametrize("error, expected", [
    (None, "unknown"),
    (ProcessLookupError(errno.ESRCH, "gone"), "stopped"),
    (PermissionError(errno.EPERM, "denied"), "unknown"),
    (OSError(errno.EIO, "probe failed"), "unknown"),
])
def test_unknown_stop_requires_group_to_be_absent(tmp_path, monkeypatch, error, expected):
    calls = []
    def killpg(pgid, sig):
        calls.append((pgid, sig))
        if error:
            raise error
    monkeypatch.setattr(worker.os, "killpg", killpg, raising=False)
    state = {"state": "unknown", "pid": 101, "pgid": 101}
    assert worker._normalize_stop(tmp_path, state)["state"] == expected
    assert calls == [(101, 0)]


def test_no_group_identity_never_confirms_stop(tmp_path, monkeypatch):
    def unexpected(*args):
        raise AssertionError("must not probe an invalid process group")
    monkeypatch.setattr(worker.os, "killpg", unexpected, raising=False)
    assert worker._normalize_stop(tmp_path, {"state": "unknown", "pid": 101})["state"] == "unknown"
    assert worker._normalize_stop(tmp_path, {"state": "running", "pgid": 101})["state"] == "running"


def test_stop_request_outlasts_grace_and_force_kill(tmp_path):
    calls = []
    manager = DeploymentManager(tmp_path, transport=lambda node, request: calls.append(request))
    node = {"id": "n", "cards": [1], "runtime_device_ids": [1], "workspace": "/tmp"}
    service = {"id": "s", "node": "n", "cards": [1], "argv": ["vllm"], "readiness": {"kind": "http"}}
    state = {"deployment": {"nodes": [node]}, "session_id": "sid", "deadline_epoch": 100}
    manager._request(state, service, "start")
    manager._request(state, service, "stop")
    assert calls[0]["spec"]["stop_grace"] == 30
    assert calls[1]["timeout"] >= calls[0]["spec"]["stop_grace"] + 5


# ------------------------------------------------- 121 验尸刀(worker 兜底 stop)


class _KillTracker:
    """stop_group 的替身:记录调用,按 stub 决定组是否死透。"""

    def __init__(self, dies=True, raise_exc=None):
        self.calls = []
        self.dies = dies
        self.raise_exc = raise_exc

    def __call__(self, process, grace):
        self.calls.append((process.pid, grace))
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.dies


def _worker_stop_via_rpc(tmp_path, monkeypatch, *, timeout_exhausted=True, state=None):
    """把 worker.main 的 stop 分支直接当函数驱动(绕过 RPC 管道):
    落便签+start.lock 后,注入 state.json,调用 stop 逻辑——等价于
    timeout 耗尽后的收尾段。"""
    import json as _json

    root = tmp_path / "session" / "model"
    root.mkdir(parents=True)
    (root / "owner.json").write_text(_json.dumps({"token": "t"}), encoding="utf-8")
    (root / "start.lock").write_text("", encoding="utf-8")
    (root / "stop.json").write_text(_json.dumps({"token": "t"}), encoding="utf-8")
    (root / "state.json").write_text(_json.dumps(state or {
        "state": "unknown", "pid": 101, "pgid": 101}), encoding="utf-8")

    request = {"action": "stop", "root": str(root), "token": "t", "timeout": 0}
    tracker = _KillTracker()
    monkeypatch.setattr(worker, "stop_group", tracker)
    monkeypatch.setattr(worker.sys, "platform", "linux")
    # _normalize_stop 的探活在 Windows 缺 os.killpg——桩成「组不在场」会直接
    # 翻 stopped,测不到兜底段;桩成「探不出」(OSError)让它保持 unknown,
    # 走进我们要测的 stop_group 兜底分支
    def _probe_unknown(pgid, sig):
        raise OSError(1, "probe unavailable")
    monkeypatch.setattr(worker.os, "killpg", _probe_unknown, raising=False)
    receipt = worker.main(request, worker_source="")

    if not timeout_exhausted:
        raise AssertionError("helper always exhausts timeout")
    return receipt, tracker, root


def test_stop_fallback_kills_orphan_group_and_verifies(tmp_path, monkeypatch):
    """121 验尸刀正向:supervisor 不动(账本 unknown),worker 兜底 stop_group
    杀组 → 回执 verified:true。假成功从此不可能——回执要么 verified 要么
    unknown,不再有「stopped 但进程活着」。"""
    receipt, tracker, root = _worker_stop_via_rpc(tmp_path, monkeypatch)
    assert tracker.calls == [(101, 10)]
    assert receipt["state"] == "stopped"
    assert receipt["verified"] is True


def test_stop_fallback_reports_unknown_when_group_survives(tmp_path, monkeypatch):
    """反向:杀完组还在(权限不足等)→ 回执 unknown+verified:false——编排器
    侧判 termination not confirmed,不冒充成功。"""
    receipt, tracker, root = _worker_stop_via_rpc(tmp_path, monkeypatch)
    tracker2 = _KillTracker(dies=False)
    monkeypatch.setattr(worker, "stop_group", tracker2)
    monkeypatch.setattr(worker.sys, "platform", "linux")
    receipt2 = worker.main({"action": "stop", "root": str(root), "token": "t", "timeout": 0}, worker_source="")
    assert receipt2["state"] == "unknown"
    assert receipt2["verified"] is False


def test_stop_fallback_no_pgid_reports_unverified(tmp_path, monkeypatch):
    """无 pgid(启动半截,supervisor 没来得及写 pid)→ 不乱杀,回执
    verified:false——归 unknown 由编排器如实报错。"""
    root = tmp_path / "session" / "model"
    root.mkdir(parents=True)
    (root / "owner.json").write_text(json.dumps({"token": "t"}), encoding="utf-8")
    (root / "start.lock").write_text("", encoding="utf-8")
    (root / "stop.json").write_text(json.dumps({"token": "t"}), encoding="utf-8")
    (root / "state.json").write_text(json.dumps({"state": "unknown", "pid": 101}), encoding="utf-8")
    tracker = _KillTracker()
    monkeypatch.setattr(worker, "stop_group", tracker)
    monkeypatch.setattr(worker.sys, "platform", "linux")
    receipt = worker.main({"action": "stop", "root": str(root), "token": "t", "timeout": 0}, worker_source="")
    assert tracker.calls == []
    assert receipt.get("verified") is False
    assert receipt["state"] == "unknown"


def test_manager_stop_rejects_unverified_receipt(tmp_path):
    """manager.stop 消费面:verified:false 的回执按 termination not
    confirmed 处理(stop_errors 非空),不再把「账面 stopped 但进程活着」
    当成成功收尾。"""
    calls = []

    def transport(node, request):
        if request["action"] == "stop":
            calls.append(request)
            return {"state": "stopped", "verified": False, "pid": 100, "pgid": 100}
        return {"state": "running", "ready": True, "pid": 100, "pgid": 100}

    mgr = DeploymentManager(tmp_path, transport=transport, sleep=lambda _: None)
    mgr.bind = lambda value, grant=None: value
    node = {"id": "n", "cards": [1], "runtime_device_ids": [1], "workspace": "/tmp"}
    state = {"deployment": {"nodes": [node], "services": [
                 {"id": "s", "node": "n", "cards": [1], "argv": ["vllm"], "readiness": {"kind": "http"}}]},
             "session_id": "sid", "deadline_epoch": 100, "attempted": ["s"],
             "receipts": {}, "state": "running"}
    (tmp_path / "service.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(Exception):
        mgr.stop()
    assert mgr.read()["stop_errors"] == {"s": "termination not confirmed"}


def test_manager_stop_accepts_verified_receipt(tmp_path):
    """对照:verified:true 的回执放行——stop_errors 空,注册表归 stopped。"""
    def transport(node, request):
        if request["action"] == "stop":
            return {"state": "stopped", "verified": True, "pid": 100, "pgid": 100}
        return {"state": "running", "ready": True, "pid": 100, "pgid": 100}

    mgr = DeploymentManager(tmp_path, transport=transport, sleep=lambda _: None)
    mgr.bind = lambda value, grant=None: value
    node = {"id": "n", "cards": [1], "runtime_device_ids": [1], "workspace": "/tmp"}
    state = {"deployment": {"nodes": [node], "services": [
                 {"id": "s", "node": "n", "cards": [1], "argv": ["vllm"], "readiness": {"kind": "http"}}]},
             "session_id": "sid", "deadline_epoch": 100, "attempted": ["s"],
             "receipts": {}, "state": "running"}
    (tmp_path / "service.json").write_text(json.dumps(state), encoding="utf-8")
    result = mgr.stop()
    assert result["state"] == "stopped"
    assert result["stop_errors"] == {}
