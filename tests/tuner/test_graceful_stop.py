"""SIGTERM/SIGINT 落账停机（停机收队统一化 v2 档 1）的回归面。

钉四件事——install 的平台/线程语义（Windows 恒 False、非主线程 False）；
逃生门（handler 首次触发即把 SIGTERM/SIGINT **两个**都还原 SIG_DFL——任意
第二击＝硬死，堵「跨信号第二击在 except 块内二次抛出冒穿 run()」）；run()
的 StopRequested 收口（stopped 落账＋停服＋放租约，与 crashed 同款收尾面
不同 reason）；stopped 不受 keep_service_on_stop 豁免（既有 reason 豁免零
变化的对照面在 test_smoke_findings 的 blocked 用例）。真机 POSIX 信号
送达面归步 4 真机工单——Windows 开发机上不可测，如实照录。
"""

from __future__ import annotations

import signal
import sys

import pytest

from tuner import graceful_stop
from tuner.graceful_stop import StopRequested
from test_coordinator import make_coordinator


# ---------------------------------------------------------------- install 语义


@pytest.mark.skipif(sys.platform != "win32", reason="POSIX 反向对照：Windows 无温和信号恒 False")
def test_install_refuses_on_windows():
    assert graceful_stop.install() is False


def test_install_refuses_off_main_thread():
    """非主线程装 handler：signal.signal 抛 ValueError → 返回 False、行为退回
    现状（步 0 后生产路径在主线程，这是异常环境的保险面）。"""
    import threading

    result: dict = {}

    def _try():
        result["installed"] = graceful_stop.install()

    worker = threading.Thread(target=_try)
    worker.start()
    worker.join()
    assert result["installed"] is False
    assert graceful_stop._previous == {}  # noqa: SLF001 - 没装就不留还原账


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX 专属：主线程注册")
def test_install_registers_and_uninstall_restores():
    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    assert graceful_stop.install() is True
    try:
        assert signal.getsignal(signal.SIGTERM) is not previous_term
        assert signal.getsignal(signal.SIGINT) is not previous_int
    finally:
        graceful_stop.uninstall()
    assert signal.getsignal(signal.SIGTERM) is previous_term
    assert signal.getsignal(signal.SIGINT) is previous_int


@pytest.mark.skipif(sys.platform == "win32", reason="handler 体经注册表直调（POSIX 注册成功后）")
def test_first_hit_rearms_both_signals_to_default():
    """逃生门：首击即双信号还原 SIG_DFL——SIGTERM 收尾中按 Ctrl+C 也是立即
    硬死，不存在跨信号第二击二次抛出的未定义形态。"""
    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    assert graceful_stop.install() is True
    try:
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        with pytest.raises(StopRequested):
            handler(signal.SIGINT, None)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is signal.SIG_DFL
    finally:
        graceful_stop.uninstall()
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)


def test_uninstall_without_install_is_noop():
    """幂等保险：没装过直接 uninstall 不炸、不留账。"""
    graceful_stop.uninstall()
    graceful_stop.uninstall()


# ---------------------------------------------------------------- run() 收口


def _raise_stop_requested(**_kwargs):
    raise StopRequested(signal.SIGTERM)


def test_run_collects_stopped_on_stop_requested(tmp_path, monkeypatch):
    """StopRequested 冒出循环 → 收口 stopped：run_stopped 事件、stop_reason、
    停服、放租约——消费面（_record_stop 触发集/round_budget）等的就是这个名字。"""
    coordinator = make_coordinator(tmp_path)
    try:
        manager = coordinator.deps.services
        manager.start(["vllm", "serve"], port=8004)
        assert manager.is_running()

        monkeypatch.setattr(coordinator, "_run_loop", _raise_stop_requested)
        outcome = coordinator.run()

        assert outcome.stop_reason == "stopped"
        assert "信号" in outcome.detail
        events = [
            e for e in coordinator.store.events() if e["type"] == "run_stopped"
        ]
        assert events and events[-1]["payload"]["reason"] == "stopped"
        assert coordinator.store.get_run()["stop_reason"] == "stopped"
        assert not manager.is_running(), "硬停须停服"
        assert coordinator.resources.active_leases() == [], "硬停须放租约"
        assert any(
            e["type"] == "service_released"
            and e["payload"]["reason"] == "stopped"
            for e in coordinator.store.events()
        )
    finally:
        coordinator.close()


def test_stopped_is_not_exempted_by_keep_service(tmp_path, monkeypatch):
    """keep_service_on_stop 豁免词表显式排除 stopped：硬停照停服。
    对照面：同参数下 blocked 仍豁免——既有行为零变化
    （test_keep_service_on_stop_preserves_it_for_inspection）。"""
    coordinator = make_coordinator(tmp_path, params={"keep_service_on_stop": True})
    try:
        manager = coordinator.deps.services
        manager.start(["vllm", "serve"], port=8004)

        def _raise_sigint(**_kwargs):
            raise StopRequested(signal.SIGINT)

        monkeypatch.setattr(coordinator, "_run_loop", _raise_sigint)
        outcome = coordinator.run()

        assert outcome.stop_reason == "stopped"
        assert not manager.is_running(), "stopped 不在豁免词表——人明确说拆"
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 收口分段


def test_stop_gracefully_orders_account_before_service(tmp_path, monkeypatch):
    """次序即预算（v2 §6）：关键账最先落（SIGKILL 截断时事件与 stop_reason
    已保住）、停服梯殿后、租约放、进度面收笔。"""
    coordinator = make_coordinator(tmp_path)
    try:
        calls: list[str] = []
        monkeypatch.setattr(
            coordinator, "_write_stop_account", lambda *a, **k: calls.append("account")
        )
        monkeypatch.setattr(
            coordinator, "_finalize_round_usage", lambda *a, **k: calls.append("usage")
        )
        monkeypatch.setattr(
            coordinator, "_release_service", lambda reason: calls.append("service")
        )
        monkeypatch.setattr(coordinator.resources, "active_leases", lambda: [object()])
        monkeypatch.setattr(
            coordinator.resources, "release", lambda lease: calls.append("lease")
        )
        monkeypatch.setattr(
            coordinator, "_refresh_workflow_state", lambda: calls.append("refresh")
        )

        coordinator._stop_gracefully("次序测试")  # noqa: SLF001

        assert calls == ["account", "usage", "service", "lease", "refresh"]
    finally:
        coordinator.close()


def test_stop_gracefully_survives_segment_failures(tmp_path, monkeypatch):
    """fail-soft 分段：记账段/停服段炸，租约与状态面照走——落账失败不许
    跳过收尾（1123 版样例把全部收尾合一个 try 的反面钉）。"""
    coordinator = make_coordinator(tmp_path)
    try:
        calls: list[str] = []

        def _boom_account(*_a, **_k):
            calls.append("account")
            raise RuntimeError("记账面坏了")

        def _boom_service(*_a, **_k):
            calls.append("service")
            raise RuntimeError("停服梯坏了")

        monkeypatch.setattr(coordinator, "_write_stop_account", _boom_account)
        monkeypatch.setattr(coordinator, "_release_service", _boom_service)
        monkeypatch.setattr(coordinator.resources, "active_leases", lambda: [object()])
        monkeypatch.setattr(
            coordinator.resources, "release", lambda lease: calls.append("lease")
        )
        monkeypatch.setattr(
            coordinator, "_refresh_workflow_state", lambda: calls.append("refresh")
        )

        coordinator._stop_gracefully("分段失败测试")  # noqa: SLF001

        assert calls[:2] == ["account", "service"]
        assert "lease" in calls and "refresh" in calls
    finally:
        coordinator.close()


# ---------------------------------------------------------------- 记账面


def test_write_stop_account_writes_event_and_reason(tmp_path):
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator._write_stop_account("stopped", "记账面单测")  # noqa: SLF001
        events = [
            e for e in coordinator.store.events() if e["type"] == "run_stopped"
        ]
        assert events and events[-1]["payload"] == {
            "reason": "stopped",
            "detail": "记账面单测",
        }
        assert coordinator.store.get_run()["stop_reason"] == "stopped"
    finally:
        coordinator.close()


def test_finalize_round_usage_routes_terminal_reasons_only(tmp_path, monkeypatch):
    """停终 reason（预算耗尽/崩溃/硬停）才收用量账；停泊 reason 不触发。"""
    import tuner.round_budget as rb

    coordinator = make_coordinator(tmp_path)
    try:
        seen: list[str] = []
        monkeypatch.setattr(rb, "finalize_usage", lambda run_dir, reason: seen.append(reason))

        coordinator._finalize_round_usage("stopped")  # noqa: SLF001
        coordinator._finalize_round_usage("paused")  # noqa: SLF001

        assert seen == ["stopped"]
    finally:
        coordinator.close()


def test_record_stop_keeps_existing_reason_order(tmp_path, monkeypatch):
    """既有 reason 路径次序零变化（步 1 重构的双向对照面）：
    run_stopped → service_released → finalize_usage——与重构前逐位一致。"""
    import tuner.round_budget as rb

    coordinator = make_coordinator(tmp_path)
    try:
        calls: list[str] = []
        monkeypatch.setattr(rb, "finalize_usage", lambda run_dir, reason: calls.append("usage"))
        monkeypatch.setattr(
            coordinator, "_release_service", lambda reason: calls.append("service")
        )

        coordinator._record_stop("crashed", "次序钉")  # noqa: SLF001

        assert calls == ["service", "usage"]
        assert coordinator.store.get_run()["stop_reason"] == "crashed"
    finally:
        coordinator.close()
