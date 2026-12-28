"""交接硬化用例（gpt-oss run 复盘的四类缺陷）。

本文件只钉"换场景也成立"的通用契约，不钉某个模型/某台机器：

1. **轮询异常降级**：活进程继续等待，退出后仍走正常收账与复测交接。
2. **收账外设清理异常降级**：``_stop_domain_services`` 捕获非
   ``(OSError, ValueError)`` 的清理异常，返回 ``stopped: False`` 回执，
   不击穿收账主路径。
3. **卡面交接有界等待**：``wait_cards_free`` 只在"忙"时等待，超时仍忙照旧
   返回忙；探不到（None）不等待。
4. **解释器契约**：``collect_cases`` 不再假设节点声明 ``python``；旧派单
   声明了才比对（防回退成"静默接受错解释器"）。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tuner.domains import registry as dreg
from tuner.executors import aisbench_baseline_result as abr
from tuner.executors import domain as domain_exec
from tuner.executors.base import ExecutorDeps
from tuner.executors.script import ScriptRunner

from test_domain_spawn_collect import (
    SMI_TEXT,
    SMI_TEXT_FREE,
    _collect,
    _ctx,
    _result_from_brief,
    _spawn_for_collect,
    _spawned_workspace,
)

# 采集期（任何用例执行前）的内置登记表快照：隔离 BUILTIN_AGENTS 的测试期
# 补丁（test_domain_wiring 一族会临时替换 hyperparam 条目），让本文件的
# `_spawn_for_collect` 不受执行顺序影响。
_REAL_HYPERPARAM = copy.deepcopy(dreg.BUILTIN_AGENTS.get("hyperparam"))


@pytest.fixture(autouse=True)
def _restore_builtin_hyperparam():
    """本文件每条用例前后复位 hyperparam 内置条目（顺序无关）。"""
    if _REAL_HYPERPARAM is not None:
        dreg.BUILTIN_AGENTS["hyperparam"] = copy.deepcopy(_REAL_HYPERPARAM)
    yield
    if _REAL_HYPERPARAM is not None:
        dreg.BUILTIN_AGENTS["hyperparam"] = copy.deepcopy(_REAL_HYPERPARAM)



def _patch_poll_crash(monkeypatch) -> None:
    def _boom(*args):
        raise AttributeError("'function' object has no attribute 'get'")

    monkeypatch.setattr(domain_exec, "_poll_agent", _boom)


# --------------------------------------------------------------- collect 降级


def test_collect_crash_degrades_to_valid_on_disk_result(tmp_path, monkeypatch):
    """collect 自身崩了、result 合法 → 照收（degraded_collect 留审计）。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    result_doc = _result_from_brief(brief)
    (workspace / "result.json").write_text(
        json.dumps(result_doc, ensure_ascii=False), encoding="utf-8"
    )
    spawn = json.loads((workspace / "spawn.json").read_text("utf-8"))
    spawn["post_run_verification"] = {"enabled": ["accuracy"]}
    (workspace / "spawn.json").write_text(json.dumps(spawn), encoding="utf-8")
    (workspace / "hyperparam-resolved.json").write_text('{"model":"present"}', encoding="utf-8")
    _patch_poll_crash(monkeypatch)

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)

    assert result.ok, result.error
    assert result.metrics["degraded_collect"].startswith("AttributeError")
    assert result.metrics["status"] == result_doc.get("status")
    assert result.artifacts and result.artifacts[0]["path"].endswith("result.json")
    assert result.metrics["effective_recipe"]["promoted"]
    assert result.metrics["post_run_book"]["enabled"] == ["accuracy"]


def test_poll_crash_without_result_uses_normal_retry(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    _patch_poll_crash(monkeypatch)
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert not result.ok and result.metrics["exit_without_result"]


def test_poll_crash_does_not_clean_live_agent(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "result.json").write_text("{}", encoding="utf-8")
    _patch_poll_crash(monkeypatch)
    monkeypatch.setattr(domain_exec, "_stop_domain_services", lambda *_: pytest.fail("live cleanup"))
    monkeypatch.setattr(domain_exec, "reap_by_mark", lambda *_: pytest.fail("live reap"))
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda _: True)
    ctx = _ctx("pending", "domain.collect", {"slot": "hyperparam", "round_no": 3}, run_dir)
    result = domain_exec.collect(ctx, deps)
    assert result.ok and result.metrics["still_running"]
    assert not result.metrics.get("reaped_pids") and "status" not in result.metrics


def test_collect_result_does_not_shadow_spawn_record(tmp_path, monkeypatch):
    """根因回归：``record`` 参数不得被 ``from tuner.budget import record`` 覆盖。

    gpt-oss run 两次域末 collect 崩在 ``record.get("spawn_attempt")``，
    原因就是同一函数里裸导入同名 ``record`` 函数，把 spawn 记账参数
    （dict）覆盖了；只在 ``budget_control`` 在场的交付路径触发。这里钉
    住：带 budget_control 的合法交付必须正常收账。
    """
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    brief["process"]["budget_control"] = {"deadline_epoch": None}
    result_doc = _result_from_brief(brief)
    result_path = workspace / "result.json"
    result_path.write_text(json.dumps(result_doc, ensure_ascii=False), encoding="utf-8")
    spawn_record = json.loads((workspace / "spawn.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(domain_exec, "_stop_domain_services", lambda *a, **k: None)
    monkeypatch.setattr(domain_exec, "reap_by_mark", lambda mark: [])
    # 测试 run 没有 run 级预算计划：把记账函数替成 no-op（仍走同一条
    # `from tuner.budget import record as record_budget` 导入路径）。
    import tuner.budget

    monkeypatch.setattr(tuner.budget, "record", lambda *a, **k: None)

    result = domain_exec._collect_result(
        brief, result_path, pid=spawn_record.get("pid"),
        record=spawn_record, deps=deps,
    )

    assert result.ok, result.error
    assert result.metrics["status"] == result_doc.get("status")


def test_collect_crash_keeps_readable_result_and_contract_warnings(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "result.json").write_text(
        json.dumps({"status": "completed"}, ensure_ascii=False), encoding="utf-8"
    )
    _patch_poll_crash(monkeypatch)

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.ok and result.metrics["degraded_collect"]
    assert result.metrics["status"] == "completed"
    assert result.metrics["warnings"]
    assert result.metrics["proposals"] == 0


# ------------------------------------------------------- 清理异常降级为回执


def test_stop_domain_services_returns_receipt_when_cleanup_raises(
    tmp_path, monkeypatch
):
    """清理路径抛 AttributeError 时返回 stopped:False 回执，不向上击穿。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))

    from domain_agents.common.model_service import manager

    def _boom(*args, **kwargs):
        raise AttributeError("release exploded")

    monkeypatch.setattr(manager, "cleanup_workspace", _boom)

    receipt = domain_exec._stop_domain_services(brief, run_dir)

    assert receipt == {"stopped": False, "error": "AttributeError: release exploded"}


# --------------------------------------------------------------- 卡面等待


class _ScriptedSmi:
    """按调用次数返回不同 npu-smi 文本的探测替身。"""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls = 0

    def __call__(self, command, *, cwd, env, timeout):
        index = min(self.calls, len(self.texts) - 1)
        self.calls += 1
        return (0, self.texts[index], "")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _deps_with_smi(texts: list[str]) -> tuple[ExecutorDeps, _ScriptedSmi]:
    probe = _ScriptedSmi(*texts)
    deps = ExecutorDeps(run_dir=Path("/tmp/run"), scripts=ScriptRunner(executor=probe))
    return deps, probe


def test_wait_cards_free_waits_until_hbm_drops():
    """先忙后闲：等待到清，返回最终空闲判定。"""
    deps, probe = _deps_with_smi([SMI_TEXT, SMI_TEXT_FREE])
    clock = _Clock()

    verdict, error = domain_exec.wait_cards_free(
        deps, [4], timeout_s=30.0, interval_s=5.0, clock=clock, sleep=clock.sleep
    )

    assert error is None
    assert verdict[4] is False
    assert probe.calls >= 2
    assert clock.now >= 5.0


def test_wait_cards_free_gives_up_after_timeout():
    """一直忙：超时后仍返回忙（只推迟拒绝、不放宽判据）。"""
    deps, probe = _deps_with_smi([SMI_TEXT])
    clock = _Clock()

    verdict, error = domain_exec.wait_cards_free(
        deps, [4], timeout_s=10.0, interval_s=5.0, clock=clock, sleep=clock.sleep
    )

    assert error is None
    assert verdict[4] is True
    assert clock.now >= 10.0
    assert probe.calls >= 2


def test_wait_cards_free_does_not_wait_when_probe_fails():
    """探不到（npu-smi 缺席）＝unverified，不进等待，保持原语义。"""

    def _gone(command, *, cwd, env, timeout):
        raise FileNotFoundError("npu-smi")

    deps = ExecutorDeps(run_dir=Path("/tmp/run"), scripts=ScriptRunner(executor=_gone))
    clock = _Clock()

    verdict, error = domain_exec.wait_cards_free(
        deps, [4], timeout_s=30.0, interval_s=5.0, clock=clock, sleep=clock.sleep
    )

    assert verdict[4] is None
    assert error is not None
    assert clock.now == 0.0


# ------------------------------------------------------------ 解释器契约（P2）


def _control(path: Path, task_id: str, *, runtime: Path, delivery: Path,
             python: str = "/py") -> Path:
    path.write_text(json.dumps({"tasks": {task_id: {
        "self": True, "root": str(runtime), "task_root": str(delivery), "host": "h",
        "allowed_root": str(runtime), "python": python,
    }}}), encoding="utf-8")
    return path


def test_collect_cases_tolerates_node_without_python(tmp_path, monkeypatch):
    """节点不声明 python（新契约）不再 KeyError——继续走到后续校验。"""
    runtime, delivery = tmp_path / "r", tmp_path / "d"
    config = _control(tmp_path / "control.json", "t1",
                      runtime=runtime, delivery=delivery)
    node = {"host": "h", "allowed_root": str(runtime)}

    monkeypatch.setattr(
        abr, "_cli", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("reached-cli"))
    )

    with pytest.raises(RuntimeError, match="reached-cli"):
        abr.collect_cases(
            config, None, delivery, runtime, node, "perf", "t1", {}, {},
            retain=False,
        )


def test_collect_cases_still_rejects_declared_python_mismatch(tmp_path, monkeypatch):
    """旧派单声明了 python：仍按冻结任务比对（不静默接受错解释器）。"""
    runtime, delivery = tmp_path / "r", tmp_path / "d"
    config = _control(tmp_path / "control.json", "t1", runtime=runtime,
                      delivery=delivery, python="/py")
    node = {"host": "h", "allowed_root": str(runtime), "python": "/other"}

    with pytest.raises(ValueError, match="does not match the frozen task"):
        abr.collect_cases(
            config, None, delivery, runtime, node, "perf", "t1", {}, {},
            retain=False,
        )
