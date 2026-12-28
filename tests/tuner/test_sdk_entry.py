"""Agent SDK 启动器（sdk_entry）的测试：映射、围栏、对账与退出码。

SDK 层整体假替（不真起 CC 运行时）——本文件钉的是启动器自己的契约：
brief 校验与路径围栏 fail-closed、invocation_id 绑定（brief_id:REAP 标）、
prompt 只指路不增删事实、对账纪律（声明 vs 盘上卷，不代写不代改）、退出
码三态。SDK 本体的行为由 tests/domain_agents/common/agent_sdk 的自带用例钉。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import tuner.domains.sdk_entry as entry
from test_domain_brief_and_verify import _sources

RUN_DIR_STR = "/data1/xm/orch-smoke/tuner-Qwen3-30B-A3B-20261109005059"


@dataclass
class _FakeResult:
    role_id: str = "serving-agent"
    run_id: str = "run"
    invocation_id: str = "inv"
    status: str = "completed"
    text: str = ""
    data: dict | None = None
    backend_session_id: str | None = None
    usage: dict = field(default_factory=dict)
    trace_dir: Path | None = None
    error: dict | None = None


class _FakeSDK:
    """记录 run_role 映射并按预设应答的假 SDK。"""

    instances: list["_FakeSDK"] = []
    answer: Any = None
    calls: list[dict[str, Any]] = []

    def __init__(self, *, config_path: Path | None = None, **kwargs: Any):
        self.config_path = config_path
        _FakeSDK.instances.append(self)

    async def __aenter__(self) -> "_FakeSDK":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def run_role(self, role_id: str, **kwargs: Any) -> Any:
        _FakeSDK.calls.append({"role_id": role_id, **kwargs})
        answer = _FakeSDK.answer
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture()
def fake_sdk(monkeypatch: pytest.MonkeyPatch):
    _FakeSDK.instances = []
    _FakeSDK.calls = []
    _FakeSDK.answer = _FakeResult()
    monkeypatch.setattr(entry, "AgentSDK", _FakeSDK)
    return _FakeSDK


def _brief_payload(tmp_path: Path) -> dict[str, Any]:
    """出：合法 brief（run 目录与工作区按域相位布局落盘）。"""
    from tuner.domains.brief import build_domain_brief

    run_dir = tmp_path / "tuner-demo-run"
    workspace = run_dir / "domains" / "hyperparam" / "c0-r3"
    workspace.mkdir(parents=True)
    brief = build_domain_brief(_sources(run_dir=str(run_dir)))
    return brief


def _write_brief(tmp_path: Path) -> Path:
    brief = _brief_payload(tmp_path)
    path = Path(brief["process"]["workspace_dir"]) / "handoff_brief.json"
    path.write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    return path


def _result_of(brief: dict[str, Any]) -> dict[str, Any]:
    """出：与 brief 对账面一致的 result（schema 以 result.py 的词表为准）。"""
    identity = brief["identity"]
    node = identity["hardware"]["nodes"][0]
    return {
        "schema_version": "1.3",
        "brief_id": brief["brief_id"],
        "status": "completed",
        "identity_echo": {
            "model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "hardware_host": node["host"],
        },
    }


def _argv(brief_path: Path, *, role: str = "serving-agent") -> list[str]:
    return [
        "--config",
        str(brief_path.parent / "agent-sdk.yml"),
        "--role",
        role,
        str(brief_path),
    ]


def test_config_path_defaults_to_the_packaged_profile(
    monkeypatch: pytest.MonkeyPatch,
):
    """解析序＝CLI > 环境变量 > 随包那份（配置随代码走，缺省零配置）。"""
    monkeypatch.setenv(entry.CONFIG_ENV_VAR, "/env/agent-sdk.yml")
    assert entry.resolve_config_path("/explicit/agent-sdk.yml") == Path("/explicit/agent-sdk.yml")
    assert entry.resolve_config_path(None) == Path("/env/agent-sdk.yml")
    monkeypatch.delenv(entry.CONFIG_ENV_VAR)
    packaged = entry.resolve_config_path(None)
    assert packaged.is_file() and packaged.name == "agent-sdk.yaml"


# ---------------------------------------------------------------- 映射与对账


def test_completed_and_matching_delivery_exits_zero(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """正路：调起完成、结构化声明与盘上交卷一致 → exit 0；映射逐项对上。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    result_path = Path(brief["process"]["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _result_of(brief)
    result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=dict(payload))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    monkeypatch.setenv("TUNER_DOMAIN_E2E_TIMEOUT_S", "7000")

    assert entry.main(_argv(brief_path)) == 0
    (call,) = fake_sdk.calls
    assert call["role_id"] == "serving-agent"
    assert call["run_id"] == brief["run_id"]
    assert call["invocation_id"] == f"{brief['brief_id']}:reap-0001"
    assert call["workspace"] == Path(brief["process"]["workspace_dir"])
    assert call["approval_policy"] == "approve"
    assert call["timeout_sec"] is None
    # 轮次帽透传 brief 预算（新接口 max_turns）；subagents 改由角色配置
    # 内部绑定，调起面不再显式传空表
    assert call["max_turns"] == brief["process"]["budget"]["max_turns"]
    # prompt 只指路不增删事实：brief 全文嵌入＋关键指路行在场
    embedded = json.dumps(brief, ensure_ascii=False, indent=2)
    assert embedded[:200] in call["prompt"]
    assert str(result_path) in call["prompt"]


@pytest.mark.parametrize("damaged_trial", [False, True])
def test_hyperparam_registers_progress_and_finalizes(tmp_path, fake_sdk, monkeypatch, damaged_trial):
    from tuner.domains.brief import build_domain_brief
    from domain_agents.common.model_service import manager
    from domain_agents.optix import aisbench, cleanup

    run_dir = tmp_path / "tuner-demo-run"
    brief = build_domain_brief(_sources(run_dir=str(run_dir), slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    payload = _result_of(brief)
    Path(brief["process"]["result_path"]).write_text(json.dumps(payload), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=dict(payload))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    cleaned = []
    def recover(ws, root):
        cleaned.append(("recover", ws, root))
        if damaged_trial:
            raise ValueError("AISBench trial identity differs from workspace")

    monkeypatch.setattr(aisbench, "recover_trials", recover)
    monkeypatch.setattr(manager, "cleanup_workspace", lambda ws, root: cleaned.append(("cleanup", ws, root)))
    monkeypatch.setattr(cleanup, "check_legacy_cleanup", lambda *_: None)
    assert entry.main(_argv(brief_path, role="optix")) == 0
    assert cleaned == [("recover", workspace, run_dir), ("cleanup", workspace, run_dir)]
    assert fake_sdk.calls[0]["tool_registry"].get("report_progress")
    with pytest.raises(ValueError, match="Application tool is not registered"):
        fake_sdk.calls[0]["tool_registry"].get("bind_optix_run")
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["workflow"] == "optix/v1"
    assert state["execution_status"] == "completed"
    # Only a partial schema is available. Do not convert it to a failed role.
    assert state["finalization"] == {"cleanup": "completed", "delivery_check": "completed"}
    assert state["domain_status"] == "completed"


def test_hyperparam_observes_trial_records_during_session(tmp_path, fake_sdk, monkeypatch):
    import asyncio
    from tuner.domains.brief import build_domain_brief
    from domain_agents.common.model_service import manager
    from domain_agents.optix import cleanup

    run_root = tmp_path / "tuner-demo-run"
    brief = build_domain_brief(_sources(run_dir=str(run_root), slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    run = workspace / "trials/candidate"
    run.mkdir(parents=True)
    (run / "trial.json").write_text(json.dumps({
        "id": "candidate", "phase": "search", "status": "interrupted", "started": True,
    }), encoding="utf-8")
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    payload = _result_of(brief)
    Path(brief["process"]["result_path"]).write_text(json.dumps(payload), encoding="utf-8")
    async def invoke(self, role_id, **kwargs):
        registry = kwargs["tool_registry"]
        assert (await registry.invoke("report_progress", {"action": "enter", "stage": "search"}))["recorded"]
        await asyncio.sleep(0.1)
        return _FakeResult(data=dict(payload))
    monkeypatch.setattr(fake_sdk, "run_role", invoke)
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    monkeypatch.setattr(manager, "cleanup_workspace", lambda *_: None)
    monkeypatch.setattr(cleanup, "check_legacy_cleanup", lambda *_: None)
    assert entry.main(_argv(brief_path, role="optix")) == 0
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["optix_observation"]["last_round"]["candidate_id"] == "candidate"
    assert state["current_stage"] == "search"


def test_hyperparam_progress_write_failure_does_not_block_delivery(tmp_path, fake_sdk, monkeypatch):
    from tuner.domains.brief import build_domain_brief
    from domain_agents.common.model_service import manager
    from domain_agents.optix import cleanup
    from domain_agents.common import role_progress as progress

    run_dir = tmp_path / "tuner-demo-run"
    brief = build_domain_brief(_sources(run_dir=str(run_dir), slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    payload = _result_of(brief)
    Path(brief["process"]["result_path"]).write_text(json.dumps(payload), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=dict(payload))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    monkeypatch.setattr(manager, "cleanup_workspace", lambda *_: None)
    monkeypatch.setattr(cleanup, "check_legacy_cleanup", lambda *_: None)
    def unavailable(*_args, **_kwargs):
        raise OSError("state unavailable")
    monkeypatch.setattr(progress, "atomic_json", unavailable)
    assert entry.main(_argv(brief_path, role="optix")) == 0
    assert fake_sdk.calls[0]["tool_registry"].get("report_progress")


def test_hyperparam_interrupted_session_recovers_before_cleanup(tmp_path, fake_sdk, monkeypatch):
    from tuner.domains.brief import build_domain_brief
    from domain_agents.common.model_service import manager
    from domain_agents.optix import aisbench, cleanup

    run_dir = tmp_path / "tuner-demo-run"
    brief = build_domain_brief(_sources(run_dir=str(run_dir), slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    fake_sdk.answer = RuntimeError("agent interrupted")
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    calls = []
    monkeypatch.setattr(aisbench, "recover_trials", lambda ws, root: calls.append(("recover", ws, root)))
    monkeypatch.setattr(manager, "cleanup_workspace", lambda ws, root: calls.append(("cleanup", ws, root)))
    monkeypatch.setattr(cleanup, "check_legacy_cleanup", lambda *_: None)

    with pytest.raises(RuntimeError, match="agent interrupted"):
        entry.main(_argv(brief_path, role="optix"))
    assert calls == [("recover", workspace, run_dir), ("cleanup", workspace, run_dir)]


def test_hyperparam_cleanup_failure_preserves_delivery(tmp_path, fake_sdk, monkeypatch):
    from tuner.domains.brief import build_domain_brief
    from domain_agents.common.model_service import manager

    run_dir = tmp_path / "tuner-demo-run"
    brief = build_domain_brief(_sources(run_dir=str(run_dir), slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    workspace.mkdir(parents=True)
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    payload = _result_of(brief)
    Path(brief["process"]["result_path"]).write_text(json.dumps(payload), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=payload)
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-0001")
    def fail_cleanup(*_args):
        raise ValueError("cleanup not confirmed")
    monkeypatch.setattr(manager, "cleanup_workspace", fail_cleanup)
    assert entry.main(_argv(brief_path, role="optix")) == 0
    state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
    assert state["execution_status"] == "completed"
    assert state["finalization"]["cleanup"] == "failed"
    assert state["domain_status"] == "completed"


def test_self_stop_budget_is_optional(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """自停预算 env 缺席＝timeout None（只靠外层收队梯）。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    result_path = Path(brief["process"]["result_path"])
    payload = _result_of(brief)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=dict(payload))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-2")
    monkeypatch.delenv("TUNER_DOMAIN_E2E_TIMEOUT_S", raising=False)
    assert entry.main(_argv(brief_path)) == 0
    assert fake_sdk.calls[0]["timeout_sec"] is None


def test_unfinished_invocation_exits_nonzero_without_touching_the_tree(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """SDK 未完成态（timed_out/failed/无 data）＝exit 1，不写不删任何卷。"""
    brief_path = _write_brief(tmp_path)
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-3")
    fake_sdk.answer = _FakeResult(
        status="timed_out", error={"code": "timeout", "message": "deadline"}
    )
    assert entry.main(_argv(brief_path)) == 1
    fake_sdk.answer = _FakeResult(status="completed", data=None)
    assert entry.main(_argv(brief_path)) == 1
    workspace = brief_path.parent
    assert not any(workspace.glob("**/result.json"))


def test_sdk_timeout_does_not_publish_a_staged_success(tmp_path, fake_sdk, monkeypatch):
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_bytes())
    path = Path(brief["process"]["result_path"])
    path.write_text(json.dumps(_result_of(brief)), encoding="utf-8")
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "timed-out")
    fake_sdk.answer = _FakeResult(status="timed_out")
    assert entry.main(_argv(brief_path)) == 1
    assert not path.exists()
    assert json.loads(next(path.parent.glob("result.json.rejected-*")).read_bytes())["status"] == "completed"


def test_declaration_disk_mismatch_keeps_written_delivery(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """声明与盘上交卷不一致时告警并保留盘上状态。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    result_path = Path(brief["process"]["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    on_disk = _result_of(brief)
    on_disk["status"] = "partial"
    result_path.write_text(json.dumps(on_disk), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data={**_result_of(brief), "status": "completed"})
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-4")
    assert entry.main(_argv(brief_path)) == 0
    # 盘上卷原样（不代改成声明的形态）
    assert json.loads(result_path.read_text(encoding="utf-8"))["status"] == "partial"


def test_completed_without_a_written_result_exits_nonzero(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """调起完成而交卷缺席＝exit 1（声明不能替代盘上事实）。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    fake_sdk.answer = _FakeResult(data=_result_of(brief))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-5")
    assert entry.main(_argv(brief_path)) == 1


# ---------------------------------------------------------------- 围栏与用法


def test_paths_outside_the_run_root_are_refused(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """workspace/result_path 指到 run 根外＝拒绝执行（注册面污染防线）。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    brief["process"]["result_path"] = str(tmp_path / "elsewhere" / "result.json")
    brief_path.write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-6")
    assert entry.main(_argv(brief_path)) == 2
    assert fake_sdk.calls == []


def test_missing_reap_mark_refuses_to_run(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """环境缺 REAP 标＝拒绝（invocation_id 无从构造，不猜）。"""
    brief_path = _write_brief(tmp_path)
    monkeypatch.delenv("TUNER_DOMAIN_REAP_MARK", raising=False)
    assert entry.main(_argv(brief_path)) == 2
    assert fake_sdk.calls == []


def test_unreadable_or_invalid_brief_exits_two(
    tmp_path: Path, fake_sdk: _FakeSDK
):
    """brief 读不出/词表不过＝exit 2（与确定性桩同款 fail-closed 形）。"""
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    assert entry.main(_argv(broken)) == 2
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"schema_version": "1.3"}), encoding="utf-8")
    assert entry.main(_argv(wrong)) == 2
    assert fake_sdk.calls == []


def test_run_root_is_located_by_the_run_id(
    tmp_path: Path, fake_sdk: _FakeSDK, monkeypatch: pytest.MonkeyPatch
):
    """run 根＝自 brief 位上行找 run_id 同名目录（trace 落位的锚）。"""
    brief_path = _write_brief(tmp_path)
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    result_path = Path(brief["process"]["result_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _result_of(brief)
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    fake_sdk.answer = _FakeResult(data=dict(payload))
    monkeypatch.setenv("TUNER_DOMAIN_REAP_MARK", "reap-7")
    assert entry.main(_argv(brief_path)) == 0
    run_root = Path(brief["process"]["workspace_dir"]).parents[2]
    assert fake_sdk.calls[0]["run_dir"] == run_root
    assert run_root.name == brief["run_id"]


def test_cli_module_is_runnable() -> None:
    """``python -m`` 形态可起：模块带 __main__ 分支且入口符号在 __all__。"""
    assert "main" in entry.__all__
    spec = entry.__spec__
    assert spec is not None and spec.name.endswith("sdk_entry")
