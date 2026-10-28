"""agent 调起的时间预算测试（dbc9461 后续：单步挂死兜底）。

``runner.run_agent`` 的 ``ainvoke`` 此前不消费 ``request.deadline``——单次 chat
请求挂死在代理层时（真机：GLM 代理间歇挂死 26min，CPU 8s 挂起），整个调起
陪挂，预算文档宣称的"一份预算两层执行"在 runner 层没有兑现。本文件钉住
预算的三条路径：挂死被截断、预算已尽不起图、无预算不受限。

用假图（``ainvoke`` 即普通 async 函数）测，不依赖 LLM 网关——真跑路径由
真机验证覆盖，这里钉的是超时语义本身。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents import runner
from msagent.tuner_orchestrator.agents.runner import _ainvoke_within_deadline

# ---------------------------------------------------------------- 假件


class _HungGraph:
    """ainvoke 永不返回的图——模拟代理层挂死的单个 chat 请求。"""

    def __init__(self) -> None:
        self.invoked = 0

    async def ainvoke(self, payload, config, context=None):  # noqa: ANN001
        self.invoked += 1
        await asyncio.sleep(60)
        return {"messages": []}


class _InstantGraph:
    """立即返回的图。"""

    def __init__(self) -> None:
        self.invoked = 0

    async def ainvoke(self, payload, config, context=None):  # noqa: ANN001
        self.invoked += 1
        return {"messages": []}


async def _noop_cleanup() -> None:
    return None


def _fake_channel() -> SimpleNamespace:
    """出：一个无 store 的通道——计数路径对它取 (0,0,0)，reader 占位。"""
    return SimpleNamespace(store=None, reader=None)


def _request(**overrides) -> reg.AgentRequest:
    fields = {
        "role": "operator",
        "phase": "OPERATOR_TUNING",
        "round_no": 1,
        "prompt": "测试调起",
        "run_dir": Path("."),
        "channel": _fake_channel(),
        "reader": None,
        "deadline": None,
        "max_turns": 4,
        "attempt": 1,
        "approval_policy": "approve",
    }
    fields.update(overrides)
    return reg.AgentRequest(**fields)


# ---------------------------------------------------------------- 预算三态


def test_a_hung_graph_is_cut_at_the_deadline(monkeypatch, tmp_path):
    """挂死的图在预算线被截断，按失败归一——不陪挂。"""
    graph = _HungGraph()

    async def fake_create_graph(agent_name, working_dir):  # noqa: ANN001
        return graph, _noop_cleanup

    monkeypatch.setattr(runner, "_create_graph", fake_create_graph)
    # 预算含建图/工具目录的准备时间（deadline 是整个调起的时间上限）——给足
    # 准备余量，让截断落在 ainvoke 挂死那一段上
    request = _request(
        run_dir=tmp_path, deadline=time.monotonic() + 3.0
    )
    outcome = asyncio.run(runner.run_agent(request, working_dir=tmp_path))
    assert outcome.ok is False
    assert "时间预算" in outcome.error
    # turns 留空而非 0：截断时拿不到 messages，"没跑"与"跑了很久被截断"处置不同
    assert outcome.turns is None
    assert graph.invoked == 1  # 真的起过，不是预算前置检查拦的


def test_a_spent_deadline_fails_before_the_graph_runs(monkeypatch, tmp_path):
    """预算已尽：不建图不起会话，如实报"调起前"。"""
    graph = _InstantGraph()

    async def fake_create_graph(agent_name, working_dir):  # noqa: ANN001
        return graph, _noop_cleanup

    monkeypatch.setattr(runner, "_create_graph", fake_create_graph)
    request = _request(run_dir=tmp_path, deadline=time.monotonic() - 1)
    outcome = asyncio.run(runner.run_agent(request, working_dir=tmp_path))
    assert outcome.ok is False
    assert "调起前" in outcome.error
    assert graph.invoked == 0


def test_without_a_deadline_the_graph_runs_to_completion():
    """无时间预算（仅 max_turns 一层）：不受截断，跑完即返回。"""
    graph = _InstantGraph()
    result = asyncio.run(
        _ainvoke_within_deadline(graph, {}, {}, None, deadline=None)
    )
    assert result == {"messages": []}
    assert graph.invoked == 1


# ---------------------------------------------------------------- 清理护栏


async def _hung_cleanup() -> None:
    """永不返回的清理——模拟清理卡在与挂死同一个死资源上（aiosqlite 线程）。"""
    await asyncio.sleep(60)


def test_a_hung_cleanup_is_abandoned_not_awaited(monkeypatch, tmp_path):
    """挂死的清理被护栏放弃：调起结论照常返回，不陪挂。

    真机 27B 间歇挂死现场的配套：清理若卡在死资源上，没有护栏时 finally
    永不返回，agent_finished/budget_exhausted 一起被吞——挂死从"无声"变
    "更无声"。护栏语义是结论先行：超时放弃清理（资源泄漏可接受），结论
    必然入账。
    """
    monkeypatch.setattr(runner, "CLEANUP_TIMEOUT_SEC", 0.2)
    graph = _InstantGraph()

    async def fake_create_graph(agent_name, working_dir):  # noqa: ANN001
        return graph, _hung_cleanup

    monkeypatch.setattr(runner, "_create_graph", fake_create_graph)
    request = _request(run_dir=tmp_path)
    t0 = time.monotonic()
    outcome = asyncio.run(runner.run_agent(request, working_dir=tmp_path))
    assert outcome.ok is True
    # 结论在护栏时限内拿到，没陪挂清理的 60 秒
    assert time.monotonic() - t0 < 10


def test_a_hung_cleanup_does_not_swallow_the_budget_verdict(monkeypatch, tmp_path):
    """图挂死+清理也挂死：预算结论仍然返回——两层挂死不叠加成无声。"""
    monkeypatch.setattr(runner, "CLEANUP_TIMEOUT_SEC", 0.2)
    graph = _HungGraph()

    async def fake_create_graph(agent_name, working_dir):  # noqa: ANN001
        return graph, _hung_cleanup

    monkeypatch.setattr(runner, "_create_graph", fake_create_graph)
    request = _request(run_dir=tmp_path, deadline=time.monotonic() + 1.0)
    outcome = asyncio.run(runner.run_agent(request, working_dir=tmp_path))
    assert outcome.ok is False
    assert "时间预算" in outcome.error
