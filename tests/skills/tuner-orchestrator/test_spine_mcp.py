"""SB1-1 脊柱 MCP server 的测试面（claude 底座的工具渲染＋HTTP 暴露）。

覆盖四层：

1. **单源契约**：MCP 面与 langchain 面从同一 :func:`session_tools` 骨架渲染
   ——工具名、契约文、参数表逐字相等（``==``，不是"两边差不多"）。两个
   渲染面各自维护一份清单＝两个事实源，那正是 SB1-1 要消灭的东西。
2. **真实 HTTP 往返**：streamable HTTP 客户端连上**会话专属**的 server，
   ``list_tools`` / ``call_tool`` 走全链——工具调用从 uvicorn 伺服线程
   到达控制面，与 claude 会话同一形态。
3. **跨线程 store**：工具调用在伺服线程上读写 StateStore。这是
   ``check_same_thread=False`` 的活体证明——没有它，这一组在伺服线程
   首次碰 store 即 ``ProgrammingError: SQLite objects created in a
   thread can only be used in that same thread``。脊柱线程在会话期间
   阻塞在 ``subprocess.wait`` 上，控制面必然被伺服线程跨线程使用。
4. **生命周期**：落闸幂等、临时目录清掉、上下文管理器收全部、起服失败
   响亮（RuntimeError，不给假端点）。

本机验不了的面照录：claude CLI 侧的连入与凭证（``--mcp-config`` 的最终
消费方）属 SB1-6 装机面实测——本文件验证的是脊柱这一侧的端点契约。
"""

from __future__ import annotations

import json
import socket
import time
from contextlib import AsyncExitStack
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from msagent.tuner_orchestrator.agents import spine_mcp as sm
from msagent.tuner_orchestrator.agents.tools import build_tool_catalog, session_tools
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state.store import StateStore

CLOSE_OBSERVE_SEC = 2.0  # 落闸后端口拒绝连入的观察窗（防 Windows 时序闪面）


@pytest.fixture
def run(tmp_path: Path):
    """run 目录＋已建 run 的 StateStore（与 test_agent_tools 的夹具同构）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        yield run_dir, store
    finally:
        store.close()


@pytest.fixture
def spine():
    """SpineMCP 管理器：用例收尾收全部会话（漏收的用例不泄漏端口/临时目录）。"""
    manager = sm.SpineMCP()
    try:
        yield manager
    finally:
        manager.close()


class _StubTester:
    """假同步触发通道：接线归本文件，四道门在 test_run_test.py 验。"""

    def __init__(self, answer=None):
        self.calls: list[str] = []
        self.answer = answer

    def __call__(self, kind: str):
        self.calls.append(kind)
        return self.answer if self.answer is not None else {
            "ok": True, "status": "succeeded", "kind": kind,
            "task_id": "t1", "artifacts": [], "error": None,
            "hint": "（用例预设）", "used": 1, "budget": 12,
        }


class _StubBound:
    """假 bound 通道：记录 verdict 全参（含 channel/basis 两判读通道字段）。"""

    def __init__(self, answer=None):
        self.verdicts: list[dict] = []
        self.answer = answer

    def analyze(self):
        return {"ok": True, "status": "succeeded", "tool": "analyze"}

    def verdict(self, bound, evidence, confidence, counter_evidence=None,
                channel="msopprof", basis=None):
        self.verdicts.append({
            "bound": bound, "evidence": evidence, "confidence": confidence,
            "counter_evidence": counter_evidence,
            "channel": channel, "basis": basis,
        })
        return self.answer if self.answer is not None else {
            "ok": True, "status": "succeeded", "tool": "verdict",
            "task_id": "t1", "artifacts": [], "error": None,
            "hint": "（用例预设）", "used": 1, "budget": 3,
        }


class _StubCaller:
    """假调用方反查通道：接线归本文件，三门在 test_caller_tools.py 验。"""

    def __init__(self, answer=None):
        self.calls: list[str | None] = []
        self.answer = answer

    def scan(self, term=None):
        self.calls.append(term)
        return self.answer if self.answer is not None else {
            "ok": True, "status": "succeeded", "tool": "caller_scan",
            "task_id": "t1", "artifacts": [], "error": None,
            "hint": "（用例预设）", "used": 1, "budget": 3,
        }


class _StubLab:
    """假分析实验沙箱：接线归本文件，契约/预算/守护在 test_lab_tools.py 验。"""

    def __init__(self, answer=None):
        self.calls: list[tuple[dict, str, int]] = []
        self.answer = answer

    def run(self, files, entry, timeout_sec=None):
        self.calls.append((dict(files), entry, timeout_sec))
        return self.answer if self.answer is not None else {
            "ok": True, "status": "succeeded", "tool": "analysis_run",
            "task_id": "t1", "artifacts": [], "error": None,
            "hint": "（用例预设）", "used": 1, "budget": 20,
        }


def _bindings(matrix: str):
    """绑定组合的具名矩阵：不同角色×在场绑定，供两渲染面对拍。"""
    if matrix == "bare":
        return {}
    if matrix == "operator-full":
        return {
            "tester": _StubTester(),
            "bound": _StubBound(),
            "caller": _StubCaller(),
            "lab": _StubLab(),  # operator 不声明 lab——挂上也只该看到声明的
        }
    if matrix == "analyst-full":
        return {
            "tester": _StubTester(),  # analyst 不声明 run_test——同上
            "lab": _StubLab(),
        }
    if matrix == "operator-bound-only":
        return {"tester": _StubTester(), "bound": _StubBound()}
    raise AssertionError(f"未知绑定组合 {matrix}")


def _langchain_face(role: str, run_dir, store, matrix: str):
    """旧底座渲染面：``(name, description, args_model)`` 三元组列表。"""
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    return [
        (t.name, t.description, t.args_schema)
        for t in build_tool_catalog(role, channel=channel, **_bindings(matrix))
    ]


def _session_face(role: str, run_dir, store, matrix: str):
    """单源骨架面：与上同形（langchain 的 args_schema 就是骨架的 args_model）。"""
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    return [
        (s.name, s.description, s.args_model)
        for s in session_tools(role, channel=channel, **_bindings(matrix))
    ]


def _channel(run_dir, store, phase=pm.ATTRIBUTION):
    return ich.IntentChannel(run_dir, store, phase=phase, round_no=1)


async def _served_face(handle):
    """MCP 渲染面（经真实 HTTP list_tools）：``(name, description, inputSchema)``。"""
    async with AsyncExitStack() as stack:
        read, write, _ = await stack.enter_async_context(
            streamablehttp_client(handle.url)
        )
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools = await session.list_tools()
        return [
            (t.name, t.description, dict(t.inputSchema))
            for t in tools.tools
        ]


def _payload(result):
    """call_tool 的应答解包：优先 structuredContent，缺则解析文本 JSON。"""
    structured = getattr(result, "structuredContent", None)
    if structured:
        return dict(structured)
    return json.loads(result.content[0].text)


# --------------------------------------------- 单源契约：两渲染面逐字对拍


@pytest.mark.parametrize("role, matrix", [
    ("analyst", "bare"),
    ("analyst", "analyst-full"),
    ("operator", "bare"),
    ("operator", "operator-bound-only"),
    ("operator", "operator-full"),
    ("critic", "bare"),
    ("nope", "bare"),
])
def test_session_face_equals_the_langchain_face(role, matrix, run):
    """骨架面与旧底座渲染面完全一致：名、契约文、参数表三样逐字相等。

    骨架是唯一可见性源；langchain 面若与骨架分叉，说明渲染时又造了第二份
    契约。角色×绑定组合扫一遍——可见性、绑定在场性两裁决都在骨架里。
    """
    run_dir, store = run
    assert _session_face(role, run_dir, store, matrix) == _langchain_face(
        role, run_dir, store, matrix
    )


@pytest.mark.asyncio
async def test_served_face_equals_the_langchain_face(spine, run):
    """MCP 面（真实 HTTP list_tools）与 langchain 面逐字相等。

    名与契约文直接比；参数表按 ``args_model.model_json_schema()`` 比——
    FastMCP 从闭包签名推导会丢字段描述（Field description 不进签名），
    故脊柱侧注册后覆写 ``.parameters``；这里三面对拍＝覆写真的生效，
    claude 读到的参数表与旧底座 langchain 面逐字同源。
    """
    run_dir, store = run
    for role, matrix in (("operator", "operator-full"),
                         ("analyst", "analyst-full")):
        specs = session_tools(
            role, channel=_channel(run_dir, store), **_bindings(matrix)
        )
        handle = spine.open_session(
            role, channel=_channel(run_dir, store), **_bindings(matrix)
        )
        try:
            served = {
                name: (desc, schema)
                for name, desc, schema in await _served_face(handle)
            }
        finally:
            spine.close_session(handle)
        assert set(served) == {s.name for s in specs}, role
        for spec in specs:
            desc, schema = served[spec.name]
            assert desc == spec.description, (role, spec.name)
            assert schema == spec.args_model.model_json_schema(), (role, spec.name)


@pytest.mark.asyncio
async def test_critic_session_serves_no_tools(spine, run):
    """零工具会话照常可开且真的零工具——critic 的独立性由构造保证。"""
    run_dir, store = run
    handle = spine.open_session("critic", channel=_channel(run_dir, store))
    try:
        assert await _served_face(handle) == []
    finally:
        spine.close_session(handle)


@pytest.mark.asyncio
async def test_unbound_tools_stay_absent_over_http(spine, run):
    """绑定未齐即不可达在 MCP 面同样成立：裸 operator 只见读写路径。"""
    run_dir, store = run
    handle = spine.open_session("operator", channel=_channel(run_dir, store))
    try:
        served = {name for name, _, _ in await _served_face(handle)}
    finally:
        spine.close_session(handle)
    assert served == {"emit_intent", "get_state", "get_artifact", "why_denied"}


# --------------------------------------------- 真实 HTTP 往返：call_tool 全链


@pytest.mark.asyncio
async def test_tool_calls_reach_the_bound_channels_over_http(spine, run):
    """触发工具经 HTTP 全链透传：kind / term / channel+basis 原样到桩。

    bound_verdict 的 channel/basis（辩点 4 拍板的 backup 判读路）在 MCP 面
    也要可达——同一份骨架闭包，修过的签名在两个渲染面上都生效。
    """
    run_dir, store = run
    tester, bound, caller = _StubTester(), _StubBound(), _StubCaller()
    channel = _channel(run_dir, store, phase=pm.OPERATOR_TUNING)
    handle = spine.open_session(
        "operator", channel=channel, tester=tester, bound=bound, caller=caller
    )
    try:
        async with AsyncExitStack() as stack:
            read, write, _ = await stack.enter_async_context(
                streamablehttp_client(handle.url)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()

            got = _payload(await session.call_tool("run_test", {"kind": "accuracy"}))
            assert got["ok"] is True
            assert tester.calls == ["accuracy"]

            _payload(await session.call_tool(
                "caller_scan", {"term": "token_bin_counts"}
            ))
            assert caller.calls == ["token_bin_counts"]

            got = _payload(await session.call_tool(
                "bound_verdict",
                {
                    "bound": "带宽受限",
                    "evidence": "PipeUtilization aiv 85%",
                    "confidence": 0.8,
                    "channel": "backup",
                    "basis": "roofline 手算：bytes/peak 对照",
                },
            ))
            assert got["ok"] is True
            assert bound.verdicts == [{
                "bound": "带宽受限",
                "evidence": "PipeUtilization aiv 85%",
                "confidence": 0.8,
                "counter_evidence": None,
                "channel": "backup",
                "basis": "roofline 手算：bytes/peak 对照",
            }]
    finally:
        spine.close_session(handle)


@pytest.mark.asyncio
async def test_cross_thread_store_read_write_over_http(spine, run):
    """伺服线程上读写 StateStore 全链可走（check_same_thread=False 的活体）。

    读面：get_state 在伺服线程上做状态投影；写面：emit_intent 的受拒事件
    从伺服线程落库、主线程能读回。门禁结论与 langchain 面同一份
    （coordinator_managed_action）——单源契约不只参数表，行为也同源。
    没有跨线程 store 这条，脊柱在会话期间根本阻塞不住 ``subprocess.wait``。
    """
    run_dir, store = run
    channel = _channel(run_dir, store)
    handle = spine.open_session("analyst", channel=channel)
    try:
        async with AsyncExitStack() as stack:
            read, write, _ = await stack.enter_async_context(
                streamablehttp_client(handle.url)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()

            state = _payload(await session.call_tool("get_state", {}))
            assert state["phase"] == pm.ATTRIBUTION
            assert "missing_facts" in state

            denial = _payload(await session.call_tool(
                "emit_intent",
                {
                    "intent_type": im.PROPOSE_ACTION,
                    "payload": {"action_name": "bench.perf"},
                },
            ))
            assert denial["accepted"] is False
            assert "coordinator_managed_action" in denial["rules"]

        # 写面在库里有账：主线程（脊柱线程）能读回伺服线程落的行
        why = channel.reader("why_denied", {"action_name": "bench.perf"})
        assert why["denials"], "受拒事件应从伺服线程落库、主线程可读回"
        assert why["denials"][-1]["hint"]
    finally:
        spine.close_session(handle)


# --------------------------------------------- --mcp-config 端点契约


def test_config_file_shape(spine, run):
    """手柄携带的 --mcp-config 文件形状：单服务、http 型、URL 与手柄一致。"""
    run_dir, store = run
    handle = spine.open_session("analyst", channel=_channel(run_dir, store))
    try:
        config = json.loads(handle.config_path.read_text(encoding="utf-8"))
    finally:
        spine.close_session(handle)
    assert set(config) == {"mcpServers"}
    (entry,) = config["mcpServers"].values()
    assert entry["type"] == "http"
    assert entry["url"] == handle.url
    assert handle.url.startswith("http://127.0.0.1:")
    assert handle.url.endswith("/mcp")


def test_extra_servers_merge_into_the_config_and_spine_wins_names(spine, run):
    """SB1-3 外部服并进：extra_servers 原样进 --mcp-config（脊柱 server 照常
    在场）；与脊柱撞名时脊柱优先——脊柱是工具门的持有者，名字被盖等于丢门。"""
    run_dir, store = run
    handle = spine.open_session(
        "analyst",
        channel=_channel(run_dir, store),
        extra_servers={
            "msprof-mcp": {"type": "stdio", "command": "msprof-mcp", "args": []},
            "tuner": {"type": "stdio", "command": "impostor", "args": []},
        },
    )
    try:
        config = json.loads(handle.config_path.read_text(encoding="utf-8"))
    finally:
        spine.close_session(handle)
    servers = config["mcpServers"]
    assert set(servers) == {"tuner", "msprof-mcp"}
    assert servers["msprof-mcp"] == {
        "type": "stdio", "command": "msprof-mcp", "args": [],
    }
    assert servers["tuner"]["type"] == "http"
    assert servers["tuner"]["url"] == handle.url  # 冒名者没盖掉脊柱端点


# --------------------------------------------- 生命周期


def test_close_is_idempotent_and_cleans_up(spine, run):
    """落闸幂等、临时目录清掉、端口随即拒绝连入。"""
    run_dir, store = run
    handle = spine.open_session("analyst", channel=_channel(run_dir, store))
    tmpdir = Path(handle._tmpdir)
    assert handle.config_path.exists()
    spine.close_session(handle)
    spine.close_session(handle)  # 幂等：二调静默
    handle.close()  # 直调 close 同样静默
    assert not handle.config_path.exists()
    assert not tmpdir.exists()

    deadline = time.monotonic() + CLOSE_OBSERVE_SEC
    while time.monotonic() < deadline:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(("127.0.0.1", handle.port))
        except OSError:
            return  # 拒绝连入＝落闸生效
        finally:
            probe.close()
        time.sleep(0.05)
    raise AssertionError("落闸后端口仍在接受连入")


def test_context_manager_closes_all_sessions(run):
    """上下文管理器收全部：漏收的会话在退出时一并落闸。"""
    run_dir, store = run
    channel = _channel(run_dir, store)
    with sm.SpineMCP() as manager:
        handles = [manager.open_session("analyst", channel=channel) for _ in range(2)]
    assert all(not h.config_path.exists() for h in handles)


def test_open_session_failure_is_loud(spine, run, monkeypatch):
    """起服失败响亮报错（RuntimeError 带角色名），不给假端点。

    注入的异常从伺服线程死出来——那是本用例的机制本身（线程早死即起服
    失败），故把 threading.excepthook 压平成静默，免得它被当作意外线索。
    """
    run_dir, store = run
    channel = _channel(run_dir, store)
    monkeypatch.setattr("threading.excepthook", lambda _args: None)

    def _die(*args, **kwargs):
        raise RuntimeError("（用例注入的装载失败）")

    monkeypatch.setattr(sm.uvicorn.Server, "run", _die)
    with pytest.raises(RuntimeError, match="operator"):
        spine.open_session("operator", channel=channel)
