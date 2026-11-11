"""runner 的 claude 底座测试面（SB1-2：调起契约、信封归一、预算纪律、收尾回账）。

假 claude 策略：``claude_executable`` 是唯一装机 seam（公共名单源——env.py 的
版本快照探针同走这里），测试面注入一个假可执行
文件（python 脚本＋Windows 的 .cmd／POSIX 的 .sh 包装）——它吃 argv 与 stdin、
按脚本打印信封，不依赖真实 claude 与网关。真 claude 的旗标行为（``--max-turns``
真截断、``--mcp-config`` 真连入、凭证面）属 SB1-6 装机面实测；本文件钉的是
脊柱这一侧的契约：

1. **argv 装配**：``-p``、``--output-format json``、``--max-turns``、
   ``--mcp-config``，提示词走 stdin，cwd＝run 目录（旧 AgentContext.working_dir
   的同一条纪律）；角色旗标段（``--append-system-prompt`` 等三件套）来自
   session_config——runner 测试里桩成短文案（Windows .cmd 包装的 argv 长度面
   与真角色说明内容无关，真内容在 ``test_session_config.py`` 钉）。
2. **信封归一**：success／error_max_turns／error_during_execution／非零退出码／
   垃圾输出各归各的 ``ok=False``；turns 只在拿得到时给。
3. **预算纪律**：调起前已耗尽不起进程；会话中到期 TERM→宽限→KILL——调用序
   经假 Popen 平台无关心钉死，真子进程用例钉接线。
4. **收尾回账**：提取候选序（从尾往头）＋UPDATE_NOTE 同一份校验器（不合
   schema＝None，不翻盘会话结论）。
5. **端到端全链**：假 claude 以真 MCP 客户端连上脊柱的真 server 调真工具——
   工具调用经伺服线程落真 StateStore，计数从真事件流回 AgentOutcome
   （analyst 弧：emit_intent 落真事件流；operator 弧：run_test 触发到代码侧
   的测量桩——SB1 收口门「两角色端到端」的机器面都在此）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents import runner as rn
from msagent.tuner_orchestrator.agents import session_config as sc
from msagent.tuner_orchestrator.intents import channel as ich
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state.store import StateStore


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


# ---------------------------------------------------------------- 假 claude

# 生成脚本的前奏：流按 utf-8 重配（Popen 侧写 utf-8；子进程 Windows 缺省 cp936
# 会把中文提示词与信封读成乱码），argv／prompt／out 三样备好，再给两个 helper。
_PREAMBLE = """import json, os, sys
for _stream in (sys.stdin, sys.stdout):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
argv = sys.argv[1:]
prompt = sys.stdin.read()
out = os.environ.get("FAKE_CLAUDE_OUT")
NL = chr(10)

def envelope(result="", subtype="success", is_error=False, num_turns=1, **extra):
    doc = {"type": "result", "subtype": subtype, "is_error": is_error,
           "num_turns": num_turns, "result": result}
    doc.update(extra)
    sys.stdout.write(json.dumps(doc, ensure_ascii=False) + NL)

def record(tag, data):
    if out:
        with open(os.path.join(out, tag), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(data, ensure_ascii=False) + NL)
"""


def _install_fake_claude(monkeypatch, tmp_path: Path, body: str) -> Path:
    """生成并注入一个假 claude 可执行文件。

    入：``body`` 假 claude 的脚本正文（可用 ``argv``／``prompt``／``record``／
    ``envelope``／``NL``）。出：可执行文件路径。

    同时把会话配置三件套桩成短文案：角色说明真内容在 ``test_session_config.py``
    钉，这里只需要旗标在 argv 里（Windows .cmd 包装的命令行长度有限，真角色
    说明是数 KB 中文）；skill 物化桩空——本文件不测 skill 面，真 skill 集合
    也不该被每次调起拷进 tmp run 目录。
    """
    monkeypatch.setattr(
        sc, "system_prompt_text", lambda role: f"[{role} 角色说明（测试桩）]"
    )
    monkeypatch.setattr(sc, "skills_for_role", lambda role: [])
    script = tmp_path / "fake_claude.py"
    script.write_text(_PREAMBLE + body, encoding="utf-8")
    if os.name == "nt":
        wrapper = tmp_path / "fake_claude.cmd"
        wrapper.write_text(
            f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8"
        )
    else:
        wrapper = tmp_path / "fake_claude.sh"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    monkeypatch.setattr(rn, "claude_executable", lambda: str(wrapper))
    return wrapper


@pytest.fixture
def rec_dir(tmp_path: Path, monkeypatch):
    """假 claude 的记录目录（FAKE_CLAUDE_OUT 指过去，脚本往里落记录）。"""
    path = tmp_path / "rec"
    path.mkdir()
    monkeypatch.setenv("FAKE_CLAUDE_OUT", str(path))
    yield path


def _read(rec_dir: Path, tag: str) -> dict:
    lines = (rec_dir / tag).read_text(encoding="utf-8").splitlines()
    assert lines, f"假 claude 没有落 {tag} 记录"
    return json.loads(lines[0])


def _request(run_dir, store, **overrides) -> reg.AgentRequest:
    """出：一个绑定真通道的 analyst 调起输入；``overrides`` 透传 AgentRequest。"""
    channel = ich.IntentChannel(run_dir, store, phase=pm.ATTRIBUTION, round_no=1)
    fields = {
        "role": "analyst",
        "phase": pm.ATTRIBUTION,
        "round_no": 1,
        "prompt": "（用例提示词）",
        "run_dir": run_dir,
        "channel": channel,
        "reader": channel.reader,
    }
    fields.update(overrides)
    return reg.AgentRequest(**fields)


# ---------------------------------------------------------------- 信封归一


def test_success_envelope_maps_to_ok(run, tmp_path, monkeypatch):
    """success 信封：ok／turns／last_message 逐键对上，计数零。"""
    _install_fake_claude(
        monkeypatch, tmp_path, 'envelope("归因收尾说明", num_turns=3)'
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok, outcome.error
    assert outcome.turns == 3
    assert outcome.last_message == "归因收尾说明"
    assert outcome.error == ""
    assert (outcome.intents, outcome.accepted, outcome.denied) == (0, 0, 0)
    assert outcome.closing_note is None


def test_argv_prompt_cwd_and_config_reach_claude(run, tmp_path, monkeypatch, rec_dir):
    """argv 装配、提示词走 stdin、cwd＝run 目录、--mcp-config 文件在会话期间
    真在场且形状对；会话收尾后临时配置随会话清掉。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        """
config_path = argv[argv.index("--mcp-config") + 1]
record("call", {
    "argv": argv,
    "prompt": prompt,
    "cwd": os.getcwd(),
    "config": json.loads(open(config_path, encoding="utf-8").read()),
})
envelope("完成", num_turns=1)
""",
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok, outcome.error
    rec = _read(rec_dir, "call")
    assert rec["prompt"] == "（用例提示词）"
    assert os.path.normcase(rec["cwd"]) == os.path.normcase(str(run_dir.resolve()))
    for flag in ("-p", "--output-format", "json", "--max-turns", "120"):
        assert flag in rec["argv"], f"argv 缺 {flag}：{rec['argv']}"
    # 三件套旗标段在场（真值内容由 test_session_config.py 钉）
    assert "--append-system-prompt" in rec["argv"]
    assert (
        rec["argv"][rec["argv"].index("--append-system-prompt") + 1]
        == "[analyst 角色说明（测试桩）]"
    )
    assert "--allowedTools" in rec["argv"]
    assert "--disallowedTools" in rec["argv"]
    assert "--setting-sources" in rec["argv"]
    allowed = rec["argv"][rec["argv"].index("--allowedTools") + 1]
    assert "mcp__tuner" in allowed.split(","), allowed
    entry = rec["config"]["mcpServers"]["tuner"]
    assert entry["type"] == "http"
    assert entry["url"].startswith("http://127.0.0.1:")
    config_path = Path(rec["argv"][rec["argv"].index("--mcp-config") + 1])
    # 会话收尾：配置文件（连同临时目录）被 close_session 清掉
    assert not config_path.exists()


def test_max_turns_flag_follows_the_request(run, tmp_path, monkeypatch, rec_dir):
    """``--max-turns`` 跟着 AgentRequest 走（角色预算→旗标值，直迁语义）。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'record("call", {"argv": argv})\nenvelope("完成")',
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store, max_turns=7))
    assert outcome.ok, outcome.error
    argv = _read(rec_dir, "call")["argv"]
    assert argv[argv.index("--max-turns") + 1] == "7"


def test_role_gate_rejects_non_session_roles(run, tmp_path, monkeypatch):
    """门（SESSION_ROLES）先于一切：非会话角色不起 MCP、不起进程。"""
    run_dir, store = run
    sentinel = _NoSpine()
    monkeypatch.setattr(rn, "_spine_mcp", sentinel)
    monkeypatch.setattr(
        rn, "claude_executable",
        lambda: pytest.fail("角色门没拦住就去找可执行文件了"),
    )
    outcome = rn.run_agent(_request(run_dir, store, role="critic"))
    assert outcome.ok is False
    assert "不开 MCP 会话" in outcome.error
    assert "critic" in outcome.error


class _NoSpine:
    """哨兵：被调用即败——证明门在开 server 之前。"""

    def __call__(self):
        pytest.fail("角色门没拦住就开 MCP 会话了")


def test_missing_claude_exe_is_a_clean_failure(run, monkeypatch):
    """claude 未装机：干净失败（ok=False 带指引），不抛、不开会话。"""
    monkeypatch.setattr(rn, "claude_executable", lambda: None)
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok is False
    assert "找不到 claude 可执行文件" in outcome.error


def test_spent_deadline_fails_before_the_spawn(run, tmp_path, monkeypatch, rec_dir):
    """预算已尽：不起进程，如实报「调起前」——区别于会话中到期被截断。"""
    _install_fake_claude(
        monkeypatch, tmp_path, 'record("call", {"argv": argv})\nenvelope("完成")'
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store, deadline=time.monotonic() - 1))
    assert outcome.ok is False
    assert "调起前时间预算已耗尽" in outcome.error
    assert not (rec_dir / "call").exists(), "预算已尽仍起了进程"


def test_garbage_stdout_is_a_clean_failure(run, tmp_path, monkeypatch):
    """输出不是 JSON：ok=False、turns 留空（没测到≠0 次）、stdout 尾进 detail。"""
    _install_fake_claude(monkeypatch, tmp_path, 'sys.stdout.write("hello world")')
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok is False
    assert "不是合法的 JSON 信封" in outcome.error
    assert outcome.turns is None
    assert "hello world" in outcome.detail


def test_error_envelope_maps_to_failure(run, tmp_path, monkeypatch):
    """is_error／非 success subtype：ok=False，result 尾巴带回去，turns 照带。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'envelope("执行中途崩溃", subtype="error_during_execution",'
        "is_error=True, num_turns=2)",
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok is False
    assert "error_during_execution" in outcome.error
    assert "is_error" in outcome.error
    assert outcome.turns == 2
    assert "执行中途崩溃" in outcome.detail
    assert outcome.last_message == "执行中途崩溃"


def test_max_turns_exhaustion_keeps_the_turn_count(run, tmp_path, monkeypatch):
    """error_max_turns 单列：会话真跑过（turns 有值）被旗标截断——与预算截断
    （turns=None）的处置分流。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'envelope("达到上限", subtype="error_max_turns", num_turns=120)',
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store, max_turns=120))
    assert outcome.ok is False
    assert "轮次上限" in outcome.error
    assert outcome.turns == 120


def test_nonzero_exit_is_a_clean_failure(run, tmp_path, monkeypatch):
    """非零退出码：ok=False、stderr 尾进 detail。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'sys.stderr.write("boom")\nsys.exit(3)',
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok is False
    assert "claude 退出码 3" in outcome.error
    assert "boom" in outcome.detail


# ---------------------------------------------------------------- 预算纪律


def test_budget_deadline_cuts_the_session(run, tmp_path, monkeypatch, rec_dir):
    """会话中到期：不陪挂，TERM→宽限→KILL 收掉，turns 留空、计数照带回。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'record("call", {"argv": argv})\nimport time\ntime.sleep(60)',
    )
    run_dir, store = run
    t0 = time.monotonic()
    outcome = rn.run_agent(
        _request(run_dir, store, deadline=time.monotonic() + 1.5)
    )
    assert outcome.ok is False
    assert "时间预算" in outcome.error
    assert outcome.turns is None
    assert time.monotonic() - t0 < 30  # 没陪挂 60s
    argv = _read(rec_dir, "call")["argv"]
    config_path = Path(argv[argv.index("--mcp-config") + 1])
    assert not config_path.exists(), "截断路径上会话也要收掉"


def test_kill_discipline_terminates_then_kills(monkeypatch):
    """超时纪律的调用编排（经假 Popen，平台无关）：收停 → 宽限
    （CLEANUP_TIMEOUT_SEC）→ 硬杀，三步不缺；宽限轮不再喂 stdin。

    平台机械层（POSIX 的 TERM/KILL、Windows 的 taskkill 树杀）单测里照直穿到
    假进程——本用例钉的是 ``_run_claude`` 的编排序，平台面由真子进程用例
    （test_budget_deadline_cuts_the_session，本机即 Windows 树杀活体）盖住。
    """
    monkeypatch.setattr(rn, "CLEANUP_TIMEOUT_SEC", 0.05)
    calls: list[tuple] = []

    class _Proc:
        pid = 4242
        returncode = -9
        n = 0

        def communicate(self, input=None, timeout=None):  # noqa: A002
            self.n += 1
            calls.append(("communicate", input, timeout))
            if self.n <= 2:  # 前两轮都拒退（模拟 TERM 抗命）
                raise subprocess.TimeoutExpired(cmd="claude", timeout=timeout)
            return ("", "")

        def terminate(self) -> None:
            calls.append(("terminate",))

        def kill(self) -> None:
            calls.append(("kill",))

    monkeypatch.setattr(rn.subprocess, "Popen", lambda *a, **k: _Proc())
    monkeypatch.setattr(rn, "_graceful_stop", lambda proc: proc.terminate())
    monkeypatch.setattr(rn, "_final_kill", lambda proc: proc.kill())
    rc, out, err, timed_out = rn._run_claude(["claude"], "提示词", cwd=None, timeout=1.0)
    assert timed_out is True
    assert [c[0] for c in calls] == [
        "communicate", "terminate", "communicate", "kill", "communicate",
    ]
    # 首发：提示词上 stdin；宽限轮：不再喂、时限＝CLEANUP_TIMEOUT_SEC
    assert calls[0][1] == "提示词"
    assert calls[2][1] is None
    assert calls[2][2] == 0.05
    assert rc == -9


def test_no_timeout_runs_to_completion(run, tmp_path, monkeypatch):
    """无时间预算（仅 max_turns 一层）：不限时，子进程跑完即返回。"""
    _install_fake_claude(monkeypatch, tmp_path, 'envelope("跑完了", num_turns=1)')
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok, outcome.error


# ---------------------------------------------------------------- 收尾回账

_NOTE = {
    "phase": "ATTRIBUTION",
    "task_summary": "完成 rank0 decode 归因，选定 demo_op",
    "attempts": ["读 manifest", "排占比"],
    "failure_evidence": "（无失败）",
    "conclusion": "候选 demo_op 入池首位",
}


def test_closing_note_adopts_a_compliant_fenced_block():
    """合 schema 的围栏块被采纳：五字段逐键对上。"""
    text = (
        "总结：本次归因完成。\n```json\n"
        + json.dumps({"handoff_memory": _NOTE}, ensure_ascii=False)
        + "\n```"
    )
    assert rn._closing_note(text) == _NOTE


def test_closing_note_takes_the_last_block_and_skips_bad_ones():
    """多块时从尾往头：最后一块合 schema 即采纳，前面的坏块不挡路。"""
    bad = json.dumps(
        {"handoff_memory": {k: v for k, v in _NOTE.items() if k != "conclusion"}},
        ensure_ascii=False,
    )
    text = (
        "```json\n" + bad + "\n```\n正文……\n```json\n"
        + json.dumps({"handoff_memory": _NOTE}, ensure_ascii=False)
        + "\n```"
    )
    assert rn._closing_note(text) == _NOTE


def test_closing_note_accepts_bare_json_and_the_old_string_form():
    """裸 JSON（无围栏）与旧形态纯字符串（同一份校验器说合法）都被采纳。"""
    bare = json.dumps({"handoff_memory": _NOTE}, ensure_ascii=False)
    assert rn._closing_note(bare) == _NOTE
    assert rn._closing_note('{"handoff_memory": "旧形态纯文本"}') == "旧形态纯文本"


@pytest.mark.parametrize(
    "memory",
    [
        {k: v for k, v in _NOTE.items() if k != "conclusion"},  # 缺字段
        {**_NOTE, "extra_key": "未知键"},  # 封闭词表外
        {**_NOTE, "task_summary": ""},  # 字段值为空
    ],
)
def test_closing_note_refuses_schema_violations(memory):
    """不合 schema＝None，且判定与 UPDATE_NOTE 门禁同一份校验器——回账面不造
    第二套标准（校验器说有问题，这里就不采纳）。"""
    assert im.validate_handoff_note({"handoff_memory": memory}), "用例前提：门禁侧判不合规"
    assert rn._closing_note(
        "```json\n" + json.dumps({"handoff_memory": memory}, ensure_ascii=False) + "\n```"
    ) is None


def test_closing_note_without_json_or_with_prose_only():
    """散文收尾／空文本＝None：回账是增益不是门。"""
    assert rn._closing_note("干完了，收工。") is None
    assert rn._closing_note("") is None


def test_closing_note_rides_the_envelope(run, tmp_path, monkeypatch):
    """全链位：回账从 claude 的最终回答提取，装进 AgentOutcome.closing_note。"""
    body = (
        'envelope("收尾如下：" + NL + NL + "```json" + NL + '
        + repr(json.dumps({"handoff_memory": _NOTE}, ensure_ascii=False))
        + ' + NL + "```", num_turns=2)'
    )
    _install_fake_claude(monkeypatch, tmp_path, body)
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok, outcome.error
    assert outcome.closing_note == _NOTE
    assert outcome.last_message.startswith("收尾如下：")


# ------------------------------------- 端到端全链（假 claude 驱动真脊柱）


def test_end_to_end_fake_claude_drives_the_real_spine_tools(
    run, tmp_path, monkeypatch, rec_dir
):
    """端到端全链：假 claude 以真 MCP 客户端连脊柱真 server、调真工具——
    get_state 读到真投影、emit_intent 落真事件流，计数经 ``_channel_counts``
    从事件流回到 AgentOutcome。SB1 收口门「claude 会话 analyst 端到端」的
    机器面在此；真 claude 的连入属 SB1-6 装机面实测。
    """
    _install_fake_claude(
        monkeypatch, tmp_path,
        """
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

config_path = argv[argv.index("--mcp-config") + 1]
url = json.loads(open(config_path, encoding="utf-8").read())["mcpServers"]["tuner"]["url"]

def payload(result):
    structured = getattr(result, "structuredContent", None)
    if structured:
        return dict(structured)
    return json.loads(result.content[0].text)

async def main():
    async with streamablehttp_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            state = payload(await session.call_tool("get_state", {}))
            denial = payload(await session.call_tool("emit_intent", {
                "intent_type": "PROPOSE_ACTION",
                "payload": {"action_name": "bench.perf"},
            }))
            return state, denial

state, denial = asyncio.run(main())
record("loop", {
    "phase": state.get("phase"),
    "accepted": denial.get("accepted"),
    "rules": denial.get("rules"),
})
envelope("全链收尾", num_turns=2)
""",
    )
    run_dir, store = run
    outcome = rn.run_agent(_request(run_dir, store))
    assert outcome.ok, outcome.error
    assert outcome.turns == 2
    rec = _read(rec_dir, "loop")
    # 工具侧：会话真连上了本会话专属 server，读到真投影、真门禁回执
    assert rec["phase"] == pm.ATTRIBUTION
    assert rec["accepted"] is False
    assert "coordinator_managed_action" in rec["rules"]
    # 计数侧：intent 与被拒从真事件流数出来（不信 claude 自述）
    assert outcome.intents == 1
    assert outcome.accepted == 0
    assert outcome.denied == 1


class _StubTester:
    """假测量触发：记录 kind、按预设应答——e2e 只验「触发权在会话、执行在
    代码侧」的接线，测量本身的四道门不在此（见 test_agent_tools 的 run_test 节）。"""

    def __init__(self):
        self.kinds: list[str] = []

    def __call__(self, kind):
        self.kinds.append(kind)
        return {
            "status": "ok",
            "artifact": "round-1/tuning/demo_op/accuracy.json",
            "next": "先 accuracy 后 perf；读数经 get_artifact 读产物",
        }


def test_end_to_end_operator_session_triggers_run_test_over_the_spine(
    run, tmp_path, monkeypatch, rec_dir
):
    """operator 端到端伪件弧（SB1 收口门另一半）：假 claude 以真 MCP 客户端
    连脊柱、以 operator 会话触发 run_test——测量执行在代码侧（tester 桩），
    应答经 MCP 回到会话。触发权在会话、执行权与口径在控制面的接线在此钉；
    真测量面与真 claude 连入属 SB1-6 装机面实测。
    """
    tester = _StubTester()
    _install_fake_claude(
        monkeypatch, tmp_path,
        """
import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

config_path = argv[argv.index("--mcp-config") + 1]
url = json.loads(open(config_path, encoding="utf-8").read())["mcpServers"]["tuner"]["url"]

def payload(result):
    structured = getattr(result, "structuredContent", None)
    if structured:
        return dict(structured)
    return json.loads(result.content[0].text)

async def main():
    async with streamablehttp_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = [t.name for t in tools.tools]
            reading = payload(await session.call_tool("run_test", {"kind": "accuracy"}))
            return names, reading

names, reading = asyncio.run(main())
record("loop", {"tools": names, "reading": reading})
envelope("改-测循环完成", num_turns=3)
""",
    )
    run_dir, store = run
    outcome = rn.run_agent(
        _request(
            run_dir, store, role="operator", phase=pm.OPERATOR_TUNING, tester=tester
        )
    )
    assert outcome.ok, outcome.error
    assert outcome.turns == 3
    rec = _read(rec_dir, "loop")
    # 工具可见性按角色×绑定：operator 会话（tester 已绑）看得到 run_test
    assert "run_test" in rec["tools"], rec["tools"]
    # 触发真到了代码侧（执行权不在会话手里），应答经 MCP 原样回到会话
    assert tester.kinds == ["accuracy"]
    assert rec["reading"]["status"] == "ok"
    assert "artifact" in rec["reading"]


# ---------------------------------------------------------------- 独立审查


def test_critic_parses_a_well_formed_verdict(tmp_path, monkeypatch, rec_dir):
    """critic 的 claude 形态：信封 result 里的 VERDICT/REASON 解析成裁决。"""
    _install_fake_claude(
        monkeypatch, tmp_path,
        'record("call", {"prompt": prompt})\n'
        'envelope("审阅通过。" + NL + "VERDICT: approve" + NL + "REASON: 证据齐",'
        " num_turns=1)",
    )
    review = rn.build_critic(working_dir=tmp_path)
    verdict = review([str(tmp_path / "ev.md")], None)
    assert verdict == {"verdict": "approve", "rationale": "证据齐", "timed_out": False}
    prompt = _read(rec_dir, "call")["prompt"]
    # 提示词自带结论格式教学（角色说明虽经 --append-system-prompt 挂上，
    # 输出契约钉在调起提示词里——控制面的解析面不进角色 md）
    assert "VERDICT:" in prompt
    assert "===== 结论格式 =====" in prompt


def test_critic_prompt_carries_the_evidence_and_the_gaps(
    tmp_path, monkeypatch, rec_dir
):
    """证据就地展开；读不到的如实写「读不到」而不是省略。"""
    (tmp_path / "ev.md").write_text("编辑已落盘，命中热区", encoding="utf-8")
    _install_fake_claude(
        monkeypatch, tmp_path,
        'record("call", {"prompt": prompt})\nenvelope("VERDICT: reject" + NL'
        ' + "REASON: 缺证据", num_turns=1)',
    )
    review = rn.build_critic(working_dir=tmp_path)
    review([str(tmp_path / "ev.md"), str(tmp_path / "nope.md")], None)
    prompt = _read(rec_dir, "call")["prompt"]
    assert "编辑已落盘，命中热区" in prompt
    assert "[读不到" in prompt  # 缺的证据点名，不静默省略


def test_critic_timeout_is_reject(tmp_path, monkeypatch):
    """超时归一 reject＋timed_out=True——拿不到结论默认不合入。"""
    _install_fake_claude(
        monkeypatch, tmp_path, "import time\ntime.sleep(60)"
    )
    review = rn.build_critic(working_dir=tmp_path)
    verdict = review([str(tmp_path / "ev.md")], 0.5)
    assert verdict["verdict"] == "reject"
    assert verdict["timed_out"] is True


def test_critic_failure_paths_never_raise(tmp_path, monkeypatch):
    """未装机／垃圾输出／散文无格式：一律归一 reject，不抛（调用方在执行器里）。"""
    review = rn.build_critic(working_dir=tmp_path)

    monkeypatch.setattr(rn, "claude_executable", lambda: None)
    verdict = review([str(tmp_path / "ev.md")], None)
    assert verdict["verdict"] == "reject"
    assert "审查调起失败" in verdict["rationale"]
    assert verdict["timed_out"] is False

    _install_fake_claude(monkeypatch, tmp_path, 'sys.stdout.write("not json")')
    verdict = review([str(tmp_path / "ev.md")], None)
    assert verdict["verdict"] == "reject"
    assert "JSON 信封" in verdict["rationale"]

    _install_fake_claude(
        monkeypatch, tmp_path,
        'envelope("我觉得这个改动还行。", num_turns=1)',
    )
    verdict = review([str(tmp_path / "ev.md")], None)
    assert verdict["verdict"] == "reject"
    assert "未按约定格式" in verdict["rationale"]
