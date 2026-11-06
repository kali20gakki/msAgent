"""Tuner facade 三受限工具与 detached 进程管理的契约测试（工具瘦身 Phase A + B）。

覆盖四件：①``process.py`` 的 spawn/探活/停机（**真子进程**——经
``python -m msagent.cli.bootstrap.app`` 自举真实 CLI，子进程自举路径与
日志重定向只有真跑才验得出）；②facade 工具的参数→CLI 旗标组装与校验
（spawn 打桩捕获 argv，钉 facade 与 CLI 的旗标契约——两处各写一份迟早
漂移）；③status/approve 的读写契约与 factory 装配（``impl:tuner:*``
恰纳三件、不纳 deepagents 内建）；④Phase B 下线面——Tuner.yml 收窄为
三工具/零 skill/零子代理、prompt 换指 TunerController.md、旧 Tuner.md
退役哨兵（两份 facade 说明的漂移不会有任何检查抓，单一事实源靠删除兜底）。

facade 起**真**调优 run 的端到端不在此层（小时级），装机验收归真机。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from msagent.tools.internal.tuner import (
    TUNER_FACADE_TOOL_NAMES,
    tuner_approve,
    tuner_run,
    tuner_status,
)
from msagent.tuner_orchestrator import process
from msagent.tuner_orchestrator.state.store import StateStore

from test_cli import dispatch, seed_run


def _spawn_and_wait(argv: list[str], run_dir: Path, timeout: float = 30.0) -> str:
    """出：spawn 真子进程跑完后的日志内容（超时即断言失败）。"""
    info = process.spawn_detached(argv, run_dir=run_dir)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process.run_process_alive(run_dir):
            break
        time.sleep(0.2)
    else:
        process.terminate_run(run_dir)
        pytest.fail(f"子进程 {timeout}s 未退出：argv={argv}")
    return info.log_path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- process.py


def test_spawn_runs_real_cli_and_logs_output(tmp_path: Path):
    """spawn 经 ``python -m`` 自举真实 CLI：子进程退出、输出进 run 目录日志。

    code-id 是最快的只读子命令——它真跑通就证明自举路径（同一解释器、同一
    份安装、模块带 ``__main__`` 守卫）与日志重定向都成立。
    """
    run_dir = tmp_path / "r"
    log = _spawn_and_wait(["tuner", "code-id"], run_dir)
    assert "tuner_orchestrator" in log or "code" in log.lower()


def test_spawn_records_pid_and_metadata(tmp_path: Path):
    """spawn 落 ``run.pid`` 与 ``run.proc.json``：元数据与返回值一致，复盘有账。"""
    run_dir = tmp_path / "r"
    info = process.spawn_detached(["tuner", "code-id"], run_dir=run_dir)
    assert int((run_dir / "run.pid").read_text(encoding="utf-8").strip()) == info.pid
    meta = json.loads((run_dir / "run.proc.json").read_text(encoding="utf-8"))
    assert meta["pid"] == info.pid
    assert meta["argv"] == ["tuner", "code-id"]
    assert meta["started_at"]
    process.terminate_run(run_dir)  # 清场：不让子进程跨用例存活


def test_spawn_alive_then_exited(tmp_path: Path):
    """探活的两态：进程在跑为 True，退出后为 False（正常结束也是"不在了"）。"""
    run_dir = tmp_path / "r"
    sleeper = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        (run_dir / "logs").mkdir(parents=True)
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert process.run_process_alive(run_dir) is True
        sleeper.terminate()
        sleeper.wait(timeout=10)
        assert process.run_process_alive(run_dir) is False
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_terminate_run_stops_a_live_process(tmp_path: Path):
    """停机闸对非子进程也有效：detached 进程没有可继承终端，这是唯一停止路。"""
    run_dir = tmp_path / "r"
    sleeper = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
    try:
        assert process.run_process_alive(run_dir) is True
        assert process.terminate_run(run_dir) is True
        assert process.run_process_alive(run_dir) is False
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


# ---------------------------------------------------------------- tuner_run


class _Captured:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], Path]] = []

    def __call__(self, argv, *, run_dir):
        self.calls.append((list(argv), run_dir))
        return process.SpawnInfo(
            pid=4242,
            run_dir=run_dir,
            log_path=run_dir / process.RUN_LOG_NAME,
            argv=tuple(argv),
            started_at="2026-10-27T00:00:00+00:00",
        )


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> _Captured:
    cap = _Captured()
    monkeypatch.setattr(process, "spawn_detached", cap)
    return cap


@pytest.mark.asyncio
async def test_tuner_run_assembles_the_cli_flags(tmp_path: Path, captured: _Captured):
    """facade 参数组装与 ``msagent tuner run`` 旗标同名同义——argv 即契约。

    本测试也钉参数透传：pydantic 字段曾叫 ``config`` 被 langchain 当
    RunnableConfig 吞掉（入参静默落默认值），改名 ``config_path`` 后此处
    必须继续透传到 ``--config`` 旗标——同型回归先红在这里。
    """
    result = await tuner_run.ainvoke(
        {
            "action": "run",
            "model": "Qwen3-8B",
            "run_dir": str(tmp_path / "r"),
            "config_path": "cfg.yaml",
            "mode": "operator_only",
            "goal_pct": 7.5,
            "budget_minutes": 60,
            "max_rounds": 9,
            "dataset": "golden.jsonl",
            "npu_devices": "0,1",
            "port": 8003,
            "auto_agent": True,
            "agent_approval": "error",
        }
    )
    argv = captured.calls[0][0]
    assert argv[:4] == ["tuner", "run", "--model", "Qwen3-8B"]
    for flag, value in (
        ("--config", "cfg.yaml"),
        ("--mode", "operator_only"),
        ("--goal", "7.5"),
        ("--budget-minutes", "60.0"),
        ("--max-rounds", "9"),
        ("--dataset", "golden.jsonl"),
        ("--npu-devices", "0,1"),
        ("--port", "8003"),
        ("--agent-approval", "error"),
    ):
        assert flag in argv and argv[argv.index(flag) + 1] == value, f"{flag} 组装错"
    assert "--auto-agent" in argv
    assert result["pid"] == 4242 and result["argv"] == argv


@pytest.mark.asyncio
async def test_tuner_run_omits_budget_flag_when_unset(tmp_path: Path, captured: _Captured):
    """budget_minutes 缺省不设：argv 不带 --budget-minutes（与 CLI 缺省同口径）。

    11-05 用户直令：skill 模式无墙钟截断，编排器默认同口径——显式传值的
    组装对照钉在 test_tuner_run_assembles_the_cli_flags（60 → "60.0"）。
    11-06 同型追加：max_rounds 缺省不设（skill 停止条件对齐——不硬编码轮数），
    argv 也不带 --max-rounds；显式传值对照钉在同上（9 → "9"）。
    """
    await tuner_run.ainvoke(
        {"action": "run", "model": "Qwen3-8B", "run_dir": str(tmp_path / "r")}
    )
    argv = captured.calls[0][0]
    assert "--budget-minutes" not in argv
    assert "--max-rounds" not in argv


@pytest.mark.asyncio
async def test_tuner_run_resume_assembles_resume_flags(tmp_path: Path, captured: _Captured):
    """resume 旗标：run_dir 位置参数 + 可选 --unblock/--auto-agent/审批策略。"""
    await tuner_run.ainvoke(
        {
            "action": "resume",
            "run_dir": str(tmp_path / "r"),
            "unblock": True,
            "agent_approval": "reject",
        }
    )
    argv = captured.calls[0][0]
    assert argv[:3] == ["tuner", "resume", str(tmp_path / "r")]
    assert "--unblock" in argv
    assert argv[argv.index("--agent-approval") + 1] == "reject"


@pytest.mark.asyncio
async def test_tuner_run_dry_run_flag_passes_through(tmp_path: Path, captured: _Captured):
    """dry_run 透传 --dry-run（仅 action=run）：TunerController.md 承诺的试跑路径。

    CLI 的 resume 没有这个旗标，故只在 run 分支组装——TunerController.md 的
    首跑建议（先试跑确认编排顺序）靠的就是它。
    """
    await tuner_run.ainvoke(
        {"action": "run", "model": "Qwen3-8B", "run_dir": str(tmp_path / "r"), "dry_run": True}
    )
    argv = captured.calls[0][0]
    assert "--dry-run" in argv


@pytest.mark.asyncio
async def test_tuner_run_validates_required_inputs(tmp_path: Path, captured: _Captured):
    """校验先行、不空投子进程：resume 缺 run_dir、run 缺 model、目录已非空。"""
    assert "error" in await tuner_run.ainvoke({"action": "resume"})
    assert "error" in await tuner_run.ainvoke({"action": "run"})
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "旧产物").write_text("x", encoding="utf-8")
    result = await tuner_run.ainvoke({"action": "run", "model": "m", "run_dir": str(occupied)})
    assert "已非空" in result["error"]
    assert captured.calls == [], "校验失败不得 spawn"


# ---------------------------------------------------------------- tuner_status


@pytest.mark.asyncio
async def test_tuner_status_returns_projection_with_facade_view(tmp_path: Path):
    """status 与 CLI 同一份投影，另加审批明细与进程活度两个 facade 视图键。"""
    run_dir = seed_run(tmp_path, phase="BASELINE", round_no=2)
    store = StateStore(run_dir, run_dir.name)
    store.request_approval("ap-1", "CANN_CLONE", {"repo": "vllm-ascend"})
    store.close()

    result = await tuner_status.ainvoke({"run_dir": str(run_dir)})
    assert result["phase"] == "BASELINE" and result["round_no"] == 2
    assert result["model"] == "Qwen3-8B"
    assert result["pending_approvals"] == ["ap-1"]
    assert result["pending_approval_details"][0]["kind"] == "CANN_CLONE"
    assert result["process_alive"] is False, "没 spawn 过的 run 没有持有进程"


@pytest.mark.asyncio
async def test_tuner_status_reports_missing_paths_honestly(tmp_path: Path):
    """三条坏路径各自如实报错：目录不存在 / 不是 run 目录 / 无 run 记录。"""
    missing = await tuner_status.ainvoke({"run_dir": str(tmp_path / "没有")})
    assert "不存在" in missing["error"]
    plain = tmp_path / "普通目录"
    plain.mkdir()
    wrong_dir = await tuner_status.ainvoke({"run_dir": str(plain)})
    assert "不是 run 目录" in wrong_dir["error"]
    empty_run = tmp_path / "空run"
    (empty_run / "state").mkdir(parents=True)
    (empty_run / "state" / "coordinator.db").touch()
    no_record = await tuner_status.ainvoke({"run_dir": str(empty_run)})
    assert "没有 run 记录" in no_record["error"]


# ---------------------------------------------------------------- tuner_approve


@pytest.mark.asyncio
async def test_tuner_approve_decides_and_reports_remaining(tmp_path: Path):
    """审批落账、剩余清单如实；词表与 store 一致（approved/denied）。"""
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.request_approval("ap-1", "CANN_CLONE", {})
    store.request_approval("ap-2", "CANN_CLONE", {})
    store.close()

    result = await tuner_approve.ainvoke(
        {"run_dir": str(run_dir), "approval_id": "ap-1", "decision": "denied"}
    )
    assert result["decision"] == "denied"
    assert result["remaining_pending"] == ["ap-2"]

    store = StateStore(run_dir, run_dir.name)
    pending = [row["approval_id"] for row in store.pending_approvals()]
    store.close()
    assert pending == ["ap-2"]


@pytest.mark.asyncio
async def test_tuner_approve_rejects_unknown_id(tmp_path: Path):
    """不在待决清单（已判定或不存在）报错并附当前待决——不静默成功。"""
    run_dir = seed_run(tmp_path)
    result = await tuner_approve.ainvoke(
        {"run_dir": str(run_dir), "approval_id": "不存在", "decision": "approved"}
    )
    assert "不在待决清单" in result["error"]


# ---------------------------------------------------------------- factory 装配


def test_impl_tuner_pattern_admits_exactly_the_facade_tools():
    """``impl:tuner:*`` 恰纳三件 facade 工具、不纳 deepagents 内建。

    这是收窄后 Tuner.yml 的工具面断言——收窄 commit 落地前先钉住装配侧
    语义：模块名映射错会把内建漏进 facade 或把 facade 挡在外面。
    """
    from msagent.agents.factory import AgentFactory

    factory = AgentFactory()
    positives, negatives = factory._compile_tool_patterns(["impl:tuner:*"])  # noqa: SLF001
    for name in sorted(TUNER_FACADE_TOOL_NAMES):
        matched = factory._tool_matches_patterns(  # noqa: SLF001
            positive_patterns=positives,
            negative_patterns=negatives,
            category="impl",
            modules=factory._runtime_modules_for_tool(name),  # noqa: SLF001
            names={name},
        )
        assert matched, f"{name} 应被 impl:tuner:* 放行"
    for name in ("fetch_tools", "get_tool", "run_tool", "write_todos"):
        matched = factory._tool_matches_patterns(  # noqa: SLF001
            positive_patterns=positives,
            negative_patterns=negatives,
            category="impl",
            modules=factory._runtime_modules_for_tool(name),  # noqa: SLF001
            names={name},
        )
        assert not matched, f"{name} 不得被 impl:tuner:* 放行"


# ---------------------------------------------------------------- CLI approve


def test_cli_approve_decides_pending_approval(tmp_path: Path, capsys):
    """``tuner approve`` 是 facade 的人侧孪生：落决定、报剩余。"""
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.request_approval("ap-1", "CANN_CLONE", {})
    store.close()

    assert dispatch(["tuner", "approve", str(run_dir), "ap-1", "approved"]) == 0
    assert "ap-1 → approved" in capsys.readouterr().out


def test_cli_approve_rejects_unknown_id(tmp_path: Path, capsys):
    """不在待决清单退出码 1，并给出当前待决——与 facade 工具同款诚实。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "approve", str(run_dir), "ap-9", "denied"]) == 1
    assert "不在待决清单" in capsys.readouterr().out


# ---------------------------------------------------------------- code-id 探针


def test_code_id_expect_reaches_the_whole_installed_package():
    """``code-id --expect`` 探整个装好的 msagent 包，不只 ``tuner_orchestrator`` 子包。

    探照灯曾只照子包：facade 标记有一半在 ``tools/internal`` 与 ``agents`` 下，
    它们假阴性——字符串装进包里、探针报 FAIL，验证方只能 grep 手工补验（真机
    首装验出）。此测试拿子包外的真实标记钉住：探针范围与 code_id 身份同覆盖。
    """
    assert dispatch(["tuner", "code-id", "--expect", "TUNER_FACADE_TOOL_NAMES"]) == 0


# ---------------------------------------------------------------- Phase B 下线面

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONFIGS = _REPO_ROOT / "resources" / "configs" / "default"


def test_tuner_yml_is_narrowed_to_the_facade_tools():
    """Tuner.yml 收窄后的配置面：patterns 只放行三件、skill 面清空、无子代理。

    这是下线面的落点断言——装配语义（``impl:tuner:*`` 恰纳三件）已有专门
    测试，这里钉的是配置文件本身说的就是那件事，且 prompt 引用的文件真实
    存在（收窄把 Tuner.md 换成了 TunerController.md，写错路径没有任何人报错）。
    """
    import yaml

    cfg = yaml.safe_load((_DEFAULT_CONFIGS / "agents" / "Tuner.yml").read_text(encoding="utf-8"))
    assert cfg["tools"]["patterns"] == ["impl:tuner:*"]
    assert cfg["skills"]["patterns"] == []
    assert cfg["subagents"] == []
    for rel in cfg["prompt"]:
        assert (_DEFAULT_CONFIGS / rel).is_file(), f"prompt 引用不存在：{rel}"


def test_old_tuner_prompt_is_retired():
    """旧 Tuner.md 已退役：文件不复存在，Tuner.yml 也不再引用。

    留着两份 facade 说明（旧 Tuner.md + TunerController.md）不会有任何检查
    抓它们的漂移——单一事实源靠物理删除兜底，谁想复活它先过这条测试。
    """
    assert not (_DEFAULT_CONFIGS / "prompts" / "agents" / "Tuner.md").exists()


def test_facade_prompt_and_tools_agree_on_the_surface():
    """TunerController.md 与三件工具同源：工具名变了提示词必须跟。

    名字对不上时 agent 会去调一个不存在的工具——真机那 27 条字段名错误
    换来的同款教训，此处用最便宜的存在性断言钉住。
    """
    text = (_DEFAULT_CONFIGS / "prompts" / "agents" / "TunerController.md").read_text(
        encoding="utf-8"
    )
    for name in sorted(TUNER_FACADE_TOOL_NAMES):
        assert name in text, f"{name} 不在 TunerController.md——提示词与工具面已漂移"


# ---------------------------------------------------------------- CLI pause / stop


def _sleeper() -> subprocess.Popen:
    """出：一个睡 30s 的子进程（run 持有进程的替身）。"""
    return subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_cli_pause_reports_honestly_without_a_live_process(tmp_path: Path, capsys):
    """没有在跑的 run 进程：退出码 1、报上次的停止原因，不落请求文件。

    暂停请求给的是活进程；已停的 run 落一个没人消费的请求，只会绊住
    下一次 resume。
    """
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.update_run(stop_reason="handoff")
    store.close()

    assert dispatch(["tuner", "pause", str(run_dir)]) == 1
    captured = capsys.readouterr()
    assert "没有在跑的 run 进程" in captured.out + captured.err
    assert "handoff" in captured.out + captured.err
    assert not (run_dir / "state" / "pause.request").exists()


def test_cli_pause_writes_the_request_for_a_live_process(tmp_path: Path, capsys):
    """活进程：落归属该 pid 的请求文件，输出说清生效时机与续跑入口。"""
    run_dir = seed_run(tmp_path)
    sleeper = _sleeper()
    try:
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert dispatch(["tuner", "pause", str(run_dir)]) == 0
        captured = capsys.readouterr()
        assert "已请求暂停" in captured.out + captured.err
        assert "tick" in captured.out + captured.err  # 生效时机说清是边界不是立即
        data = json.loads(
            (run_dir / "state" / "pause.request").read_text(encoding="utf-8")
        )
        assert data["pid"] == sleeper.pid
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_cli_stop_terminates_a_live_process(tmp_path: Path, capsys):
    """``stop`` 是硬停机闸：进程终止、退出码 0，善后口径如实说（不假装优雅）。"""
    run_dir = seed_run(tmp_path)
    sleeper = _sleeper()
    try:
        (run_dir / "run.pid").write_text(f"{sleeper.pid}\n", encoding="utf-8")
        assert process.run_process_alive(run_dir) is True
        assert dispatch(["tuner", "stop", str(run_dir)]) == 0
        assert process.run_process_alive(run_dir) is False
        captured = capsys.readouterr()
        assert "善后" in captured.out + captured.err
        assert "resume" in captured.out + captured.err
    finally:
        if sleeper.poll() is None:  # pragma: no cover - 清场兜底
            sleeper.kill()


def test_cli_stop_reports_without_a_live_process(tmp_path: Path, capsys):
    """没有在跑的进程：退出码 1——与 pause 同款诚实，不给错觉。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "stop", str(run_dir)]) == 1
    captured = capsys.readouterr()
    assert "没有在跑的 run 进程" in captured.out + captured.err
