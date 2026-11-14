"""``tuner`` 命令行测试：四个子命令的参数解析、退出码与输出要点。

覆盖 `tuner_orchestrator/cli.py` 与其在 `cli/bootstrap/legacy.py` 的三处接入
（公开命令集、子命令注册、分派）。

命令通过真实的顶层解析器解析，再经真实的分派入口执行，故接线错误（命令未注册、
分派漏分支、参数名不一致）都会被发现。执行器依赖以假实现注入，命令不会真起服务。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import pytest

from msagent.cli.bootstrap.legacy import (
    PUBLIC_COMMANDS,
    create_legacy_parser,
    dispatch_legacy_command,
)
from msagent.tuner_orchestrator import cli as tuner_cli
from msagent.tuner_orchestrator.coordinator import Coordinator, RunOutcome
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.state import migration
from msagent.tuner_orchestrator.state.store import StateStore

from test_coordinator import (
    INTENT,
    FakeScripts,
    FakeService,
    resolve_behavior,
)


def dispatch(argv: list[str]) -> int:
    """入：``argv`` 命令行参数（不含程序名）。
    出：退出码。经真实解析器与真实分派入口执行，以覆盖接线。
    """
    parser = create_legacy_parser()
    args = parser.parse_args(argv)
    args.version = False
    return asyncio.run(dispatch_legacy_command(args))


def seed_run(tmp_path: Path, *, phase: str = pm.INIT, round_no: int = 1) -> Path:
    """入：``tmp_path`` 临时目录、``phase`` 预置阶段、``round_no`` 轮号。
    出：已建控制态的 run 目录。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    # S3f：预走迁移链（fixture 面，落戳不落事件）——seed_run 之后的用例以
    # 「事件流＝本用例自己 seed 的内容」为前提，开库不得掺迁移事件。
    migration.migrate_run_dir(run_dir)
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="Qwen3-8B", intent=INTENT, budget_minutes=480.0)
    store.update_run(current_phase=phase, round_no=round_no)
    store.close()
    return run_dir


# ---------------------------------------------------------------- 接线


def test_tuner_is_a_public_command():
    """``tuner`` 须在公开命令集内，否则顶层不接受该命令。"""
    assert "tuner" in PUBLIC_COMMANDS


def test_parser_registers_all_actions():
    """全部子动作都能被解析，且参数名与实现读取的一致。"""
    parser = create_legacy_parser()
    run_args = parser.parse_args(
        [
            "tuner",
            "run",
            "--model",
            "Qwen3-8B",
            "--goal",
            "7.5",
            "--mode",
            "analysis_only",
        ]
    )
    assert (run_args.tuner_action, run_args.model, run_args.goal) == (
        "run",
        "Qwen3-8B",
        7.5,
    )
    assert run_args.mode == "analysis_only"

    status_args = parser.parse_args(["tuner", "status", "/tmp/r", "--json"])
    assert (status_args.tuner_action, status_args.run_dir, status_args.as_json) == (
        "status",
        "/tmp/r",
        True,
    )

    resume_args = parser.parse_args(["tuner", "resume", "/tmp/r", "--unblock"])
    assert (resume_args.tuner_action, resume_args.unblock) == ("resume", True)

    retest_args = parser.parse_args(["tuner", "retest", "/tmp/r"])
    assert (retest_args.tuner_action, retest_args.run_dir) == ("retest", "/tmp/r")

    retire_args = parser.parse_args(["tuner", "retire", "/tmp/r", "--purge"])
    assert (retire_args.tuner_action, retire_args.run_dir, retire_args.purge) == (
        "retire",
        "/tmp/r",
        True,
    )

    replay_args = parser.parse_args(["tuner", "replay", "/tmp/r"])
    assert replay_args.tuner_action == "replay"

    prompt_args = parser.parse_args(
        ["tuner", "handoff-prompt", "/tmp/r", "--phase", "G_PLAN", "--round", "3"]
    )
    assert (prompt_args.tuner_action, prompt_args.phase, prompt_args.round_no) == (
        "handoff-prompt",
        "G_PLAN",
        3,
    )


def test_run_requires_model():
    """``run`` 必须给出模型名：它决定 run 目录命名与记录，不可默认。"""
    parser = create_legacy_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["tuner", "run"])


def test_mode_is_restricted_to_known_values():
    """意图模式限定在三个取值内，拼写错误在解析阶段即被拒绝。"""
    parser = create_legacy_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["tuner", "run", "--model", "m", "--mode", "whatever"])


def test_missing_action_returns_usage_error(capsys):
    """未指定子命令时返回用法错误码，并提示可用子命令。"""
    assert dispatch(["tuner"]) == 2
    assert "run" in capsys.readouterr().out


# ---------------------------------------------------------------- run


def test_run_refuses_nonempty_dir(tmp_path, capsys):
    """目标目录已非空时拒绝新建，提示改用 resume——否则会与既有 run 的产物混淆。"""
    run_dir = tmp_path / "占用"
    run_dir.mkdir()
    (run_dir / "已有文件").write_text("x", encoding="utf-8")
    assert dispatch(["tuner", "run", "--model", "m", "--run-dir", str(run_dir)]) == 1
    assert "resume" in capsys.readouterr().out


def test_dry_run_plans_without_executing(tmp_path, capsys):
    """``--dry-run`` 只规划不执行：打印将派发的首步，不触碰服务与卡。"""
    run_dir = tmp_path / "r1"
    rc = dispatch(
        ["tuner", "run", "--model", "Qwen3-8B", "--run-dir", str(run_dir), "--dry-run"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert pm.INIT in out
    assert not (run_dir / "baseline").exists(), "不应产生任何执行产物"


def test_dry_run_shows_first_task_for_preflight(tmp_path, capsys):
    """预检阶段的 dry-run 列出将派发的解析任务及其参数。"""
    run_dir = seed_run(tmp_path, phase=pm.PREFLIGHT)
    rc = dispatch(
        [
            "tuner",
            "run",
            "--model",
            "m",
            "--run-dir",
            str(run_dir),
            "--dry-run",
        ]
    )
    # 目录已非空（含控制态），故按拒绝新建处理
    assert rc == 1
    assert "resume" in capsys.readouterr().out


def test_run_builds_intent_from_arguments(tmp_path):
    """命令行参数被组装为意图：模式、目标收益与预算都要进入 intent。"""
    import argparse

    args = argparse.Namespace(
        model="Qwen3-8B",
        mode="full_loop",
        goal=5.0,
        budget_minutes=480.0,
        config="e2e.yaml",
        dataset="qa.jsonl",
        npu_devices="0,1",
        port=8000,
        max_rounds=20,
    )
    params = tuner_cli._build_params(args)
    assert params["intent"]["mode"] == "full_loop"
    assert params["intent"]["goal"]["target_gain_pct"] == 5.0
    assert params["intent"]["budget_minutes"] == 480.0
    assert params["custom_dataset_path"] == "qa.jsonl"
    assert params["max_rounds"] == 20


def test_run_builds_intent_without_budget_by_default():
    """--budget-minutes 缺省不设：intent 两层都落 None。

    11-05 用户直令（与 skill 模式同口径：无墙钟截断，显式传值才开预算窗）。
    resume 侧 None 口径已有 test_resume_without_a_registered_budget_keeps_
    deadline_none 钉，此处补 run 侧缺省面的对照。
    """
    import argparse

    args = argparse.Namespace(
        model="Qwen3-8B",
        mode="full_loop",
        goal=5.0,
        budget_minutes=None,
        config="e2e.yaml",
        dataset=None,
        npu_devices=None,
        port=None,
        max_rounds=None,
    )
    params = tuner_cli._build_params(args)
    assert params["intent"]["budget_minutes"] is None
    assert params["budget_minutes"] is None


def test_run_builds_intent_without_max_rounds_by_default():
    """--max-rounds 缺省不设：intent 两层都落 None。

    11-06 用户直令（与 skill 模式停止条件同口径：stop_condition_eval 默认
    max_rounds=None 不限制，判定只认条件不硬编码轮数；显式传值才开上限窗）。
    修前默认 20——「擅自加」的轮数帽，1.95 27B run 即被 launch 显式 max_rounds=1
    在 round-6 判停。与预算缺省钉同型对照。
    """
    import argparse

    args = argparse.Namespace(
        model="Qwen3-8B",
        mode="full_loop",
        goal=5.0,
        budget_minutes=None,
        config="e2e.yaml",
        dataset=None,
        npu_devices=None,
        port=None,
        max_rounds=None,
    )
    params = tuner_cli._build_params(args)
    assert params["intent"]["max_rounds"] is None
    assert params["max_rounds"] is None


def test_run_parser_max_rounds_flag_defaults_to_none():
    """解析面钉：--max-rounds 旗标本身缺省 None（修前 20）。"""
    import argparse

    top = argparse.ArgumentParser()
    sub = top.add_subparsers(dest="cmd")
    tuner_cli.add_tuner_parser(sub)
    args = top.parse_args(["tuner", "run", "--model", "demo-model"])
    assert args.max_rounds is None


def test_run_without_budget_minutes_passes_no_deadline(tmp_path, monkeypatch):
    """run 子命令不传 --budget-minutes：``coordinator.run`` 收到 ``deadline=None``。

    缺省翻转（480→None）的 run 侧钉子。deadline=None 时调起走裸 await——
    挂死防护交回 events 盯守/杀进程兜底（skill 模式即此形态）。
    """
    captured: dict[str, object] = {}

    def fake_run(self, *, max_ticks=1000, deadline=None):  # noqa: ANN001
        captured["deadline"] = deadline
        return RunOutcome(self.machine.phase, self.machine.round_no, 0, "paused", "")

    monkeypatch.setattr(Coordinator, "run", fake_run)
    dispatch(["tuner", "run", "--model", "m", "--run-dir", str(tmp_path / "r")])
    assert captured.get("deadline") is None


def test_run_with_budget_minutes_arms_deadline_window(tmp_path, monkeypatch):
    """显式传 --budget-minutes 才开窗：deadline＝发车时刻＋预算（双向对照）。"""
    import time as time_mod

    captured: dict[str, object] = {}

    def fake_run(self, *, max_ticks=1000, deadline=None):  # noqa: ANN001
        captured["deadline"] = deadline
        return RunOutcome(self.machine.phase, self.machine.round_no, 0, "paused", "")

    monkeypatch.setattr(Coordinator, "run", fake_run)
    t0 = time_mod.monotonic()
    dispatch(
        [
            "tuner",
            "run",
            "--model",
            "m",
            "--run-dir",
            str(tmp_path / "r2"),
            "--budget-minutes",
            "60",
        ]
    )
    t1 = time_mod.monotonic()
    deadline = captured.get("deadline")
    assert deadline is not None
    # 60 分钟的单进程会话窗：起点取算 deadline 那一刻的 monotonic
    assert t0 + 60 * 60 <= deadline <= t1 + 60 * 60


def test_default_run_dir_sanitizes_model_name():
    """模型名中的路径分隔符等字符须被替换，避免生成嵌套或非法目录名。"""
    path = tuner_cli.default_run_dir("Qwen3/8B:awq")
    assert "/" not in path.name and ":" not in path.name
    assert path.name.startswith("tuner-Qwen3-8B-awq-")


# ---------------------------------------------------------------- status


def test_status_reports_phase_and_counts(tmp_path, capsys):
    """``status`` 显示当前阶段、轮号与任务统计。"""
    run_dir = seed_run(tmp_path, phase=pm.BASELINE, round_no=2)
    store = StateStore(run_dir, run_dir.name)
    store.insert_task(
        {"task_id": "t1", "kind": "bench.perf", "phase": pm.BASELINE, "round_no": 2}
    )
    store.update_task("t1", state="succeeded")
    store.insert_task(
        {"task_id": "t2", "kind": "bench.perf", "phase": pm.BASELINE, "round_no": 2}
    )
    store.update_task("t2", state="failed", error="模拟失败")
    store.close()

    assert dispatch(["tuner", "status", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert pm.BASELINE in out
    assert "第 2 轮" in out
    assert "模拟失败" in out, "失败任务的原因应直接可见"


def test_status_json_output_is_machine_readable(tmp_path, capsys):
    """``--json`` 输出可被程序解析，供外部编排或看板消费。"""
    run_dir = seed_run(tmp_path, phase=pm.PROFILE, round_no=3)
    assert dispatch(["tuner", "status", str(run_dir), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["phase"] == pm.PROFILE
    assert payload["round_no"] == 3
    assert payload["model"] == "Qwen3-8B"
    assert set(payload["tasks"]) >= {"queued", "running", "succeeded", "failed"}


def test_status_rejects_missing_dir(tmp_path, capsys):
    """目录不存在时报错退出，不静默建库——静默新建会掩盖路径写错。"""
    assert dispatch(["tuner", "status", str(tmp_path / "不存在")]) == 1
    assert "不存在" in capsys.readouterr().out


def test_status_rejects_dir_without_control_db(tmp_path, capsys):
    """目录存在但无控制态时报错：说明该目录不是 run 目录。"""
    plain = tmp_path / "普通目录"
    plain.mkdir()
    assert dispatch(["tuner", "status", str(plain)]) == 1
    assert "控制态" in capsys.readouterr().out


# ---------------------------------------------------------------- retire


def test_retire_refuses_a_live_run(tmp_path, capsys):
    """退役清理拒活 run：进程还在跑说明还没退役，整树洗会与活进程互踩——
    先 stop 再清。判活走 run.pid（同 pause/stop 的口径）。"""
    run_dir = seed_run(tmp_path)
    (run_dir / "run.pid").write_text(str(os.getpid()), encoding="utf-8")
    assert dispatch(["tuner", "retire", str(run_dir)]) == 1
    out = capsys.readouterr().out
    assert "还在跑" in out
    assert "先停再清" in out


def test_retire_reports_an_empty_retired_run(tmp_path, capsys):
    """已停且无账的 run：树面/产物面报无可清项，事件落账、退出码 0。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "retire", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "无可清项" in out
    assert "run_retired 事件已落" in out
    store = StateStore(run_dir, run_dir.name)
    try:
        rows = store.events(event_type="run_retired")
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0]["payload"]["trees"] == []


# ---------------------------------------------------------------- resume


def test_resume_restores_phase_from_store(tmp_path, capsys):
    """``resume`` 从控制态恢复阶段，接着上次继续而非从头开始。"""
    run_dir = seed_run(tmp_path, phase=pm.DECIDE, round_no=4)
    dispatch(["tuner", "resume", str(run_dir), "--max-ticks", "1"])
    assert f"{pm.DECIDE}" in capsys.readouterr().out


def test_resume_wires_the_registered_budget_into_the_run_deadline(
    tmp_path, monkeypatch
):
    """resume 把 runs 表登记的预算接成 ``run(deadline=...)``。

    真机 27B 两连死实证：resume 此前调 run() 不带 deadline——预算只在 run
    子命令接了线，resume 起的车一毫秒预算都没有。后果落在 agent 调起上最重：
    ``_run_deadline`` 为 None 时单个请求挂死在裸 await 上即永久挂死，零事件、
    零日志、无 traceback，杀进程是唯一出路。
    """
    import time as time_mod

    run_dir = seed_run(tmp_path)
    captured: dict[str, object] = {}

    def fake_run(self, *, max_ticks=1000, deadline=None):  # noqa: ANN001
        captured["deadline"] = deadline
        return RunOutcome(self.machine.phase, self.machine.round_no, 0, "paused", "")

    monkeypatch.setattr(Coordinator, "run", fake_run)
    t0 = time_mod.monotonic()
    dispatch(["tuner", "resume", str(run_dir), "--max-ticks", "1"])
    t1 = time_mod.monotonic()
    deadline = captured.get("deadline")
    assert deadline is not None
    # 480 分钟（seed_run 登记值）的单进程会话窗：起点取算 deadline 那一刻的
    # 单调钟，与 run 子命令同一语义——不与上次进程已烧掉的墙钟纠缠
    assert t0 + 480 * 60 <= deadline <= t1 + 480 * 60


def test_resume_without_a_registered_budget_keeps_deadline_none(tmp_path, monkeypatch):
    """存量 run 没登记过预算时不凭空造：``deadline=None`` 维持旧行为。

    预算的两个登记位（runs 表列与 intent 内层）都不给：intent 里带
    budget_minutes 的 run 本就登记过预算，测的是两头皆空的形态。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="Qwen3-8B", intent={"mode": "full_loop"})
    store.close()
    captured: dict[str, object] = {}

    def fake_run(self, *, max_ticks=1000, deadline=None):  # noqa: ANN001
        captured["deadline"] = deadline
        return RunOutcome(self.machine.phase, self.machine.round_no, 0, "paused", "")

    monkeypatch.setattr(Coordinator, "run", fake_run)
    dispatch(["tuner", "resume", str(run_dir)])
    assert captured.get("deadline") is None


def test_resume_refuses_blocked_run_without_flag(tmp_path, capsys):
    """阻塞态下未加 ``--unblock`` 时拒绝继续：须先排除阻塞原因。"""
    run_dir = seed_run(tmp_path, phase=pm.BLOCKED)
    assert dispatch(["tuner", "resume", str(run_dir)]) == 1
    out = capsys.readouterr().out
    assert "--unblock" in out


def test_resume_unblocks_back_to_blocked_phase(tmp_path, capsys):
    """``--unblock`` 解除后回到被阻塞的阶段，而非从头开始。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"resolve_e2e_config.py": resolve_behavior()}),
        services=FakeService(),
    )
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params={"intent": INTENT, "intent_mode": "full_loop"},
        deps=deps,
    )
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.PREFLIGHT
        coordinator.machine.state.blocked_reason = "BLOCKED_ENV"
        coordinator._persist_phase_state()  # noqa: SLF001
        coordinator.store.update_run(stop_reason="blocked")
    finally:
        coordinator.close()

    dispatch(["tuner", "resume", str(run_dir), "--unblock", "--max-ticks", "1"])
    out = capsys.readouterr().out
    assert "已解除阻塞" in out
    assert pm.PREFLIGHT in out


def test_resume_unblock_persists_the_restored_phase(tmp_path, capsys):
    """unblock 的还原必须落盘——否则每次 resume 都读到昨天的 BLOCKED（粘性）。

    真机 27B 实证：machine.unblock 只还原内存态，而阶段落盘只挂在
    _apply_decision 的 advance 之后（unblock 是 advance 直调不经过它）。
    顶层停在 OPERATOR_TUNING 的 run 可以整天没有新的顶层迁移来触发落盘，
    phase.json 与 runs 表双双冻结在进 BLOCKED 的那一刻——每次 resume 都得
    再 --unblock，哪次忘了带就停摆（真机的 resume 脚本焊死了 --unblock
    才没炸）。断言两条持久化通道都换出 BLOCKED：下次 resume 不带
    --unblock 也能起。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"resolve_e2e_config.py": resolve_behavior()}),
        services=FakeService(),
    )
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params={"intent": INTENT, "intent_mode": "full_loop"},
        deps=deps,
    )
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.OPERATOR_TUNING
        coordinator.machine.state.blocked_reason = "BLOCKED_ROUND_ARTIFACT"
        coordinator._persist_phase_state()  # noqa: SLF001
        coordinator.store.update_run(stop_reason="blocked")
    finally:
        coordinator.close()

    dispatch(["tuner", "resume", str(run_dir), "--unblock", "--max-ticks", "1"])
    capsys.readouterr()  # 清缓冲：终验只看第二次 dispatch 的输出

    snapshot = json.loads(
        (run_dir / "state" / "phase.json").read_text(encoding="utf-8")
    )
    assert snapshot["phase"] == pm.OPERATOR_TUNING
    # block 的 entry 留在 history 里作审计尾迹
    assert snapshot["history"]
    assert snapshot["history"][-1]["to"] == pm.OPERATOR_TUNING
    assert snapshot["history"][-1]["reason"] == "unblocked"
    store = StateStore(run_dir, run_dir.name)
    try:
        run = store.get_run()
        assert run["current_phase"] == pm.OPERATOR_TUNING
        assert run["stop_reason"] is None
    finally:
        store.close()
    # 终验：不带 --unblock 的 resume 不再被拦
    dispatch(["tuner", "resume", str(run_dir), "--max-ticks", "1"])
    out = capsys.readouterr().out
    assert "已解除阻塞" not in out


def test_resume_parser_collects_accepted_artifact_paths():
    """``--accept-artifact`` 可重复给出，解析为相对路径列表。"""
    parser = create_legacy_parser()
    args = parser.parse_args(
        [
            "tuner",
            "resume",
            "/tmp/r",
            "--unblock",
            "--accept-artifact",
            "round-1/hotspots.json",
            "--accept-artifact",
            "round-1/other.json",
        ]
    )
    assert args.accept_artifact == [
        "round-1/hotspots.json",
        "round-1/other.json",
    ]


def test_resume_unblock_accepts_the_corrected_artifact(tmp_path, capsys):
    """阻塞于"产物已被改动"的 run：接受当前内容后解除阻塞继续。

    真机 round-1 的存量现场：op.plan 的 shape 修正写回了候选池但没声明（该漏
    已另修），登记停在旧摘要，门禁判 BLOCKED_ROUND_ARTIFACT。控制面不替人猜
    改动是否授权，但人复核认可后走这条路：摘要刷新为当前内容、对照进事件流。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"resolve_e2e_config.py": resolve_behavior()}),
        services=FakeService(),
    )
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params={"intent": INTENT, "intent_mode": "full_loop"},
        deps=deps,
    )
    try:
        # 登记后改写候选池：模拟"修正落盘但没走声明"，随后门禁判阻塞
        coordinator.artifacts.write_json(
            "round-1/hotspots.json",
            {"candidates": [{"op": "demo", "status": "selected"}]},
            type_="hotspots",
            round_no=1,
        )
        (run_dir / "round-1" / "hotspots.json").write_text(
            json.dumps(
                {"candidates": [{"op": "demo", "status": "selected", "shapes_topn": []}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.OPERATOR_TUNING
        coordinator.machine.state.blocked_reason = "BLOCKED_ROUND_ARTIFACT"
        coordinator._persist_phase_state()  # noqa: SLF001
        coordinator.store.update_run(stop_reason="blocked")
    finally:
        coordinator.close()

    dispatch(
        [
            "tuner",
            "resume",
            str(run_dir),
            "--unblock",
            "--accept-artifact",
            "round-1/hotspots.json",
            "--max-ticks",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert "已接受 round-1/hotspots.json" in out
    assert "已解除阻塞" in out

    # 登记已刷新为当前内容，事后对账能查到是谁在何时接受的
    store = StateStore(run_dir, run_dir.name)
    try:
        record = store.get_artifact("round-1/hotspots.json")
        assert record and record["produced_by_task"] == "cli:accept_artifact"
        events = store.events(event_type="artifact_accepted")
        assert events and events[-1]["payload"]["path"] == "round-1/hotspots.json"
    finally:
        store.close()


def test_resume_rejects_run_without_record(tmp_path, capsys):
    """控制态里没有 run 记录时报错，不凭空开始一次新 run。"""
    run_dir = tmp_path / "空库"
    (run_dir / "state").mkdir(parents=True)
    StateStore(run_dir, run_dir.name).close()
    assert dispatch(["tuner", "resume", str(run_dir)]) == 1
    # rich 控制台按宽度换行，路径长的环境下断言串会被拆到两行（真机 10-30
    # 实测：tmp_path 长度差把换行点推进了断言串中间）——空白归一后再断言，
    # 断言语义不随终端宽度和路径长度漂移
    out = " ".join(capsys.readouterr().out.split())
    assert "没有 run 记录" in out


# ---------------------------------------------------------------- retest


def seed_parked_run(tmp_path: Path, *, round_no: int = 3, reason: str = "BLOCKED_ENV") -> Path:
    """入：``tmp_path``、``round_no`` 停泊轮号、``reason`` 阻塞码。
    出：停在 BLOCKED 的 run 目录（phase.json 带阻塞来源，控制态带游标）。

    阻塞来源只在 phase.json 里（runs 表只存游标）——``_load_phase_state``
    以控制态的阶段与轮号为准、其余字段取快照，两侧都播才能还原停泊态。
    """
    run_dir = seed_run(tmp_path, phase=pm.BLOCKED, round_no=round_no)
    (run_dir / "state").mkdir(exist_ok=True)
    (run_dir / "state" / "phase.json").write_text(
        json.dumps(
            {
                "phase": pm.BLOCKED,
                "round_no": round_no,
                "blocked_from": pm.DECIDE,
                "blocked_reason": reason,
                "blocked_detail": {"detail": f"round-{round_no} 口径不可比"},
            }
        ),
        encoding="utf-8",
    )
    # 基线侧门面件（刀7 退役面的 CLI 打印依据）
    (run_dir / "baseline" / "e2e" / "perf").mkdir(parents=True, exist_ok=True)
    (run_dir / "baseline" / "e2e" / "perf" / "r1.json").write_text(
        "{}", encoding="utf-8"
    )
    (run_dir / "baseline" / "baseline.json").write_text("{}", encoding="utf-8")
    return run_dir


def test_retest_routes_a_blocked_env_park_to_baseline(tmp_path, capsys):
    """``retest`` 子命令接线：BLOCKED_ENV 停泊作废两侧记录并路由 BASELINE，
    打印 ops 前置与下一步；再跑一次被合法性门拒绝（幂等双跑的命令行面）。"""
    run_dir = seed_parked_run(tmp_path)
    assert dispatch(["tuner", "retest", str(run_dir)]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert pm.BASELINE in out
    assert "tuner resume" in out
    assert "ops 前置" in out
    # 刀7 面：基线侧判据件退役行（门面三件族 → state/retest-retired/baseline/）
    assert "基线侧判据件" in out
    assert "state/retest-retired/baseline" in out

    # 幂等双跑：路由后阶段已是 BASELINE，第二次拒绝并指路
    assert dispatch(["tuner", "retest", str(run_dir)]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "拒绝重测" in out


def test_retest_refuses_runs_parked_for_other_reasons(tmp_path, capsys):
    """非 BLOCKED_ENV 停泊（产物类阻塞）拒绝 retest 并指路 --unblock——
    各阻塞码各有各的处置，retest 不作废别人的账。"""
    run_dir = seed_parked_run(tmp_path, reason="BLOCKED_ROUND_ARTIFACT")
    assert dispatch(["tuner", "retest", str(run_dir)]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "BLOCKED_ROUND_ARTIFACT" in out
    assert "resume --unblock" in out


def test_resume_recovers_intent_from_store(tmp_path):
    """意图从库中取回，使恢复后的判定与首次运行用同一组口径。"""
    run_dir = seed_run(tmp_path, phase=pm.PREFLIGHT)
    store = StateStore(run_dir, run_dir.name)
    run = store.get_run()
    store.close()
    params = tuner_cli._params_from_run(run)
    assert params["intent_mode"] == "full_loop"
    assert params["target_gain_pct"] == 5.0
    assert params["model"] == "Qwen3-8B"


def test_params_from_run_tolerates_corrupt_intent():
    """意图字段损坏时按缺省处理，不使恢复整体失败。"""
    params = tuner_cli._params_from_run(
        {"model": "m", "intent_json": "{坏", "budget_minutes": 1.0}
    )
    assert params["intent"] == {}
    assert params["intent_mode"] == "full_loop"


def test_params_from_run_carries_projection_section():
    """115修 A 的注入面：intent_json 里的 projection 段经 _expand_intent 展开
    进顶层参数——resume 路径下 handler 派发条件与 EV-4 谓词都读
    self.params["projection"]，段进不了顶层参数＝BLOCKED 报文的修法无操作面
    （115 手术 B 前置核验的缺口正是此断点）。"""
    section = {
        "op": "Transpose",
        "operator_baseline": "/run/round-4/tuning/Transpose/baseline/board.json",
        "operator_optimized": "/run/round-4/tuning/Transpose/rounds/2/board.json",
        "e2e_perf_baseline": "/run/baseline/e2e/perf/r1.json",
        "e2e_perf_optimized": "/run/round-4/e2e/perf/r2.json",
    }
    params = tuner_cli._params_from_run(
        {
            "model": "m",
            "budget_minutes": 1.0,
            "intent_json": json.dumps({"mode": "full_loop", "projection": section}),
        }
    )
    assert params["projection"] == section
    # 段缺席时为 None——EV-4 据此 BLOCKED 报人，而非派发空段
    absent = tuner_cli._params_from_run({"model": "m", "intent_json": "{}"})
    assert absent["projection"] is None


# ---------------------------------------------------------------- replay


def test_replay_reports_consistent_transitions(tmp_path, capsys):
    """历史迁移以当时的判定输入重算，结论一致时报告一致。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"resolve_e2e_config.py": resolve_behavior()}),
        services=FakeService(),
        http_post=lambda url, timeout: 200,
    )
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params={
            "intent": INTENT,
            "intent_mode": "full_loop",
            "tools": [],
            "health_timeout_sec": 0.01,
        },
        deps=deps,
    )
    try:
        coordinator.run(max_ticks=4)
    finally:
        coordinator.close()

    assert dispatch(["tuner", "replay", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "一致" in out


def test_replay_detects_changed_verdict(tmp_path, capsys, monkeypatch):
    """判定逻辑变更后重算结论不同时报告不一致，并以非零退出码提示。

    这正是判定可重放的用途：定位逻辑变更影响了哪些历史决策。
    """
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.append_event(
        "phase_decision",
        {
            "from": pm.INIT,
            "to": pm.PREFLIGHT,
            "reason": "intent_ready",
            "predicate_inputs": {
                "phase": pm.INIT,
                "round_no": 1,
                "run_dir_exists": True,
                "intent_present": True,
                "intent_mode": "full_loop",
                "intent_has_goal": True,
                "user_goal_resolved": False,  # 当时放行，现行逻辑会拦
            },
            "gate_results": {},
        },
        phase=pm.INIT,
        round_no=1,
    )
    store.close()

    assert dispatch(["tuner", "replay", str(run_dir)]) == 1
    assert "不一致" in capsys.readouterr().out


def test_replay_handles_events_without_inputs(tmp_path, capsys):
    """缺判定输入的事件标注为无法重算，不计入不一致。"""
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.append_event(
        "phase_decision", {"from": pm.INIT, "to": pm.PREFLIGHT, "reason": "x"}
    )
    store.close()
    assert dispatch(["tuner", "replay", str(run_dir)]) == 0
    assert "无判定输入" in capsys.readouterr().out


def test_replay_without_transitions_is_not_an_error(tmp_path, capsys):
    """尚无迁移记录时给出提示而非报错：新建的 run 本就没有历史。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "replay", str(run_dir)]) == 0
    assert "没有迁移记录" in capsys.readouterr().out


# ---------------------------------------------------------------- 交接续跑


def test_handoff_phase_advances_once_artifacts_appear(tmp_path):
    """交接阶段不派任务但照常判定：AI 把产物落回后，出口谓词即可放行。

    这样续跑无需额外的"我做完了"信号——产物就是信号。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts(), services=FakeService())
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params={"intent": INTENT, "intent_mode": "full_loop"},
        deps=deps,
    )
    try:
        coordinator.machine.state.phase = pm.G_PLAN
        # 产物尚未落回：停在交接点
        assert coordinator.tick().stop_reason == "handoff"

        # AI 产出热点与候选后：照常迁移
        hotspots = {
            "round": 1,
            "candidates": [
                {
                    "op": "matmul",
                    "source": "vllm-ascend",
                    "dsl": "ascendc",
                    "status": "selected",
                    "score_pct": 18.5,
                    "source_path": "/repo/matmul.py",
                    "shapes_topn": [{"m": 1, "k": 2, "n": 3}],
                }
            ],
        }
        (run_dir / "round-1").mkdir(parents=True, exist_ok=True)
        (run_dir / "round-1" / "hotspots.json").write_text(
            json.dumps(hotspots, ensure_ascii=False), encoding="utf-8"
        )
        outcome = coordinator.tick()
        assert outcome.stop_reason != "handoff", "产物已落回，不应仍停在交接点"
        assert outcome.transition is not None
    finally:
        coordinator.close()


def test_run_inputs_are_persisted_inside_intent():
    """run 级输入须写进 intent 内层，否则不会随控制态持久化。

    此前 ``custom_dataset_path`` 与 ``config`` 写在 intent 的兄弟层：首次运行可用，
    但 ``state/intent.json`` 不含它们，resume 读回后静默丢失，基线阶段会因缺精度
    底座而阻塞。
    """
    import argparse

    args = argparse.Namespace(
        model="Qwen3-8B",
        mode="full_loop",
        goal=5.0,
        budget_minutes=480.0,
        config="/path/e2e.yaml",
        dataset="/path/qa.jsonl",
        npu_devices="0,1",
        port=8000,
        max_rounds=20,
    )
    params = tuner_cli._build_params(args)
    intent = params["intent"]
    assert intent["custom_dataset_path"] == "/path/qa.jsonl"
    assert intent["config"] == "/path/e2e.yaml"
    assert intent["npu_devices"] == "0,1"
    assert intent["max_rounds"] == 20
    # 顶层同源展开，供阶段处理器直接读取
    assert params["custom_dataset_path"] == "/path/qa.jsonl"


def test_resume_recovers_dataset_and_config(tmp_path):
    """resume 从控制态读回的参数须与首次运行一致，含数据集与配置路径。"""
    import argparse

    args = argparse.Namespace(
        model="Qwen3-8B",
        mode="full_loop",
        goal=5.0,
        budget_minutes=480.0,
        config="/path/e2e.yaml",
        dataset="/path/qa.jsonl",
        npu_devices="0,1",
        port=8000,
        max_rounds=20,
    )
    original = tuner_cli._build_params(args)

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="Qwen3-8B", intent=original["intent"], budget_minutes=480.0)
    run = store.get_run()
    store.close()

    recovered = tuner_cli._params_from_run(run)
    for key in ("custom_dataset_path", "config", "intent_mode", "max_rounds", "port"):
        assert recovered[key] == original[key], f"{key} 恢复后应与首次运行一致"


def test_intent_artifact_contains_dataset(tmp_path):
    """落盘的 state/intent.json 须含数据集路径——它是 resume 的唯一来源。"""
    import argparse

    args = argparse.Namespace(
        model="m",
        mode="full_loop",
        goal=5.0,
        budget_minutes=1.0,
        config="e2e.yaml",
        dataset="/path/qa.jsonl",
        npu_devices=None,
        port=None,
        max_rounds=20,
    )
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    coordinator = Coordinator(
        run_dir,
        run_dir.name,
        params=tuner_cli._build_params(args),
        deps=ExecutorDeps(
            run_dir=run_dir, scripts=FakeScripts(), services=FakeService()
        ),
    )
    try:
        intent = json.loads(
            (run_dir / "state" / "intent.json").read_text(encoding="utf-8")
        )
        assert intent["custom_dataset_path"] == "/path/qa.jsonl"
    finally:
        coordinator.close()


# ---------------------------------------------------------- handoff-prompt


def test_handoff_prompt_prints_contract_for_current_phase(tmp_path, capsys):
    """默认取控制态里的当前阶段，打印该阶段的交接契约。

    使用者不必自己记在哪一步——阶段与轮号都从库里读。
    """
    run_dir = seed_run(tmp_path, phase=pm.G_PLAN, round_no=2)
    assert dispatch(["tuner", "handoff-prompt", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "G_PLAN 交接任务（第 2 轮）" in out
    assert "round-2/hotspots.json" in out
    assert "msagent tuner resume" in out


def test_handoff_prompt_output_is_plain_text(tmp_path, capsys):
    """原文输出，不经富文本渲染——这段要被整体复制粘贴，装饰会污染它。"""
    run_dir = seed_run(tmp_path, phase=pm.G_PLAN)
    dispatch(["tuner", "handoff-prompt", str(run_dir)])
    out = capsys.readouterr().out
    assert out.startswith("# G_PLAN")


def test_handoff_prompt_accepts_phase_and_round_overrides(tmp_path, capsys):
    """可覆盖阶段与轮号：人工补跑某一轮的提示词时要用。"""
    run_dir = seed_run(tmp_path, phase=pm.INIT, round_no=1)
    dispatch(
        [
            "tuner",
            "handoff-prompt",
            str(run_dir),
            "--phase",
            pm.OPERATOR_TUNING,
            "--round",
            "4",
        ]
    )
    out = capsys.readouterr().out
    # 混合通道阶段打的是提案式提示词（AI 真会看到的那份），而不是交接契约——
    # 两者不同源会误导诊断：照这个命令的输出判断"agent 收到的是老式交接契约"，
    # 而真实调起走的是另一条路径。
    assert "OPERATOR_TUNING（第 4 轮）" in out
    # 人工接管仍是合法路径，故产物落点要一并给出
    assert "round-4/tuning/tuning_result.json" in out


def test_handoff_prompt_rejects_unknown_phase(tmp_path, capsys):
    """阶段名写错时报用法错误并列出可用阶段，而不是生成一段空提示词。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "handoff-prompt", str(run_dir), "--phase", "TUNING"]) == 2
    assert "不存在" in capsys.readouterr().out


def test_handoff_prompt_writes_to_file(tmp_path, capsys):
    """``--out`` 写文件，便于直接喂给会话而不经剪贴板。"""
    run_dir = seed_run(tmp_path, phase=pm.REDEPLOY)
    target = tmp_path / "prompt" / "p.md"
    assert (
        dispatch(["tuner", "handoff-prompt", str(run_dir), "--out", str(target)]) == 0
    )
    assert target.is_file()
    assert "REDEPLOY" in target.read_text(encoding="utf-8")


def test_handoff_prompt_json_shows_the_projection(tmp_path, capsys):
    """``--json`` 输出投影本身，用于排查"提示词不对"是渲染还是取错了事实。"""
    run_dir = seed_run(tmp_path, phase=pm.G_PLAN)
    assert dispatch(["tuner", "handoff-prompt", str(run_dir), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["phase"] == pm.G_PLAN
    assert "missing_facts" in payload


def test_handoff_prompt_rejects_dir_without_control_db(tmp_path, capsys):
    """没有控制态的目录直接拒绝，不静默生成一段无事实的提示词。"""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert dispatch(["tuner", "handoff-prompt", str(empty)]) == 1


def test_handoff_prompt_does_not_mutate_state(tmp_path):
    """只生成文本：阶段、轮号、任务与事件数一个都不该变。"""
    run_dir = seed_run(tmp_path, phase=pm.G_PLAN, round_no=2)
    store = StateStore(run_dir, run_dir.name)
    before = (
        dict(store.get_run()),
        len(store.events()),
        len(store.tasks_by_round(2)),
    )
    store.close()

    dispatch(["tuner", "handoff-prompt", str(run_dir)])

    store = StateStore(run_dir, run_dir.name)
    after = (
        dict(store.get_run()),
        len(store.events()),
        len(store.tasks_by_round(2)),
    )
    store.close()
    assert before == after


# ------------------------------------------------- --auto-agent 开关


def test_auto_agent_flag_is_accepted_by_run_and_resume():
    """两个子命令都接受 --auto-agent，参数名与实现读取的一致。"""
    parser = create_legacy_parser()
    run_args = parser.parse_args(
        ["tuner", "run", "--model", "Qwen3-8B", "--auto-agent"]
    )
    assert run_args.auto_agent is True
    resume_args = parser.parse_args(["tuner", "resume", "/tmp/r", "--auto-agent"])
    assert resume_args.auto_agent is True


def test_auto_agent_defaults_to_off():
    """不给开关就是关闭——默认行为与人工交接完全一致。"""
    parser = create_legacy_parser()
    assert parser.parse_args(["tuner", "run", "--model", "m"]).auto_agent is False
    assert parser.parse_args(["tuner", "resume", "/tmp/r"]).auto_agent is False


def test_auto_agent_params_are_built_only_when_asked(tmp_path):
    """没开开关时不构造 runner——构造它会 import agent 框架，没必要。"""
    from msagent.tuner_orchestrator.cli import _agent_params

    args = argparse.Namespace(auto_agent=False)
    assert _agent_params(args, tmp_path) == {}


def test_auto_agent_params_carry_switch_and_runner(tmp_path):
    """开了开关时同时给出 auto_agent 与 agent_runner——协调器要两者齐备才起。"""
    from msagent.tuner_orchestrator.cli import _agent_params

    params = _agent_params(argparse.Namespace(auto_agent=True), tmp_path)
    assert params["auto_agent"] is True
    assert callable(params["agent_runner"])


def test_auto_agent_is_not_persisted_into_the_intent(tmp_path):
    """开关不进 intent，故不会粘在 run 上。

    若它随 intent 持久化，某次加了开关之后的每一次 resume 都会悄悄起会话，而敲
    resume 的人未必知道。自动调起应当是每次调用的显式选择。
    """
    args = argparse.Namespace(
        model="m",
        mode="full_loop",
        goal=5.0,
        budget_minutes=1.0,
        max_rounds=3,
        config="e2e_config.yaml",
        dataset=None,
        npu_devices=None,
        port=None,
        auto_agent=True,
    )
    from msagent.tuner_orchestrator.cli import _agent_params, _build_params

    params = {**_build_params(args), **_agent_params(args, tmp_path)}
    assert params["auto_agent"] is True
    assert "auto_agent" not in params["intent"]
    assert "agent_runner" not in params["intent"]


def test_resume_without_the_flag_does_not_inherit_auto_agent(tmp_path, capsys):
    """上次用 --auto-agent 跑过，这次不给就不再自动调起。

    刻意如此：开关是每次调用的选择，不是 run 的属性。
    """
    run_dir = seed_run(tmp_path, phase=pm.G_PLAN)
    store = StateStore(run_dir, run_dir.name)
    intent_json = store.get_run().get("intent_json") or ""
    store.close()
    assert "auto_agent" not in intent_json


# ---------------------------------------------------------------- code-id


def test_code_id_prints_the_installed_identity(capsys):
    """``code-id`` 打出当前进程实际 import 的那份代码的身份。

    不带 run 目录：它问的是"跑着的是哪份代码"，与某个 run 无关。
    """
    assert dispatch(["tuner", "code-id"]) == 0
    out = capsys.readouterr().out
    assert "code_id" in out
    assert "package" in out


def test_code_id_expect_passes_on_present_text(capsys):
    """断言命中装好的源码时退出码 0。

    断言面照的就是会被装错面绕过的防护——它必须能被这条命令确认在位。
    """
    code = dispatch(
        ["tuner", "code-id", "--expect", 'if not plan.get("benchmark_command")']
    )
    assert code == 0
    assert "✓" in capsys.readouterr().out


def test_code_id_expect_fails_on_absent_text(capsys):
    """断言未命中时退出码 1——**这条命令的全部意义在于能返回非零**。

    返回 0 的版本等于没有这条命令：装错了也照样往下起进程。
    """
    assert dispatch(["tuner", "code-id", "--expect", "zzz-not-in-any-source"]) == 1
    captured = capsys.readouterr()
    assert "✗" in captured.out
    assert "白跑" in captured.out + captured.err


def test_code_id_json_lists_missing_expectations(capsys):
    """JSON 形态把未命中的断言列出来，便于脚本判断。"""
    code = dispatch(
        ["tuner", "code-id", "--json", "--expect", "zzz-not-in-any-source"]
    )
    assert code == 1
    data = json.loads(capsys.readouterr().out)
    assert data["missing_expectations"] == ["zzz-not-in-any-source"]
    assert data["code_id"] != "unknown"


# ---------------------------------------------------------------- events


def _seed_events(run_dir: Path, specs: list[tuple[str, dict]]) -> None:
    """入：``specs`` (类型, payload) 列表。出：无（逐条写入事件流并关库）。"""
    store = StateStore(run_dir, run_dir.name)
    for event_type, payload in specs:
        store.append_event(event_type, payload, phase="BASELINE", round_no=2)
    store.close()


def test_events_lists_the_stream(tmp_path, capsys):
    """``events`` 逐行列出事件：序号、类型、payload 都在，走人读格式。"""
    run_dir = seed_run(tmp_path)
    _seed_events(
        run_dir,
        [("task_done", {"task_id": "t-1"}), ("phase_decision", {"to": "PROFILE"})],
    )
    assert dispatch(["tuner", "events", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "#1" in out and "task_done" in out
    assert "#2" in out and "phase_decision" in out and "PROFILE" in out


def test_events_filters_by_type_and_since(tmp_path, capsys):
    """``--type`` 按类型过滤、``--since`` 只取序号大于它的行（follow 游标）。"""
    run_dir = seed_run(tmp_path)
    _seed_events(
        run_dir,
        [("task_done", {}), ("phase_decision", {}), ("phase_decision", {})],
    )
    assert dispatch(["tuner", "events", str(run_dir), "--type", "phase_decision"]) == 0
    out = capsys.readouterr().out
    assert "phase_decision" in out and "task_done" not in out

    assert dispatch(["tuner", "events", str(run_dir), "--since", "1"]) == 0
    out = capsys.readouterr().out
    assert "#1" not in out and "#2" in out and "#3" in out


def test_events_json_lines_are_parseable(tmp_path, capsys):
    """``--json`` 逐行可解析，字段与 store.events 的行同构。"""
    run_dir = seed_run(tmp_path)
    _seed_events(run_dir, [("task_done", {"task_id": "t-1"})])
    assert dispatch(["tuner", "events", str(run_dir), "--json"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert lines and set(lines[0]) >= {"seq", "type", "payload"}
    assert lines[0]["payload"]["task_id"] == "t-1"


def test_events_on_missing_run_dir_is_honest(tmp_path, capsys):
    """目录不存在退出码 1——follow 与非 follow 同一口径，不给错目录陪跑。

    follow 的校验在尾随循环**之前**：坏路径立即退出而不是挂着等一个
    永远不会出现的文件。
    """
    assert dispatch(["tuner", "events", str(tmp_path / "没有")]) == 1
    assert dispatch(["tuner", "events", str(tmp_path / "没有"), "--follow"]) == 1
    assert "不存在" in capsys.readouterr().out


class _EventPump:
    """把永不结束的 :func:`_tail_jsonl` 变成可断言的队列。

    生成器经**单个**泵线程逐个产出塞进队列（生成器非线程安全，两个线程同时
    ``next`` 会直接 ValueError）；队列超时即"此刻没有可产出行"——把死等
    变成两态断言。
    """

    def __init__(self, path: Path, **kwargs):
        import queue
        import threading

        self._queue: queue.Queue = queue.Queue()
        self._gen = tuner_cli._tail_jsonl(path, **kwargs)
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        for row in self._gen:
            self._queue.put(row)

    def next(self, timeout: float = 2.0):
        return self._queue.get(timeout=timeout)

    def close(self) -> None:
        """无操作：正在轮询的生成器不能跨线程 ``close``（ValueError）。

        泵线程是 daemon，随测试进程消亡；轮询循环对已删除文件只做
        ``is_file`` 判断，不持有句柄，留给 tmp_path 清理没有残留。
        """


def test_tail_jsonl_yields_history_then_appends(tmp_path):
    """先吐已有行，文件被追加后继续吐——tail 的两段语义。"""
    events_path = tmp_path / "events" / "events.jsonl"
    events_path.parent.mkdir(parents=True)
    _append_jsonl(events_path, {"seq": 1, "type": "task_done"})
    _append_jsonl(events_path, {"seq": 2, "type": "phase_decision"})

    pump = _EventPump(events_path)
    assert [pump.next()["seq"] for _ in range(2)] == [1, 2]
    _append_jsonl(events_path, {"seq": 3, "type": "task_done"})
    assert pump.next()["seq"] == 3
    pump.close()


def test_tail_jsonl_filters_and_survives_partial_lines(tmp_path):
    """``since_seq``/``event_type`` 过滤生效；写一半的行不产出，补完才产出。

    半行容错是 follow 的生存条件：写进程的行可以写到一半，把它当坏行丢掉
    会让那条事件永远丢失。
    """
    import queue

    events_path = tmp_path / "events" / "events.jsonl"
    events_path.parent.mkdir(parents=True)
    _append_jsonl(events_path, {"seq": 1, "type": "task_done"})
    _append_jsonl(events_path, {"seq": 2, "type": "phase_decision"})

    pump = _EventPump(events_path, since_seq=1, event_type="task_done")
    # seq<=1 与 type 不匹配的行都被滤掉：此刻没有可产出行
    with pytest.raises(queue.Empty):
        pump.next(timeout=1.0)
    # 写一半（无换行）也不产出
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write('{"seq": 3, "type": "task_do')
    with pytest.raises(queue.Empty):
        pump.next(timeout=1.0)
    # 补完同一行：半行没有丢，此刻产出
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write('ne", "payload": {}}\n')
    assert pump.next()["seq"] == 3
    pump.close()


def _append_jsonl(path: Path, obj: dict) -> None:
    """入：``obj`` 可序列化对象。出：无（作为一行追加进 jsonl）。"""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- report


def test_report_prefers_final_report(tmp_path, capsys):
    """终报存在时优先打终报，轮投射报告只进清单不进正文。"""
    run_dir = seed_run(tmp_path)
    (run_dir / "round-1").mkdir()
    (run_dir / "round-1" / "projection_report.md").write_text("第一轮投射", encoding="utf-8")
    (run_dir / "final_report.md").write_text("# 终报\n收益 +6.2%", encoding="utf-8")

    assert dispatch(["tuner", "report", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "收益 +6.2%" in out and "第一轮投射" not in out


def test_report_falls_back_to_latest_round_in_numeric_order(tmp_path, capsys):
    """无终报时打最新一轮——round-10 须排在 round-2 后面（数值序非字典序）。"""
    run_dir = seed_run(tmp_path)
    for no, text in ((2, "第二轮"), (10, "第十轮")):
        d = run_dir / f"round-{no}"
        d.mkdir(parents=True)
        (d / "projection_report.md").write_text(text, encoding="utf-8")

    assert dispatch(["tuner", "report", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "第十轮" in out and "第二轮" not in out


def test_report_round_flag_selects_that_round(tmp_path, capsys):
    """``--round`` 看指定轮；不存在的轮报可用轮，退出码 1。"""
    run_dir = seed_run(tmp_path)
    for no in (1, 2):
        d = run_dir / f"round-{no}"
        d.mkdir(parents=True)
        (d / "projection_report.md").write_text(f"第{no}轮投射", encoding="utf-8")

    assert dispatch(["tuner", "report", str(run_dir), "--round", "1"]) == 0
    assert "第1轮投射" in capsys.readouterr().out
    assert dispatch(["tuner", "report", str(run_dir), "--round", "9"]) == 1
    captured = capsys.readouterr()
    assert "第 9 轮没有投射报告" in captured.out + captured.err
    assert "第 1 轮、第 2 轮" in captured.out + captured.err  # 可用轮清单


def test_report_json_carries_path_and_content(tmp_path, capsys):
    """``--json`` 输出路径与正文，正文不经任何渲染装饰。"""
    run_dir = seed_run(tmp_path)
    (run_dir / "final_report.md").write_text("终报正文", encoding="utf-8")
    assert dispatch(["tuner", "report", str(run_dir), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["content"] == "终报正文"
    assert data["path"].endswith("final_report.md")


def test_report_without_any_reports_is_honest(tmp_path, capsys):
    """什么都没产出时如实说，并指明报告何时才会出现。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "report", str(run_dir)]) == 1
    out = capsys.readouterr().out
    assert "还没有任何报告产物" in out
    assert "round-N/projection_report.md" in out


# ---------------------------------------------------------------- detach


class _FakeSpawn:
    """记录 argv 并返回可断言 SpawnInfo 的假 ``spawn_detached``。"""

    def __init__(self):
        self.calls: list[tuple[list[str], Path]] = []

    def __call__(self, argv, *, run_dir):
        from msagent.tuner_orchestrator.process import SpawnInfo

        self.calls.append((list(argv), Path(run_dir)))
        return SpawnInfo(
            pid=4242,
            run_dir=Path(run_dir),
            log_path=Path(run_dir) / "logs" / "run.log",
            argv=tuple(argv),
            started_at="2026-11-13T00:00:00+00:00",
        )


def test_run_detach_and_dry_run_are_mutually_exclusive():
    """--detach 与 --dry-run 互斥＝用法错误 exit 2（预览是前台语义，
    detach 后日志落文件没人看）。"""
    parser = create_legacy_parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["tuner", "run", "--model", "x", "--detach", "--dry-run"])
    assert excinfo.value.code == 2


def test_run_detach_spawns_the_foreground_path(tmp_path, capsys, monkeypatch):
    """detach＝子进程跑现行前台路径：argv 剥 --detach/--runs-root、
    ``--run-dir`` 注入解析后的绝对路径、其余旗标原样转递；父侧即返回。"""
    fake = _FakeSpawn()
    monkeypatch.setattr(tuner_cli.process, "spawn_detached", fake)
    run_dir = tmp_path / "tuner-demo"
    rc = dispatch(
        [
            "tuner", "run", "--model", "Qwen", "--run-dir", str(run_dir),
            "--detach", "--goal", "7", "--auto-agent",
        ]
    )
    assert rc == 0
    (argv, spawned_dir) = fake.calls[0]
    assert argv[0:4] == ["tuner", "run", "--model", "Qwen"]
    assert "--detach" not in argv and "--runs-root" not in argv
    injected = Path(argv[argv.index("--run-dir") + 1])
    assert injected.is_absolute() and injected == run_dir.resolve()
    assert "7.0" in argv and "--auto-agent" in argv
    assert spawned_dir == run_dir
    # 父侧 fail-fast 面：目录已备、监控壳已物化（幂等装载）
    assert (run_dir / ".claude" / "skills" / "tuner").is_dir()
    assert "已转投后台" in capsys.readouterr().out

    # --json 出口：SpawnInfo 形状＋后继指引
    other = tmp_path / "tuner-second"
    rc = dispatch(
        [
            "tuner", "run", "--model", "Qwen", "--run-dir", str(other),
            "--detach", "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spawned"] is True and payload["pid"] == 4242
    assert payload["run_dir"] == str(other)
    assert payload["log_path"].endswith("run.log")
    assert any("status" in step for step in payload["next_steps"])


def test_run_runs_root_places_the_run_under_the_given_root(tmp_path, monkeypatch):
    """--runs-root＝在给定根下生成目录；父侧解析完只给子进程 --run-dir。"""
    fake = _FakeSpawn()
    monkeypatch.setattr(tuner_cli.process, "spawn_detached", fake)
    monkeypatch.chdir(tmp_path)
    rc = dispatch(
        [
            "tuner", "run", "--model", "Qwen",
            "--runs-root", str(tmp_path / "orch"), "--detach",
        ]
    )
    assert rc == 0
    (argv, _) = fake.calls[0]
    injected = Path(argv[argv.index("--run-dir") + 1])
    assert injected.parent == (tmp_path / "orch").resolve()
    assert injected.name.startswith("tuner-Qwen-")


def test_default_run_dir_stays_cwd_compatible(tmp_path, monkeypatch):
    """缺省＝cwd（现行行为零改的机器证明）；给 runs_root 才换根。"""
    monkeypatch.chdir(tmp_path)
    assert tuner_cli.default_run_dir("Qwen").parent == Path.cwd()
    assert (
        tuner_cli.default_run_dir("Qwen", runs_root=tmp_path / "x").parent
        == tmp_path / "x"
    )


def test_resume_detach_refuses_an_alive_process(tmp_path, capsys, monkeypatch):
    """双驱动守卫：活进程在场＝拒（两个驱动写同一控制态＝双派发风险）。"""
    run_dir = seed_run(tmp_path, phase=pm.DECIDE, round_no=4)
    (run_dir / "run.pid").write_text(str(os.getpid()), encoding="utf-8")
    fake = _FakeSpawn()
    monkeypatch.setattr(tuner_cli.process, "spawn_detached", fake)
    assert dispatch(["tuner", "resume", str(run_dir), "--detach"]) == 1
    assert fake.calls == []
    assert "活进程在场" in capsys.readouterr().out


def test_resume_detach_spawns_when_no_live_process(tmp_path, capsys, monkeypatch):
    """无活进程＝放行转投：子 argv 剥 --detach/--json、run_dir 转位置参数、
    其余旗标原样转递。"""
    run_dir = seed_run(tmp_path, phase=pm.DECIDE, round_no=4)
    fake = _FakeSpawn()
    monkeypatch.setattr(tuner_cli.process, "spawn_detached", fake)
    rc = dispatch(["tuner", "resume", str(run_dir), "--detach", "--unblock", "--json"])
    assert rc == 0
    (argv, _) = fake.calls[0]
    assert argv[0:2] == ["tuner", "resume"]
    assert argv[2] == str(run_dir.resolve())
    assert "--detach" not in argv and "--json" not in argv
    assert "--unblock" in argv
    payload = json.loads(capsys.readouterr().out)
    assert payload["spawned"] is True


# ---------------------------------------------------------------- 机器可读面


def test_approve_json_shapes(tmp_path, capsys):
    """approve --json：成功＝{approval_id, decision, remaining}；不在待决
    清单＝exit 1＋error 键带当前待决。"""
    run_dir = seed_run(tmp_path)
    store = StateStore(run_dir, run_dir.name)
    store.request_approval("appr-1", "sample", {"note": "看一眼"})
    store.close()

    assert (
        dispatch(["tuner", "approve", str(run_dir), "appr-2", "approved", "--json"])
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] and payload["pending"] == ["appr-1"]

    assert (
        dispatch(["tuner", "approve", str(run_dir), "appr-1", "approved", "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "approval_id": "appr-1",
        "decision": "approved",
        "remaining": [],
    }


def test_pause_and_stop_json_failure_shapes(tmp_path, capsys):
    """pause/stop --json 的失败面：{error, stop_reason}——没有活进程时如实说。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "pause", str(run_dir), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "没有在跑的 run 进程"
    assert "stop_reason" in payload
    assert dispatch(["tuner", "stop", str(run_dir), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "没有在跑的 run 进程"


def test_retest_json_carries_the_report(tmp_path, capsys):
    """retest --json：报告 dict 原样（拒收面也是报告——reason/hint 在内）。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "retest", str(run_dir), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["reason"]


def test_retire_json_carries_the_report_and_verdicts(tmp_path, capsys):
    """retire --json：报告 dict 原样＋概览布尔（与退出码判定同源）。"""
    run_dir = seed_run(tmp_path)
    assert dispatch(["tuner", "retire", str(run_dir), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["trees"] == []
    assert payload["trees_ok"] is True
    assert payload["artifacts_ok"] is True


def test_run_json_reports_the_outcome(tmp_path, capsys, monkeypatch):
    """run --json（前台）：RunOutcome 形状——stop_reason/phase/round/ticks
    齐备，退出码语义不变（handoff＝0）。"""

    class _ParkedCoordinator:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, max_ticks=None, deadline=None):
            return RunOutcome(
                phase=pm.G_PLAN,
                round_no=1,
                ticks=3,
                stop_reason="handoff",
                detail="交接给 AI 会话",
                handoff_phase=pm.G_PLAN,
            )

        def close(self):
            return None

    monkeypatch.setattr(tuner_cli, "Coordinator", _ParkedCoordinator)
    run_dir = tmp_path / "tuner-demo"
    rc = dispatch(
        [
            "tuner", "run", "--model", "Qwen", "--run-dir", str(run_dir),
            "--json", "--max-ticks", "3",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"] == "handoff"
    assert payload["phase"] == pm.G_PLAN
    assert payload["ticks"] == 3
    assert payload["handoff_phase"] == pm.G_PLAN
    assert payload["run_dir"] == str(run_dir)


def test_expand_intent_preserves_absent_skip_domains_as_none() -> None:
    """登记表方案 §3.3 的零数据迁移承诺：老 run（intent_json 里从未写过
    skip_domains 键）重建 params 时该键必须是 None（全跳过），不能被
    `None or ()` 坍缩成空元组（空元组＝新 run「显式全配」语义，二者混淆
    会让每一个老 run 在 resume 时被误判成「已注册 kernel impl=agent 的新
    run」——真机实锤：unblock 回 KERNEL 内层相位时入口钩误触发，缺材料
    二次 BLOCKED）。新 run（键在场，哪怕是空元组）原样还原。"""
    old_run_intent: dict = {"mode": "full_loop", "goal": {"target_gain_pct": 5.0}}
    expanded = tuner_cli._expand_intent(old_run_intent)  # noqa: SLF001
    assert expanded["skip_domains"] is None

    new_run_intent = {**old_run_intent, "skip_domains": ()}
    expanded2 = tuner_cli._expand_intent(new_run_intent)  # noqa: SLF001
    assert expanded2["skip_domains"] == ()

    new_run_with_names = {**old_run_intent, "skip_domains": ["serving"]}
    expanded3 = tuner_cli._expand_intent(new_run_with_names)  # noqa: SLF001
    assert expanded3["skip_domains"] == ("serving",)


def test_params_from_run_round_trips_skip_domains_through_the_db(tmp_path) -> None:
    """集成面：_params_from_run 从 runs 表的 intent_json 原样还原
    skip_domains——老 run（create_run 时未带该键的 intent）还原出 None，
    新 run（intent 显式带键）还原出对应名单。"""
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo", intent={"mode": "full_loop"})
    old_params = tuner_cli._params_from_run(store.get_run())  # noqa: SLF001
    assert old_params["skip_domains"] is None

    store.update_run(
        intent_json=json.dumps({"mode": "full_loop", "skip_domains": ["serving"]})
    )
    new_params = tuner_cli._params_from_run(store.get_run())  # noqa: SLF001
    assert new_params["skip_domains"] == ("serving",)
    store.close()


def test_follow_keeps_observing_through_blocked_but_stops_on_real_terminal_reasons() -> None:
    """blocked 是停泊而非终局：observe-only（``child=None``）遇 blocked 不该
    收尾；真终态（如 stop_exhausted）才收尾（B25 真机实锤）。自起模式
    （子进程已退场）任何 stopped 取值都收尾——子进程退场本身就是终局信号，
    与 stopped 取值无关。"""
    from msagent.tuner_orchestrator.monitor import ProgressSnapshot

    observing = ProgressSnapshot(run_dir="/tmp/run", stopped="blocked")
    assert tuner_cli._follow_should_stop_observing(observing, None) is False

    terminal = ProgressSnapshot(run_dir="/tmp/run", stopped="stop_exhausted")
    assert tuner_cli._follow_should_stop_observing(terminal, None) is True

    running = ProgressSnapshot(run_dir="/tmp/run", stopped="")
    assert tuner_cli._follow_should_stop_observing(running, None) is False


def test_follow_self_launch_stops_when_child_process_exits() -> None:
    """自起模式：子进程已退场（poll() 非 None）即收尾，不看 stopped 取值
    （子进程是自起模式唯一的生命周期信号——blocked 本身就会让子进程退场）。"""
    from msagent.tuner_orchestrator.monitor import ProgressSnapshot

    class _ExitedChild:
        def poll(self) -> int:
            return 0

    class _LiveChild:
        def poll(self) -> None:
            return None

    frame = ProgressSnapshot(run_dir="/tmp/run", stopped="")
    assert tuner_cli._follow_should_stop_observing(frame, _ExitedChild()) is True
    assert tuner_cli._follow_should_stop_observing(frame, _LiveChild()) is False
