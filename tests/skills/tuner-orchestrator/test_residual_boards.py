"""残局枚举常驻化：任意可达残局盘面不得两头堵死（审计技术②的收编）。

审计时的一次性脚本扫出三处同构死锁（dbc9461 修）与五个死端盘面；脚本用完即弃，
同类回归只能等下一次人工审计。本文件把那套枚举变成常驻矩阵：每个盘面 =
子状态 × 产物伤 × 任务记录模式，判活标准与协调器 tick 的推进面同源——
**规划器派得出任务、或转移门出得了判定、或 pending_proposal 说得出在等什么**
（前两者是确定性推进，第三者是混合通道调 agent 提案/交付）。三者皆空即死端：
机器既不走也不派，每次 resume 空转一次调起预算（真机 #29 修前的形状）。

**记录 params 一律按真实派发口径构造**（审计换来的教训）：一次性脚本手写
params 极易摆错口径——相对路径 vs freeze 绝对路径、文件名时间戳差一位、
动作 kind 拼错（"op.bound" 不是真 kind）——摆错即假活或假死，两种都漏报。
故 delta 的两份 result 路径与 stop_eval 的迭代状态都取自当前 freeze，
不手写一个字。

产物伤是"残局"的来源：升级控制面、口径拨回归档、人工手术、崩溃残留——
盘上的产物会缺会坏，而新代码必须在每一种残局上仍能推进或明确等待。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from msagent.tuner_orchestrator.coordinator import Coordinator
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.state.store import StateStore

from test_op_wiring import (
    OP,
    PLAN_WITH_BENCH,
    _baseline_done,
    _seed_succeeded,
    _write,
    coordinator_for,
    seed,
)

# 全部十个子状态：八个迭代态加两个终态（终态的活路是 pending 指向调优结论——
# bc0302e 修 #29 前它们是死端，收编后一并钉住）
STATES = (
    om.OP_BASELINE,
    om.OP_PROFILE,
    om.BOUND_ANALYSIS,
    om.CANDIDATE_EDIT,
    om.OP_ACCURACY,
    om.OP_PERF,
    om.OP_REVIEW,
    om.CRITIC_GATE,
    om.ACCEPT,
    om.REJECT,
)

# 十三类产物伤。.json 走"损坏"（写半截 JSON——盘上有文件但读不出来），
# 其余走"缺失"（unlink / rmtree）：两种残局的恢复路径不同，都得验
INJURIES = (
    ("scope.json", ("scope.json",)),
    ("baseline 读数", ("baseline",)),
    ("plan.json", ("plan.json",)),
    ("msopprof/", ("msopprof",)),
    ("bound.json", ("bound.json",)),
    ("comparison.md", ("comparison.md",)),
    ("stop_verdict.json", ("stop_verdict.json",)),
    ("critic.json", ("critic.json",)),
    ("整棵 rounds/", ("rounds",)),
    ("本轮 patch", ("rounds/1/patch.diff",)),
    ("本轮 accuracy", ("rounds/1/accuracy.json",)),
    ("本轮 perf", ("rounds/1/perf.json",)),
    ("本轮读数文件", ("rounds/1/round1_event_20261021T020000Z.json",)),
)

RECORD_MODES = ("无记录", "全记录")


def _tuning(run_dir: Path) -> Path:
    """出：当前候选的产物目录（与协调器 _op_facts 同一拼法）。"""
    return run_dir / "round-1" / "tuning" / OP


def _build_board(
    tmp_path: Path, *, op_state: str, injuries: tuple[str, ...], full_records: bool
) -> Path:
    """出：摆好盘、施完伤的 run 目录（含真实口径的任务记录）。

    摆序：满盘产物 → freeze 一遍取真实派发参数（delta 的 result 路径、
    stop_eval 的迭代状态）→ 按口径摆记录 → verdict/critic 盖真实摘要章 →
    施伤。章在伤前盖：伤到迭代状态相关产物时摘要自然失配，verdict 视同
    不在——这正是键控设计的语义，不是夹具失真。
    """
    run_dir = seed(
        tmp_path,
        op_state=op_state,
        plan=dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
    )
    _baseline_done(run_dir)
    t = _tuning(run_dir)
    _write(
        t / "bound.json", {"bound": "memory", "evidence": ["x"], "confidence": 0.8}
    )
    (t / "comparison.md").write_text("# 对比\n", encoding="utf-8")
    (t / "msopprof").mkdir(exist_ok=True)
    (t / "msopprof" / "op.csv").write_text("k,v\n", encoding="utf-8")
    rd = t / "rounds" / "1"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(rd / "edit.json", {"tree": "/x", "variable": "v1"})
    # 实测产物带章（真机 #1）：章由 patch+edit 算——满盘的语义是"产物齐且可
    # 归属"，无章产物在门禁眼里是旧编辑的读数，不顶门
    stamp = om.round_edit_fingerprint(rd)
    _write(
        rd / "accuracy.json",
        {"pass": True, "exit_code": 0, "measured_diff_sha256": stamp},
    )
    _write(
        rd / "perf.json",
        {
            "measured": True,
            "speedup_pct": 5.0,
            "baseline_us": 100.0,
            "after_us": 95.0,
            "measured_diff_sha256": stamp,
        },
    )
    _write(
        rd / "round1_event_20261021T020000Z.json",
        {"op": OP, "variant": "round1", "kernel_avg_us": 95.0, "status": "ok"},
    )

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
    finally:
        coordinator.close()

    store = StateStore(run_dir, "tuner-demo")
    try:
        if full_records:
            _seed_real_records(store, facts)
    finally:
        store.close()

    # 盖章用伤前那份真实摘要（与 freeze 同源，见 state_digest 的键控约定）
    digest = om.state_digest(facts["op_iteration_state"])
    _write(
        t / "stop_verdict.json",
        {"action": "continue", "reason": "r", "state_sha256": digest, "edit_round": 1},
    )
    _write(
        t / "critic.json", {"verdict": "approve", "rationale": "ok", "edit_round": 1}
    )

    for injury in injuries:
        p = t / injury
        if injury == "rounds":
            shutil.rmtree(t / "rounds")
        elif injury.endswith(".json"):
            # .json 一律"损坏"而非删除：文件在而读不出，是升级残留里更阴的形态
            p.write_text("{ 坏 JSON", encoding="utf-8")
        elif p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    return run_dir


def _seed_real_records(store: StateStore, facts: dict[str, Any]) -> None:
    """按真实派发口径摆九类成功记录（params 全部取自当前 freeze 或 plan）。"""
    base = {"op": OP, "round_no": 1}
    _seed_succeeded(
        store,
        "op.baseline",
        {
            **base,
            "benchmark_command": PLAN_WITH_BENCH["benchmark_command"],
            "timing_regex": PLAN_WITH_BENCH["timing_regex"],
        },
    )
    _seed_succeeded(
        store,
        "op.msopprof",
        {**base, "args": PLAN_WITH_BENCH["msopprof_args"]},
    )
    _seed_succeeded(store, "op.bound_analyze", dict(base))
    _seed_succeeded(store, "op.edit", {**base, "edit_round": 1})
    _seed_succeeded(
        store,
        "op.accuracy",
        {**base, "edit_round": 1, "command": ["pytest", "-k", OP]},
    )
    _seed_succeeded(store, "op.perf", {**base, "edit_round": 1})
    _seed_succeeded(
        store,
        "op.delta_report",
        {
            **base,
            "baseline_result": facts.get("op_baseline_result"),
            "after_result": facts.get("op_after_result"),
        },
    )
    _seed_succeeded(
        store,
        "op.stop_eval",
        {**base, "edit_round": 1, "state": facts.get("op_iteration_state") or {}},
    )
    _seed_succeeded(store, "op.critic", {**base, "edit_round": 1})


def _is_alive(run_dir: Path) -> tuple[bool, dict[str, Any]]:
    """出：``(是否活盘面, 三面观察)``——派发/转移/等待任一非空即活。"""
    coordinator: Coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        decision = om.decide_next_op_state(facts)
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=coordinator._freeze(pm.OPERATOR_TUNING, 1),  # noqa: SLF001
            resolved={},
            params=coordinator.params,
        )
        kinds = [task.kind for task in handlers.plan_tasks(context)]
        pending = om.pending_proposal(facts, bound_analyzed=True)
    finally:
        coordinator.close()
    observation = {
        "派发": kinds,
        "转移": None if decision is None else f"{decision.target}/{decision.reason}",
        "等待": None if pending is None else pending.action,
    }
    return (bool(kinds) or decision is not None or pending is not None), observation


@pytest.mark.parametrize("rec_mode", RECORD_MODES)
@pytest.mark.parametrize(
    "injury_label,injuries", INJURIES, ids=[label for label, _ in INJURIES]
)
@pytest.mark.parametrize("op_state", STATES, ids=list(STATES))
def test_no_residual_board_is_dead(tmp_path, op_state, injury_label, injuries, rec_mode):
    """每个残局盘面至少有一条推进路：派发、转移或明确的等待，不许三面皆空。

    三面皆空的代价真机付过：#29 之前 REJECT 终态正是这样的盘面——不派、不走、
    不说等什么，agent 每轮被叫来即兴发挥，调起预算烧完为止。这道矩阵是它的
    常驻哨兵：任何新门禁、新键控把某个残局推进成死端，这里先红。
    """
    run_dir = _build_board(
        tmp_path,
        op_state=op_state,
        injuries=injuries,
        full_records=(rec_mode == "全记录"),
    )
    alive, observation = _is_alive(run_dir)
    assert alive, (
        f"死端盘面：state={op_state} 伤={injury_label} 记录={rec_mode}；"
        f"三面观察={observation}"
    )
