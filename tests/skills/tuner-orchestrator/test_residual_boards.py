"""残局枚举常驻化：任意可达残局盘面不得两头堵死（审计技术②的收编）。

审计时的一次性脚本扫出三处同构死锁（dbc9461 修）与五个死端盘面；脚本用完即弃，
同类回归只能等下一次人工审计。本文件把那套枚举变成常驻矩阵：每个盘面 =
子状态 × 产物伤 × 任务记录模式，判活标准与协调器 tick 的推进面同源——
**规划器派得出任务、或转移门出得了判定、或 pending_proposal 说得出在等什么**
（前两者是确定性推进，第三者是混合通道调 agent 提案/交付）。三者皆空即死端：
机器既不走也不派，每次 resume 空转一次调起预算（真机 #29 修前的形状）。

**伤型判据随消费方的读法走，不随扩展名走**（真机 #3/#7 的 taxonomy 修正）：
json.loads 型消费方（scope/plan/bound/verdict/critic/accuracy/perf——经
``_json``/``_json_or_none``）眼里"坏 ≡ 缺"，坏式一档即覆盖两型；glob 型消费方
（读数文件——``_latest_result`` 按非空计数，坏文件占着位）与文本型消费方
（patch.diff——read_text 原样入指纹，坏内容是"另一份编辑"）眼里"坏 ≠ 缺"，
两型都得单列。此前 .json 一律按"坏"摆，**删除从未进过矩阵**——而归档、误删、
清障手术恰恰是删。双伤（一个编辑轮内两件产物同时受损）同样从未进过矩阵：
a412366 的留洞声称"读数与 perf.json 同丢 + verdict 失配"是死端，1200 盘
全空间扫描（6 产物两两 × 删/坏混合 × 10 子状态 × 两记录模式）实证**零死端**
——拨回链把双伤也盖住了；本文件把其中交互最密的一簇收编常驻，留洞除名。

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

# 全部子状态：四段收敛（P2.7 ①②③）后的三活态加两个终态（终态的活路是
# pending 指向调优结论——bc0302e 修 #29 前它们是死端，收编后一并钉住）。
# 被撤的五态（OP_PROFILE/BOUND_ANALYSIS/OP_ACCURACY/OP_PERF/OP_REVIEW）
# 移入会话后不再出现于 state/，矩阵随之收窄——新盘面由会话面（run_test/bound
# 工具/caller_scan 的状态门）接住，那是 test_agent_tools 的地界
STATES = (
    om.OP_BASELINE,
    om.CANDIDATE_EDIT,
    om.CRITIC_GATE,
    om.ACCEPT,
    om.REJECT,
)

# 产物伤：``(标签, ((相对路径, 伤型), ...))``。伤型两型——"坏"（.json 写半截、
# 其余写垃圾文本：盘上有文件而内容不可信）与"缺"（unlink / rmtree）。
# json.loads 型消费方坏 ≡ 缺（见模块 docstring），那些产物只摆坏式一档；
# glob 型（读数、baseline 读数）与文本型（patch）两型分列。
INJURIES = (
    ("scope.json 坏", (("scope.json", "坏"),)),
    ("baseline 读数 缺", (("baseline", "缺"),)),
    ("baseline 读数 坏", (("baseline/baseline_event_20261021T010000Z.json", "坏"),)),
    ("plan.json 坏", (("plan.json", "坏"),)),
    ("msopprof/ 缺", (("msopprof", "缺"),)),
    ("bound.json 坏", (("bound.json", "坏"),)),
    ("comparison.md 缺", (("comparison.md", "缺"),)),
    ("stop_verdict.json 坏", (("stop_verdict.json", "坏"),)),
    ("critic.json 坏", (("critic.json", "坏"),)),
    ("整棵 rounds/ 缺", (("rounds", "缺"),)),
    ("本轮 patch 缺", (("rounds/1/patch.diff", "缺"),)),
    ("本轮 patch 坏", (("rounds/1/patch.diff", "坏"),)),
    ("本轮 accuracy 坏", (("rounds/1/accuracy.json", "坏"),)),
    ("本轮 perf 坏", (("rounds/1/perf.json", "坏"),)),
    ("本轮读数 坏", (("rounds/1/round1_event_20261021T020000Z.json", "坏"),)),
    ("本轮读数 缺", (("rounds/1/round1_event_20261021T020000Z.json", "缺"),)),
)

RECORD_MODES = ("无记录", "全记录")


def _tuning(run_dir: Path) -> Path:
    """出：当前候选的产物目录（与协调器 _op_facts 同一拼法）。"""
    return run_dir / "round-1" / "tuning" / OP


def _build_board(
    tmp_path: Path,
    *,
    op_state: str,
    injuries: tuple[tuple[str, str], ...],
    full_records: bool,
) -> Path:
    """出：摆好盘、施完伤的 run 目录（含真实口径的任务记录）。

    injuries 是 ``((相对路径, 伤型), ...)``，伤型"坏"=盘上有文件而内容不可信
    （.json 写半截、其余写垃圾文本），"缺"=unlink/rmtree。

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
            # 消费分母须与盘上的基线读数同值（真实机器形态：perf.json 的
            # baseline_us 由 round_timings 从 baseline/ 现读——2b 漂移对账
            # 的消费账面读它，随手写一个不符值会被拨回当真漂移拦下）
            "baseline_us": 42.5,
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

    for rel, mode in injuries:
        p = t / rel
        if mode == "坏":
            # .json 写半截（json.loads 型消费方读不出）；其余写垃圾文本
            # （文本型消费方 read_text 原样入指纹——垃圾内容等于"另一份编辑"）
            p.write_text(
                "{ 坏 JSON" if rel.endswith(".json") else "垃圾内容",
                encoding="utf-8",
            )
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
        pending = om.pending_proposal(facts, edit_refusal=None)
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


# 双伤：同一编辑轮内两件产物同时受损。单伤矩阵证明拨回链对单点缺失自愈；
# 双伤的交互面——拨回条件与门禁键控互相踩（读数丢拨回 CANDIDATE_EDIT、
# patch 在又推 patch_ready、perf 的章对不上新指纹……）——只有组合矩阵盖得住。
# 取 {读数, perf, accuracy, patch} 两两 6 对：四件都是本轮编辑的产物，
# 伤型两两组合覆盖删/坏的全部混合。
_DOUBLE_PRODUCTS = (
    ("读数", "rounds/1/round1_event_20261021T020000Z.json"),
    ("perf", "rounds/1/perf.json"),
    ("accuracy", "rounds/1/accuracy.json"),
    ("patch", "rounds/1/patch.diff"),
)
_DOUBLE_PAIRS = tuple(
    (a, b)
    for i, a in enumerate(_DOUBLE_PRODUCTS)
    for b in _DOUBLE_PRODUCTS[i + 1 :]
)
_MODE_COMBOS = (
    ("删删", ("缺", "缺")),
    ("坏坏", ("坏", "坏")),
    ("删坏", ("缺", "坏")),
    ("坏删", ("坏", "缺")),
)
# 消费这四件产物的两个状态（原五个态里的 OP_ACCURACY/OP_PERF/OP_REVIEW 已
# 移入会话）；OP_BASELINE 与本轮编辑产物无交互（单伤矩阵已盖），终态的活路
# 不经过编辑轮产物
_DOUBLE_STATES = (
    om.CANDIDATE_EDIT,
    om.CRITIC_GATE,
)


@pytest.mark.parametrize("combo", _MODE_COMBOS, ids=[c for c, _ in _MODE_COMBOS])
@pytest.mark.parametrize(
    "pair", _DOUBLE_PAIRS, ids=[f"{a[0]}+{b[0]}" for a, b in _DOUBLE_PAIRS]
)
@pytest.mark.parametrize("op_state", _DOUBLE_STATES, ids=list(_DOUBLE_STATES))
def test_no_double_injury_board_is_dead(tmp_path, op_state, pair, combo):
    """同一编辑轮两件产物同时受损仍不得死端：拨回链与门禁键控的交互面。

    1200 盘全空间扫描（6 产物两两 × 删/坏四型 × 10 状态 × 两记录模式）实证
    零死端后，把交互最密的一簇收编常驻：6 对 × 4 型 × 5 消费态 × 全记录。
    任何新键控若把其中一格推成死端，这里先红。
    """
    combo_label, modes = combo
    injuries = (
        (pair[0][1], modes[0]),
        (pair[1][1], modes[1]),
    )
    run_dir = _build_board(
        tmp_path, op_state=op_state, injuries=injuries, full_records=True
    )
    alive, observation = _is_alive(run_dir)
    assert alive, (
        f"双伤死端：state={op_state} 伤={pair[0][0]}{modes[0]}+{pair[1][0]}{modes[1]}"
        f"（{combo_label}）；三面观察={observation}"
    )


@pytest.mark.parametrize("rec_mode", RECORD_MODES)
@pytest.mark.parametrize("combo", _MODE_COMBOS, ids=[c for c, _ in _MODE_COMBOS])
def test_the_documented_leftover_hole_is_not_a_dead_end(tmp_path, combo, rec_mode):
    """a412366 留洞的点名哨兵：读数与 perf.json 同伤、verdict 章恰好失配。

    文档当年按分析外推记了"patch 在、读数与 perf.json 同丢、verdict 恰好
    失配——仍是死端"；1200 盘实证扫描推翻了它：审查态的拨回链
    （读数丢 → ``_reset_on_edit_loss`` 拨回 CANDIDATE_EDIT → 会话主循环
    重走测量与提交）把四种伤型组合全部接住，坏式也一样——坏读数占着
    glob 的位时拨回不触发，但 op.delta_report 会把坏文件喂给
    执行器，失败记录可见，属"活着但喂坏料"，不是静默死端。留洞除名后
    这道哨兵留着：谁改拨回条件，最先红的应该是这里。
    （四段收敛前此哨兵挂在 OP_REVIEW，随①④换态到 CRITIC_GATE——
    死端形状变了，哨兵不变。）
    """
    combo_label, modes = combo
    readout, perf = _DOUBLE_PRODUCTS[0], _DOUBLE_PRODUCTS[1]
    injuries = (
        (readout[1], modes[0]),
        (perf[1], modes[1]),
    )
    run_dir = _build_board(
        tmp_path,
        op_state=om.CRITIC_GATE,
        injuries=injuries,
        full_records=(rec_mode == "全记录"),
    )
    alive, observation = _is_alive(run_dir)
    assert alive, (
        f"留洞组合死端：state=CRITIC_GATE 伤=读数{modes[0]}+perf{modes[1]}"
        f"（{combo_label}）记录={rec_mode}；三面观察={observation}"
    )
