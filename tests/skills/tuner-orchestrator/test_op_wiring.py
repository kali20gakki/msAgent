"""算子调优子状态机接入阶段的测试（Gap 1 的修复）。

批次 3 造了 `phases/op_machine.py` 与 `executors/operator.py`，批次 4 漏了把它们接到
`OPERATOR_TUNING` 上——两个模块一度是死代码，`OPERATOR_TUNING` 的行为与 P1 完全一样。
本文件钉住接入后的行为。

三类用例：

* **子状态机真的驱动任务规划**——每个确定性子状态派对应任务，判断类子状态派不出。
* **向下兼容**——回传产物已在时不派任何任务，故停在本阶段等人工接管的既有 run 行为不变。
* **两个事实源不复发**——子状态机的门禁字段不并入阶段级冻结输入。

规划经真实协调器的冻结路径（而非手搭 PlanContext）：子状态、选中候选、提案计划三者
都要从产物里读出来，手搭上下文会把这条链路绕过去——那正是夹具不保真那一类。
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.coordinator import _OP_PLANNER_KEYS, Coordinator
from msagent.tuner_orchestrator.executors.base import ERROR_BUILD, ERROR_SCRIPT, ExecutorDeps
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.state.store import StateStore

from test_coordinator import FakeScripts, FakeService

OP = "demo_op"

SELECTED = {
    "op": OP,
    "source": "vllm-ascend",
    "dsl": "triton",
    "status": "selected",
    "score_pct": 10.0,
    "source_path": "/src/demo.py",
    "shapes_topn": [["8,157", "int64"]],
}

TUNING_RESULT = {
    "round": 1,
    "op": OP,
    "converged": True,
    "build_failed": False,
    "precision_pass": True,
    "op_speedup_pct": 9.0,
    "gain_threshold_pct": 0.0,
    "critic_verdict": "approve",
    "comparison": "round-1/tuning/" + OP + "/comparison.md",
}


def seed(
    tmp_path: Path,
    *,
    op_state: str | None = None,
    plan: dict | None = None,
    tuning_result: bool = False,
    edit_round: int = 1,
) -> Path:
    """出：预置好产物的 run 目录。

    产物按真实落盘形态摆：候选池在 `round-1/hotspots.json`、子状态在
    `state/op-r1.json`、提案计划在 `round-1/tuning/<op>/plan.json`。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    tuning = run_dir / "round-1" / "tuning" / OP
    tuning.mkdir(parents=True, exist_ok=True)

    _write(
        run_dir / "round-1" / "hotspots.json",
        {"round": 1, "non_operator": False, "candidates": [dict(SELECTED)]},
    )
    if op_state is not None:
        _write(
            run_dir / "state" / "op-r1.json",
            {"op_state": op_state, "edit_round": edit_round, "profile_retries": 0},
        )
    if plan is not None:
        _write(tuning / "plan.json", plan)
    if tuning_result:
        _write(run_dir / "round-1" / "tuning" / "tuning_result.json", TUNING_RESULT)
        (tuning / "comparison.md").write_text("# delta\n", encoding="utf-8")

    # 服务存活判定的 PID 一半（另一半是协调器注入的存活假服务）：缺了它，
    # OT 的基准/采集/性能规划会改道去重启服务，既有用例全部跟着改道
    baseline = run_dir / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    (baseline / "serve.pid").write_text(str(os.getpid()), encoding="utf-8")
    # 回灌门槛的权威源（真机 115 的形态）：用户在 e2e_config.yaml tuning 段配置、
    # resolver 透传落盘。缺这份文件时 OT-7 收口判定按 BLOCKED_MISSING_INPUT
    # 报缺——需要的用例自行删掉它
    _write(
        baseline / "resolved.json",
        {"tuning": {"op_gain_threshold_pct": 5.0}},
    )

    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    return run_dir


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def coordinator_for(
    run_dir: Path,
    *,
    service_alive: bool = True,
    scripts: FakeScripts | None = None,
    extra_params: dict[str, Any] | None = None,
) -> Coordinator:
    """出：接好假依赖的协调器；``service_alive`` 控制注入的假服务是否在跑。

    基准/采集/性能的规划先确认服务存活：缺省存活使既有用例的规划结果不变；
    置 False 即走"先重启服务"分支。``running`` 在构造后手动置位——构造器
    置 False 是因为"从未启动"，而这里要模拟的是"启动过且仍在跑"。
    ``scripts`` 可注入带 git 回放的假件（拨回回退要走 git 原语）。
    ``extra_params`` 并进 run 级参数（如停止准则的采信开关）。
    """
    service = FakeService(run_dir=run_dir)
    service.running = service_alive
    deps: dict[str, Any] = {
        "run_dir": run_dir,
        "http_post": lambda url, timeout: 200,
        "services": service,
    }
    if scripts is not None:
        deps["scripts"] = scripts
    return Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}, **(extra_params or {})},
        deps=ExecutorDeps(**deps),
    )


def planned(
    tmp_path: Path,
    *,
    service_alive: bool = True,
    baseline_done: bool = False,
    **kwargs,
) -> list[str]:
    """出：该子状态下规划出的任务类型列表。经真实冻结路径。

    ``baseline_done`` 摆齐"基线已建"的盘面（口径一致的 scope 与一份基线读数）。
    子状态摆在 OP_BASELINE 之后的夹具必须给：口径失效逻辑把"有提案而无 scope"
    判成"基线从未成立"，机器会被拨回 OP_BASELINE——测的就不再是摆的那个子状态。
    """
    run_dir = seed(tmp_path, **kwargs)
    if baseline_done:
        _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir, service_alive=service_alive)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        return [task.kind for task in handlers.plan_tasks(context)]
    finally:
        coordinator.close()


# ------------------------------------------------- 阶段定位


def test_operator_tuning_is_mixed_not_handoff():
    """OPERATOR_TUNING 从交接阶段改为混合通道——它既规划任务也调起会话。"""
    assert pm.OPERATOR_TUNING not in handlers.HANDOFF_PHASES
    assert pm.OPERATOR_TUNING in handlers.MIXED_PHASES


def test_other_handoff_phases_stay_handoff():
    """归因与回灌仍是纯交接——它们的产出就是产物本身，没有确定性子步骤要派。"""
    assert pm.ATTRIBUTION in handlers.HANDOFF_PHASES
    assert pm.REDEPLOY in handlers.HANDOFF_PHASES


# ------------------------------------------------- 子状态机驱动规划


PLAN_WITH_BENCH = {
    "msopprof_args": ["--kernel-name", OP],
    "benchmark_command": ["python", "bench.py"],
    "timing_regex": r"kernel_avg_us=([0-9.]+)",
}


def test_baseline_waits_for_the_proposed_benchmark_command(tmp_path):
    """基准命令未提案时不派基线。

    与采集、精度那两步同一条规则。真机验过漏掉它的后果：进 OPERATOR_TUNING 后
    op.baseline 连失败 4 次然后阻塞，而那 4 次**全都不可能成功**——agent 还没被
    调起提 op.plan，参数永远不会到。派一个必然失败的任务只是把它重复到失败上限。
    """
    assert planned(tmp_path) == []


def test_baseline_is_planned_once_the_command_is_proposed(tmp_path):
    """提案给了基准命令与读法之后派 op.baseline。"""
    assert planned(tmp_path, plan=PLAN_WITH_BENCH) == ["op.baseline"]


def test_baseline_carries_the_real_shapes(tmp_path):
    """基线任务的 shape 取自选中候选的实际调用值，不是 smoke shape。"""
    run_dir = seed(tmp_path, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        task = handlers.plan_tasks(context)[0]
        assert task.params["shapes_topn"] == SELECTED["shapes_topn"]
        assert task.params["op"] == OP
    finally:
        coordinator.close()


def test_collection_waits_for_the_proposed_args(tmp_path):
    """采集参数未提案时不派采集。

    msprof op 的参数集随 CANN/SoC 变化，不得跨版本复制，故由提案给出而非控制面构造。
    """
    assert planned(tmp_path, op_state=om.OP_PROFILE) == []


def test_collection_is_planned_once_args_are_proposed(tmp_path):
    """提案落盘了采集参数后派 op.msopprof——参数由提案给，执行权在代码。

    计划以 ``PLAN_WITH_BENCH`` 作底并摆齐基线盘面：摆在 OP_PROFILE 的机器其
    基线必然已建，缺了 scope 会被口径失效逻辑拨回 OP_BASELINE。
    """
    assert planned(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
        baseline_done=True,
    ) == ["op.msopprof"]


def test_wrong_channel_collection_parks_instead_of_redispatching(tmp_path):
    """错通道交付件停采不重派（真机 115 round 2 的现场，115 刀）。

    采集执行过、交付件在而缺 PipeUtilization*.csv（torch profiler 的默认
    五件套形态）：同一份 msopprof_args 再采还是同一套缺，重派只会把
    89.7s×N 烧在确定性复现上。子机器停留（不进 RECOLLECT 自环）、规划器
    零派发，等待项经 pending_proposal 说破修法——规划器停派与提示词/
    停泊文案同键同源，协调器据此把「在等什么」交到 agent 会话面前。
    """
    import os as _os
    import time as _time

    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    tuning = run_dir / "round-1" / "tuning" / OP
    ms = tuning / "msopprof"
    ms.mkdir(parents=True, exist_ok=True)
    (ms / "timeline.csv").write_text("x\n", encoding="utf-8")
    # plan 提前 100 秒落：交付件是「plan 纪元之后」的——不是陈旧件，
    # 陈旧与否走的是另一条重采分支，两种形态不得混在一个用例里
    now = _time.time()
    _os.utime(tuning / "plan.json", (now - 100, now - 100))
    # 重采预算抬高到派发门放行的位置（1 次成功对 1 次预算）：零派发只能
    # 来自 pending 停派，不是重试门挡的——不然这个用例证的是别的事
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 1, "profile_retries": 1},
    )

    coordinator = coordinator_for(run_dir)
    try:
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        assert om.decide_next_op_state(coordinator._op_facts(1)) is None  # noqa: SLF001
        context = _planning_context(coordinator)
        assert handlers.plan_tasks(context) == []
        pending = om.pending_proposal(context.inputs, bound_analyzed=False, edit_refusal=None)
        assert pending is not None
        assert "msprof op CLI" in pending.why
    finally:
        coordinator.close()


def test_stale_collection_after_a_new_plan_redispatches(tmp_path):
    """重提 plan 后旧交付件按纪元失效，重采照派（115 刀的回收半场）。

    agent 修通道重提 op.plan：新 plan.json 落地即改纪元，旧五件套不再顶
    present——子机器转入重采分支，派发门放出 op.msopprof（带新 plan 的
    msopprof_args）。不键控的话，旧交付件会把机器钉死在「交付件在而契约
    输入缺」的停泊里，修了参数也永远采不上来。
    """
    import os as _os
    import time as _time

    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    tuning = run_dir / "round-1" / "tuning" / OP
    ms = tuning / "msopprof"
    ms.mkdir(parents=True, exist_ok=True)
    (ms / "timeline.csv").write_text("x\n", encoding="utf-8")
    now = _time.time()
    _os.utime(tuning / "plan.json", (now + 100, now + 100))  # 新 plan 晚于交付件

    coordinator = coordinator_for(run_dir)
    try:
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        facts = coordinator._op_facts(1)  # noqa: SLF001
        decision = om.decide_next_op_state(facts)
        assert decision is not None and decision.target == om.OP_PROFILE
        assert decision.reason == om.OpReason.RECOLLECT
        # 真 tick 的次序：先迁移（RECOLLECT 自环累加重采预算）再按新账派发。
        # 跳过迁移的话预算停在 0，1 次成功记录会把派发门顶死——测的就不是
        # 纪元失效而是重试门了
        coordinator._advance_op_state(1, facts)  # noqa: SLF001
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.msopprof"]
    finally:
        coordinator.close()


# ------------------------------------------------- 停泊文案说破真实等待


def test_operator_tuning_handoff_detail_names_the_real_wait(tmp_path):
    """混合通道停泊文案渲染子机器此刻的等待项（#48，真机 1.95 serial 21）。

    phase 层契约（tuning_result 九字段）只在子机器走到 ACCEPT/REJECT 时才是
    真实等待；中途停泊时渲染它，等于把现场指向一个要靠测量才能填的产物——
    而测量恰被这次停泊拦住。错通道卡在 OP_PROFILE 的停泊该说的是「改
    msopprof_args 重提 plan」。
    """
    import os as _os
    import time as _time

    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    tuning = run_dir / "round-1" / "tuning" / OP
    ms = tuning / "msopprof"
    ms.mkdir(parents=True, exist_ok=True)
    (ms / "timeline.csv").write_text("x\n", encoding="utf-8")
    now = _time.time()
    _os.utime(tuning / "plan.json", (now - 100, now - 100))
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 1, "profile_retries": 1},
    )
    coordinator = coordinator_for(run_dir)
    try:
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        detail = coordinator._handoff_detail(pm.OPERATOR_TUNING, inputs)  # noqa: SLF001
        assert "op.plan" in detail
        assert "msprof op CLI" in detail
        assert "tuning_result" not in detail
    finally:
        coordinator.close()


def test_operator_tuning_handoff_detail_keeps_the_terminal_contract(tmp_path):
    """终态停泊仍给 tuning_result 契约——只是换了渲染源，内容不缩水。

    pending_proposal 的 ACCEPT/REJECT 分支同样从 handoff.required_fields 单源
    渲染必填字段，故换源后终态停泊的交接信息与原 phase 层契约一致。
    """
    run_dir = seed(tmp_path, op_state=om.REJECT, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        detail = coordinator._handoff_detail(pm.OPERATOR_TUNING, inputs)  # noqa: SLF001
        assert "tuning_result.json" in detail
        assert "converged" in detail and "critic_verdict" in detail
        assert "SUBMIT_RESULT" in detail
    finally:
        coordinator.close()


# ------------------------------------------------- 停泊与推进的次序（#49）


class _VerdictRunner:
    """调起即经通道提交一条 op.bound_verdict 提案（真机 serial 21 的形态）。

    只在第一次调起时提案：第二次调起是「走到真需要判断的等待位」的证据，
    它什么也不交——正好钉「无产物则诚实停泊」的下半场。
    """

    def __init__(self) -> None:
        self.requests: list[Any] = []

    def __call__(self, request):
        from msagent.tuner_orchestrator.agents import registry as reg

        self.requests.append(request)
        accepted = denied = intents = 0
        if len(self.requests) == 1:
            intents = 1
            answer = request.channel.emit(
                "PROPOSE_ACTION",
                {
                    "action_name": "op.bound_verdict",
                    "args": {
                        "op": OP,
                        "bound": "VEC_COMPUTE + LAUNCH_CHAIN",
                        "evidence": ["msopprof 读数：PipeUtilization 向量打满"],
                        "confidence": 0.78,
                    },
                },
                ["msopprof_metrics"],
            )
            accepted, denied = (1, 0) if answer.get("accepted") else (0, 1)
        return reg.AgentOutcome(
            ok=True,
            turns=1,
            intents=intents,
            accepted=accepted,
            denied=denied,
            error="",
            last_message="",
        )


def _bound_analysis_waiting_for_a_verdict(tmp_path) -> Path:
    """摆出 serial 21 停泊现场的盘面：BOUND_ANALYSIS、初筛已毕、判证未落。

    采集是 CLI 通道形态（PipeUtilization 在场且新于 plan）——错通道会让 115
    刀的拨回边先把机器送回 OP_PROFILE，测的就不是 #49。patch 先落（serial 21
    同会话里 op.edit 也收了 diff），好让拨回后的机器在 CANDIDATE_EDIT 还能
    继续往前走。
    """
    import os as _os
    import time as _time

    run_dir = seed(
        tmp_path,
        op_state=om.BOUND_ANALYSIS,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    tuning = run_dir / "round-1" / "tuning" / OP
    ms = tuning / "msopprof"
    ms.mkdir(parents=True, exist_ok=True)
    (ms / "PipeUtilization_20261028.csv").write_text("x\n", encoding="utf-8")
    now = _time.time()
    _os.utime(tuning / "plan.json", (now - 100, now - 100))
    rounds1 = tuning / "rounds" / "1"
    rounds1.mkdir(parents=True, exist_ok=True)
    (rounds1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    return run_dir


def _op_state_of(run_dir: Path) -> str:
    return json.loads(
        (run_dir / "state" / "op-r1.json").read_text(encoding="utf-8")
    )["op_state"]


def test_post_agent_products_keep_the_run_alive_instead_of_parking(tmp_path):
    """会话产物落盘的同 tick 不停泊（#49，真机 1.95 serial 21）。

    serial 21 现场：agent 经通道提交 bound_verdict 与 op.edit，写盘任务在会话
    返回前已同步执行完；tick 尾段只重判 phase 层——它按设计返回 None（子
    机器在迭代期）——于是停泊退出，新落盘的 bound.json 永远没人再读，测量
    零派发。真机 r26/r27 用逐发 resume 换来了推进（每发推一格再 park），
    证明产物无损、缺的只是停泊前没人再问一句子机器。修法：MIXED 停泊门在
    调起前后各设一道闸——子机器还能走就放行下一 tick，走到真需要判断的
    等待位再调起或停泊。
    """
    run_dir = _bound_analysis_waiting_for_a_verdict(tmp_path)
    tuning = run_dir / "round-1" / "tuning" / OP
    runner = _VerdictRunner()
    coordinator = coordinator_for(
        run_dir, extra_params={"auto_agent": True, "agent_runner": runner}
    )
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        # 初筛已成功（serial 21 现场）：不摆的话本 tick 会先派 op.bound_analyze，
        # 走不进调起分支
        _seed_succeeded(coordinator.store, "op.bound_analyze", {"op": OP})
        # tick 1：调起 → 会话经通道落 bound.json（写盘在会话返回前同步完）→
        # 子机器可推进 → 不停泊。缺这道闸时这里即停成 handoff：产物落了盘，
        # 要等下一次 resume 才有人读——serial 21 的测量零派发即此形
        outcome = coordinator.tick()
        assert outcome.stop_reason is None
        assert (tuning / "bound.json").is_file()
        assert len(runner.requests) == 1
        # tick 2：步 1 推进到 CANDIDATE_EDIT。它无可派任务、phase 层不放行，
        # 但 patch 在场还能再走——不能再多烧一次调起（「一次 run 最多调起
        # 一次」此前靠「停泊即退出」兜着，闸门挪到停泊门后由它接管）
        outcome = coordinator.tick()
        assert outcome.stop_reason is None
        assert len(runner.requests) == 1
        assert _op_state_of(run_dir) == om.CANDIDATE_EDIT
        # tick 3：推进到 OP_ACCURACY。plan 没给 accuracy_command——这是真需要
        # 判断的等待位：调起第二次会话，它交不出产物，诚实停泊并说破在等什么
        # （#48 的渲染：等待项来自 pending_proposal，不是 phase 层契约）
        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        assert len(runner.requests) == 2
        assert "accuracy_command" in outcome.detail
        assert "tuning_result" not in outcome.detail
        assert _op_state_of(run_dir) == om.OP_ACCURACY
    finally:
        coordinator.close()


def test_a_walking_machine_does_not_wake_the_agent(tmp_path):
    """子机器还能走时调起分支不起会话（#49 的前半道闸）。

    判证已落、patch 已收的盘面：旧闸会在第一个「无可派任务」的 tick 立刻
    调起一次会话——而子机器自己两步就能走到 OP_ACCURACY，那一发纯属白烧
    （真机 r26 即此形：走一格就 park，额度却被 cap 记着）。闸在前：能走
    先走，走不动了再喊人。
    """
    run_dir = _bound_analysis_waiting_for_a_verdict(tmp_path)
    tuning = run_dir / "round-1" / "tuning" / OP
    _write(
        tuning / "bound.json",
        {
            "bound": "VEC_COMPUTE + LAUNCH_CHAIN",
            "evidence": ["msopprof 读数：PipeUtilization 向量打满"],
            "confidence": 0.78,
            "counter_evidence": None,
        },
    )
    runner = _VerdictRunner()
    coordinator = coordinator_for(
        run_dir, extra_params={"auto_agent": True, "agent_runner": runner}
    )
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        _seed_succeeded(coordinator.store, "op.bound_analyze", {"op": OP})
        # tick 1：步 1 推进 BOUND_ANALYSIS→CANDIDATE_EDIT，patch 又在场——
        # 旧闸此刻已烧掉一发；新闸零调起放行
        outcome = coordinator.tick()
        assert outcome.stop_reason is None
        assert runner.requests == []
        # tick 2：推进到 OP_ACCURACY，plan 没给 accuracy_command——走不动了，
        # 这才喊人；交不出产物即诚实停泊
        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        assert len(runner.requests) == 1
        assert "accuracy_command" in outcome.detail
    finally:
        coordinator.close()


# ------------------------------------------------- 度量任务先确保服务存活


def test_baseline_ensures_the_service_before_dispatch(tmp_path):
    """服务不在时先派重启，不派必败的基准任务。

    真机验出的形状：serve 两天前已 EngineDeadError 崩掉且无监听，而 op.baseline
    的基准命令打在它的端口上——没有这一步，解除阻塞后的第一个任务就是必败，
    且失败文案里看不出真因（正是 BASELINE 注释说的那件事在 OT 重演）。
    """
    assert (
        planned(tmp_path, plan=PLAN_WITH_BENCH, service_alive=False)
        == ["service.start"]
    )


def test_collection_ensures_the_service_before_dispatch(tmp_path):
    """msopprof 采的是服务进程的算子数据，服务不在就没有可采的对象——先重启。"""
    assert (
        planned(
            tmp_path,
            op_state=om.OP_PROFILE,
            plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
            baseline_done=True,
            service_alive=False,
        )
        == ["service.start"]
    )


def test_perf_ensures_the_service_before_dispatch(tmp_path):
    """性能复测走同一条基准命令，同一条"先确保服务"的纪律。"""
    assert (
        planned(
            tmp_path,
            op_state=om.OP_PERF,
            plan=PLAN_WITH_BENCH,
            baseline_done=True,
            service_alive=False,
        )
        == ["service.start"]
    )


def test_bound_screen_is_deterministic(tmp_path):
    """Bound 初筛是确定性的，由协调器派；证据与置信度由提案补齐。"""
    assert planned(tmp_path, op_state=om.BOUND_ANALYSIS) == ["op.bound_analyze"]


def test_accuracy_waits_for_the_engineering_command(tmp_path):
    """没给精度命令就不派——容差只能来自工程现有测试，不得由控制面臆造。"""
    assert planned(tmp_path, op_state=om.OP_ACCURACY) == []


def test_accuracy_is_planned_with_the_proposed_command(tmp_path):
    """提案给了精度命令后派 op.accuracy。"""
    assert planned(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
        baseline_done=True,
    ) == ["op.accuracy"]


def test_accuracy_task_carries_the_plan_s_accuracy_regex(tmp_path):
    """精度读法随派发透传——plan 冻结的 accuracy_regex 原样进任务参数。

    判读升级（真机 27B 假 pass）的接线端：执行器只认 task.params，这条链断在
    派发侧的话 regex 永远是 None，精度结论退回退出码判据而 nobody 报错。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(
            PLAN_WITH_BENCH,
            accuracy_command=["aisbench", "--port", "8003"],
            accuracy_regex=r"acc_avg.*=\s*([0-9.]+)",
        ),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        tasks = handlers.plan_tasks(context)
    finally:
        coordinator.close()
    assert [t.kind for t in tasks] == ["op.accuracy"]
    assert tasks[0].params["accuracy_regex"] == r"acc_avg.*=\s*([0-9.]+)"


def test_accuracy_task_carries_the_plan_s_suite_error_codes(tmp_path):
    """套件自爆退出码随派发透传——与 accuracy_regex 同一条链。

    断在派发侧的话（真机 1.95 r27 解锁弧正等这条链）：plan 声明 [3]、
    执行器收不到，套件自爆照旧被记成 accuracy_pass=false 烧 edit_round。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(
            PLAN_WITH_BENCH,
            accuracy_command=["python", "accuracy_apply_penalties.py"],
            accuracy_suite_error_codes=[3],
        ),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        tasks = handlers.plan_tasks(context)
    finally:
        coordinator.close()
    assert [t.kind for t in tasks] == ["op.accuracy"]
    assert tasks[0].params["accuracy_suite_error_codes"] == [3]


def test_accuracy_ensures_the_service_before_dispatch(tmp_path):
    """精度全集打在推理服务上——服务不在时先重启，不派必败的精度任务。

    真机 27B 第二次假 pass 的另一半：OP_ACCURACY 直派（origin=coordinator，
    resume 后 6 秒）比 service.start 早 3 个事件，aisbench 打在拒连的 :8003
    上——warmup 全灭后外壳照样退出码 0，判读层再准也是对着空转的外壳出
    结论。基准/采集/性能早有同一条纪律，精度是漏网的那条。
    """
    assert (
        planned(
            tmp_path,
            op_state=om.OP_ACCURACY,
            plan=dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
            baseline_done=True,
            service_alive=False,
        )
        == ["service.start"]
    )


def test_perf_is_planned_deterministically(tmp_path):
    """性能 microbench 由协调器派——度量主权。"""
    assert planned(tmp_path, op_state=om.OP_PERF) == ["op.perf"]


def test_judgement_substates_plan_nothing(tmp_path):
    """判断类子状态派不出任务——机制选择与写 patch 交提案。

    混合通道的分界就在这里：**派不出不等于无事可做**，故协调器据 MIXED_PHASES 把它
    当成"在等一个判断"而非停滞。
    """
    assert planned(tmp_path, op_state=om.CANDIDATE_EDIT) == []


def test_critic_gate_plans_the_review(tmp_path):
    """CRITIC_GATE 派 op.critic——审查是同步调用，由协调器开通道。"""
    assert planned(tmp_path, op_state=om.CRITIC_GATE) == ["op.critic"]


def test_review_plans_the_stop_evaluation(tmp_path):
    """OP_REVIEW 先出对比报告，再派停止准则——由脚本判，不由提议方收手。

    顺序是键控的一部分：停止准则的输入（迭代状态）含各轮对比结论，对比没重算
    过就先判停止，等于拿旧量测下新结论。run 级 ``stop_conditions``（采信开关）
    随派发透传进任务参数：默认不开，开了也只影响 stop_eval 怎么读证据。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    coordinator = coordinator_for(
        run_dir, extra_params={"stop_conditions": {"hardware_limit_evidence": True}}
    )
    try:
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.delta_report"]

        # 对比报告按当前两份 result 入账后，停止准则才轮到派
        _seed_succeeded(
            coordinator.store,
            "op.delta_report",
            {
                "baseline_result": context.inputs["op_baseline_result"],
                "after_result": context.inputs["op_after_result"],
            },
        )
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.stop_eval"]
        # 采信开关原样进任务参数，执行器据此物化 --config
        assert tasks[0].params["stop_conditions"] == {
            "hardware_limit_evidence": True
        }
    finally:
        coordinator.close()


def _planning_context(coordinator: Coordinator) -> handlers.PlanContext:
    """出：该 run 上的规划上下文（每次重取冻结输入，成功记录入账后须重建）。"""
    inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
    return handlers.PlanContext(
        coordinator.store,
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        inputs=inputs,
        resolved={},
        params=coordinator.params,
    )


def _review_ready(run_dir: Path) -> None:
    """摆齐 OP_REVIEW 的合法盘面：基线读数 + 当前编辑轮的可归属实测集。

    不摆的话两份 result 缺失，规划器无从出对比报告——旧代码在这里落穿到
    停止准则（没对比也判停），那是把"量测还没齐"藏进了停止判定里。
    真机 #1 起实测须带章（patch+edit 定指纹）：无章的读数按"未测到"处理，
    "同轮重测换了结果文件"也就不再改变迭代状态——digest 键控测试靠它。
    """
    _baseline_done(run_dir)
    round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    round1.mkdir(parents=True, exist_ok=True)
    (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(round1 / "edit.json", {"variable": "v1"})
    stamp = om.round_edit_fingerprint(round1)
    _write(
        round1 / "round1_event_20261021T020000Z.json",
        {"op": OP, "variant": "round1", "kernel_avg_us": 30.1},
    )
    _write(round1 / "perf.json", {"measured": True, "measured_diff_sha256": stamp})


def _seed_succeeded(store: StateStore, kind: str, params: dict) -> str:
    """入：任务类型与派发参数。出：task_id（已置 succeeded 的任务行）。"""
    task_id = f"r001-{kind}-{len(store.tasks_by_round(1)) + 1:04d}"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": params,
        }
    )
    store.update_task(task_id, state="succeeded", finished_at="2020-01-01T00:00:00+00:00")
    return task_id


def _seed_failed(
    store: StateStore, kind: str, params: dict, error_class: str, error: str | None = None
) -> str:
    """入：任务类型、派发参数、失败类别、失败文本（可缺）。出：task_id（已置 failed 的任务行）。

    失败行带 ``error_class``（任务表列）——量具连败计数读的就是它，不翻事件流；
    ``error`` 是任务表 ``error`` 列——量具自爆窗的尾行渲染读它（#51）。
    """
    task_id = f"r001-{kind}-{len(store.tasks_by_round(1)) + 1:04d}"
    store.insert_task(
        {
            "task_id": task_id,
            "kind": kind,
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
            "params": params,
        }
    )
    store.update_task(task_id, state="failed", error_class=error_class, error=error)
    return task_id


def test_nothing_is_planned_without_a_selected_candidate(tmp_path):
    """没有选中候选时不造任务——由 OT 门禁判，不在规划器里替它决定。"""
    run_dir = seed(tmp_path)
    _write(run_dir / "round-1" / "hotspots.json", {"round": 1, "candidates": []})
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context) == []
    finally:
        coordinator.close()


# ------------------------------------------------- 向下兼容


def test_existing_tuning_result_suppresses_all_planning(tmp_path):
    """回传产物已在时不派任何任务。

    这条让混合通道与人工交接向下兼容：停在本阶段等人工接管的既有 run，拉到新代码后
    行为不变——否则协调器会开始派它拿不到参数的任务。
    """
    assert planned(tmp_path, tuning_result=True) == []


def test_valid_tuning_result_still_advances_the_phase(tmp_path):
    """人工给的合规回传产物仍能让阶段放行——阶段级契约未变。

    seed 目录里 resolved.json 的 tuning 节配了门槛（真机 115 的权威源形态），
    合规产物的收益 10% 过 5% 门槛——放行链不因门槛收紧（missing → BLOCKED）
    而被误伤：只有门槛读不到时才拦。
    """
    run_dir = seed(tmp_path, tuning_result=True)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_converged"] is True
        assert inputs["op_gain_above_threshold"] is True
        # 门槛显式落键（可观测性）：此前判定事件里只能从 op_iteration_state.goal
        # 猜门槛——那其实不是它
        assert inputs["op_gain_threshold_pct"] is not None
        assert inputs["op_gain_threshold_missing"] is False
    finally:
        coordinator.close()


def test_in_progress_tuning_result_does_not_stop_planning(tmp_path):
    """converged=false 的中间态收口产物不拦派发——解两头的死锁（真机 #46）。

    serial 19 合格交卷（converged=false 据实）反成死锁源：派发门 present 即
    零派发，出口谓词见 converged=false 判"仍在迭代"不放行——两头夹死，每
    tick 只能空调起 agent，口径重置后的流水（基线→采集→…）永远走不动。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    # 口径重置后 agent 据实交的中间态结论：产物合规、但子状态机没收敛
    _write(
        run_dir / "round-1" / "tuning" / "tuning_result.json",
        {**TUNING_RESULT, "converged": False},
    )
    (run_dir / "round-1" / "tuning" / OP / "comparison.md").write_text(
        "# delta\n", encoding="utf-8"
    )
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["tuning_result_present"] is True
        assert inputs["op_converged"] is False
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        kinds = [task.kind for task in handlers.plan_tasks(context)]
        # 流水照派：口径已换，基线是第一步。不再两头夹死
        assert "op.baseline" in kinds
    finally:
        coordinator.close()


def test_schema_rejected_tuning_result_still_suppresses_planning(tmp_path):
    """schema 拒收的产物仍零派发——三连拒的正交设计不动（真机 1.95 attempt 1-3）。

    产物错误的正确出口是 handoff 反馈环自纠重写；掺新任务进来混跑，会把
    「等 agent 改产物」变成「等一个没人要的新测量」。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    bad = {**TUNING_RESULT}
    del bad["op"]  # 缺必填：schema 拒收
    _write(run_dir / "round-1" / "tuning" / "tuning_result.json", bad)
    (run_dir / "round-1" / "tuning" / OP / "comparison.md").write_text(
        "# delta\n", encoding="utf-8"
    )
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["tuning_result_present"] is True
        assert inputs["tuning_result_schema_ok"] is False
        assert "op_converged" not in inputs
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context) == []
    finally:
        coordinator.close()


def test_missing_threshold_blocks_instead_of_defaulting_to_zero(tmp_path):
    """门槛读不到时不再 0 兜底——收口判定 BLOCKED 报缺。

    真机 115 全 run 取证：resolved.json 配了 20 而 c0b7b0f 之前的 reader 读
    baseline.json user_goal 节（不存在）→ 0 兜底放走带错符号的 +9.457% 假
    收益。收紧后缺配置当场说破，配置补齐前不做回灌判定。
    """
    run_dir = seed(tmp_path, tuning_result=True)
    resolved = run_dir / "baseline" / "resolved.json"
    if resolved.is_file():
        resolved.unlink()
    coordinator = coordinator_for(run_dir)
    try:
        decision = decide_next_phase(
            coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        )
        assert decision is not None
        assert decision.target == pm.BLOCKED
        assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"
    finally:
        coordinator.close()


# ------------------------------------------------- 两个事实源不复发


def test_substate_facts_do_not_leak_into_phase_gates(tmp_path):
    """子状态机的门禁字段不并入阶段级冻结输入。

    两者对同一判断各有来源：阶段级 OT 门禁读 tuning_result.json 推出的值，子状态机读
    自己产物目录里的文件。并进去会互相覆盖，而不一致时不会报错——接入时我就先踩了
    一次（comparison_present 被覆盖，导致合规产物也放不行）。
    """
    run_dir = seed(tmp_path, tuning_result=True)
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        # 白名单外的子状态事实不出现在阶段级输入里
        for leaked in ("bound_has_evidence", "patch_present", "stop_verdict_present"):
            assert leaked not in inputs, f"{leaked} 泄漏进了阶段级输入"
    finally:
        coordinator.close()


def test_planner_whitelist_is_not_empty_and_is_explicit():
    """白名单非空，且只含规划器真正要用的键。

    白名单而非黑名单：新增一个子状态事实时默认不外泄，要外泄得显式加进来——反过来
    会让某天新加的门禁字段悄悄覆盖掉阶段级的同名值。
    """
    assert _OP_PLANNER_KEYS
    assert all(key.startswith("op_") for key in _OP_PLANNER_KEYS)


def test_substate_persists_across_reads(tmp_path):
    """子状态落在 state/op-rN.json，跨 tick 与 resume 保留。

    与阶段游标同一纪律：state/ 下只有控制面写，"走到哪一步"只有一个事实源。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE)
    coordinator = coordinator_for(run_dir)
    try:
        state = coordinator._read_op_state(1)  # noqa: SLF001
        state["op_state"] = om.OP_PERF
        state["edit_round"] = 3
        coordinator._write_op_state(1, state)  # noqa: SLF001
        reread = coordinator._read_op_state(1)  # noqa: SLF001
        assert reread["op_state"] == om.OP_PERF
        assert reread["edit_round"] == 3
        on_disk = json.loads(
            (run_dir / "state" / "op-r1.json").read_text(encoding="utf-8")
        )
        assert on_disk["op_state"] == om.OP_PERF
    finally:
        coordinator.close()


def test_substate_defaults_to_baseline_when_absent(tmp_path):
    """没有子状态文件时回落到初始子状态，不抛。"""
    run_dir = seed(tmp_path)
    coordinator = coordinator_for(run_dir)
    try:
        assert coordinator._read_op_state(1)["op_state"] == om.OP_BASELINE  # noqa: SLF001
    finally:
        coordinator.close()


def test_illegal_substate_transition_is_recorded_not_applied(tmp_path):
    """非法子状态迁移记事件但不应用——迁移表是唯一权威。"""
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE)
    coordinator = coordinator_for(run_dir)
    try:
        # 构造一个表外目标：从 OP_BASELINE 直接到 CRITIC_GATE
        coordinator._advance_op_state(  # noqa: SLF001
            1,
            {
                "op_state": om.OP_BASELINE,
                "scope_present": True,
                "baseline_present": True,
                "edit_round": 1,
            },
        )
        # 合法迁移（→ OP_PROFILE）应被应用
        assert coordinator._read_op_state(1)["op_state"] == om.OP_PROFILE  # noqa: SLF001
        assert not om.is_legal_op_transition(om.OP_BASELINE, om.CRITIC_GATE)
    finally:
        coordinator.close()


def test_substate_advance_writes_an_event(tmp_path):
    """子状态迁移经事件落盘，故可离线复算"当时为什么走这条边"。"""
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._advance_op_state(  # noqa: SLF001
            1,
            {
                "op_state": om.OP_BASELINE,
                "scope_present": True,
                "baseline_present": True,
                "edit_round": 1,
            },
        )
        events = coordinator.store.events(event_type="op_decision")
        assert events and events[-1]["payload"]["to"] == om.OP_PROFILE
        assert "op_inputs" in events[-1]["payload"]
    finally:
        coordinator.close()


# ------------------------------------------------- 重采预算的记账


def test_new_collect_args_reset_the_retry_budget(tmp_path):
    """新一份采集参数落地即重置重采计数——旧参数烧掉的预算不顶死新参数的。

    真机死法：拒字典形态的那版代码使 agent 重提期间重采计数照样自增（假成功
    行在 completed 里，机器按"采集失败"处理），新计划到手时预算已烧光，采集
    一次都没派出去整候选就被拒。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 1, "profile_retries": 2},
    )
    coordinator = coordinator_for(run_dir)
    try:
        coordinator._op_facts(1)  # noqa: SLF001
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["profile_retries"] == 0, "第一份签名须清零预算"
        assert state["collect_args_signature"]

        # 同一份参数反复冻结不重复清零：预算变动只认参数变动——同参数失败过
        # 两次，第三次也不会变好
        _write(run_dir / "state" / "op-r1.json", {**state, "profile_retries": 1})
        coordinator._op_facts(1)  # noqa: SLF001
        assert coordinator._read_op_state(1)["profile_retries"] == 1  # noqa: SLF001

        # 换一组参数：新一轮尝试，再清零
        _write(
            run_dir / "round-1" / "tuning" / OP / "plan.json",
            dict(PLAN_WITH_BENCH, msopprof_args=["--kernel-name", OP, "--output", "x"]),
        )
        coordinator._op_facts(1)  # noqa: SLF001
        assert coordinator._read_op_state(1)["profile_retries"] == 0  # noqa: SLF001
    finally:
        coordinator.close()


def test_entering_profile_from_another_state_resets_retries(tmp_path):
    """从别的子状态回到采集（新候选、Bound 被推翻）清零重采计数。

    RECOLLECT 自环不清零——它就是这个计数器在累加的那条边。新候选带着旧候选
    的欠账起步没有道理：那组失败对应的是另一份采集参数。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_BASELINE, "edit_round": 1, "profile_retries": 2},
    )
    coordinator = coordinator_for(run_dir)
    try:
        # OT-1/OT-2 全过 → BASELINE_READY 进采集：预算清零
        coordinator._advance_op_state(  # noqa: SLF001
            1,
            {
                "op_state": om.OP_BASELINE,
                "scope_present": True,
                "baseline_present": True,
                "edit_round": 1,
            },
        )
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.OP_PROFILE
        assert state["profile_retries"] == 0

        # RECOLLECT 自环：不清零，照常累加
        coordinator._advance_op_state(  # noqa: SLF001
            1,
            {
                "op_state": om.OP_PROFILE,
                "completed_kinds": ["op.msopprof"],
                "profile_retries": 0,
                "msopprof_present": False,
                "edit_round": 1,
            },
        )
        assert coordinator._read_op_state(1)["profile_retries"] == 1  # noqa: SLF001
    finally:
        coordinator.close()


def test_msopprof_gate_ignores_stale_success_rows_from_old_code(tmp_path):
    """假成功 + 复用的存量行（全部旧代码判的）不顶死新代码的重试门。

    真机上正是这四行把门关死的：count=4 对上限 2，重采预算怎么加都轮不到
    派发。修复后门只数当前代码分界点之后的成功。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)  # 摆在 OP_PROFILE：基线盘面必须在，否则被拨回 OP_BASELINE
    store = StateStore(run_dir, "tuner-demo")
    for seq in range(1, 5):
        task_id = f"r001-op.msopprof-{seq:04d}"
        store.insert_task(
            {
                "task_id": task_id,
                "kind": "op.msopprof",
                "phase": pm.OPERATOR_TUNING,
                "round_no": 1,
                "state": "queued",
                "idempotency_key": task_id,
            }
        )
        store.update_task(
            task_id, state="succeeded", finished_at="2020-01-01T00:00:00+00:00"
        )
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
            code_since="2099-01-01T00:00:00+00:00",
        )
        kinds = [task.kind for task in handlers.plan_tasks(context)]
        assert kinds == ["op.msopprof"], f"旧代码的成功行不顶新代码的门，实际：{kinds}"
    finally:
        coordinator.close()


# ------------------------------------------------- 显式收益目标进停止判据（#4）


def test_op_facts_carry_the_run_goal_into_the_stop_state(tmp_path):
    """run 级 target_gain_pct（--goal）经冻结进 op_iteration_state——停止准则
    的达标线随用户目标走，不再恒按噪声带（真机账 #4）。

    消费方是随包分发的 stop_condition_eval.py：goal_pct 非 None 时达标线取
    abs(goal_pct) 而非噪声带。缺省 --goal 5.0 与噪声带同值，数值上不动现状；
    显式改目标（如 20）时单轮 6% 的改善不再够线。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir, extra_params={"target_gain_pct": 20.0})
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_iteration_state"]["goal"]["goal_pct"] == 20.0
        # extra 折进冻结事实：重放与事件里看得到当时的目标线
        assert facts["op_stop_goal_pct"] == 20.0
    finally:
        coordinator.close()


def test_op_facts_leave_the_goal_unset_without_run_params(tmp_path):
    """run 级参数没带目标时维持现状：goal_pct 恒 None，脚本按噪声带判达标。"""
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_iteration_state"]["goal"]["goal_pct"] is None
    finally:
        coordinator.close()


def test_op_facts_do_not_forward_a_zero_goal(tmp_path):
    """目标为 0 不透传：0 是缺省门槛的形状，goal_reached 会在一轮微量改善上
    即停——噪声带就是防这个的（宁可漏传不可传 0）。"""
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir, extra_params={"target_gain_pct": 0.0})
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_iteration_state"]["goal"]["goal_pct"] is None
    finally:
        coordinator.close()


# ------------------------------------------------- 基线口径的失效与重测


def _baseline_done(run_dir: Path) -> None:
    """摆齐"基线已建"的盘面：口径对齐 ``PLAN_WITH_BENCH`` 的 scope + 一份读数。

    夹具的计划须带同一组口径键（用 ``PLAN_WITH_BENCH`` 作底）——scope 的口径与
    plan 不一致同样会被判过期拨回，家具就白摆了。
    """
    _write_scope(run_dir)
    _write(
        run_dir / "round-1" / "tuning" / OP / "baseline"
        / "baseline_event_20261021T010000Z.json",
        {"op": OP, "variant": "baseline", "kernel_avg_us": 42.5},
    )


def _write_scope(run_dir: Path, **caliber) -> None:
    """按基线执行器的落盘形态写一份与 plan 同口径的 scope。

    ``caliber`` 覆盖要变的那一项。口径四件套（命令、正则、JSON 字段、方向）必须
    与 plan 的缺省一致，否则测的不是"要测的那项变化"。
    """
    _write(
        run_dir / "round-1" / "tuning" / OP / "scope.json",
        {
            "op": OP,
            "benchmark_command": PLAN_WITH_BENCH["benchmark_command"],
            "timing_regex": PLAN_WITH_BENCH["timing_regex"],
            "timing_direction": "lower",
            **caliber,
        },
    )


def test_a_changed_caliber_reopens_the_baseline(tmp_path):
    """提案换了基准口径即拨回 OP_BASELINE 重测——旧基线是错的量尺。

    真机翻的车：基线冻的是 E2E 吞吐（越大越好），收益却按耗时判，符号整个颠倒，
    +8.1% 的噪声带被当成了收益空间。``done("op.baseline")`` 只知道"成功过"，
    不知道那份成功量的是什么口径；口径记录在 scope.json，拿它对 plan 即可。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 3, "profile_retries": 2},
    )
    # 提案换了口径：换一条基准命令
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, benchmark_command=["python", "bincount_bench.py"]),
    )

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.OP_BASELINE, "换口径须拨回重测基线"
        assert state["edit_round"] == 1 and state["profile_retries"] == 0
        assert facts["op_baseline_stale"] is True
        # 门槛显式落键（真机 115 round 1）：判定事件里此前猜不出 op 层用的门槛。
        # seed 的 resolved.json 配了 5.0——同源单点读得到，不再 0 兜底
        assert facts["op_gain_threshold_pct"] == 5.0
        assert facts["op_gain_threshold_missing"] is False
    finally:
        coordinator.close()


def test_a_flipped_direction_alone_reopens_the_baseline(tmp_path):
    """只换方向（命令与读法都不动）也算口径变化——符号口径就是口径。"""
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, timing_direction="higher"),
    )
    coordinator = coordinator_for(run_dir)
    try:
        assert coordinator._op_facts(1)["op_baseline_stale"] is True  # noqa: SLF001
        assert (
            coordinator._read_op_state(1)["op_state"] == om.OP_BASELINE  # noqa: SLF001
        )
    finally:
        coordinator.close()


def test_a_matching_caliber_leaves_the_machine_alone(tmp_path):
    """口径一致时不拨——重测基线是真跑一次基准命令，不能白烧。

    同时钉住缺省对齐：基线落盘时**永远写显式值**（缺省 lower），plan 没提方向
    等于提了 lower。若按字面比较（None != "lower"），新代码建的每个基线都会被
    判成永远过期——重测死循环。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    # 读数与 scope 成对落盘（基线执行器成功才写 scope）——只摆 scope 的盘面
    # 在残局拨回看来是"读数丢了"，测不到"口径一致"这一层
    _baseline_done(run_dir)  # timing_direction 显式 lower，plan 无此键
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 3, "profile_retries": 2},
    )
    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_baseline_stale"] is False
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.OP_PROFILE
        assert state["edit_round"] == 3  # 不重测就不动轮次
    finally:
        coordinator.close()


def test_reject_is_not_reopened_by_a_caliber_change(tmp_path):
    """REJECT 不翻案：那份"调不动"的结论与口径无关。"""
    run_dir = seed(tmp_path, op_state=om.REJECT, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir, benchmark_command=["python", "other.py"])
    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_baseline_stale"] is True  # 事实照记
        assert coordinator._read_op_state(1)["op_state"] == om.REJECT  # noqa: SLF001
    finally:
        coordinator.close()


def test_stale_scope_does_not_pass_the_baseline_gate():
    """OT-1 对脱节的 scope 不放行——否则拨回的同一 tick 又被旧产物迁走。

    ``_op_baseline`` 只看 ``scope_present`` 时，盘上的旧 scope 会让刚拨回的状态
    立刻 BASELINE_READY 进采集，重测基线永远轮不到。
    """
    common = {
        "op_state": om.OP_BASELINE,
        "scope_present": True,
        "baseline_present": True,
        "edit_round": 1,
    }
    assert om.decide_next_op_state({**common, "op_baseline_stale": True}) is None
    decision = om.decide_next_op_state(common)
    assert decision is not None and decision.target == om.OP_PROFILE


def test_a_stale_baseline_is_remeasured_even_after_a_success(tmp_path):
    """基线成功过也重测：``done()`` 记的是"派过且成功过"，量的是什么它不知道。

    规划器越过 done 门重派 op.baseline（新口径=新幂等键，不会被旧行复用）。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, benchmark_command=["python", "bincount_bench.py"]),
    )
    task_id = "r001-op.baseline-0001"
    store = StateStore(run_dir, "tuner-demo")
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "op.baseline",
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
        }
    )
    store.update_task(task_id, state="succeeded")
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_baseline_stale"] is True
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.baseline"]
        assert tasks[0].params["benchmark_command"] == ["python", "bincount_bench.py"]
    finally:
        coordinator.close()


def test_a_missing_scope_with_a_plan_reopens_the_baseline(tmp_path):
    """有提案口径而无 scope 同样判过期——半写清障后的恢复路径。

    真机 op.baseline-0056 半写（新口径 scope 先落、result_saver 失败）之后，恢复
    手术把那份 scope 归了档：plan 在而 scope 不在。此前的 ``scope is not None``
    守卫把这种状态当"无从比较"放过——stale 不置位，已进 OP_PROFILE 的机器拨
    不回来，带着旧口径的基线读数继续走（E2E 读数当 µs 比，对比出假收益）。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 3, "profile_retries": 2},
    )
    # 不写 scope：模拟归档后的盘面

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_baseline_stale"] is True, "无 scope 须判过期"
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.OP_BASELINE, "须拨回重测基线"
        assert state["edit_round"] == 1 and state["profile_retries"] == 0
    finally:
        coordinator.close()


def test_a_caliber_reset_leaves_an_audit_event(tmp_path):
    """口径拨回经事件落盘——迁移表里的边有 op_decision，这条外来失效边也该有名字。

    真机 f3ed33d 恢复时 OP_PROFILE→OP_BASELINE 静默发生（只改状态文件），审计
    只能靠对照 op-r1.json 的写入时间线倒推。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 3, "profile_retries": 2},
    )

    coordinator = coordinator_for(run_dir)
    try:
        coordinator._op_facts(1)  # noqa: SLF001
        events = coordinator.store.events(event_type="op_caliber_reset")
        assert events, "拨回必须留事件"
        assert events[-1]["payload"]["from"] == om.OP_PROFILE
        assert events[-1]["payload"]["to"] == om.OP_BASELINE
    finally:
        coordinator.close()


def test_a_baseline_result_taken_off_the_shelf_is_remeasured(tmp_path):
    """盘上没有基线读数时重派——量尺下架而口径记录还在的恢复路径。

    恢复手术把旧口径的基线结果归了档而 scope 留着（口径一致、stale 不置位）：
    ``done()`` 记得成功过，stale 只比 plan 与 scope、看不见读数文件——前两道门
    都放行，机器停在 OP_BASELINE 空等一个永远不会来的迁移，谁也不报错。第三道
    门据 ``op_baseline_result``（baseline/ 里最新结果文件的路径）补上这个盲区。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)  # 口径一致：stale 不置位
    _mark_baseline_succeeded(run_dir)
    # 不写 baseline/ 结果文件：模拟旧读数被归档

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_baseline_stale"] is False
        assert "op_baseline_result" not in inputs, "盘上无读数，此键应缺席"
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.baseline"]
    finally:
        coordinator.close()


def test_a_current_baseline_is_not_remeasured(tmp_path):
    """读数在、口径一致、成功过——三道门都关，不白烧一次基准命令。"""
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)
    _mark_baseline_succeeded(run_dir)

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_baseline_stale"] is False
        assert inputs["op_baseline_result"].endswith(
            "baseline_event_20261021T010000Z.json"
        )
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context) == []
    finally:
        coordinator.close()


def _mark_baseline_succeeded(run_dir: Path) -> None:
    """在账本里记一次成功的 op.baseline——``done()`` 只认这个。"""
    task_id = "r001-op.baseline-0001"
    store = StateStore(run_dir, "tuner-demo")
    store.insert_task(
        {
            "task_id": task_id,
            "kind": "op.baseline",
            "phase": pm.OPERATOR_TUNING,
            "round_no": 1,
            "state": "queued",
            "idempotency_key": task_id,
        }
    )
    store.update_task(task_id, state="succeeded")
    store.close()


def test_baseline_dispatch_carries_the_timing_direction(tmp_path):
    """方向随口径一起派给 op.baseline——scope 里冻的值由这一步带过去。"""
    run_dir = seed(tmp_path, plan=dict(PLAN_WITH_BENCH, timing_direction="higher"))
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        task = handlers.plan_tasks(context)[0]
        assert task.params["timing_direction"] == "higher"
    finally:
        coordinator.close()


def test_baseline_dispatch_takes_the_planned_soc_when_config_has_none(tmp_path):
    """配置没配 soc 时派发参数取 plan 落盘的值——双源的 plan 一侧真的通。

    真机 27B：提案带了 soc 而 plan 落库剥掉它，resolved 与 plan 双源皆空，
    op.baseline 拒收又调 agent 重提（再剥），三个 attempt 会话空转。配置侧
    优先一并在本测试钉住——提案只是配置缺时的兜底，不是另一票。
    """
    run_dir = seed(tmp_path, plan=dict(PLAN_WITH_BENCH, soc="a2"))
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context)[0].params["soc"] == "a2"
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={"soc": "a3"},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context)[0].params["soc"] == "a3"
    finally:
        coordinator.close()


def test_executed_commands_are_confined_to_this_run_cards(tmp_path):
    """会执行外部命令的动作都要带上本 run 的可见卡。

    **这一条关系到同机其他用户。** 此前三处执行外部命令都传 ``env=None``——继承父
    环境，于是一条贪婪抓卡的 benchmark 会撞到别人正在用的卡上。后果不是"命令失败"，
    是**别人的任务被挤掉**，而那不会出现在本 run 的任何日志里。

    卡号取自配置解析的 ``npu_devices``（产出方给的事实），不让提案复述。
    """
    run_dir = seed(
        tmp_path,
        plan={
            "msopprof_args": ["--kernel-name", OP],
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "accuracy_command": ["pytest", "-k", OP],
        },
    )
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        for sub_state in (om.OP_BASELINE, om.OP_PROFILE, om.OP_ACCURACY, om.OP_PERF):
            context = handlers.PlanContext(
                coordinator.store,
                phase=pm.OPERATOR_TUNING,
                round_no=1,
                inputs={**inputs, "op_state": sub_state},
                resolved={"npu_devices": "2,3", "vllm_ascend_root": "/work/va"},
                params=coordinator.params,
            )
            tasks = handlers.plan_tasks(context)
            assert tasks, f"{sub_state} 没派出任务"
            for task in tasks:
                assert task.params.get("npu_devices") == "2,3", (
                    f"{task.kind} 没带上本 run 的可见卡"
                )
    finally:
        coordinator.close()


def test_device_env_is_omitted_when_unknown(tmp_path):
    """卡号解析不出时不设该变量，而不是设成空串。

    设成空串在昇腾上的含义是"没有可见卡"，那会让命令直接失败——而"不知道卡号"
    与"没有卡"是两件事。
    """
    import os

    from msagent.tuner_orchestrator.executors import operator as op_exec

    assert op_exec._device_env({}) is None  # noqa: SLF001
    assert op_exec._device_env({"npu_devices": ""}) is None  # noqa: SLF001
    # **给卡号时返回的是完整环境表，不是只含该变量的增量。** 下游
    # ``subprocess.run(env=...)`` 的语义是整体替换——只回一个键的话，基准命令会在
    # 一个没有 PATH、没有 CANN 环境的空壳里跑。第一版就是这么写的，文档还写着
    # "追加"
    env = op_exec._device_env({"npu_devices": "2,3"})  # noqa: SLF001
    assert env is not None
    assert env[op_exec.NPU_VISIBLE_ENV] == "2,3"
    assert env.get("PATH") == os.environ.get("PATH"), "父环境的其余变量必须保留"
    assert len(env) > 1, "只含一个键的环境表等于把基准命令扔进空环境"


# ------------------------------------------------- import 路径交叉验证


def _probe_interpreter(tmp_path, answers: dict):
    """入：``tmp_path``、``answers`` 命令 → 输出。出：记录调用的假执行器。"""
    calls: list[list[str]] = []

    def fake_executor(command, *, cwd, env, timeout):
        calls.append(list(command))
        key = " ".join(command[:2])
        answer = answers.get(key, answers.get(tuple(command), (0, "", "")))
        return answer[0], answer[1], answer[2]

    return calls, fake_executor


def test_measure_blocks_when_import_resolves_elsewhere(tmp_path):
    """改动树与 import 解析处不一致时，测量必须拦下而不是照测。

    那种情形的表现是**性能毫无变化**，而"优化无效"是调优里的常态——不会被任何门禁
    觉得异常，会被 `stop_no_gain` 正常计数三轮后收手，全链路不报错而结论是错的。
    能抓它的只有交叉验证两个本该一致的来源。
    """
    import json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "vllm_ascend_root": "/work/vllm-ascend",
                "torch_npu_python": "/opt/torchnpu/bin/python",
            }
        ),
        encoding="utf-8",
    )
    deps = ExecutorDeps(run_dir=run_dir)
    calls, fake = _probe_interpreter(
        tmp_path,
        {
            "/opt/torchnpu/bin/python -c": (
                0,
                "/somewhere-else/vllm_ascend/__init__.py\n",
                "",
            )
        },
    )
    deps.scripts._executor = fake  # noqa: SLF001

    value, note = op_exec._measure(
        deps,
        {
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"(\d+)",
            "cwd": "/work/vllm-ascend",
        },
        log_path=run_dir / "bench.log",
    )
    assert value is None
    assert "不被 import 的那一份" in note
    # 探测解释器用的是配置解析的那份，且带着可见卡约束
    probe = [c for c in calls if c[0] == "/opt/torchnpu/bin/python"]
    assert probe, "应先用配置解析的解释器探 import 路径"


def test_measure_proceeds_when_import_matches_the_tree(tmp_path):
    """两边一致时不得拦——这个检查的职责只是拦"两份都对、各说各话"的情形。"""
    import json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "vllm_ascend_root": str(tmp_path / "repo"),
                "torch_npu_python": "/opt/torchnpu/bin/python",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "repo").mkdir()
    deps = ExecutorDeps(run_dir=run_dir)

    def fake_executor(command, *, cwd, env, timeout):
        if command[0] == "/opt/torchnpu/bin/python":
            return 0, f"{tmp_path / 'repo' / 'vllm_ascend' / '__init__.py'}\n", ""
        return 0, "kernel_avg_us=42.0\n", ""

    deps.scripts._executor = fake_executor  # noqa: SLF001

    value, note = op_exec._measure(
        deps,
        {
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": str(tmp_path / "repo"),
        },
        log_path=run_dir / "bench.log",
    )
    assert value == 42.0


def test_measure_proceeds_when_the_probe_cannot_answer(tmp_path):
    """探不出（解释器不在、模块导入不了）就放行：那条路的失败归基准命令自己报。

    本检查拦的是"两份都对、各说各话"——那才是没有任何一方会报错的情形。
    """
    import json

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps(
            {
                "vllm_ascend_root": "/work/vllm-ascend",
                "torch_npu_python": "/no-such/python",
            }
        ),
        encoding="utf-8",
    )
    deps = ExecutorDeps(run_dir=run_dir)

    def fake_executor(command, *, cwd, env, timeout):
        if command[0] == "/no-such/python":
            return 1, "", "解释器不在"
        return 0, "kernel_avg_us=7.5\n", ""

    deps.scripts._executor = fake_executor  # noqa: SLF001

    value, _ = op_exec._measure(
        deps,
        {
            "benchmark_command": ["python", "bench.py"],
            "timing_regex": r"kernel_avg_us=([0-9.]+)",
            "cwd": "/work/vllm-ascend",
        },
        log_path=run_dir / "bench.log",
    )
    assert value == 7.5


# ------------------------------------------------- plan 拒收的路由


def _refuse_the_plan(
    run_dir: Path, *, kind: str = "op.perf", error: str = "基准命令把可见卡钉在 4"
) -> None:
    """按协调器的键控方式落一条拒收事件：摘要取盘上 plan.json 的当前内容。"""
    import hashlib

    digest = hashlib.sha256(
        (run_dir / "round-1" / "tuning" / OP / "plan.json").read_bytes()
    ).hexdigest()
    store = StateStore(run_dir, "tuner-demo")
    store.append_event(
        "op_plan_refused",
        {"kind": kind, "error": error, "plan_sha256": digest},
        phase=pm.OPERATOR_TUNING,
        round_no=1,
    )
    store.close()


def test_a_refused_plan_stops_redispatching_perf(tmp_path):
    """plan 被执行器拒收时 OP_PERF 停派——重派只会重复同一个失败。

    真机形状：卡钉门拦下 op.perf，四连败熔断，每次 --unblock 再烧一次失败，
    而 agent 侧 denied: 0——执行器拒收走任务失败行，唯一的反馈通道
    （failed_proposals）又只收提案路由出来的任务。停派后混合通道把"派不出
    任务"当"在等一个判断"调起 agent，拒收原因经"在等什么"到它手上。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PERF, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)
    _refuse_the_plan(run_dir)

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_refusal"] and inputs["op_refusal"]["kind"] == "op.perf"
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert handlers.plan_tasks(context) == []
    finally:
        coordinator.close()


def test_a_reproposed_plan_clears_the_refusal(tmp_path):
    """拒收的解除只认"提案换了内容"——重提后照常派发。

    这里换的是非口径字段（不触发拨回），验证摘要键控而不是"永久拉黑"：
    同一份内容重提多少次都仍被拒（内容没变），换了内容即解除。
    """
    run_dir = seed(tmp_path, op_state=om.OP_PERF, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)
    _refuse_the_plan(run_dir)
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
    )

    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._freeze(pm.OPERATOR_TUNING, 1)  # noqa: SLF001
        assert inputs["op_refusal"] is None
        context = handlers.PlanContext(
            coordinator.store,
            phase=pm.OPERATOR_TUNING,
            round_no=1,
            inputs=inputs,
            resolved={},
            params=coordinator.params,
        )
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.perf"]
    finally:
        coordinator.close()


def test_the_recorder_gates_on_kind_and_error_class(tmp_path):
    """只有 plan 源类型的 contract 拒收才入账，且同一份 plan 只记一次。

    script 失败与确定性任务照走熔断门——拒收路由只管"提案内容不合法"这一类：
    命令跑了而世界说不（script）不是提案形状的毛病，重试与人工处置是对的。
    """
    from types import SimpleNamespace

    from msagent.tuner_orchestrator.executors.base import (
        ERROR_CONTRACT,
        ERROR_SCRIPT,
        failed,
    )

    run_dir = seed(tmp_path, op_state=om.OP_PERF, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        task = SimpleNamespace(kind="op.perf", params={"op": OP, "round_no": 1})
        coordinator._record_plan_refusal(  # noqa: SLF001
            1, task, failed("钉卡", ERROR_CONTRACT)
        )
        coordinator._record_plan_refusal(  # noqa: SLF001
            1, task, failed("钉卡", ERROR_CONTRACT)
        )
        coordinator._record_plan_refusal(  # noqa: SLF001
            1, task, failed("命令崩了", ERROR_SCRIPT)
        )
        coordinator._record_plan_refusal(
            1,
            SimpleNamespace(kind="op.bound_analyze", params={"op": OP}),
            failed("x", ERROR_CONTRACT),
        )  # noqa: SLF001
        events = coordinator.store.events(event_type="op_plan_refused")
        assert len(events) == 1, f"去重与类别门都要起作用，实际 {len(events)} 条"
        assert events[0]["payload"]["kind"] == "op.perf"
        assert "钉卡" in events[0]["payload"]["error"]
        assert events[0]["payload"]["plan_sha256"]
    finally:
        coordinator.close()


# ------------------------------------------------- 拨回对编辑现场的处置


class FakeGitScripts(FakeScripts):
    """按 git 子命令回放的假件——拨回的回退要过 classify/revert 全套 git 问询。

    回放成一棵主工作树（``--git-common-dir`` 与 ``--absolute-git-dir`` 同指
    ``<tree>/.git``）；``porcelain`` 控制 ``status`` 看到什么。非 git 命令走
    假件缺省（成功 + 一行可读耗时）。
    """

    def __init__(
        self,
        tree: Path,
        *,
        porcelain: str = "",
        apply_check_ok: bool = True,
        apply_ok: bool = True,
    ) -> None:
        super().__init__()
        self.tree = tree
        self.porcelain = porcelain
        # 轮间劣化回退走 ``git apply --reverse``：``--check`` 与正式应用各给一个
        # 失败开关，两者分开才测得出"--check 过而应用失败"的在途标记窗口
        self.apply_check_ok = apply_check_ok
        self.apply_ok = apply_ok
        self.git: list[str] = []

    def _executor(self, command, *, cwd, env, timeout):
        if command[:1] == ["git"]:
            args = command[3:]  # git -C <tree> 之后
            self.git.append(" ".join(args))
            if "--is-inside-work-tree" in args:
                return 0, "true\n", ""
            if "--show-toplevel" in args:
                return 0, f"{self.tree}\n", ""
            if "rev-parse" in args:
                return 0, f"{self.tree}/.git\n", ""
            if "status" in args:
                return 0, self.porcelain, ""
            if args[:1] == ["apply"]:
                if "--check" in args:
                    return (
                        (0, "", "")
                        if self.apply_check_ok
                        else (1, "", "error: 反向应用校验未过\n")
                    )
                return (0, "", "") if self.apply_ok else (1, "", "error: 应用失败\n")
            return 0, "", ""
        return 0, "kernel_avg_us=42.5\n", ""


def test_a_caliber_reset_reverts_the_edit_and_archives_rounds(tmp_path):
    """拨回先回退编辑现场再归档旧轮次——两颗都会把新基线判成假 no-gain 的雷。

    ①树=M 时重测基线量的是 edited vs edited，delta≈0（真机 a15 的教训，当时靠
    人工手术回退）；②旧 rounds/1/patch.diff 会在 CANDIDATE_EDIT 被不等新提案
    直接消费，而树已回退、patch 实际未应用。回退按 op.edit 落盘的记录来：
    已跟踪改动过 checkout，新建文件按名单逐个删。
    """
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()
    (tree / "untracked_helper.py").write_text("x = 1\n", encoding="utf-8")

    run_dir = seed(
        tmp_path, op_state=om.OP_ACCURACY, plan=PLAN_WITH_BENCH, edit_round=1
    )
    _baseline_done(run_dir)
    rounds = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    rounds.mkdir(parents=True)
    (rounds / "patch.diff").write_text("diff --git a/x.py b/x.py\n", encoding="utf-8")
    _write(
        rounds / "edit.json",
        {"tree": str(tree), "untracked_not_in_diff": ["untracked_helper.py"]},
    )
    # 提案换了口径（换基准命令）触发拨回
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, benchmark_command=["python", "micro.py"]),
    )

    scripts = FakeGitScripts(tree)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        coordinator._op_facts(1)  # noqa: SLF001
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.OP_BASELINE
        assert state["edit_round"] == 1
        # 旧轮次整体归档：rounds/ 不在，patch_present 随之归零
        assert not (run_dir / "round-1" / "tuning" / OP / "rounds").is_dir()
        archived = list((run_dir / "round-1" / "tuning" / OP).glob("rounds-*"))
        assert archived and (archived[0] / "1" / "patch.diff").is_file()
        # 回退真的动了树：checkout 已跟踪改动，按名单删了新建文件
        assert "checkout -- ." in scripts.git
        assert not (tree / "untracked_helper.py").exists()
        events = coordinator.store.events(event_type="op_caliber_reset")
        assert events[-1]["payload"]["edit_reverted"].startswith("已按记录回退")
        assert events[-1]["payload"]["rounds_archived"]
    finally:
        coordinator.close()


def test_a_reset_without_a_pending_edit_touches_nothing(tmp_path):
    """无挂起编辑的拨回只动状态——不碰 git、不造归档目录、事件里不带现场键。"""
    run_dir = seed(tmp_path, op_state=om.OP_PROFILE, plan=PLAN_WITH_BENCH)
    _write_scope(run_dir)
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": om.OP_PROFILE, "edit_round": 1, "profile_retries": 0},
    )
    # 只换方向也算口径变化
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        dict(PLAN_WITH_BENCH, timing_direction="higher"),
    )

    coordinator = coordinator_for(run_dir)
    try:
        coordinator._op_facts(1)  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.OP_BASELINE  # noqa: SLF001
        events = coordinator.store.events(event_type="op_caliber_reset")
        assert events, "拨回必须留事件"
        assert "edit_reverted" not in events[-1]["payload"]
        assert "rounds_archived" not in events[-1]["payload"]
    finally:
        coordinator.close()


def test_a_reject_decision_reverts_the_candidate_edit(tmp_path):
    """REJECT 弃候选前先把编辑现场收拾干净（真机 #28d 同源）。

    stop verdict 的 rollback_and_stop 只改子状态走向，此前**没人执行"rollback"**：
    REJECT 转次候选后树还挂着本候选的改动，下一个候选的基线量的是脏树，会被
    "基线必须量干净实现"的门拦死在原地。多轮累积时回退要聚合各轮的新建名单——
    只拿最后一轮的名单会漏掉早前轮次建的新文件。
    """
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()
    (tree / "helper_r1.py").write_text("x = 1\n", encoding="utf-8")
    (tree / "helper_r2.py").write_text("y = 2\n", encoding="utf-8")
    (tree / "bystander.py").write_text("别人的东西\n", encoding="utf-8")

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    # 第二轮读数劣化（42.5 → 45.0：delta +5.9%、speedup -5.9%）→ OT-7 不过
    _write(
        run_dir / "round-1" / "tuning" / OP / "rounds" / "2"
        / "round2_event_20261021T030000Z.json",
        {"op": OP, "variant": "round2", "kernel_avg_us": 45.0},
    )
    for index, helper in ((1, "helper_r1.py"), (2, "helper_r2.py")):
        rounds_dir = run_dir / "round-1" / "tuning" / OP / "rounds" / str(index)
        _write(rounds_dir / "patch.diff", "diff --git a/x.py b/x.py\n")
        _write(
            rounds_dir / "edit.json",
            {"tree": str(tree), "untracked_not_in_diff": [helper]},
        )

    scripts = FakeGitScripts(tree)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "rollback_and_stop",
                "reason": "连续多轮无稳定收益",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        fresh = coordinator._op_facts(1)  # noqa: SLF001
        assert fresh["stop_action"] == "rollback_and_stop"

        coordinator._advance_op_state(1, fresh)  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.REJECT  # noqa: SLF001
        # 两轮新建的文件都按名单删了（聚合），别人的东西一根毫毛没动
        assert not (tree / "helper_r1.py").exists()
        assert not (tree / "helper_r2.py").exists()
        assert (tree / "bystander.py").exists()
        assert "checkout -- ." in scripts.git
        events = coordinator.store.events(event_type="op_decision")
        assert events[-1]["payload"]["to"] == om.REJECT
        assert events[-1]["payload"]["edit_reverted"].startswith("已按记录回退")
    finally:
        coordinator.close()


def test_a_reject_without_a_pending_edit_records_no_revert(tmp_path):
    """无挂起编辑的 REJECT（如采集就失败）不留回退键——事件如实反映"没动树"。"""
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)
    # 唯一读数在噪声带内（42.5 → 44.0：+3.5%）→ OT-7 不过、且无任何 patch
    #（不走 _review_ready：那会摆上可归属实测集，本用例要的恰是无挂起编辑）
    _write(
        run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
        / "round1_event_20261021T030000Z.json",
        {"op": OP, "variant": "round1", "kernel_avg_us": 44.0},
    )
    coordinator = coordinator_for(run_dir)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "rollback_and_stop",
                "reason": "无稳定收益",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 1,
            },
        )
        coordinator._advance_op_state(1, coordinator._op_facts(1))  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.REJECT  # noqa: SLF001
        events = coordinator.store.events(event_type="op_decision")
        assert events[-1]["payload"]["to"] == om.REJECT
        assert "edit_reverted" not in events[-1]["payload"]
    finally:
        coordinator.close()


def _degrading_round(run_dir: Path, tree: Path, *, after_us: float) -> None:
    """摆一个带指纹章的第 2 轮实测（含 patch 与新建名单）——劣化判定读的就是它。"""
    round2 = run_dir / "round-1" / "tuning" / OP / "rounds" / "2"
    round2.mkdir(parents=True)
    (round2 / "patch.diff").write_text("diff --git a/y.py b/y.py\n", encoding="utf-8")
    _write(
        round2 / "edit.json",
        {"variable": "v2", "tree": str(tree), "untracked_not_in_diff": ["helper_r2.py"]},
    )
    stamp = om.round_edit_fingerprint(round2)
    _write(
        round2 / "round2_event_20261021T030000Z.json",
        {"op": OP, "variant": "round2", "kernel_avg_us": after_us},
    )
    _write(round2 / "perf.json", {"measured": True, "measured_diff_sha256": stamp})


def test_a_continue_reverts_only_the_degraded_round(tmp_path):
    """劣化轮在继续迭代前被**单轮**回退——早前轮的有意叠加不动（0e56bd9 记账②）。

    continue 此前只递增轮次计数，劣化改动留在树上跟着进下一轮：新改动的 diff
    叠着旧的，测出来的变化分不清是谁的贡献，单变量归因就此失守。机器现在在
    迁移点上反向应用该轮 patch——与 REJECT 的整树洗分工：那边弃候选现场全废，
    这边迭代继续，正收益轮（第 1 轮 30.1µs）叠加逼近门是提案方的正当策略。
    """
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()
    (tree / "helper_r1.py").write_text("x = 1\n", encoding="utf-8")
    (tree / "helper_r2.py").write_text("y = 2\n", encoding="utf-8")
    (tree / "bystander.py").write_text("别人的东西\n", encoding="utf-8")

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    # 第 1 轮补上落树记录（_review_ready 摆的是无 tree 形状）——它是叠加轮，回退
    # 绝不能碰它
    _write(
        run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "edit.json",
        {"variable": "v1", "tree": str(tree), "untracked_not_in_diff": ["helper_r1.py"]},
    )
    # 第 2 轮劣化（42.5 → 45.0：speedup -5.882%、出 5% 噪声带）
    _degrading_round(run_dir, tree, after_us=45.0)

    scripts = FakeGitScripts(tree)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "continue",
                "reason": "未达停止准则",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        fresh = coordinator._op_facts(1)  # noqa: SLF001
        assert fresh["stop_action"] == "continue"

        coordinator._advance_op_state(1, fresh)  # noqa: SLF001
        state = coordinator._read_op_state(1)  # noqa: SLF001
        assert state["op_state"] == om.CANDIDATE_EDIT
        assert state["edit_round"] == 3
        # 单轮回退的形状：反向应用；整树洗的 checkout 一步都没跑
        assert any(cmd.startswith("apply --reverse ") for cmd in scripts.git)
        assert not any("checkout" in cmd for cmd in scripts.git)
        # 第 2 轮新建文件按名单删了；第 1 轮的叠加与别人的东西原封不动
        assert not (tree / "helper_r2.py").exists()
        assert (tree / "helper_r1.py").exists()
        assert (tree / "bystander.py").exists()
        events = coordinator.store.events(event_type="op_decision")
        payload = events[-1]["payload"]
        assert payload["to"] == om.CANDIDATE_EDIT
        assert "第 2 轮" in payload["degraded_revert"]
        assert "-5.882" in payload["degraded_revert"]
        assert "已回退该轮改动" in payload["degraded_revert"]
        # 与 REJECT 的键分开：弃候选洗整树与继续迭代撤单轮是两种处置
        assert "edit_reverted" not in payload
    finally:
        coordinator.close()


def test_a_continue_keeps_an_improving_round(tmp_path):
    """正收益轮不撤——叠加逼近门是提案方的决策空间，机器不替它做掉。"""
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()
    (tree / "helper_r2.py").write_text("y = 2\n", encoding="utf-8")

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    # 第 2 轮继续改善（42.5 → 30.0：speedup +29.4%）
    _degrading_round(run_dir, tree, after_us=30.0)

    scripts = FakeGitScripts(tree)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "continue",
                "reason": "未达停止准则",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        coordinator._advance_op_state(1, coordinator._op_facts(1))  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.CANDIDATE_EDIT  # noqa: SLF001
        assert not any("apply" in cmd or "checkout" in cmd for cmd in scripts.git)
        assert (tree / "helper_r2.py").exists()
        events = coordinator.store.events(event_type="op_decision")
        assert "degraded_revert" not in events[-1]["payload"]
    finally:
        coordinator.close()


def test_a_continue_keeps_a_noise_band_round(tmp_path):
    """带内微小劣化不撤——无可归因效应，撤与不撤测不出差别，白扰一次树。"""
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    # 第 2 轮劣化但出不了噪声带（42.5 → 44.0：speedup -3.5%、|delta| < 5%）
    _degrading_round(run_dir, tree, after_us=44.0)

    scripts = FakeGitScripts(tree)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "continue",
                "reason": "未达停止准则",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        coordinator._advance_op_state(1, coordinator._op_facts(1))  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.CANDIDATE_EDIT  # noqa: SLF001
        assert not any("apply" in cmd for cmd in scripts.git)
        events = coordinator.store.events(event_type="op_decision")
        assert "degraded_revert" not in events[-1]["payload"]
    finally:
        coordinator.close()


def test_a_failed_degraded_revert_records_and_continues(tmp_path):
    """回退未成不拦迁移——挡住只会把"一轮劣化"升级成"一轮卡死"；如实记事件，
    基线脏树门兜底（那边的措辞会指向该处置的正是这份残留）。"""
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    _degrading_round(run_dir, tree, after_us=45.0)

    scripts = FakeGitScripts(tree, apply_check_ok=False)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "continue",
                "reason": "未达停止准则",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        coordinator._advance_op_state(1, coordinator._op_facts(1))  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.CANDIDATE_EDIT  # noqa: SLF001
        events = coordinator.store.events(event_type="op_decision")
        note = events[-1]["payload"]["degraded_revert"]
        assert "回退未成" in note
        assert "校验未过" in note
        # --check 就没过：树一步没动，在途标记也不该在
        assert not (run_dir / "state" / "patch_apply.inprogress").exists()
    finally:
        coordinator.close()


def test_a_failed_reverse_apply_keeps_the_inflight_marker(tmp_path):
    """``--check`` 过而正式应用失败的窗口：在途标记保留——反向的半应用与正向的
    半应用是同一种"代码态未知"，拦截逻辑不分方向。"""
    tree = tmp_path / "vllm-ascend"
    tree.mkdir()

    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)
    _degrading_round(run_dir, tree, after_us=45.0)

    scripts = FakeGitScripts(tree, apply_ok=False)
    coordinator = coordinator_for(run_dir, scripts=scripts)
    try:
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        _write(
            run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
            {
                "action": "continue",
                "reason": "未达停止准则",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 2,
            },
        )
        coordinator._advance_op_state(1, coordinator._op_facts(1))  # noqa: SLF001
        assert coordinator._read_op_state(1)["op_state"] == om.CANDIDATE_EDIT  # noqa: SLF001
        events = coordinator.store.events(event_type="op_decision")
        note = events[-1]["payload"]["degraded_revert"]
        assert "回退未成" in note
        assert "在途标记保留" in note
        assert (run_dir / "state" / "patch_apply.inprogress").exists()
    finally:
        coordinator.close()


# ------------------------------------------------- 完成记录的纪元键控
#
# b24d4d3 真机卡死的根因：完成记录（任务表 succeeded 行）与产物脱钩。口径拨回
# 把旧 rounds/ 归档后，op.accuracy 的成功记录还在、产物已挪走，派发门只看记录
# → 机器停在 OP_ACCURACY 既不派也不走。转移门按产物判（accuracy_pass），派发门
# 按记录判——两扇门两把钥匙，本节让它们同源。


def test_an_accuracy_record_without_its_artifact_does_not_hold_the_gate(tmp_path):
    """产物随 rounds/ 归档后，旧 op.accuracy 成功记录不再顶门——重派。"""
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
    )
    _baseline_done(run_dir)
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.accuracy", {"op": OP, "edit_round": 1})
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.accuracy"]

        # 产物落回当前轮目录（可归属集，真机 #1：patch+edit 定指纹、实测带同章）：
        # 记录与产物重新对上，门关上
        round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
        round1.mkdir(parents=True, exist_ok=True)
        (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
        _write(round1 / "edit.json", {"variable": "v1"})
        _write(
            round1 / "accuracy.json",
            {
                "op": OP,
                "pass": True,
                "measured_diff_sha256": om.round_edit_fingerprint(round1),
            },
        )
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == []
    finally:
        coordinator.close()


def test_a_perf_record_without_its_artifact_does_not_hold_the_gate(tmp_path):
    """op.perf 同款产物背书——本次 run 它只有失败记录没踩到，重入必踩。"""
    run_dir = seed(tmp_path, op_state=om.OP_PERF, plan=PLAN_WITH_BENCH)
    _baseline_done(run_dir)
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.perf", {"op": OP, "edit_round": 1})
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.perf"]

        # 同款可归属集（真机 #1）：无章的 perf 不背书——章由 patch+edit 算
        round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
        round1.mkdir(parents=True, exist_ok=True)
        (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
        _write(round1 / "edit.json", {"variable": "v1"})
        _write(
            round1 / "perf.json",
            {
                "op": OP,
                "speedup_pct": 12.5,
                "measured_diff_sha256": om.round_edit_fingerprint(round1),
            },
        )
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == []
    finally:
        coordinator.close()


def test_a_stale_stamp_reopens_the_measurement_gate(tmp_path):
    """同轮再次落盘编辑后，旧实测的章对不上——记录与产物都在也不顶门，重派。

    真机 #1（r22 round 2）：实测发生在 a26、冻结时盘上是 a29，旧代码把 a26 的
    数安在 a29 头上。指纹对账后这种盘面不再算"测过了"——重派实测自愈，新读数
    盖上新章才把门关上。与上一节的"产物不在"同走键缺席分支，但盘面不同：
    产物在、记录在、章失配。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(PLAN_WITH_BENCH, accuracy_command=["pytest", "-k", OP]),
    )
    _baseline_done(run_dir)
    round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    round1.mkdir(parents=True, exist_ok=True)
    (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(round1 / "edit.json", {"variable": "v1"})
    stamp = om.round_edit_fingerprint(round1)
    _write(
        round1 / "accuracy.json",
        {"pass": True, "exit_code": 0, "measured_diff_sha256": stamp},
    )
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.accuracy", {"op": OP, "edit_round": 1})
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        # 记录与产物都在、章也对：门关着
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == []

        # 同轮再次落盘另一份编辑：章失配，门重开——错配的精度结论不顶门
        (round1 / "patch.diff").write_text("diff --git a/y b/y\n", encoding="utf-8")
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.accuracy"]
    finally:
        coordinator.close()


def test_a_suite_error_record_does_not_hold_the_gate_and_redispatches(tmp_path):
    """撞声明码的在盘旧记录判无效——不顶门、照派 op.accuracy（#50）。

    真机 1.95 r27 的解锁弧：旧口径把套件自爆（exit 3）记成
    ``accuracy_pass=false`` 的业务结论，ACCURACY_FAIL_RETRY 烧掉一轮
    edit_round、逼换机制，而九用例零跑成、机制从未被测过。plan 补声明
    ``accuracy_suite_error_codes=[3]`` 后，同一份在盘记录按「测量无效」
    处理——不落 ``accuracy_pass``（子状态机不动，不烧轮次）、派发门走
    「未测到」分支自动重派；修好 harness 后 resume，重派的有效测量覆盖
    本件。**旧件不删不改名**：无效那次的痕留在任务表与事件流里，
    ``accuracy_suite_error`` 标进冻结事实随 op_decision 事件落盘——离线
    复算时才分得清「盘上有记录却不顶门」是指纹错配还是无效测量，两种
    缺口的处置完全不同。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(
            PLAN_WITH_BENCH,
            accuracy_command=["python", "accuracy_apply_penalties.py"],
            accuracy_suite_error_codes=[3],
        ),
    )
    _baseline_done(run_dir)
    round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    round1.mkdir(parents=True, exist_ok=True)
    (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(round1 / "edit.json", {"variable": "v1"})
    _write(
        round1 / "accuracy.json",
        {
            "pass": False,
            "exit_code": 3,
            "measured_diff_sha256": om.round_edit_fingerprint(round1),
        },
    )
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.accuracy", {"op": OP, "edit_round": 1})
    store.close()

    # 冻结事实：无效测量不落 accuracy_pass，落 suite_error 标记
    inputs = om.freeze_op_inputs(
        run_dir / "round-1" / "tuning" / OP,
        op_state=om.OP_ACCURACY,
        edit_round=1,
    )
    assert "accuracy_pass" not in inputs
    assert inputs["accuracy_suite_error"] is True
    # 子状态机不动——不是「未通过」，是「没有可判的东西」
    assert om.decide_next_op_state(inputs) is None

    coordinator = coordinator_for(run_dir)
    try:
        # 记录在、产物在、章也对——仍按「未测到」重派，不短路
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.accuracy"]
        # 重派的任务仍带声明码：harness 未修好时再爆，执行器还能认出来
        assert tasks[0].params["accuracy_suite_error_codes"] == [3]
    finally:
        coordinator.close()


def test_config_declared_codes_cover_a_plan_that_predates_the_declaration(tmp_path):
    """plan 未声明、config 声明——在盘旧记录照样判无效（r28 首发必烧的回退层）。

    r28 实锤：装新版本后 resume，首 tick 的判定就消费在盘旧记录，而 plan 还
    没有任何机会声明——CANDIDATE_EDIT 态机器不向 plan 要提案，agent 只能在
    烧轮之后才被调起，「先重提 plan 再判旧件」的恢复弧在机器次序上不可执行。
    config（resolved.json 的 tuning 段）在 run setup 时就落盘，装机后第一
    tick 即生效——mid-run 恢复的声明通道由此走配置不走提案。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(
            PLAN_WITH_BENCH,
            accuracy_command=["python", "accuracy_apply_penalties.py"],
        ),
    )
    _write(
        run_dir / "baseline" / "resolved.json",
        {"tuning": {"op_gain_threshold_pct": 5.0, "accuracy_suite_error_codes": [3]}},
    )
    _baseline_done(run_dir)
    round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    round1.mkdir(parents=True, exist_ok=True)
    (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(round1 / "edit.json", {"variable": "v1"})
    _write(
        round1 / "accuracy.json",
        {
            "pass": False,
            "exit_code": 3,
            "measured_diff_sha256": om.round_edit_fingerprint(round1),
        },
    )
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.accuracy", {"op": OP, "edit_round": 1})
    store.close()

    inputs = om.freeze_op_inputs(
        run_dir / "round-1" / "tuning" / OP,
        op_state=om.OP_ACCURACY,
        edit_round=1,
    )
    assert "accuracy_pass" not in inputs
    assert inputs["accuracy_suite_error"] is True

    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["op.accuracy"]
        # 重派传参与冻结判定同源：config 的 [3] 一路带到执行器
        assert tasks[0].params["accuracy_suite_error_codes"] == [3]
    finally:
        coordinator.close()


def test_plan_codes_override_the_config_fallback(tmp_path):
    """plan 声明整体优先于 config 回退——套件源码语义由读过它的 agent 按算子定。

    换套件即换语义：config 的口径是装机时的人类快照，本算子真用哪套码以 plan
    为准。既不是并集也不是 config 盖 plan——plan 声明 [4] 而 config 给 [3]
    时，exit 4 判无效、exit 3 维持业务判据收账，重派传参带 [4] 不带 [3]。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_ACCURACY,
        plan=dict(
            PLAN_WITH_BENCH,
            accuracy_command=["python", "accuracy_apply_penalties.py"],
            accuracy_suite_error_codes=[4],
        ),
    )
    _write(
        run_dir / "baseline" / "resolved.json",
        {"tuning": {"op_gain_threshold_pct": 5.0, "accuracy_suite_error_codes": [3]}},
    )
    _baseline_done(run_dir)
    round1 = run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    round1.mkdir(parents=True, exist_ok=True)
    (round1 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    _write(round1 / "edit.json", {"variable": "v1"})
    _write(
        round1 / "accuracy.json",
        {
            "pass": False,
            "exit_code": 4,
            "measured_diff_sha256": om.round_edit_fingerprint(round1),
        },
    )
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.accuracy", {"op": OP, "edit_round": 1})
    store.close()

    inputs = om.freeze_op_inputs(
        run_dir / "round-1" / "tuning" / OP,
        op_state=om.OP_ACCURACY,
        edit_round=1,
    )
    # exit 4 只在 plan 的 [4] 里：config 若参与（并集或覆盖），判据就不是这组
    assert "accuracy_pass" not in inputs
    assert inputs["accuracy_suite_error"] is True

    coordinator = coordinator_for(run_dir)
    try:
        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["op.accuracy"]
        assert tasks[0].params["accuracy_suite_error_codes"] == [4]
    finally:
        coordinator.close()


def test_the_delta_report_is_rekeyed_when_the_measured_result_changes(tmp_path):
    """复测换了结果文件（翻轮或同轮重测），旧对比报告记录对不上即重出。

    多轮编辑是 MAX_EDIT_ROUNDS=8 的主路径：第二轮起若旧记录仍顶门，机器会拿
    第一轮的 comparison 判第二轮的收益。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    store = StateStore(run_dir, "tuner-demo")
    # 旧记录量的是另一份 after_result（旧轮次的结果文件）
    _seed_succeeded(
        store,
        "op.delta_report",
        {
            "baseline_result": "round-1/tuning/demo_op/baseline/baseline_event_old.json",
            "after_result": "round-1/tuning/demo_op/rounds/1/round1_event_old.json",
        },
    )
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.delta_report"]
        # 且这次派的是当前盘面上的那两份 result，不是旧记录里的
        assert tasks[0].params["after_result"] == context.inputs["op_after_result"]
        assert tasks[0].params["baseline_result"] == context.inputs["op_baseline_result"]
    finally:
        coordinator.close()


def test_the_stop_verdict_only_counts_for_the_state_it_judged(tmp_path):
    """stop_verdict 按迭代状态摘要对账：换轮/重测后旧 verdict 视同不存在。

    转移门读 ``stop_action``——不键控的话，多轮循环里机器会在再入的 OP_REVIEW
    上拿着上一轮的结论直接走人，重判根本不会发生。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        # 转移门消费的是 _op_facts 的未过滤事实（_freeze 按白名单裁剪）
        inputs = coordinator._op_facts(1)  # noqa: SLF001
        verdict_path = run_dir / "round-1" / "tuning" / OP / "stop_verdict.json"

        # 无键的旧文件：对不上账，视同不存在（重跑一次脚本的代价远小于拿旧结论）
        _write(verdict_path, {"action": "continue", "reason": "带内"})
        assert coordinator._op_facts(1)["stop_verdict_present"] is False  # noqa: SLF001

        # 盖上当前状态的摘要：verdict 生效
        _write(
            verdict_path,
            {
                "action": "continue",
                "reason": "带内",
                "state_sha256": om.state_digest(inputs["op_iteration_state"]),
                "edit_round": 1,
            },
        )
        fresh = coordinator._op_facts(1)  # noqa: SLF001
        assert fresh["stop_verdict_present"] is True
        assert fresh["stop_action"] == "continue"

        # 同轮重测换了结果文件：迭代状态变了，旧 verdict 不再顶门
        _write(
            run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
            / "round1_event_20261021T030000Z.json",
            {"op": OP, "variant": "round1", "kernel_avg_us": 28.7},
        )
        assert coordinator._op_facts(1)["stop_verdict_present"] is False  # noqa: SLF001
    finally:
        coordinator.close()


def test_the_critic_verdict_only_counts_for_its_edit_round(tmp_path):
    """critic 结论属于某一轮：翻轮后旧 verdict 不顶 OT-8，重审。"""
    run_dir = seed(tmp_path, op_state=om.CRITIC_GATE, plan=PLAN_WITH_BENCH, edit_round=2)
    _baseline_done(run_dir)
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.critic", {"op": OP, "edit_round": 1})
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.critic"]
        # 派出的任务带上当前轮次——执行器落盘盖章用
        assert tasks[0].params["edit_round"] == 2

        # 审查记录属于当前轮、且 verdict 文件可读：门关上
        _seed_succeeded(coordinator.store, "op.critic", {"op": OP, "edit_round": 2})
        _write(
            run_dir / "round-1" / "tuning" / OP / "critic.json",
            {"verdict": "approve", "rationale": "ok", "edit_round": 2},
        )
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == []
    finally:
        coordinator.close()


def test_a_stale_stop_verdict_replans_the_stop_evaluation(tmp_path):
    """第二轮编辑再入 OP_REVIEW：第一轮的 stop_eval 记录不再顶派发门。

    多轮编辑同住一个 round_no——``done`` 只知道"本阶段本轮成功过"，不知道判的
    是哪一份状态。转移门按状态摘要对账（翻轮后旧 verdict 视同不存在，等重判），
    派发门若只认记录就永远不派重判：两门各等各的，机器死锁在 OP_REVIEW。多轮
    编辑是 MAX_EDIT_ROUNDS=8 的主路径，这是第二轮起必踩的死锁。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH, edit_round=2)
    _review_ready(run_dir)  # 第一轮读数
    # edit_round=2 记的是已完成的第二轮编辑——patch 在。它的读数尚未落地不是
    # 真机形态（读数与 OP_REVIEW 入口同时落：OP_PERF 的转移以量测过为前提），
    # 故第一份摘要直接按 iteration_state 算、不经协调器——残局拨回会把
    # "读数不在的 OP_REVIEW"当残局拨走，而这个块只是要盖旧章
    rounds2 = run_dir / "round-1" / "tuning" / OP / "rounds" / "2"
    rounds2.mkdir(parents=True)
    (rounds2 / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
    old_state = om.iteration_state(
        run_dir / "round-1" / "tuning" / OP, edit_round=2, goal_pct=None
    )
    _write(
        run_dir / "round-1" / "tuning" / OP / "stop_verdict.json",
        {
            "action": "continue",
            "reason": "带内",
            "state_sha256": om.state_digest(old_state),
            "edit_round": 1,
        },
    )

    # 第二轮读数落地——读数与 perf 章同落（真机 #1 起，OP_PERF 的转移以量测
    # 过为前提，无章读数不进迭代状态）——迭代状态变了，旧 verdict 对不上账
    _write(
        run_dir / "round-1" / "tuning" / OP / "rounds" / "2"
        / "round2_event_20261021T030000Z.json",
        {"op": OP, "variant": "round2", "kernel_avg_us": 28.7},
    )
    _write(
        run_dir / "round-1" / "tuning" / OP / "rounds" / "2" / "perf.json",
        {
            "measured": True,
            "measured_diff_sha256": om.round_edit_fingerprint(rounds2),
        },
    )
    coordinator = coordinator_for(run_dir)
    try:
        # 对比报告已按当前两份 result 入账（delta 键控放行），第一轮的 stop_eval
        # 记录也在——但 verdict 纪元已失效，重判必须派得出去
        context = _planning_context(coordinator)
        _seed_succeeded(
            coordinator.store,
            "op.delta_report",
            {
                "op": OP,
                "baseline_result": context.inputs["op_baseline_result"],
                "after_result": context.inputs["op_after_result"],
            },
        )
        _seed_succeeded(
            coordinator.store, "op.stop_eval", {"op": OP, "edit_round": 1, "state": {}}
        )
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [task.kind for task in tasks] == ["op.stop_eval"]
        # 派出的任务带上当前迭代状态——执行器据此落盘盖新章
        assert tasks[0].params["state"] == context.inputs["op_iteration_state"]
    finally:
        coordinator.close()


def test_a_corrupted_stop_verdict_replans_the_stop_evaluation(tmp_path):
    """stop_verdict.json 写坏（进程被杀落半截文件）：记录在也要重判。

    记录只知道"做过"，不知道 verdict 还读不读得出来——只认记录的话，转移门
    （``stop_verdict_present`` 对不上账，等重判）与派发门（记录顶门，不派）各等
    各的，死锁。产物背书与 op.accuracy/op.perf 的门同款。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        context = _planning_context(coordinator)
        _seed_succeeded(
            coordinator.store,
            "op.delta_report",
            {
                "op": OP,
                "baseline_result": context.inputs["op_baseline_result"],
                "after_result": context.inputs["op_after_result"],
            },
        )
        _seed_succeeded(
            coordinator.store, "op.stop_eval", {"op": OP, "edit_round": 1, "state": {}}
        )
        # 半截 JSON：读不出来，视同没判过
        (run_dir / "round-1" / "tuning" / OP / "stop_verdict.json").write_text(
            '{"action": "contin', encoding="utf-8"
        )
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.stop_eval"]
    finally:
        coordinator.close()


def test_a_critic_record_without_its_artifact_does_not_hold_the_gate(tmp_path):
    """critic.json 损坏：审查记录在也要重审——记录与产物脱钩的死锁。

    ``done_with`` 键控住了翻轮（记录的 edit_round 对不上即重审），但键控在任务
    表上，不知道 verdict 文件是否还读得出来。转移门读 ``critic_present`` 等重审，
    派发门只认记录不派——死锁在 CRITIC_GATE。与 op.perf 的产物背书门同款。
    """
    run_dir = seed(tmp_path, op_state=om.CRITIC_GATE, plan=PLAN_WITH_BENCH, edit_round=1)
    _baseline_done(run_dir)
    store = StateStore(run_dir, "tuner-demo")
    _seed_succeeded(store, "op.critic", {"op": OP, "edit_round": 1})
    store.close()

    coordinator = coordinator_for(run_dir)
    try:
        # 记录的轮次对得上当前轮，但 verdict 文件是半截 JSON
        (run_dir / "round-1" / "tuning" / OP / "critic.json").write_text(
            '{"verdict": "appr', encoding="utf-8"
        )
        context = _planning_context(coordinator)
        assert [task.kind for task in handlers.plan_tasks(context)] == ["op.critic"]
    finally:
        coordinator.close()


def test_two_gauge_failures_open_a_window_instead_of_burning_the_candidate(tmp_path):
    """同一量具身份两连败开窗停派——量具自爆不记成候选判决（#51）。

    真机 115 r30 实锤：agent 写的基准脚本一行 kDouble bug 两连败，烧掉
    11.5% 头号候选；可基线跑在拨回后的干净参考树上，对候选机制证据量为零。
    现在两连败先开窗：停派等修量具（``pending_proposal`` 同源渲染尾行与
    修法），候选不烧、轮次不动；审计事件 ``op_bench_broken`` 按身份×败次
    去重留名。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        assert gauge is not None
        for _ in range(om.BENCH_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1, "bench_gauge": gauge},
                ERROR_BUILD,
                error=(
                    "Traceback (most recent call last):\n"
                    "RuntimeError: ERR02007 kDouble not supported"
                ),
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["build_failed"] is False
        assert facts["op_bench_window"] is True
        assert any("ERR02007" in t for t in facts["op_bench_tails"])
        # 停留 OP_BASELINE：窗是停派不是弃候选
        assert om.decide_next_op_state(facts) is None
        # 派发层同源停派：pending_proposal 开窗分支挡住基线任务并说破修法
        context = _planning_context(coordinator)
        assert handlers.plan_tasks(context) == []
        pending = om.pending_proposal(context.inputs, bound_analyzed=False, edit_refusal=None)
        assert pending is not None and pending.action == "op.plan"
        assert "量具自爆" in pending.why
        assert "ERR02007" in pending.why
        # 审计留名按（身份，败次）去重：同败次第二次冻结不重发
        events = coordinator.store.events(event_type="op_bench_broken")
        assert len(events) == 1 and events[0]["payload"]["strikes"] == 2
        coordinator._op_facts(1)  # noqa: SLF001
        assert len(coordinator.store.events(event_type="op_bench_broken")) == 1
    finally:
        coordinator.close()


def test_gauge_failures_of_a_previous_candidate_do_not_count(tmp_path):
    """只数当前候选的失败行——换候选后旧账不顶新门（与 ``done_with`` 同纪律）。

    每个候选有自己的 tuning/<op>/ 与自己的基线：旧候选跑不动说明不了新候选
    起不来。计数按 ``params.op`` 过滤（身份章同轮同候选才归账），与成功记录
    的键控同一出处。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        # 前一个候选烧满了整个窗与弃的额度，换到当前候选（demo_op）后账清零
        gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        for _ in range(om.BENCH_FAILURES_TO_REJECT):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": "old_op", "round_no": 1, "bench_gauge": gauge},
                ERROR_BUILD,
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_bench_window"] is False
        assert facts["build_failed"] is False
    finally:
        coordinator.close()


def test_four_same_gauge_failures_reject_and_a_new_plan_clears_the_account(tmp_path):
    """同一量具身份四败弃候选（REJECT_ENV_OR_BUILD）是强派兜底；plan 一换旧账即清。

    窗停派后按构造到不了 4——这条是安全带：强派路径（--unblock 恢复、并发
    排队越过 pending 闸）绕过停派时第 4 败烧候选，不让量具坏死的候选在强派
    下无限空转。弃候选的正常出口是教的产物门（tuning_result build_failed，
    见 ``test_the_taught_product_escape_exits_the_window``）。而身份是 plan
    全文摘要＋量具文件指纹的纯内容键：重提 plan（内容一变）即换身份，同一批
    失败行不再顶门——烧候选的账只属于那一份量具。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        for _ in range(om.BENCH_FAILURES_TO_REJECT - 1):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1, "bench_gauge": gauge},
                ERROR_BUILD,
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        # 窗开着（三败）但不弃：修量具的机会给满
        assert facts["op_bench_window"] is True
        assert facts["build_failed"] is False
        _seed_failed(
            coordinator.store,
            "op.baseline",
            {"op": OP, "round_no": 1, "bench_gauge": gauge},
            ERROR_BUILD,
        )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["build_failed"] is True
        decision = om.decide_next_op_state(facts)
        assert decision is not None
        assert decision.target == om.REJECT
        assert decision.reason == om.OpReason.REJECT_ENV_OR_BUILD

        # 重提 plan（内容一变）即换身份：同一批失败行不再顶任何门
        _write(
            run_dir / "round-1" / "tuning" / OP / "plan.json",
            {**PLAN_WITH_BENCH, "mechanism": "re-proposed after gauge repair"},
        )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["build_failed"] is False
        assert facts["op_bench_window"] is False
    finally:
        coordinator.close()


def test_a_gauge_file_fix_clears_the_window_without_re_proposing(tmp_path):
    """声明了 benchmark_files 时修脚本即换身份——不用重提 op.plan，下一 tick 自动重派。

    这是量具文件声明的核心价值（真机 kDouble 现场）：修复发生在脚本文件里，
    命令与 plan 都不用动；指纹一变窗即自动解除，重派的任务带着新身份章。
    """
    plan = {**PLAN_WITH_BENCH, "benchmark_files": ["gauge.py"]}
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=plan)
    gauge_file = run_dir / "gauge.py"
    gauge_file.write_text(
        "dist.all_reduce(med, op=dist.ReduceOp.MAX)  # kDouble bug", encoding="utf-8"
    )
    coordinator = coordinator_for(run_dir)
    try:
        old_gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        for _ in range(om.BENCH_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1, "bench_gauge": old_gauge},
                ERROR_BUILD,
                error="RuntimeError: ERR02007 kDouble not supported",
            )
        assert coordinator._op_facts(1)["op_bench_window"] is True  # noqa: SLF001
        # 修脚本、不重提 plan：指纹一变窗即自动解除，重派开路且带新身份章
        gauge_file.write_text("med = med.float()", encoding="utf-8")
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_bench_window"] is False
        assert facts["op_bench_gauge"] != old_gauge
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["op.baseline"]
        assert tasks[0].params["bench_gauge"] == facts["op_bench_gauge"]
    finally:
        coordinator.close()


def test_pre_knife_failure_rows_do_not_match_any_gauge(tmp_path):
    """装刀前的失败行无身份章——装机后干净起账，旧账不烧新协议的窗或弃。

    r30 的 kDouble 两败是装刀前派发的（无 ``bench_gauge``）：装机起跑时它们
    不匹配任何身份，既不立刻开窗、更不立刻弃——机器按新账重走，量具修没修
    好由新派发的成败自己证明。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        for _ in range(om.BENCH_FAILURES_TO_REJECT):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1},  # 无身份章＝装刀前的旧行
                ERROR_BUILD,
                error="RuntimeError: ERR02007 kDouble not supported",
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["build_failed"] is False
        assert facts["op_bench_window"] is False
        # 起跑不受旧账牵连：基线照派
        context = _planning_context(coordinator)
        assert [t.kind for t in handlers.plan_tasks(context)] == ["op.baseline"]
    finally:
        coordinator.close()


def test_the_taught_product_escape_exits_the_window(tmp_path):
    """窗开着的量具坏死候选走教的产物门换次候选（#51）。

    窗停派后计数器按构造到不了 4，量具真修不好时不能让候选在窗里永远等——
    开窗文案教的出口是 tuning_result（build_failed=true，阶段谓词在
    ``op_converged`` 之前就读 ``op_build_failed``）：会话落产物即换轮结转，
    机器子状态根本不必到 REJECT。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        for _ in range(om.BENCH_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1, "bench_gauge": gauge},
                ERROR_BUILD,
                error="RuntimeError: ERR02007 kDouble not supported",
            )
        # 窗开着（两连败、停派），子状态还在 OP_BASELINE
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_state"] == om.OP_BASELINE
        assert facts["op_bench_window"] is True
        # 会话按窗文案落产物（build_failed=true）：阶段经产物门换轮，
        # 不等子状态机走到 REJECT
        _write(
            run_dir / "round-1" / "tuning" / "tuning_result.json",
            {
                **TUNING_RESULT,
                "converged": False,
                "build_failed": True,
                "precision_pass": False,
                "op_speedup_pct": 0.0,
                "critic_verdict": "advise",
            },
        )
        coordinator.tick()
        assert coordinator.machine.phase == pm.ATTRIBUTION
        assert coordinator.machine.round_no == 2
        carried = json.loads(
            (run_dir / "round-2" / "hotspots.json").read_text(encoding="utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == OP]
        assert rejected["reject_reason"] == "reject_env_or_build"
        assert "ERR02007" in rejected["reject_detail"]
    finally:
        coordinator.close()


def test_env_or_build_rejection_carries_the_failure_tail_to_the_next_round(tmp_path):
    """env_or_build 弃掉的候选把基准失败末行随池结转（#51）。

    真机 AT round-3 实测：kDouble 标签就躺在归因会话读过的池条目里，分析
    照套软闸收工、零语义追究——证据不在渲染面＝不存在。结转条目带上
    ``reject_detail``（末行），下一轮归因会话的复活判断才有据可依。

    全弧两跳：机器侧 REJECT 是「写产物」的交接信号（pending 终态分支→
    SUBMIT_RESULT 指引），阶段出口认产物门（``op_build_failed``）——tuning_
    result 落盘后阶段才换轮结转。
    """
    run_dir = seed(tmp_path, op_state=om.OP_BASELINE, plan=PLAN_WITH_BENCH)
    coordinator = coordinator_for(run_dir)
    try:
        coordinator.machine.state.phase = pm.OPERATOR_TUNING
        gauge = coordinator._op_facts(1)["op_bench_gauge"]  # noqa: SLF001
        for _ in range(om.BENCH_FAILURES_TO_REJECT):
            _seed_failed(
                coordinator.store,
                "op.baseline",
                {"op": OP, "round_no": 1, "bench_gauge": gauge},
                ERROR_BUILD,
                error=(
                    "Traceback (most recent call last):\n"
                    "RuntimeError: ERR02007 kDouble not supported"
                ),
            )
        # 第一跳：机器判 REJECT（交接信号），阶段等产物
        coordinator.tick()
        assert coordinator.machine.phase == pm.OPERATOR_TUNING
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_state"] == om.REJECT
        # 交接信号渲染的是产物契约：终态等的是 tuning_result
        context = _planning_context(coordinator)
        pending = om.pending_proposal(context.inputs, bound_analyzed=False, edit_refusal=None)
        assert pending is not None and "tuning_result" in (pending.why or "")
        # 第二跳：会话按指引落产物，阶段经产物门换轮结转
        _write(
            run_dir / "round-1" / "tuning" / "tuning_result.json",
            {
                **TUNING_RESULT,
                "converged": False,
                "build_failed": True,
                "precision_pass": False,
                "op_speedup_pct": 0.0,
                "critic_verdict": "advise",
            },
        )
        coordinator.tick()
        assert coordinator.machine.phase == pm.ATTRIBUTION
        assert coordinator.machine.round_no == 2
        carried = json.loads(
            (run_dir / "round-2" / "hotspots.json").read_text(encoding="utf-8")
        )
        [rejected] = [c for c in carried["candidates"] if c["op"] == OP]
        assert rejected["status"] == "exhausted"
        assert rejected["reject_reason"] == "reject_env_or_build"
        assert "ERR02007 kDouble not supported" in rejected["reject_detail"]
    finally:
        coordinator.close()


# ------------------------------------------------- 采集通道自爆窗（#53）


def test_two_prof_failures_open_a_window_instead_of_blind_redispatch(tmp_path):
    """同一采集身份两连败开窗停派——r004 证伪的盲重派路径不再烧到 kind 熔断。

    真机 r003/r004 实锤：msopprof 空交付件（EE1003 卡号越界，msprof 吞子进程
    崩溃照退 0）三连败 kind 熔断，全 tick 零 agent 事件——#52 把尾行埋进渲染
    面却无消费者。现在同 plan 两连败先开窗：停派（``pending_proposal`` 同源
    渲染尾行与修法），RECOLLECT 自环不再烧重采预算；审计事件
    ``op_prof_broken`` 按身份×败次去重留名。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        # 曾成功采过一轮（completed_kinds 有账）再连败：decide 走得到窗检查
        # ——窗不开则 RECOLLECT 自环照走（retries=0<2）
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        gauge = coordinator._op_facts(1)["op_prof_gauge"]  # noqa: SLF001
        assert gauge is not None
        for _ in range(om.PROF_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.msopprof",
                {"op": OP, "round_no": 1, "prof_gauge": gauge},
                ERROR_SCRIPT,
                error=(
                    "msOpProf 采集失败（exit 0）：EE1003: userDevId=3 invalid,"
                    " Expected value: [0, 2)"
                ),
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_prof_window"] is True
        assert any("EE1003" in t for t in facts["op_prof_tails"])
        # 停留 OP_PROFILE：窗拦住 RECOLLECT，重采预算不烧、候选不动
        assert om.decide_next_op_state(facts) is None
        # 派发层同源停派：pending_proposal 开窗分支挡住采集任务并说破修法
        context = _planning_context(coordinator)
        assert handlers.plan_tasks(context) == []
        pending = om.pending_proposal(context.inputs, bound_analyzed=False, edit_refusal=None)
        assert pending is not None and pending.action == "op.plan"
        assert "采集通道自爆" in pending.why
        assert "EE1003" in pending.why
        # 教的修法要点破卡号病灶与产物门逃逸
        assert "卡号" in pending.why
        assert "tuning_result" in pending.why
        # 审计留名按（身份，败次）去重：同败次第二次冻结不重发
        events = coordinator.store.events(event_type="op_prof_broken")
        assert len(events) == 1 and events[0]["payload"]["strikes"] == 2
        coordinator._op_facts(1)  # noqa: SLF001
        assert len(coordinator.store.events(event_type="op_prof_broken")) == 1
    finally:
        coordinator.close()


def test_prof_window_parks_even_when_msopprof_never_succeeded(tmp_path):
    """r004 精确形态：零成功记录的空交付件连败同样开窗停泊（#53）。

    completed_kinds 只数成功行，从未采成的现场 decide 停在「尚未采集」——
    r004 的盲重派正是从这里出发的（pending 旧版无窗渲染，派发门放行）。
    窗键控在冻结侧，与 completed_kinds 无关：零成功两连败一样窗开、一样
    停派、等待项一样递到 agent 面前。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        gauge = coordinator._op_facts(1)["op_prof_gauge"]  # noqa: SLF001
        for _ in range(om.PROF_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.msopprof",
                {"op": OP, "round_no": 1, "prof_gauge": gauge},
                ERROR_SCRIPT,
                error="EE1003: userDevId=3 invalid, Expected value: [0, 2)",
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_prof_window"] is True
        # 停留在「尚未采集」的位置，但窗渲染可达（窗键在冻结侧）、停派可达
        assert om.decide_next_op_state(facts) is None
        context = _planning_context(coordinator)
        assert handlers.plan_tasks(context) == []
        pending = om.pending_proposal(context.inputs, bound_analyzed=False, edit_refusal=None)
        assert pending is not None and "采集通道自爆" in pending.why
    finally:
        coordinator.close()


def test_a_single_prof_failure_still_gets_one_recollect(tmp_path):
    """单败不开窗：偶发失败给一次重采机会（窗在两连败上）。"""
    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        gauge = coordinator._op_facts(1)["op_prof_gauge"]  # noqa: SLF001
        _seed_failed(
            coordinator.store,
            "op.msopprof",
            {"op": OP, "round_no": 1, "prof_gauge": gauge},
            ERROR_SCRIPT,
            error="采集偶发失败",
        )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_prof_window"] is False
        decision = om.decide_next_op_state(facts)
        assert decision is not None
        assert decision.target == om.OP_PROFILE
        assert decision.reason == om.OpReason.RECOLLECT
    finally:
        coordinator.close()


def test_a_re_proposed_plan_clears_the_prof_account_and_redispatches_stamped(tmp_path):
    """重提 plan（内容一变）即换采集身份：窗关、账清、重派带新章（#53）。

    身份是 plan 全文摘要单键（msopprof_args 全在 plan 里，无独立量具文件
    要指纹）：r005 手改实证——命令串删一个卡号前缀即新纪元。修好的新 plan
    落地后窗自动解除，重派的任务带新身份章起账。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        _seed_succeeded(coordinator.store, "op.msopprof", {"op": OP})
        old_gauge = coordinator._op_facts(1)["op_prof_gauge"]  # noqa: SLF001
        for _ in range(om.PROF_FAILURES_TO_WINDOW):
            _seed_failed(
                coordinator.store,
                "op.msopprof",
                {"op": OP, "round_no": 1, "prof_gauge": old_gauge},
                ERROR_SCRIPT,
                error="EE1003: userDevId=3 invalid, Expected value: [0, 2)",
            )
        assert coordinator._op_facts(1)["op_prof_window"] is True  # noqa: SLF001
        # agent 按窗文案改 msopprof_args 重提（去掉命令里的卡号前缀形态）
        _write(
            run_dir / "round-1" / "tuning" / OP / "plan.json",
            {**PLAN_WITH_BENCH, "msopprof_args": ["--op", OP, "--re-proposed"]},
        )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_prof_window"] is False
        assert facts["op_prof_gauge"] != old_gauge
        # 真 tick 的次序：先迁移（RECOLLECT 自环累加重采预算）再按新账派发——
        # 跳过迁移的话预算停在 0，既有成功记录会把派发门顶死（与
        # test_stale_collection_after_a_new_plan_redispatches 同款）
        coordinator._advance_op_state(1, facts)  # noqa: SLF001
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["op.msopprof"]
        assert tasks[0].params["prof_gauge"] == facts["op_prof_gauge"]
    finally:
        coordinator.close()


def test_pre_knife_prof_failures_do_not_open_the_window(tmp_path):
    """装刀前的失败行无身份章——装机后干净起账，r004 的三笔旧账不立刻开窗。

    旧失败行（无 ``prof_gauge``）不匹配任何身份：装机起跑既不开窗也不停派，
    修没修好由新派发的成败自己证明。
    """
    run_dir = seed(
        tmp_path,
        op_state=om.OP_PROFILE,
        plan=dict(PLAN_WITH_BENCH, msopprof_args=["--op", OP]),
    )
    _baseline_done(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        for _ in range(3):  # r004 的 0009-0011 三笔即此形态
            _seed_failed(
                coordinator.store,
                "op.msopprof",
                {"op": OP, "round_no": 1},  # 无身份章＝装刀前的旧行
                ERROR_SCRIPT,
                error="EE1003: userDevId=3 invalid, Expected value: [0, 2)",
            )
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_prof_window"] is False
        # 起跑不受旧账牵连：采集照派（带新章）
        context = _planning_context(coordinator)
        tasks = handlers.plan_tasks(context)
        assert [t.kind for t in tasks] == ["op.msopprof"]
        assert tasks[0].params["prof_gauge"] == facts["op_prof_gauge"]
    finally:
        coordinator.close()


def test_a_lost_baseline_reading_dials_back_to_remeasure_without_touching_the_edit(
    tmp_path,
):
    """基线读数丢失只拨回重测——不回退编辑、不归档轮次（残局枚举矩阵的死端之一）。

    口径记录在（plan+scope 相称）而 ``baseline/`` 读数没了：量尺没换，本轮编辑
    量的仍是这把尺。沿用口径拨回的破坏性处置会把完好的编辑也退掉——重测落新
    读数后机器沿既有记录重走，delta 因基线换了新文件自然重算，编辑无须重提。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    shutil.rmtree(run_dir / "round-1" / "tuning" / OP / "baseline")

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001 —— 拨回发生在冻结前
        assert facts["op_state"] == om.OP_BASELINE
        # 编辑现场原封不动：轮次计数与当轮读数都在
        assert facts["edit_round"] == 1
        assert facts["op_after_result"]
        # 重测的路开着：OP_BASELINE 的派发门自己会重派基线
        context = _planning_context(coordinator)
        kinds = [task.kind for task in handlers.plan_tasks(context)]
        assert "op.baseline" in kinds
    finally:
        coordinator.close()
    # 外来失效边留名：审计不该靠对照 op-r1.json 的写入时间线倒推
    store = StateStore(run_dir, "tuner-demo")
    try:
        resets = [
            e["payload"] for e in store.events(event_type="op_baseline_loss_reset")
        ]
    finally:
        store.close()
    assert resets == [{"from": om.OP_REVIEW, "to": om.OP_BASELINE}]


def test_a_lost_round_measurement_dials_back_to_a_new_edit(tmp_path):
    """OP_REVIEW 的当轮读数丢失（rounds/ 整棵没了）→ 拨回 CANDIDATE_EDIT 重提案。

    正常流进 OP_REVIEW 必带着当轮读数（OP_PERF 的转移以量测过为前提），读数不在
    即残局：派发门"两份 result 不齐：等，不造"等的是没有产出方的东西，转移门
    的 verdict 又因迭代状态变化而失配——三面皆空，每次 resume 空转一次调起
    预算。拨回后"在等什么"说得出下一步（op.edit 提案），自纠回路接上。
    """
    run_dir = seed(tmp_path, op_state=om.OP_REVIEW, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    shutil.rmtree(run_dir / "round-1" / "tuning" / OP / "rounds")

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_state"] == om.CANDIDATE_EDIT
        # 活路是提案不是空等
        pending = om.pending_proposal(facts, bound_analyzed=True, edit_refusal=None)
        assert pending is not None and pending.action == "op.edit"
    finally:
        coordinator.close()
    store = StateStore(run_dir, "tuner-demo")
    try:
        resets = [e["payload"] for e in store.events(event_type="op_edit_loss_reset")]
    finally:
        store.close()
    assert resets == [
        {"from": om.OP_REVIEW, "to": om.CANDIDATE_EDIT, "edit_round": 1}
    ]


def test_residual_dial_backs_do_not_reopen_a_closed_candidate(tmp_path):
    """终态不翻案：REJECT 后读数再丢也不拨——弃候选的现场没人再消费。"""
    run_dir = seed(tmp_path, op_state=om.REJECT, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    shutil.rmtree(run_dir / "round-1" / "tuning" / OP / "baseline")
    shutil.rmtree(run_dir / "round-1" / "tuning" / OP / "rounds")

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_state"] == om.REJECT
    finally:
        coordinator.close()


def test_a_lost_round_measurement_in_op_perf_keeps_its_own_recovery(tmp_path):
    """读数丢失只拨 OP_REVIEW：OP_PERF 的派发门有产物背书、自己重派重测。"""
    run_dir = seed(tmp_path, op_state=om.OP_PERF, plan=PLAN_WITH_BENCH)
    _review_ready(run_dir)
    shutil.rmtree(run_dir / "round-1" / "tuning" / OP / "rounds")

    coordinator = coordinator_for(run_dir)
    try:
        facts = coordinator._op_facts(1)  # noqa: SLF001
        assert facts["op_state"] == om.OP_PERF
        context = _planning_context(coordinator)
        kinds = [task.kind for task in handlers.plan_tasks(context)]
        assert "op.perf" in kinds
    finally:
        coordinator.close()
