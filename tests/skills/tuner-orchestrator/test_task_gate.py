"""任务门禁与阶段出口 hash 校验的测试（PolicyGate 第二、三层）。

第 23 轮逐层核过四层门禁，发现 ②③ 缺三项，其中两项是**同一件事**：
``ArtifactStore`` 登记产物时算了 sha256 并入库，``ArtifactStore.verify`` 也早写好
并有单测，**但生产代码里没有任何调用点**。于是产物的"存在性"受保护、"同一性"不
受保护——被改过的基线不会报错，它只会让后面每一轮的收益都算在一个错的基准上。

第六维契约测试没抓到它，原因具体：sha256 存在 ``artifacts`` 表里，而第六维的参数层
检查只扫**冻结输入**的键。判据（写而无人读）是对的，扫描范围漏了一处存储。

本文件三组：

* **派发时重放校验**——手里的任务与控制态登记行必须一致（防伪造 DB 行、防提交后被改）
* **输入校验**——声明的输入须存在；参数里出现的已登记产物须与登记摘要一致
* **阶段出口校验**——本轮登记产物被改动时一律阻塞，先于任何阶段谓词
"""

from __future__ import annotations

import json
from pathlib import Path

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.policy import taskgate
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import Task, TaskResult


def setup(tmp_path: Path):
    """出：``(run_dir, store, artifacts, dispatcher, 执行记录)``。

    执行器记录自己被调用了几次——门禁拒绝时它**必须一次都没被调用**，而只看返回值
    分不出"拒了"与"跑了但失败了"。
    """
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    artifacts = ArtifactStore(run_dir, store)
    registry = ExecutorRegistry()
    calls: list[str] = []

    def _ok(context):
        calls.append(context.task.task_id)
        return TaskResult(status="succeeded")

    registry.register("demo.work", _ok)
    dispatcher = Dispatcher(
        run_dir, store, ResourceManager(), registry, artifacts=artifacts
    )
    return run_dir, store, artifacts, dispatcher, calls


def write_registered(artifacts: ArtifactStore, rel: str, payload: dict) -> None:
    """出：无（落盘并登记，模拟真实产出方的写入）。"""
    artifacts.write_json(rel, payload, type_="demo", round_no=1)


# ------------------------------------------------- 派发时重放校验


def test_unregistered_task_is_refused(tmp_path):
    """没有登记行的任务不执行——派发链路只执行登记过的任务。

    这是"防伪造 DB 行"的另一半：伪造一行要有写库权限，而**根本不写库**更简单。
    """
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work")
    result = dispatcher.execute(task)  # 故意不 submit
    assert result.ok is False
    assert result.error_class == "gate_denied"
    assert calls == [], "门禁拒绝后执行器仍被调用了"


def test_task_altered_after_submit_is_refused(tmp_path):
    """提交后被改的任务不执行。

    事后审计读到的是登记行，真正跑的是对象——两者不一致时没有任何记录会显示这件事。
    """
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work", phase=pm.PREFLIGHT, round_no=1)
    dispatcher.submit(task)
    task.kind = "demo.other"  # 登记后被改
    result = dispatcher.execute(task)
    assert result.ok is False and result.error_class == "gate_denied"
    assert "kind" in (result.error or "")
    assert calls == []


def test_round_change_after_submit_is_refused(tmp_path):
    """轮号被改同样拒——轮号决定产物落在哪一轮，改它等于把结果记到别人头上。"""
    _, _, _, dispatcher, _ = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work", round_no=1)
    dispatcher.submit(task)
    task.round_no = 2
    result = dispatcher.execute(task)
    assert result.ok is False and result.error_class == "gate_denied"


def test_faithful_task_passes_the_gate(tmp_path):
    """未被改动的任务照常执行——钉住上面几条不是靠"一律拒"实现的。"""
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work", phase=pm.PREFLIGHT, round_no=1)
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok
    assert calls == ["t1"]


def test_empty_and_none_are_not_treated_as_altered(tmp_path):
    """登记时未给的字段读回来是 None，而对象上的默认是空串——那是存储表示而非篡改。"""
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work")  # phase 为空串
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok
    assert calls == ["t1"]


def test_gate_denial_is_recorded_as_an_event(tmp_path):
    """门禁拒绝写事件，故事后能回答"这个任务为什么没跑"。"""
    _, store, _, dispatcher, _ = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work")
    dispatcher.execute(task)
    events = store.events(event_type="task_gate_denied")
    assert events and events[-1]["payload"]["rules"] == ["gate_task_not_registered"]


def test_denied_task_does_not_stay_queued(tmp_path):
    """被拒任务须落定为失败。

    留在 queued 会让迁移栅栏认为仍有在途任务，迁移永远推迟——与复用路径同一个坑。
    """
    _, store, _, dispatcher, _ = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work", phase=pm.PREFLIGHT)
    dispatcher.submit(task)
    task.kind = "demo.other"
    dispatcher.execute(task)
    assert store.get_task("t1")["state"] == "failed"


# ------------------------------------------------- 输入校验


def test_declared_missing_input_is_refused(tmp_path):
    """声明的输入不存在时不执行——而不是让执行器自己撞上去。"""
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(
        task_id="t1",
        kind="demo.work",
        params={taskgate.INPUT_ARTIFACTS_PARAM: ["round-1/nope.json"]},
    )
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.ok is False and "round-1/nope.json" in (result.error or "")
    assert calls == []


def test_declared_empty_directory_counts_as_missing(tmp_path):
    """目录型输入空着等同于没有——msOpProf 采集目录建了但没采到数据即此情形。"""
    run_dir, _, _, dispatcher, _ = setup(tmp_path)
    (run_dir / "round-1" / "msopprof").mkdir(parents=True)
    task = Task(
        task_id="t1",
        kind="demo.work",
        params={taskgate.INPUT_ARTIFACTS_PARAM: ["round-1/msopprof"]},
    )
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok is False


def test_tampered_registered_input_is_refused(tmp_path):
    """参数里出现的已登记产物被改动时不执行。

    **这条不需要任务声明任何东西**，故对现有全部规划器立即生效：按登记表查而非按
    声明查，漏了声明的那一处正是不会报错的那一处。
    """
    run_dir, _, artifacts, dispatcher, calls = setup(tmp_path)
    write_registered(artifacts, "baseline/baseline.json", {"throughput": 100})
    (run_dir / "baseline" / "baseline.json").write_text(
        json.dumps({"throughput": 999}), encoding="utf-8"
    )
    task = Task(
        task_id="t1", kind="demo.work", params={"baseline": "baseline/baseline.json"}
    )
    dispatcher.submit(task)
    result = dispatcher.execute(task)
    assert result.ok is False and "已被改动" in (result.error or "")
    assert calls == []


def test_unchanged_registered_input_passes(tmp_path):
    """未被改动的已登记输入照常放行。"""
    _, _, artifacts, dispatcher, calls = setup(tmp_path)
    write_registered(artifacts, "baseline/baseline.json", {"throughput": 100})
    task = Task(
        task_id="t1", kind="demo.work", params={"baseline": "baseline/baseline.json"}
    )
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok
    assert calls == ["t1"]


def test_unregistered_param_path_is_not_refused(tmp_path):
    """未登记过的路径不拦——没有基准可比，拦它就是误拦。"""
    _, _, _, dispatcher, calls = setup(tmp_path)
    task = Task(task_id="t1", kind="demo.work", params={"out": "round-1/whatever.json"})
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok
    assert calls == ["t1"]


def test_gate_runs_before_idempotent_reuse(tmp_path):
    """门禁在幂等复用之前。

    顺序反了会先复用一个成功记录再校验输入，而复用路径根本不读输入——于是被改过的
    产物在复用时永远查不出来。
    """
    run_dir, _, artifacts, dispatcher, _ = setup(tmp_path)
    write_registered(artifacts, "baseline/baseline.json", {"throughput": 100})
    params = {"baseline": "baseline/baseline.json"}
    first = Task(task_id="t1", kind="demo.work", params=params, idempotency_key="k1")
    dispatcher.submit(first)
    assert dispatcher.execute(first).ok

    (run_dir / "baseline" / "baseline.json").write_text("{}", encoding="utf-8")
    second = Task(task_id="t2", kind="demo.work", params=params, idempotency_key="k1")
    dispatcher.submit(second)
    result = dispatcher.execute(second)
    assert result.ok is False, "复用路径绕过了输入校验"
    assert "reused_from" not in result.metrics


def test_input_artifacts_key_is_not_itself_hash_checked(tmp_path):
    """声明键自身不参与 hash 校验——它是声明，不必是已登记的产物。"""
    run_dir, _, _, dispatcher, _ = setup(tmp_path)
    (run_dir / "round-1").mkdir(parents=True)
    (run_dir / "round-1" / "x.json").write_text("{}", encoding="utf-8")
    task = Task(
        task_id="t1",
        kind="demo.work",
        params={taskgate.INPUT_ARTIFACTS_PARAM: ["round-1/x.json"]},
    )
    dispatcher.submit(task)
    assert dispatcher.execute(task).ok


def test_param_scan_is_depth_limited():
    """参数扫描限深，不把大结构整棵走一遍。

    停止准则的 ``state`` 参数里带各轮完整记录，派发前的检查不该有这种代价。
    """
    deep = {"a": {"b": {"c": {"d": {"e": "round-1/deep.json"}}}}}
    assert "round-1/deep.json" not in taskgate._param_paths(deep)  # noqa: SLF001


def test_nested_param_paths_are_found():
    """浅层嵌套里的路径要能找到——参数常以 dict/list 承载。"""
    params = {
        "sources": [{"path": "baseline/b.json"}],
        "cfg": {"out": "round-1/r.json"},
    }
    found = taskgate._param_paths(params)  # noqa: SLF001
    assert "baseline/b.json" in found and "round-1/r.json" in found


# ------------------------------------------------- 阶段出口校验


def tampered_inputs(phase: str = pm.BASELINE) -> dict:
    """出：带篡改事实的冻结输入。"""
    return {
        "phase": phase,
        "artifact_tamper": ("产物已被改动：baseline/baseline.json",),
    }


def test_phase_gate_blocks_on_tampered_artifacts():
    """产物被改动时阶段出口一律阻塞。

    它与"尚未完成"是两回事：尚未完成要停留等下一 tick，被改动则是**已有的判定依据
    不可信**，继续往下算只会把错误沉淀成结论。
    """
    decision = decide_next_phase(tampered_inputs())
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ROUND_ARTIFACT"
    assert "baseline/baseline.json" in decision.detail


def test_tamper_block_applies_to_every_phase():
    """每个阶段都适用，不是只在某几个阶段查。

    逐个阶段加会漏掉某一个——而漏掉的那个不会报错，它只会放行一份不可信的依据。
    """
    for phase in (
        pm.PREFLIGHT,
        pm.BASELINE,
        pm.PROFILE,
        pm.E_PRIME_REPROFILE,
        pm.F_DISTILL,
        pm.G_PLAN,
        pm.OPERATOR_TUNING,
        pm.REDEPLOY,
        pm.E2E_VALIDATE,
        pm.DECIDE,
    ):
        decision = decide_next_phase(tampered_inputs(phase))
        assert decision is not None and decision.blocked_reason == (
            "BLOCKED_ROUND_ARTIFACT"
        ), f"{phase} 没有拦住被改动的产物"


def test_clean_inputs_are_not_blocked():
    """没有篡改时不拦——钉住上面两条不是靠"一律拦"实现的。"""
    assert decide_next_phase({"phase": pm.BASELINE, "artifact_tamper": ()}) is None


def test_tamper_detail_is_capped_but_counts_the_rest():
    """被改动的产物很多时说明截断，但要报出总数。

    只报前几条而不说"另有多少"，读的人会以为就这几条——而"还有多少"决定了这是
    单个文件被动过还是整个目录被覆盖了。
    """
    many = tuple(f"产物已被改动：f{i}.json" for i in range(20))
    decision = decide_next_phase({"phase": pm.BASELINE, "artifact_tamper": many})
    assert decision is not None and "另有" in decision.detail


def test_unverified_count_is_not_a_violation():
    """未校验不是违规，但也不是"校验通过"。

    体量超限的产物不重算摘要（阶段判定每 tick 跑若干次），故如实计数——否则
    "查过了"这句话会在最需要它可靠的地方失效。
    """
    inputs = {"phase": pm.BASELINE, "artifact_tamper": (), "artifacts_unverified": 3}
    assert decide_next_phase(inputs) is None
