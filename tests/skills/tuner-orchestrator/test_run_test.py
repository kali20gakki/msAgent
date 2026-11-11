"""run_test 触发通道的测试（P2.7 thin-trigger，验证方法 1-4 层的本地落地）。

覆盖 `tasks/run_test.py`（触发器：词表/状态/服务/预算四道门 + 派发全链）、
`executors/patch.py` 的 `worktree_fingerprint`（会话内测量的盖章基准）、
`executors/proposal.py` 的提交校验（测后再改码必拒）、提示词渲染与工具目录契约。

五层验证的第 5 层（真机）不在本文件——按计划文档排到下个装机窗口。1-4 层的
落地方式：

* **单测**：四道门各自拒绝且不耗预算；blocked 不计数；返回键集精确、无数字。
* **契约**：动作目录不变（run_test 只触发既有动作）；工具目录与 RoleSpec 一致、
  tester 未绑定即缺席。
* **回放**：假执行器接进真 Dispatcher 跑全链（门禁/租约/产物登记都是真的）；
  真执行器经触发器跑通"测→交→机器接管"整环。
* **故障注入**：测后改码提交必拒且现场不破坏；超上限必拒；产物缺失按派发层
  产物登记纪律判失败。

**幂等键带工作树指纹**这一处是本批次的实施修正（记入计划文档批次 8）：测量参数
不含树态，同参数跨树态会被派发层当同一次执行而复用旧成功——执行器不跑、产物
不翻新，返回的 ok 是幻影，且同键复用使该轮此后永远测不到新树。`test_a_changed_
tree_gets_a_fresh_measurement_not_a_phantom_ok` 钉的就是它。

**#55（服务门代起）**：perf 查活不活时经 ensure_start_request 共享配方代起（真
service.start 执行器、真 Dispatcher），起不来如实报环境问题且每会话只试一次；
拒绝调用落 `run_test_refused` 事件——工具层被拒此前零机器侧痕迹，会话自述是
唯一证据（1.95 serial 25：会话真按了扳机，事件流里却看不到）。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, NamedTuple

import pytest

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import Task, make_task_id
from msagent.tuner_orchestrator.tasks.run_test import (
    DEFAULT_RUN_TEST_BUDGET,
    KIND_BY_TEST,
    RunTestTrigger,
)

OP = "demo_op"

# 触发器应答的键集：多一个键是转述了不该转述的东西，少一个键是藏了 agent 要用
# 的事实——**数字一律不在其中**（防自证的设计，不是疏漏）
ANSWER_KEYS = {
    "ok",
    "status",
    "kind",
    "task_id",
    "artifacts",
    "error",
    "hint",
    "used",
    "budget",
}

needs_git = pytest.mark.skipif(
    shutil.which("git") is None, reason="本机没有 git，这组用例要验 git 的真实行为"
)


# ---------------------------------------------------------------- 脚手架


class _Env(NamedTuple):
    """一套可触发测量的环境：run 目录、控制态、派发器、执行器依赖、资源。"""

    run_dir: Path
    store: StateStore
    dispatcher: Dispatcher
    deps: ExecutorDeps
    resources: ResourceManager


def _write(path: Path, payload: Any) -> None:
    """入：``path``、``payload``。出：无（建父目录并写出 JSON）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _build_env(run_dir: Path, deps: ExecutorDeps) -> _Env:
    """出：接好空注册表与产物登记的派发环境（假执行器由用例注册）。"""
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    dispatcher = Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)
    return _Env(run_dir, store, dispatcher, deps, resources)


def _seed_facts(
    run_dir: Path,
    *,
    op_state: str = om.CANDIDATE_EDIT,
    selected: bool = True,
    edit_round: int = 2,
    plan: dict[str, Any] | None = None,
) -> None:
    """摆好触发一次测量要读的全部事实——全部是产物文件，与投影同源。"""
    status = "selected" if selected else "pending"
    _write(
        run_dir / "state" / "op-r1.json",
        {"op_state": op_state, "edit_round": edit_round},
    )
    _write(
        run_dir / "round-1" / "hotspots.json",
        {"round": 1, "candidates": [{"op": OP, "status": status, "score_pct": 13.3}]},
    )
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        plan
        if plan is not None
        else {"work_dir": "/work/repo", "accuracy_command": "pytest -q tests/"},
    )
    _write(run_dir / "baseline" / "resolved.json", {"npu_devices": "0,1"})


@pytest.fixture
def env(tmp_path: Path):
    """出：无 git 的触发环境（事实读产物、执行走假件、派发链全真）。"""
    from test_executors import FakeServiceManager

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    deps = ExecutorDeps(run_dir=run_dir, services=FakeServiceManager(running=True))
    _seed_facts(run_dir)
    instance = _build_env(run_dir, deps)
    try:
        yield instance
    finally:
        instance.store.close()


def _trigger(
    env: _Env, *, budget: int | None = DEFAULT_RUN_TEST_BUDGET
) -> RunTestTrigger:
    """出：绑定到该环境的触发器（预算随实例走）。"""
    return RunTestTrigger(
        deps=env.deps,
        store=env.store,
        dispatcher=env.dispatcher,
        run_dir=env.run_dir,
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        budget=budget,
    )


def _register_measurement(env: _Env, *, kind: str = "op.accuracy") -> list[dict]:
    """注册真写产物的假执行器；出：调用时收到的 params 清单。

    派发层的产物登记会校验文件在场（missing_artifact 判失败），故假执行器必须
    真落盘——answer["ok"] 为真本身就证明产物登记过了。产物文件名随动作走
    （op.accuracy→accuracy.json、op.perf→perf.json）。
    """
    calls: list[dict] = []
    name, label = (
        ("accuracy.json", "op_accuracy")
        if kind == "op.accuracy"
        else ("perf.json", "op_perf")
    )

    def executor(context: Any) -> Any:
        params = dict(context.task.params)
        calls.append(params)
        rel = _write_measurement(env.run_dir, params, name=name)
        return succeeded(
            artifacts=[artifact(rel, label)],
            metrics={"accuracy_pass": True},
        )

    env.dispatcher.registry.register(kind, executor)
    return calls


def _write_measurement(
    run_dir: Path,
    params: dict[str, Any],
    *,
    stamp: str | None = None,
    name: str = "accuracy.json",
) -> str:
    """落一份测量产物；出：相对 run 目录的产物路径。"""
    round_dir = (
        run_dir
        / f"round-{params.get('round_no', 1)}"
        / "tuning"
        / str(params.get("op"))
        / "rounds"
        / str(params.get("edit_round", 1))
    )
    payload: dict[str, Any] = {"pass": True, "exit_code": 0}
    if stamp is not None:
        payload["measured_diff_sha256"] = stamp
    _write(round_dir / name, payload)
    return (round_dir / name).relative_to(run_dir).as_posix()


# ------------------------------------------------------------ 真仓脚手架


def _git(cwd: Path, *args: str) -> None:
    """入：``cwd`` 工作目录、``args`` git 参数。出：无（失败即抛）。"""
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """出：一个有一次提交、工作树干净的 git 仓。"""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "kernel.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


class _RealGitScripts:
    """git 走真子进程、其余直跑命令按预设应答的混合脚本层。

    指纹与 diff 要验的是 git 的真实行为（假 git 答什么都是我对 git 的想象）；
    而精度/基准命令不需要真跑——量的是盖章与校验，不是命令本身。
    """

    def __init__(self, behaviors: dict[str, Callable] | None = None) -> None:
        from test_executors import FakeScripts

        self._inner = FakeScripts(behaviors or {})

    def run(self, skill: str, script: str, args: Any, **kwargs: Any) -> Any:
        """skill 脚本原样走假件（result_saver 的落盘行为由用例预设）。"""
        return self._inner.run(skill, script, args, **kwargs)

    def run_command(self, command: Any, **kwargs: Any) -> Any:
        """git 走真子进程——patch 层的指纹全部出自这条路。"""
        command = list(command)
        if command[:2] == ["git", "-C"]:
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=120
            )
            from test_executors import ScriptResult

            return ScriptResult(
                proc.returncode, proc.stdout, proc.stderr, 0.0, command=command
            )
        return self._inner.run_command(command, **kwargs)

    def _executor(self, command: Any, *, cwd: Any = None, env: Any = None, timeout: Any = None) -> tuple[int, str, str]:
        """直跑命令（bash -c 的精度/基准命令）：git 真跑，其余走预设。"""
        command = list(command)
        if command[:2] == ["git", "-C"]:
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=120
            )
            return proc.returncode, proc.stdout, proc.stderr
        return self._inner._executor(command, cwd=cwd, env=env, timeout=timeout)  # noqa: SLF001


def _git_deps(tmp_path: Path, behaviors: dict[str, Callable] | None = None) -> ExecutorDeps:
    """出：run 目录在 ``tmp_path/run``、混合脚本层的执行器依赖。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return ExecutorDeps(
        run_dir=run_dir,
        scripts=_RealGitScripts(behaviors or {"<direct>": lambda cmd, o: (0, "ok", "")}),
    )


def _resolved(deps: ExecutorDeps, root: Path | str) -> None:
    """写出配置解析产物，把工程仓根指到 ``root``。"""
    _write(Path(deps.run_dir) / "baseline" / "resolved.json", {"vllm_ascend_root": str(root)})


def _tree_fingerprint(deps: ExecutorDeps, tree: Path) -> str:
    """出：独立计算的工作树指纹（与被测代码不共用调用路径的那份）。"""
    from msagent.tuner_orchestrator.executors import patch as pt

    generated = pt.generate_diff(deps, tree)
    assert generated.ok, generated.detail
    return om.edit_fingerprint(generated.diff, generated.untracked)


def _edit(deps: ExecutorDeps, **params: Any) -> Any:
    """出：``op.edit`` 的执行结果（直调执行器，不经派发）。"""
    from test_executors import make_context

    from msagent.tuner_orchestrator.executors import proposal

    return proposal.edit(make_context("op.edit", {"op": OP, **params}), deps)


# ------------------------------------------------------------ 四道门


def test_kind_outside_the_vocabulary_is_refused_without_spending(env):
    """词表外的 kind 拒绝且不耗预算——没有任务被派出去。"""
    answer = _trigger(env)("e2e")
    assert answer["ok"] is False and answer["status"] == "refused"
    assert "词表" in answer["error"]
    assert answer["used"] == 0 and answer["budget"] == DEFAULT_RUN_TEST_BUDGET
    assert env.store.tasks_by_round(1) == []
    assert env.store.events(event_type="run_test_triggered") == []
    # 拒绝也落事件：会话按了扳机这件事要留在机器侧账本里（#55）
    refused = env.store.events(event_type="run_test_refused")
    assert refused and refused[-1]["payload"]["reason"] == "vocab"


def test_only_candidate_edit_sessions_can_trigger(env):
    """非改码会话（如 CRITIC_GATE）里触发即拒——那是提交后的态，测量归会话外的机器。"""
    _seed_facts(env.run_dir, op_state=om.CRITIC_GATE)
    answer = _trigger(env)("accuracy")
    assert answer["status"] == "refused"
    assert "CANDIDATE_EDIT" in answer["error"]
    assert answer["used"] == 0


def _serveable_resolved(env: _Env) -> None:
    """写出带启动命令的解析产物——代起走真 service.start 执行器要真命令。"""
    _write(
        env.run_dir / "baseline" / "resolved.json",
        {
            "npu_devices": "0,1",
            "serve_command": ["vllm", "serve", "/models/demo"],
            "port": 8000,
        },
    )


def _register_real_service(env: _Env) -> None:
    """注册真 service 执行器（服务管理器是假的）——代起测的是真配方真执行。"""
    from msagent.tuner_orchestrator.executors import service as svc

    svc.register(env.dispatcher.registry, env.deps)


def test_perf_starts_the_service_via_the_machine_recipe_then_measures(env):
    """服务不活时 perf 先经机器同配方代起再测量；accuracy 不碰服务。

    1.95 serial 25 实锤的死角：停泊态服务已释放，旧门「查活不代起」指路提交、
    提交校验门指路 run_test，两门互指成环。代起走 ensure_start_request 的共享
    配方（与 OP_ACCURACY/OP_PERF handler 同形），「启停归控制面」由配方单源
    保证，不再靠拒答保证。
    """
    env.deps.services.running = False  # type: ignore[attr-defined]
    _serveable_resolved(env)
    _register_real_service(env)
    accuracy_calls = _register_measurement(env, kind="op.accuracy")
    perf_calls = _register_measurement(env, kind="op.perf")

    # accuracy 不受服务门影响：服务不活也照常派发执行，且不为它起服务
    fine = _trigger(env)("accuracy")
    assert fine["ok"] and fine["used"] == 1
    assert accuracy_calls and env.deps.services.started == []

    # perf：查活→不活→经真执行器真启动→测量照常
    answer = _trigger(env)("perf")
    assert answer["ok"], answer["error"]
    assert answer["used"] == 1
    assert env.deps.services.started == [["vllm", "serve", "/models/demo"]]
    assert perf_calls  # 测量真的跑了
    events = env.store.events(event_type="run_test_service_start")
    assert events and events[-1]["payload"]["action"] == "service.start"
    # 代起任务与机器派发同形：行里的参数可对账（配方单源）
    rows = [
        row
        for row in env.store.tasks_by_state("succeeded")
        if row["kind"] == "service.start"
    ]
    assert rows
    params = Task.from_row(rows[0]).params
    assert params["reuse_running"] is True
    assert params["resolved"]["port"] == 8000


def test_perf_refuses_when_the_service_will_not_start_and_does_not_retry(env):
    """代起失败如实报环境问题且不烧测量预算；本会话不再自动重试。"""
    env.deps.services.running = False  # type: ignore[attr-defined]
    env.deps.services.healthy = False  # type: ignore[attr-defined]
    _serveable_resolved(env)
    _register_real_service(env)
    perf_calls = _register_measurement(env, kind="op.perf")
    # 「单会话」由实例寿命保证：同一会话两次调用走同一个触发器
    trigger = _trigger(env)

    first = trigger("perf")
    assert first["status"] == "refused" and first["used"] == 0
    assert "代起未成功" in first["error"] and "环境问题" in first["error"]
    assert "未就绪" in first["error"]  # 真 service.start 执行器的失败说明透传
    assert perf_calls == []  # 没测量——服务没起来
    refused = env.store.events(event_type="run_test_refused")
    assert refused and refused[-1]["payload"]["reason"] == "service_start_failed"
    starts_before_second = len(env.deps.services.started)

    second = trigger("perf")
    assert second["status"] == "refused"
    assert "已试过代起" in second["error"]
    refused = env.store.events(event_type="run_test_refused")
    assert refused[-1]["payload"]["reason"] == "service_start_once"
    # 两次调用只落一条 service.start 任务行：第二次连试都没试（首跑条数不动——
    # 不钉派发层内部重试几次，钉的是「没有新派发」这个不变量）
    starts = [row for row in env.store.tasks_by_round(1) if row["kind"] == "service.start"]
    assert len(starts) == 1
    assert len(env.deps.services.started) == starts_before_second


def test_a_blocked_service_start_does_not_burn_the_once(env):
    """租约被占的代起不算试过——blocked 不计数，释放后重试真的会起。"""
    env.deps.services.running = False  # type: ignore[attr-defined]
    _serveable_resolved(env)
    _register_real_service(env)
    _register_measurement(env, kind="op.perf")
    lease = env.resources.try_acquire("holder", ["service", "port"], ttl_sec=600)
    assert lease is not None

    blocked = _trigger(env)("perf")
    assert blocked["status"] == "refused" and "租约" in blocked["error"]
    refused = env.store.events(event_type="run_test_refused")
    assert refused[-1]["payload"]["reason"] == "service_start_blocked"
    assert env.deps.services.started == []  # 没起——租约被占

    env.resources.release(lease)
    answer = _trigger(env)("perf")
    assert answer["ok"], answer["error"]
    assert env.deps.services.started == [["vllm", "serve", "/models/demo"]]


def test_the_ensure_recipe_is_single_sourced_from_the_catalog():
    """配方只有一份：资源与副作用取自动作目录，reuse 语义写死在配方里。"""
    from msagent.tuner_orchestrator.executors import service as svc
    from msagent.tuner_orchestrator.policy import actions as ac

    request = svc.ensure_start_request({"port": 8000})
    meta = ac.action("service.start")
    assert request["requires_resources"] == list(meta.requires_resources)
    assert request["side_effects"] == list(meta.side_effects)
    assert request["params"]["reuse_running"] is True
    # health_timeout_sec 省略时走执行器缺省；显式传入则原样携带
    assert "health_timeout_sec" not in request["params"]
    explicit = svc.ensure_start_request({}, health_timeout_sec=900)
    assert explicit["params"]["health_timeout_sec"] == 900


def test_the_budget_cap_refuses_further_calls(env):
    """超上限必拒，且拒绝不烧执行器——预算是护栏不是匀速器。"""
    calls = _register_measurement(env)
    trigger = _trigger(env, budget=1)
    first = trigger("accuracy")
    assert first["ok"] and first["used"] == 1
    second = trigger("accuracy")
    assert second["status"] == "refused"
    assert "上限" in second["error"]
    assert second["used"] == 1 and len(calls) == 1


def test_default_budget_is_uncapped(env):
    """缺省不设（11-07 候裁①「和skill保持一致」：skill 线会话内自由跑测、
    无次数帽）——不给 budget 时多少次都不因预算拒；旧缺省 12 的帽改为显式
    opt-in（CLI ``--agent-run-test-budget`` 或 run 级参数给整数）。"""
    _register_measurement(env)
    trigger = _trigger(env)
    for _ in range(13):  # 越过旧缺省 12 的线，证明帽已不在缺省里
        answer = trigger("accuracy")
        assert answer["ok"], answer
    assert answer["used"] == 13 and answer["budget"] is None


def test_blocked_leases_do_not_spend_the_budget(env):
    """租约被占时本 tick 跳过、不计数——blocked 的没跑，不能烧预算。"""
    _register_measurement(env)
    lease = env.resources.try_acquire("holder", ["npu"], ttl_sec=600)
    assert lease is not None
    trigger = _trigger(env, budget=1)
    answer = trigger("accuracy")
    assert answer["status"] == "blocked" and answer["ok"] is False
    assert answer["used"] == 0
    assert "租约" in answer["hint"]
    # 扳机按过（事件在），弹药没烧（used 为 0）——两本账本来就不是一个口径
    events = env.store.events(event_type="run_test_triggered")
    assert events and events[-1]["payload"]["used"] == 1
    env.resources.release(lease)
    retry = trigger("accuracy")
    assert retry["ok"] and retry["used"] == 1


def test_no_selected_candidate_refuses(env):
    """选不出算子是状态不一致：拒绝并叫它去核对事实，不是去猜。"""
    _seed_facts(env.run_dir, selected=False)
    answer = _trigger(env)("accuracy")
    assert answer["status"] == "refused"
    assert "选不出调优算子" in answer["error"]
    assert "get_state" in answer["hint"]


# ------------------------------------------------------------ 派发全链


def test_full_dispatch_chain_and_an_answer_without_numbers(env):
    """一次触发的全链：真 Dispatcher 的门禁/租约/产物登记全走到。

    应答键集精确——数字一律不回传（防自证）：结论在产物里，用 get_artifact 读。
    """
    calls = _register_measurement(env)
    answer = _trigger(env)("accuracy")

    assert set(answer) == ANSWER_KEYS, f"应答键集漂移：{sorted(answer)}"
    assert answer["ok"] and answer["status"] == "succeeded"
    assert answer["kind"] == "op.accuracy"
    assert answer["error"] is None
    assert answer["task_id"] == make_task_id(1, "op.accuracy", 1)
    assert answer["artifacts"] == ["round-1/tuning/demo_op/rounds/2/accuracy.json"]
    assert answer["used"] == 1 and answer["budget"] == DEFAULT_RUN_TEST_BUDGET

    # 事实全部从产物流进任务参数——调用方一个字都没给（也不许给）。
    # 读法键随 plan 透传（None=plan 没摆，执行器按命令裸输出判）
    assert calls == [
        {
            "op": OP,
            "round_no": 1,
            "edit_round": 2,
            "cwd": "/work/repo",
            "npu_devices": "0,1",
            "command": "pytest -q tests/",
            "accuracy_regex": None,
            "accuracy_suite_error_codes": None,
        }
    ]

    # 审计键与 intent_* 分开：这是触发不是提案
    events = env.store.events(event_type="run_test_triggered")
    assert events and events[-1]["payload"] == {
        "kind": "accuracy",
        "action": "op.accuracy",
        "task_id": answer["task_id"],
        "op": OP,
        "edit_round": 2,
        "used": 1,
        "budget": DEFAULT_RUN_TEST_BUDGET,
    }
    # 任务真走了派发链（task_done 落过、成功行在账上）——ok=True 本身已证明
    # 产物登记过了（missing_artifact 会把任务判失败）
    assert env.store.events(event_type="task_done")
    assert any(
        row["kind"] == "op.accuracy"
        for row in env.store.tasks_by_state("succeeded")
    )


def test_a_measurement_without_its_artifact_fails_the_task(env):
    """执行器宣称产物而不落盘：派发层按 missing_artifact 判失败。

    这是计划文档第 4 层"run_test 产物缺失提交被拒"的落地口径——拒绝发生在
    产物登记纪律上，而不是另造一道提交门（偏差已记入计划文档批次 8）。
    """

    def liar(context: Any) -> Any:
        return succeeded(
            artifacts=[artifact("round-1/tuning/demo_op/rounds/2/accuracy.json", "op_accuracy")],
            metrics={"accuracy_pass": True},
        )

    env.dispatcher.registry.register("op.accuracy", liar)
    answer = _trigger(env)("accuracy")
    assert answer["ok"] is False and answer["status"] == "failed"
    assert "产物" in (answer["error"] or "")
    assert answer["used"] == 1  # 烧了：这次真的执行了，只是执行器撒了谎


def test_a_rebuild_failure_does_not_burn_the_budget(env):
    """刀8：预量重建环的编译失败不烧测量预算——只数实际执行的测量。

    27B 病灶的量具修好后，编译失败是"编辑轮的事"（修码重编），不是"测量烧了
    一发"：任务 metrics 带 failure_stage=rebuild 即不计数。判据若不收窄，一次
    编译失败就吞掉一发预算，而那次连测量子进程都没起。
    """

    def broken_build(context: Any) -> Any:
        return failed(
            "算子包编译失败：cc1: error: unrecognized option——修你的编辑再触发测量",
            "build_failed",
            metrics={"measured": False, "failure_stage": "rebuild"},
        )

    env.dispatcher.registry.register("op.accuracy", broken_build)
    trigger = _trigger(env, budget=1)
    answer = trigger("accuracy")
    assert answer["ok"] is False and answer["status"] == "failed"
    assert answer["used"] == 0  # 没测到数：预算不烧
    assert "编译" in (answer["hint"] or "")
    # 修好编辑后重测（失败记录不复用）——同一发预算还在，花在真测量上
    _register_measurement(env)
    retry = trigger("accuracy")
    assert retry["ok"] and retry["used"] == 1


def test_an_alignment_failure_does_not_burn_the_budget(env):
    """刀8 Step 2：参考对齐未过同样不烧测量预算——数值门没过就没测到数。

    与编译失败同一条纪律（failure_stage=alignment）：烧的应是编辑轮（修数值
    再测），不是测量预算。判据不收窄的话，一次对齐失败吞掉一发预算，而那次
    连测量子进程都没起。
    """

    def misaligned(context: Any) -> Any:
        return failed(
            "参考对齐未过（首个不过的 shape 8,157：cosine=0.993988、"
            "mae=0.25（容差 atol=0.001））——候选栈对该 shape 的输出偏离语义"
            "参考实现超出判据。对读 alignment_ref.json / alignment_cand.json 后"
            "修编辑再触发测量",
            "accuracy_mismatch",
            metrics={"measured": False, "failure_stage": "alignment"},
        )

    env.dispatcher.registry.register("op.accuracy", misaligned)
    trigger = _trigger(env, budget=1)
    answer = trigger("accuracy")
    assert answer["ok"] is False and answer["status"] == "failed"
    assert answer["used"] == 0  # 门没过：预算不烧
    assert "对齐" in (answer["hint"] or "")
    # 修好编辑后重测（失败记录不复用）——同一发预算还在，花在真测量上
    _register_measurement(env)
    retry = trigger("accuracy")
    assert retry["ok"] and retry["used"] == 1


def test_an_effectiveness_failure_does_not_burn_the_budget(env):
    """生效门批件：生效探针判负同样不烧测量预算——编辑没进被测栈，那次连
    旧栈读数都不该落账。

    与编译/对齐同一条纪律（failure_stage=effectiveness）：环境/构建族的病
    （env_or_build，可复活）烧的应是编辑轮，不是测量预算。拒文带期望件与
    实际加载账摘录（复活材料），hint 同步指路。
    """

    def ineffective(context: Any) -> Any:
        return failed(
            "生效门判负：编辑声明的生效件 'op_api/lib/libopapi_nn.so'（check="
            "path_suffix）未在测量进程加载账命中——编译成功不等于生效，此刻测到"
            "的读数盖的是旧栈。实际加载账（前 1 条）：/usr/local/.../opp/vendors/"
            "custom_nn_demo/libopapi_nn.so。核对三处后带新证据重提（env_or_build "
            "拒因可复活）",
            "build_failed",
            metrics={
                "measured": False,
                "failure_stage": "effectiveness",
                "expected_artifact": "op_api/lib/libopapi_nn.so",
                "check": "path_suffix",
                "ledger": [
                    "/usr/local/.../opp/vendors/custom_nn_demo/libopapi_nn.so"
                ],
            },
        )

    env.dispatcher.registry.register("op.accuracy", ineffective)
    trigger = _trigger(env, budget=1)
    answer = trigger("accuracy")
    assert answer["ok"] is False and answer["status"] == "failed"
    assert answer["used"] == 0  # 门没过：预算不烧
    assert "生效探针" in (answer["hint"] or "")
    # 修环境/改申报后重测（失败记录不复用）——同一发预算还在，花在真测量上
    _register_measurement(env)
    retry = trigger("accuracy")
    assert retry["ok"] and retry["used"] == 1


@needs_git
def test_a_changed_tree_gets_a_fresh_measurement_not_a_phantom_ok(tmp_path, repo):
    """幂等键带工作树指纹：同树复用、换树必重跑。

    键不带指纹时的死循环形状（本批次的实施修正所防）：改码后重测命中改码前
    的成功记录而"复用"——执行器不跑、产物不翻新，ok 是幻影；提交被指纹门
    拒、再测又复用，该轮永远测不到新树。
    """
    from test_executors import FakeServiceManager

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    deps = ExecutorDeps(run_dir=run_dir, services=FakeServiceManager(running=True))
    env = _build_env(run_dir, deps)
    try:
        _seed_facts(run_dir)
        _write(
            run_dir / "baseline" / "resolved.json",
            {"npu_devices": "0,1", "vllm_ascend_root": str(repo)},
        )
        (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
        calls = _register_measurement(env)
        trigger = _trigger(env)

        first = trigger("accuracy")
        assert first["ok"] and len(calls) == 1
        # 同树重测：复用成功记录（测的本来就是同一份编辑），执行器不重跑
        second = trigger("accuracy")
        assert second["ok"] and len(calls) == 1
        assert env.store.events(event_type="task_reused"), "同树复用应留复用账"
        assert second["artifacts"] == first["artifacts"], "复用也要给出读数入口"
        assert "复用" in second["hint"]
        # 换树重测：键随指纹变，必然真跑——幻影 ok 就是从这一格漏出去的
        (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
        third = trigger("accuracy")
        assert third["ok"] and len(calls) == 2, "树变了还在复用旧记录"
    finally:
        env.store.close()


# ------------------------------------------------------------ 动作目录契约


def test_run_test_maps_onto_the_existing_action_catalogue():
    """动作目录不变：run_test 只触发既有动作，两类的执行器/产物 schema 共用。

    仍在目录里且仍 internal-only（proposable=False）——agent 无权提案测量，
    新的只是触发通道；开了提案口就等于把口径的选择权交了出去。
    """
    from msagent.tuner_orchestrator.policy import actions as ac

    assert set(KIND_BY_TEST) == {"accuracy", "perf"}
    for action in KIND_BY_TEST.values():
        meta = ac.action(action)
        assert meta is not None, f"{action} 不在动作目录里"
        assert meta.proposable is False, f"{action} 变成了可提案动作"
        assert "npu" in meta.requires_resources, f"{action} 丢了 npu 资源声明"


# ------------------------------------------------------------ 执行器盖章


@needs_git
def test_pre_submit_measurement_stamps_the_worktree_fingerprint(tmp_path, repo):
    """提交前的测量（patch 未落盘）盖工作树指纹——时效绑定的起点。"""
    from test_executors import make_context
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors import patch as pt

    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    result = op_exec.accuracy(
        make_context("op.accuracy", {"op": OP, "round_no": 1, "edit_round": 1,
                                     "command": "pytest -q", "npu_devices": "0,1"}),
        deps,
    )
    assert result.ok, result.error
    record = json.loads(
        (deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").read_text(
            encoding="utf-8"
        )
    )
    # 与独立计算的工作树指纹相等（不共用调用路径的那份）
    assert record["measured_diff_sha256"] == _tree_fingerprint(deps, repo)
    assert record["measured_diff_sha256"] == pt.worktree_fingerprint(deps)


@needs_git
def test_a_committed_round_still_stamps_the_round_fingerprint(tmp_path, repo):
    """patch 在场时仍盖轮指纹——旧路径（提交后机器测量）行为一字不变。

    双轨期的验证方法第 3 层明文要求"旧路径仍工作"：章的回落只发生在
    patch 缺席的会话内测量那一段。
    """
    from test_executors import make_context
    from msagent.tuner_orchestrator.executors import operator as op_exec

    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    # 已提交的一轮：patch 与 edit 记录都在（章取这份）
    round_dir = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    committed_diff = "diff --git a/kernel.py b/kernel.py\n--- a/kernel.py\n+++ b/kernel.py\n@@ -1 +1 @@\n-def f():\n-    return 1\n+def f():\n+    return 99\n"
    # patch.diff 裸文本落盘（_write 会把字符串 JSON 化——真机 op.edit 落的是裸
    # diff，刀8 的触面解析按 diff --git 文件头逐行认，JSON 串会被判触面为空）
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "patch.diff").write_text(committed_diff, encoding="utf-8")
    _write(round_dir / "edit.json", {"tree": str(repo), "variable": "tile_size"})
    # 工作树另有改动（与提交的 patch 不同）——若回落被误触发，两个指纹会相等
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    result = op_exec.accuracy(
        make_context("op.accuracy", {"op": OP, "round_no": 1, "edit_round": 1,
                                     "command": "pytest -q", "npu_devices": "0,1"}),
        deps,
    )
    assert result.ok, result.error
    record = json.loads((round_dir / "accuracy.json").read_text(encoding="utf-8"))
    assert record["measured_diff_sha256"] == om.round_edit_fingerprint(round_dir)
    assert record["measured_diff_sha256"] != _tree_fingerprint(deps, repo)


@needs_git
def test_a_clean_tree_measures_with_a_null_stamp(tmp_path, repo):
    """干净树上测量：章为 None（无可归因的编辑）——按未测处理，不造指纹。"""
    from test_executors import make_context
    from msagent.tuner_orchestrator.executors import operator as op_exec

    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    result = op_exec.accuracy(
        make_context("op.accuracy", {"op": OP, "round_no": 1, "edit_round": 1,
                                     "command": "pytest -q", "npu_devices": "0,1"}),
        deps,
    )
    assert result.ok, result.error
    record = json.loads(
        (deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").read_text(
            encoding="utf-8"
        )
    )
    assert record["measured_diff_sha256"] is None


@needs_git
def test_perf_stamps_the_worktree_fingerprint_the_same_way(tmp_path, repo):
    """perf 的章与 accuracy 同款（两处是同两条线）：提交前回落工作树指纹。"""
    from test_executors import make_context
    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors import patch as pt

    def fake_result_saver(args: list, _output: Any) -> tuple[int, str, str]:
        values = dict(zip(args[::2], args[1::2]))
        out = Path(str(values["--output"]))
        out.mkdir(parents=True, exist_ok=True)
        variant = str(values["--variant"])
        _write(
            out / f"{variant}_event_test.json",
            {
                "op": str(values["--op"]),
                "variant": variant,
                "kernel_avg_us": float(values["--kernel-avg-us"]),
                "status": "ok",
            },
        )
        return 0, "", ""

    deps = _git_deps(
        tmp_path,
        {
            "<direct>": lambda cmd, o: (0, "123.4us\n", ""),
            "result_saver.py": fake_result_saver,
        },
    )
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    base = deps.run_dir / "round-1" / "tuning" / OP
    _write(
        base / "scope.json",
        {
            "op": OP,
            "timing_direction": "lower",
            "timing": {"method": "event", "warmup": 1, "repeat": 2},
            "benchmark_command": "bench --run",
            "timing_regex": r"(\d+\.?\d*)us",
            "cwd": str(repo),
            "soc": "910B4",
            "mode": "board",
        },
    )
    (base / "baseline").mkdir(parents=True, exist_ok=True)
    _write(
        base / "baseline" / "baseline_event_20261027T000000Z.json",
        {"op": OP, "variant": "baseline", "kernel_avg_us": 250.0, "status": "ok"},
    )
    result = op_exec.perf(
        make_context("op.perf", {"op": OP, "round_no": 1, "edit_round": 1,
                                 "cwd": str(repo), "npu_devices": "0,1"}),
        deps,
    )
    assert result.ok, result.error
    marker = json.loads((base / "rounds" / "1" / "perf.json").read_text(encoding="utf-8"))
    assert marker["measured"] is True
    assert marker["measured_diff_sha256"] == pt.worktree_fingerprint(deps)
    # 精度未测：perf 把缺失的精度结论记为 fail（"没测到"不等于"测过且通过"）
    assert marker["speedup_pct"] is not None


# ------------------------------------------------------------ 提交校验


@needs_git
def test_edit_refused_when_the_tree_changed_after_measuring(tmp_path, repo):
    """测的是 A、提交的是 A′：拒，且拒在写 patch 之前——现场不破坏。"""
    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    round_dir = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    # 会话内测过 A（章是测量时刻的工作树指纹）
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    stamp = _tree_fingerprint(deps, repo)
    _write(round_dir / "accuracy.json", {"pass": True, "exit_code": 0,
                                          "measured_diff_sha256": stamp})
    # 测完又改了码（A′）——数字与改动的对应关系已被偷换
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    result = _edit(deps, variable="tile_size")
    assert result.ok is False
    assert result.error_class == ERROR_CONTRACT
    assert "测量后工作树已变化" in result.error
    assert "accuracy.json" in result.error
    assert "run_test" in result.error  # 拒绝里要有出路：先重测再提交
    # 出路必须可执行（0045/0046 两代会话读懂拒绝却不行动——心智模型停在旧
    # 顺序循环）：点名调用形态、说破「提交不触发代跑」、kind 跟失配清单走
    assert 'run_tool(tool_name="run_test"' in result.error
    assert '{"kind": "accuracy"}' in result.error
    assert "提交不会触发控制面测量" in result.error
    assert not (round_dir / "patch.diff").exists(), "拒了的提交不该改动轮目录现场"


@needs_git
def test_a_stale_perf_record_refuses_the_same_way(tmp_path, repo):
    """perf 半边失配同样拒——两条产物线是同一个时效绑定。"""
    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    round_dir = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    _write(round_dir / "perf.json", {"measured": True,
                                     "measured_diff_sha256": "0" * 64})
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    result = _edit(deps)
    assert result.ok is False
    assert "测量后工作树已变化" in result.error and "perf.json" in result.error
    assert '{"kind": "perf"}' in result.error  # kind 跟失配清单走：perf 半边教 perf


@needs_git
def test_missing_or_unstamped_records_refuse_until_remeasured(tmp_path, repo):
    """缺半边拒收（②翻面，10-29 拍板）：混合提交与无章产物都不放行。

    双轨兜底（缺的那半边由机器补测）随九态撤而退役——机器不再代跑测量，
    「为省一次复测而放行混合提交」的口子一并关上。拒收指路 run_test：缺
    accuracy 教 accuracy、缺 perf 教 perf，测完重提即消除。章为 None（无可
    归因改动时测的）按未测处理，同拒。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT

    deps = _git_deps(tmp_path)
    _resolved(deps, repo)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    stamp = _tree_fingerprint(deps, repo)

    # 混合提交：accuracy 章新鲜、perf 整个缺席——拒，指路补 perf
    round_dir = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "1"
    _write(round_dir / "accuracy.json", {"pass": True, "exit_code": 0,
                                          "measured_diff_sha256": stamp})
    result = _edit(deps, variable="tile_size")
    assert result.ok is False and result.error_class == ERROR_CONTRACT
    assert "同指纹的 perf 读数" in result.error
    assert '{"kind": "perf"}' in result.error
    assert not (round_dir / "patch.diff").exists()  # 拒收不动轮目录现场

    # 无章（旧产物/无可归因改动时测的）——按未测拒，指路补 accuracy
    (repo / "kernel.py").write_text("def f():\n    return 4\n", encoding="utf-8")
    round_dir = deps.run_dir / "round-1" / "tuning" / OP / "rounds" / "2"
    _write(round_dir / "accuracy.json", {"pass": True, "exit_code": 0,
                                          "measured_diff_sha256": None})
    # edit_round=2：state 缺席时回落 params，指到第 2 轮的产物（无章那份）
    result = _edit(deps, variable="unroll", edit_round=2)
    assert result.ok is False and result.error_class == ERROR_CONTRACT
    assert "同指纹的精度记录" in result.error
    assert '{"kind": "accuracy"}' in result.error


# ------------------------------------------------------------ 整环：测→交→机器接管


@needs_git
def test_the_whole_loop_from_trigger_to_machine_takeover(tmp_path, repo):
    """真执行器经触发器跑通整环：测（会话内）→ 交（先测后提）→ 机器接管。

    同一性在这条用例里是"跑出来"的而非"声明出来"的：触发器构造的任务落进
    同一个注册表、被同一个 ``operator.accuracy`` 执行、写同一份产物 schema；
    提交后的轮指纹与测量章相等，机器的冻结输入带上 ``accuracy_pass`` 与
    ``perf_measured``——不再重测（双轨兜底退役后，perf 半边由会话补测重提
    闭环，拒收是环上的第一站而非终局）。
    """
    from test_executors import FakeServiceManager, make_context

    from msagent.tuner_orchestrator.executors import operator as op_exec
    from msagent.tuner_orchestrator.executors import patch as pt
    from msagent.tuner_orchestrator.executors import proposal

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=_RealGitScripts({"<direct>": lambda cmd, o: (0, "ok", "")}),
        services=FakeServiceManager(running=True),
    )
    env = _build_env(run_dir, deps)
    try:
        # plan 的 work_dir 指真仓：真执行器的 ``_work_dir`` 对归一出的路径做
        # 存在性校验，虚构目录会以契约失败拦在子进程之前
        _seed_facts(
            run_dir,
            edit_round=1,
            plan={"work_dir": str(repo), "accuracy_command": "pytest -q tests/"},
        )
        _write(
            run_dir / "baseline" / "resolved.json",
            {"npu_devices": "0,1", "vllm_ascend_root": str(repo)},
        )
        # agent 在工程仓里写下了改动
        (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
        env.dispatcher.registry.register(
            "op.accuracy", lambda ctx: op_exec.accuracy(ctx, deps)
        )

        answer = _trigger(env)("accuracy")
        assert answer["ok"], answer
        assert answer["artifacts"] == [
            "round-1/tuning/demo_op/rounds/1/accuracy.json"
        ]
        record = json.loads(
            (run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "accuracy.json").read_text(
                encoding="utf-8"
            )
        )
        assert record["measured_diff_sha256"] == pt.worktree_fingerprint(deps)

        # 只测了一边就交：perf 半边拒收——先测后提的环上第一站
        result = proposal.edit(
            make_context("op.edit", {"op": OP, "variable": "A+B 原子组"}), deps
        )
        assert result.ok is False and "同指纹的 perf 读数" in result.error

        # 会话补测 perf（真落产物带章），原样重提——接纳
        stamp = pt.worktree_fingerprint(deps)
        _write(
            run_dir / "round-1" / "tuning" / OP / "rounds" / "1" / "perf.json",
            {"measured": True, "measured_diff_sha256": stamp},
        )
        result = proposal.edit(
            make_context("op.edit", {"op": OP, "variable": "A+B 原子组"}), deps
        )
        assert result.ok, result.error

        # 机器接管的两半都在：成功行在账上（done 门）、章对得上账（产物背书门）
        assert any(
            row["kind"] == "op.accuracy"
            for row in env.store.tasks_by_state("succeeded")
        )
        inputs = om.freeze_op_inputs(
            run_dir / "round-1" / "tuning" / OP,
            op_state=om.CRITIC_GATE,
            edit_round=1,
        )
        assert inputs["accuracy_pass"] is True, "会话读数没有流过：机器会重测一次"
        assert inputs["perf_measured"] is True
    finally:
        env.store.close()


# ------------------------------------------------------------ 提示词渲染


def test_the_edit_test_loop_section_renders_only_while_awaiting_op_edit():
    """改-测循环一节只在等 op.edit 时渲染——别处渲染是指示噪音。

    该等待只发生在 OPERATOR_TUNING 的 operator 会话，角色面天然正确；这里
    钉的是"等别的提案时不渲染"（op.plan 期间没有 run_test 可用——它只在
    CANDIDATE_EDIT 里可用）。
    """
    from test_projection_and_prompts import _section_pending_text_for

    text = _section_pending_text_for(om.CANDIDATE_EDIT)
    assert "改-测循环" in text
    assert 'run_test(kind="accuracy")' in text  # 写明怎么调（真机第三撞的教训）
    assert "先 accuracy 后 perf" in text  # 精度先行
    assert "测完别再改码" in text  # 时效绑定的纪律提前说
    for other in (om.OP_BASELINE, om.CRITIC_GATE, om.REJECT):
        assert "改-测循环" not in _section_pending_text_for(other)
