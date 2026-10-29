"""caller_scan 触发通道的测试（⑥d：调用方反查的会话内通道）。

覆盖 `tasks/caller_tools.py`（触发器：状态/预算/无事实三门 + 派发全链 + 幂等按
采集纪元换账）与 `executors/operator.py` 的 `caller_scan`（grep 执行器：标识符
边界、黑名单目录、截断护栏、work_dir 锚定与缺树拒收），以及动作目录映射。

真机背景（P2.7 清点 #8）：机制②（调用方 grep 反查）不在 REQUEST 五 kind 里，
会话自己也没有树面——115 serial 6 若走机制②即预期撞 policy_denial 或绕行。
⑥d 裁「给通道」：agent 调、机器执行、产出落盘。本文件钉三面——执行器扫对
东西、触发器把住门、幂等随采集纪元（同词同 plan 复用、换 plan 必真跑）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from msagent.tuner_orchestrator.executors import operator as op_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.caller_tools import (
    CALLER_SCAN_BUDGET,
    CallerTools,
)
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

OP = "Greater"

# 触发器应答的键集：多一个键是转述了不该转述的东西，少一个键是藏了 agent 要用的
# 事实——**清单不在其中**（逐条命中在产物里，与 bound 初筛同一条防自证纪律）
ANSWER_KEYS = {
    "ok",
    "status",
    "tool",
    "task_id",
    "artifacts",
    "error",
    "hint",
    "used",
    "budget",
}

# 工程树的源面：两处真引用 + 一处长符号（不得命中）+ 黑名单目录与二进制（跳过）
A_PY = (
    "from torch import Greater\n"
    "\n"
    "def run(a, b):\n"
    "    return Greater(a, b) > 0\n"
    "\n"
    "\n"
    "def other(a, b):\n"
    "    return GreaterOrEqual(a, b)\n"
)
B_PY = "out = torch.Greater(x, y)\n"
TOKEN_PY = "token_bin_counts = counts[mask]\n"


# ---------------------------------------------------------------- 脚手架


def _write(path: Path, payload: Any) -> None:
    """入：``path``、``payload``。出：无（建父目录并写出 JSON）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _src_tree(tmp_path: Path) -> Path:
    """出：一棵带真引用、长符号、黑名单目录与二进制的工程树。"""
    tree = tmp_path / "vllm-ascend"
    (tree / "deep").mkdir(parents=True)
    (tree / "a.py").write_text(A_PY, encoding="utf-8")
    (tree / "deep" / "b.py").write_text(B_PY, encoding="utf-8")
    (tree / "token.py").write_text(TOKEN_PY, encoding="utf-8")
    (tree / ".git").mkdir()
    (tree / ".git" / "config").write_text("[core]\nGreater\n", encoding="utf-8")
    (tree / "__pycache__").mkdir()
    (tree / "__pycache__" / "a.pyc").write_bytes(b"\x00\x01Greater\xff\xfe")
    (tree / "blob.bin").write_bytes(b"\x00\x01Greater\xff\xfe")
    return tree


def _seed_plan(run_dir: Path, *, work_dir: Any) -> Path:
    """出：round-1/tuning/<op>/plan.json 的落盘路径（work_dir 原样记入）。"""
    path = run_dir / "round-1" / "tuning" / OP / "plan.json"
    _write(path, {"work_dir": str(work_dir)})
    return path


class _Env(NamedTuple):
    """一套可反查的环境：run 目录、状态事实、派发器、依赖。"""

    run_dir: Path
    store: StateStore
    dispatcher: Dispatcher
    deps: ExecutorDeps
    tree: Path


def _build_env(run_dir: Path, deps: ExecutorDeps, tree: Path) -> _Env:
    """出：注册了真 caller_scan 执行器的派发环境（门禁/产物登记都是真的）。

    caller_scan 是纯 Python grep，不需要卡也不需要脚本层——真执行器直接接上，
    连执行面都是真的。
    """
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    registry.register(
        "op.caller_scan", lambda ctx: op_exec.caller_scan(ctx, deps)
    )
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    dispatcher = Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)
    return _Env(run_dir, store, dispatcher, deps, tree)


def _seed_facts(
    run_dir: Path,
    tree: Path,
    *,
    op_state: str = om.CANDIDATE_EDIT,
    selected: bool = True,
) -> None:
    """摆好反查要读的全部事实——全部是产物文件，与投影同源。"""
    _write(run_dir / "state" / "op-r1.json", {"op_state": op_state, "edit_round": 1})
    _write(
        run_dir / "round-1" / "hotspots.json",
        {
            "round": 1,
            "candidates": [
                {
                    "op": OP,
                    "status": "selected" if selected else "pending",
                    "score_pct": 13.3,
                }
            ],
        },
    )
    _seed_plan(run_dir, work_dir=str(tree))


@pytest.fixture
def env(tmp_path: Path):
    """出：树、事实与派发链全真的反查环境。"""
    tree = _src_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    deps = ExecutorDeps(run_dir=run_dir)
    _seed_facts(run_dir, tree)
    instance = _build_env(run_dir, deps, tree)
    try:
        yield instance
    finally:
        instance.store.close()


def _tools(env: _Env, *, budget: int = CALLER_SCAN_BUDGET) -> CallerTools:
    """出：绑定到该环境的触发器（预算随实例走）。"""
    return CallerTools(
        deps=env.deps,
        store=env.store,
        dispatcher=env.dispatcher,
        run_dir=env.run_dir,
        phase=pm.OPERATOR_TUNING,
        round_no=1,
        budget=budget,
    )


def _refusals(env: _Env, *, reason: str) -> list[dict]:
    """出：事件流里该原因的 caller_scan_refused 记录（#55：拒绝也留痕）。"""
    rows = env.store.events(event_type="caller_scan_refused")
    return [
        row["payload"]
        for row in rows
        if row["payload"].get("reason") == reason
    ]


# ------------------------------------------------------- 执行器（grep 面）


def _run_scan(
    tmp_path: Path, params: dict[str, Any]
) -> tuple[Any, Path]:
    """出：``(结果, run 目录)``——不走派发直接调执行器（执行面单测）。"""
    run_dir = tmp_path / "tuner-demo"
    deps = ExecutorDeps(run_dir=run_dir)
    task = Task(task_id="t1", kind="op.caller_scan", params=params)
    result = op_exec.caller_scan(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    return result, run_dir


def test_scan_finds_call_sites_and_skips_noise(tmp_path):
    """命中给全 文件/行号/命中行；长符号不命中，黑名单目录与二进制跳过。

    边界匹配是反查的语义根基：``Greater`` 要找到 ``torch.Greater(x, y)`` 的
    调用点，但不能把 ``GreaterOrEqual`` 也算成它的调用方——清单多一条假调用，
    机制②的判断就错一条。
    """
    tree = _src_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    _seed_plan(run_dir, work_dir=str(tree))
    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert result.ok, result.error
    rel = result.artifacts[0]["path"]
    payload = json.loads((run_dir / rel).read_text(encoding="utf-8"))
    assert payload["term"] == OP and payload["op"] == OP
    got = [(m["file"], m["line"]) for m in payload["matches"]]
    assert got == [("a.py", 1), ("a.py", 4), ("deep/b.py", 1)], got
    # .git/__pycache__ 目录被剪掉、blob.bin 解不开 UTF-8：账上只有三份真源码
    # （token.py 扫了但不命中——扫过不等于命中，正是 files_scanned 的语义）
    assert payload["files_scanned"] == 3
    assert payload["truncated"] is False


def test_a_term_gets_its_own_file_not_the_ops(tmp_path):
    """换词即换文件（按词哈希隔离）：多份清单并存互不覆写——产物层按 sha
    登记内容，同路径改写就是「已登记产物不可改写」要拦的形态。"""
    tree = _src_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    _seed_plan(run_dir, work_dir=str(tree))
    result, _ = _run_scan(
        tmp_path, {"op": OP, "round_no": 1, "term": "token_bin_counts"}
    )
    assert result.ok, result.error
    base = run_dir / "round-1" / "tuning" / OP
    term_file = base / op_exec.caller_scan_filename("token_bin_counts")
    op_file = base / op_exec.caller_scan_filename(OP)
    assert term_file.is_file()
    assert not op_file.exists(), "算子名的清单还没查过，不该有文件"
    payload = json.loads(term_file.read_text(encoding="utf-8"))
    assert payload["term"] == "token_bin_counts"
    assert [m["file"] for m in payload["matches"]] == ["token.py"]


def test_a_missing_work_dir_refuses_with_the_fix(tmp_path):
    """plan 没落 work_dir（或缺 plan.json）即拒收，拒绝文案带修法——反查没有
    树可查不是含糊的失败，是「重提 op.plan 带 work_dir」能修的缺口。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "tuning" / OP).mkdir(parents=True)

    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert not result.ok
    assert "work_dir" in result.error and "op.plan" in result.error

    _seed_plan(run_dir, work_dir="")
    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert not result.ok
    assert "work_dir" in result.error


def test_a_relative_work_dir_anchors_to_the_run_dir(tmp_path):
    """相对路径的 work_dir 先锚 run 目录再核（115 serial 8 的教训在反查面同款）：
    树物理上在 run 目录内，会话按其视角记了相对形态——裸解析按进程 cwd 判成
    「树不在」就是对世界说假话。"""
    run_dir = tmp_path / "tuner-demo"
    clone = run_dir / "cann-src" / "ops-math"
    clone.mkdir(parents=True)
    (clone / "wrapper.py").write_text("out = Greater(a, b)\n", encoding="utf-8")
    _seed_plan(run_dir, work_dir="cann-src/ops-math")

    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert result.ok, result.error
    rel = result.artifacts[0]["path"]
    payload = json.loads((run_dir / rel).read_text(encoding="utf-8"))
    assert payload["work_dir"] == str(clone.resolve())
    assert payload["match_count"] == 1


def test_a_gone_tree_fails_as_environment_not_contract(tmp_path):
    """plan 记的树不在盘上：环境问题如实报（不是 agent 可修的缺口）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1" / "tuning" / OP).mkdir(parents=True)
    _seed_plan(run_dir, work_dir=str(tmp_path / "no-such-tree"))

    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert not result.ok
    assert "work_dir" in result.error or "目录" in result.error


def test_the_match_cap_truncates_and_says_so(tmp_path, monkeypatch):
    """命中护栏：清单是判读用的样本不是全量镜像，封顶即截断并如实标记。"""
    monkeypatch.setattr(op_exec, "_CALLER_SCAN_MAX_MATCHES", 2)
    tree = _src_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    _seed_plan(run_dir, work_dir=str(tree))
    result, _ = _run_scan(tmp_path, {"op": OP, "round_no": 1})
    assert result.ok, result.error
    assert result.metrics["matches"] == 2
    assert result.metrics["truncated"] is True


# ------------------------------------------------------- 触发通道（门面）


def test_the_full_chain_lands_the_roster_and_answers_without_it(env):
    """全链：状态门放行 → 真派发 → 清单落盘 → 应答只带路径不带清单；事件
    ``caller_scan_triggered`` 留痕（term 缺省记算子名）。"""
    answer = _tools(env).scan()
    assert answer["ok"], answer["error"]
    assert answer["status"] == "succeeded"
    assert set(answer) == ANSWER_KEYS
    assert answer["tool"] == "caller_scan"
    rel = answer["artifacts"][0]
    payload = json.loads((env.run_dir / rel).read_text(encoding="utf-8"))
    assert payload["match_count"] == 3
    assert "get_artifact" in answer["hint"]
    events = env.store.events(event_type="caller_scan_triggered")
    assert events and events[-1]["payload"]["term"] == OP
    assert answer["used"] == 1


def test_other_substates_refuse_and_leave_a_trace(env):
    """状态门：BOUND_ANALYSIS 与 CANDIDATE_EDIT 之外拒收（与 bound 工具同款
    门），拒绝也落 ``caller_scan_refused``——「证据不在渲染面＝不存在」。"""
    _seed_facts(env.run_dir, env.tree, op_state=om.CRITIC_GATE)
    answer = _tools(env).scan()
    assert answer["ok"] is False
    assert answer["status"] == "refused"
    assert "BOUND_ANALYSIS" in answer["error"]
    assert _refusals(env, reason="state")
    assert answer["used"] == 0


def test_the_budget_cap_refuses_the_next_call(env):
    """预算门：限额内换词即新任务，满了再按拒收且不派发（重按只烧预算的
    对面——按都没按上就不烧）。"""
    tools = _tools(env)
    assert tools.scan()["ok"]
    assert tools.scan("token_bin_counts")["ok"]
    assert tools.scan("mask")["ok"]
    fourth = tools.scan("anything_else")
    assert fourth["ok"] is False and fourth["status"] == "refused"
    assert fourth["used"] == 3
    assert _refusals(env, reason="budget")


def test_no_selected_candidate_refuses(env):
    """无选中算子即拒：这是状态不一致，指引是核对事实而不是猜。"""
    _seed_facts(env.run_dir, env.tree, selected=False)
    answer = _tools(env).scan()
    assert answer["ok"] is False
    assert "status=selected" in answer["error"] or "选不出" in answer["error"]
    assert _refusals(env, reason="no_facts")


def test_the_same_term_under_the_same_epoch_reuses(env):
    """幂等：同词同 plan 纪元复用上次清单（``task_reused`` 留痕），复用应答里
    产物路径由触发层重建——读数的入口不能因为复用而消失（run_test 同款兜底）。"""
    tools = _tools(env)
    first = tools.scan()
    assert first["ok"]
    second = tools.scan()
    assert second["ok"], second["error"]
    assert "复用" in second["hint"]
    assert second["artifacts"] == first["artifacts"]
    reused = env.store.events(event_type="task_reused")
    assert reused, "同词同纪元该复用，而不是真跑第二次"


def test_a_new_plan_epoch_re_runs_instead_of_reusing(env):
    """换 plan（重提 op.plan：树或口径变了）纪元变即必真跑——不带纪元则换树
    后的反查命中旧成功，agent 拿到的是旧树调用面的幻影（⑥b 同款防线）。"""
    tools = _tools(env)
    assert tools.scan()["ok"]
    plan = env.run_dir / "round-1" / "tuning" / OP / "plan.json"
    stamp = plan.stat().st_mtime + 10
    os.utime(plan, (stamp, stamp))
    answer = tools.scan()
    assert answer["ok"], answer["error"]
    assert "复用" not in answer["hint"]
    reused = env.store.events(event_type="task_reused")
    assert not reused, "纪元变了还复用＝旧树幻影"


def test_a_task_layer_refusal_burns_budget_and_carries_the_fix(env):
    """执行器拒收（plan 缺 work_dir）如实回传 error（带修法），并且烧预算——
    触发过就是烧过，与 run_test 的「跑过才计数」同一条口径。"""
    _seed_plan(env.run_dir, work_dir="")
    answer = _tools(env).scan()
    assert answer["ok"] is False
    assert "op.plan" in answer["error"]
    assert answer["used"] == 1
    assert "修正后重试" in answer["hint"]


def test_caller_scan_maps_onto_the_action_catalogue():
    """通道不造新账：``op.caller_scan`` 在动作目录里 internal-only、只在
    OPERATOR_TUNING——agent 无权提案它，与 op.bound_analyze 同一条纪律。"""
    meta = ac.action("op.caller_scan")
    assert meta is not None
    assert meta.proposable is False, "反查不可提案——执行权在代码侧"
    assert pm.OPERATOR_TUNING in meta.phase_scope
    assert not meta.requires_resources, "grep 不要租约，别占卡"
