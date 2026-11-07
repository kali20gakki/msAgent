"""analysis_run 触发通道的测试（analyst 放宽刀：分析实验沙箱）。

覆盖 ``tasks/lab_tools.py``（触发器：契约校验/预算门 + 派发全链 + 幂等按输入
内容换账）与 ``executors/lab.py``（沙箱执行器：落盘与执行、env 洗刷、脚本
失败＝服务成功、毕即查双守护〔已登记产物 sha 与已知工程树 porcelain〕、保留
清理），以及动作目录与角色装配映射。

设计背景（11-08 用户拍板「要放宽」）：分析计算放开（CPU 沙箱、读侧开放
run 目录）×测量不放开（env 无卡、测量仍只在控制面）。本文件钉三面——沙箱
真的能算（读得着交付件、产物与留档都在）、门真的把得住（契约/预算/幂等）、
主权纪律真的在应答里（成功 hint 提醒 score_pct 仍引自控制面采集件）。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.executors import lab as lab_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.resources.leases import ResourceManager
from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
from msagent.tuner_orchestrator.state.store import StateStore
from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry
from msagent.tuner_orchestrator.tasks.lab_tools import (
    LAB_RUN_BUDGET,
    LabTools,
    validate_lab_inputs,
)
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

OP = "Greater"

# 触发器应答的键集：多一个键是转述了不该转述的东西，少一个键是藏了 agent 要用
# 的事实。**沙箱五键预览在其中**——与 bound/caller 的「清单不回传」相反：沙箱
# 输出是 agent 自算推演不是控制面测量，防自证纪律不适用（设计定谳，非疏漏）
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
PREVIEW_KEYS = {
    "exit_code",
    "timed_out",
    "duration_sec",
    "stdout_tail",
    "stderr_tail",
}

# 成功脚本：读 run 目录里的交付件（读侧开放的实证）、在沙箱里写产物、stdout
# 出汇总——一条脚本把沙箱的三件事全走到
SCRIPT_OK = (
    "import json\n"
    "rows = open('../../round-1/data.csv', encoding='utf-8')"
    ".read().strip().splitlines()\n"
    "total = sum(float(r.split(',')[1]) for r in rows)\n"
    "open('roofline.csv', 'w', encoding='utf-8')"
    ".write(f'arithmetic_intensity,{total / len(rows)}\\n')\n"
    "print(json.dumps({'rows': len(rows), 'total': total}))\n"
)
DATA_CSV = "matmul,10.0\ntranspose,3.0\nconcat,2.5\n"

# 失败脚本：非零退出＋stderr 有货——服务语义下这仍是 succeeded（内容归迭代）
SCRIPT_FAIL = "import sys\nprint('boom', file=sys.stderr)\nsys.exit(3)\n"

# 超时脚本：睡 5s 配 timeout_sec=1
SCRIPT_SLEEP = "import time\ntime.sleep(5)\nprint('never')\n"

# env 洗刷探针：两条 env 不符即非零退
SCRIPT_ENV = (
    "import os, sys\n"
    "sys.exit(0 if (os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '' "
    "and os.environ.get('PYTHONDONTWRITEBYTECODE') == '1') else 3)\n"
)


# ---------------------------------------------------------------- 脚手架


def _write(path: Path, payload: Any) -> None:
    """入：``path``、``payload``。出：无（建父目录并写出 JSON）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _git(cwd: Path, *args: str) -> None:
    """跑一条 git 命令（真仓——净树守护的判据就是 git status，桩验不了）。"""
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def _git_tree(tmp_path: Path) -> Path:
    """出：一棵带一次提交的干净工程树（已知树的守护士兵盯的就是这种树）。"""
    tree = tmp_path / "engine"
    tree.mkdir()
    (tree / "kernel.py").write_text("value = 1\n", encoding="utf-8")
    _git(tree, "init", "-q", "-b", "main")
    _git(tree, "add", "-A")
    _git(
        tree,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "-q",
        "-m",
        "init",
    )
    return tree


def _seed_plan(run_dir: Path, *, work_dir: Any) -> None:
    """落 round-1/tuning/<op>/plan.json（已知树的登记面）。"""
    _write(
        run_dir / "round-1" / "tuning" / OP / "plan.json",
        {"work_dir": str(work_dir)},
    )


class _Env(NamedTuple):
    """一套可实验的环境：run 目录、状态、派发器、产物登记。"""

    run_dir: Path
    store: StateStore
    dispatcher: Dispatcher
    deps: ExecutorDeps
    artifacts: ArtifactStore


def _build_env(run_dir: Path, deps: ExecutorDeps) -> _Env:
    """出：注册了真 analysis.run 执行器的派发环境（门禁/幂等/产物登记都真）。"""
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    registry.register(
        "analysis.run", lambda ctx: lab_exec.run_lab(ctx, deps)
    )
    resources = ResourceManager()
    artifacts = ArtifactStore(store.run_dir, store)
    dispatcher = Dispatcher(store.run_dir, store, resources, registry, artifacts=artifacts)
    return _Env(run_dir=run_dir, store=store, dispatcher=dispatcher, deps=deps, artifacts=artifacts)


@pytest.fixture
def env(tmp_path: Path):
    """出：派发链与读侧事实全真的沙箱环境（analyst 在 ATTRIBUTION 调起）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "round-1").mkdir(parents=True)
    (run_dir / "round-1" / "data.csv").write_text(DATA_CSV, encoding="utf-8")
    deps = ExecutorDeps(run_dir=run_dir)
    instance = _build_env(run_dir, deps)
    try:
        yield instance
    finally:
        instance.store.close()


def _tools(env: _Env, *, budget: int = LAB_RUN_BUDGET) -> LabTools:
    """出：绑定到该环境的触发器（预算随实例走）。"""
    return LabTools(
        deps=env.deps,
        store=env.store,
        dispatcher=env.dispatcher,
        run_dir=env.run_dir,
        phase=pm.ATTRIBUTION,
        round_no=1,
        budget=budget,
    )


def _refusals(env: _Env, *, reason: str) -> list[dict]:
    """出：事件流里该原因的 analysis_run_refused 记录（#55：拒绝也留痕）。"""
    rows = env.store.events(event_type="analysis_run_refused")
    return [
        row["payload"]
        for row in rows
        if row["payload"].get("reason") == reason
    ]


def _run_lab(
    run_dir: Path, task_id: str, params: dict[str, Any], artifacts: Any = None
):
    """出：``TaskResult``——不走派发直接调执行器（执行面单测）。

    ``artifacts`` 给 None 时以空 extra 调用（产物守护退化为不比对——守护
    「不得反噬实验」的那一侧由带真 ArtifactStore 的用例钉）。
    """
    deps = ExecutorDeps(run_dir=run_dir)
    task = Task(task_id=task_id, kind="analysis.run", params=params)
    extra = {"artifacts": artifacts} if artifacts is not None else {}
    return lab_exec.run_lab(RunnerContext(task=task, run_dir=run_dir, extra=extra), deps)


def _lab_result(run_dir: Path, task_id: str) -> dict[str, Any]:
    """出：该实验落盘的 lab_result.json 全文。"""
    return json.loads(
        (run_dir / "analysis-lab" / task_id / "lab_result.json").read_text(
            encoding="utf-8"
        )
    )


# ------------------------------------------------------- 执行器（沙箱面）


def test_a_run_reads_the_run_dir_writes_only_the_sandbox(tmp_path):
    """成功弧全链：读侧开放 run 目录（脚本能读 round-1 的交付件）、写侧只在
    沙箱（产物落实验目录）、留档完整（files sha256、outputs 清单、stdout）。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1").mkdir(parents=True)
    (run_dir / "round-1" / "data.csv").write_text(DATA_CSV, encoding="utf-8")

    result = _run_lab(
        run_dir,
        "r001-analysis.run-0001",
        {"files": {"roof.py": SCRIPT_OK}, "entry": "roof.py", "timeout_sec": 30},
    )
    assert result.ok, result.error
    assert result.metrics["exit_code"] == 0
    assert result.metrics["timed_out"] is False
    assert result.metrics["output_files"] == 1
    assert result.metrics["lab_result"] == (
        "analysis-lab/r001-analysis.run-0001/lab_result.json"
    )
    # 沙箱产物真在盘上，内容是脚本的推演
    roofline = run_dir / "analysis-lab" / "r001-analysis.run-0001" / "roofline.csv"
    assert roofline.read_text(encoding="utf-8").startswith("arithmetic_intensity,")

    payload = _lab_result(run_dir, "r001-analysis.run-0001")
    entry = payload["files"][0]
    assert entry["name"] == "roof.py"
    assert entry["sha256"] == hashlib.sha256(SCRIPT_OK.encode()).hexdigest()
    assert payload["outputs"] == [
        {
            "name": "roofline.csv",
            "size_bytes": roofline.stat().st_size,
            "sha256": hashlib.sha256(roofline.read_bytes()).hexdigest(),
        }
    ]
    assert '"rows": 3' in payload["stdout"]
    # 本用例没登记任何已知树：守护如实记 no_known_trees（round-1 首归因的常态）
    assert payload["tree_guard"] == "no_known_trees"


def test_a_failing_script_is_a_service_success(tmp_path):
    """非零退出＝服务成功：沙箱跑完了，退出码与 stderr 进 metrics 供迭代——
    失败计数与重试都不该为一个脚本 bug 起舞（改内容重提即新任务）。"""
    run_dir = tmp_path / "tuner-demo"
    result = _run_lab(
        run_dir,
        "t1",
        {"files": {"bad.py": SCRIPT_FAIL}, "entry": "bad.py"},
    )
    assert result.ok, "脚本非零退＝服务成功，不是任务失败"
    assert result.metrics["exit_code"] == 3
    assert "boom" in result.metrics["stderr_tail"]
    payload = _lab_result(run_dir, "t1")
    assert payload["exit_code"] == 3 and payload["timed_out"] is False


def test_a_timed_out_script_is_a_service_success(tmp_path):
    """超时＝服务成功（timed_out 留痕）：CPU 分析脚本的死循环不该烧重试预算。"""
    run_dir = tmp_path / "tuner-demo"
    started = time.monotonic()
    result = _run_lab(
        run_dir,
        "t1",
        {"files": {"loop.py": SCRIPT_SLEEP}, "entry": "loop.py", "timeout_sec": 1},
    )
    elapsed = time.monotonic() - started
    assert result.ok
    assert result.metrics["timed_out"] is True
    assert result.metrics["exit_code"] is None
    assert elapsed < 5, "超时该在 timeout_sec 附近杀掉，不是陪跑满 5s"
    assert _lab_result(run_dir, "t1")["timed_out"] is True


def test_the_sandbox_env_is_scrubbed(tmp_path):
    """env 洗刷真落地：无卡（ASCEND_RT_VISIBLE_DEVICES 清空）＋
    PYTHONDONTWRITEBYTECODE——脚本侧探针不满足即非零退。"""
    run_dir = tmp_path / "tuner-demo"
    result = _run_lab(
        run_dir,
        "t1",
        {"files": {"probe.py": SCRIPT_ENV}, "entry": "probe.py"},
    )
    assert result.ok, result.metrics
    assert result.metrics["exit_code"] == 0, result.metrics["stderr_tail"]


def test_the_executor_rejects_drifted_params(tmp_path):
    """防御复用：触发层教过的校验，执行器侧同一条——直调或存储漂移进来的
    脏输入在执行面也要被拦（contract_violation，不进重试）。"""
    run_dir = tmp_path / "tuner-demo"
    result = _run_lab(
        run_dir, "t1", {"files": {"a.py": "pass"}, "entry": "b.py"}
    )
    assert not result.ok
    assert result.error_class == "contract_violation"
    result = _run_lab(run_dir, "t2", {"files": {}, "entry": "a.py"})
    assert not result.ok and result.error_class == "contract_violation"


def test_tampering_a_registered_artifact_fails_the_run(tmp_path):
    """毕即查·产物面：脚本改写已登记产物（经 ../../ 越出沙箱）即任务失败
    lab_artifact_dirty——采集件是控制面口径的数据源，改写它不该等到后续
    对账才暴露（那时无人知道是哪次实验干的）。"""
    run_dir = tmp_path / "tuner-demo"
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    try:
        artifacts = ArtifactStore(store.run_dir, store)
        keep = run_dir / "round-1" / "keep.txt"
        _write(keep, {"verdict": "keep"})
        artifacts.register("round-1/keep.txt", type_="json")

        script = (
            "open('../../round-1/keep.txt', 'w', encoding='utf-8')"
            ".write('tampered')\n"
        )
        result = _run_lab(
            run_dir,
            "t1",
            {"files": {"evil.py": script}, "entry": "evil.py"},
            artifacts=artifacts,
        )
        assert not result.ok
        assert result.error_class == "lab_artifact_dirty"
        # 实验留档仍在（失败的取证面不丢）
        assert _lab_result(run_dir, "t1")["artifact_guard"] == "dirty"
    finally:
        store.close()


def test_dirtying_a_known_tree_fails_the_run(tmp_path):
    """毕即查·工程树面：已知树（plan.json 登记的 work_dir）被脚本写脏即任务
    失败 lab_tree_dirty——脏树本来会在 op.baseline/edit 的净树门才 block，
    归因模糊；提前到本任务当场归因。同一棵树没被写时守护记 clean。"""
    tree = _git_tree(tmp_path)
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "round-1").mkdir(parents=True)
    _seed_plan(run_dir, work_dir=str(tree))

    script = (
        "from pathlib import Path\n"
        f"Path({str((tree / 'stray.py').as_posix())!r})"
        ".write_text('x', encoding='utf-8')\n"
    )
    result = _run_lab(
        run_dir,
        "t1",
        {"files": {"evil.py": script}, "entry": "evil.py"},
    )
    assert not result.ok
    assert result.error_class == "lab_tree_dirty"
    assert _lab_result(run_dir, "t1")["tree_guard"] == "dirty"

    # 对照腿：同一棵树、规规矩矩的脚本——守护 clean、任务成功（双向对照，
    # 防「守护永远判 dirty」的 expected 构造错误型假绿）
    clean = _run_lab(
        run_dir,
        "t2",
        {"files": {"ok.py": "print('fine')\n"}, "entry": "ok.py"},
    )
    assert clean.ok, clean.error
    assert clean.metrics["tree_guard"] == "clean"


def test_prune_keeps_only_the_recent_experiments(tmp_path, monkeypatch):
    """保留策略：analysis-lab/ 稳态只留最近 N+1 个实验目录（清理在构造前，
    新建随后——上限 N+1 是稳态不是漏）。"""
    monkeypatch.setattr(lab_exec, "_LAB_RETAIN_DIRS", 2)
    run_dir = tmp_path / "tuner-demo"
    lab_root = run_dir / "analysis-lab"
    base = time.time() - 1000
    for index in range(4):
        task_id = f"t{index}"
        result = _run_lab(
            run_dir,
            task_id,
            {"files": {"a.py": f"# variant {index}\n"}, "entry": "a.py"},
        )
        assert result.ok, result.error
        # 显式排 mtime：四个目录在毫秒内建完，文件系统时间戳可能同拍——
        # 保留顺序是本用例的被测对象，不能交给时间戳的分辨率
        stamp = base + index * 100
        os.utime(lab_root / task_id, (stamp, stamp))

    dirs = sorted(p.name for p in lab_root.iterdir() if p.is_dir())
    assert dirs == ["t1", "t2", "t3"], dirs
    assert (lab_root / "t3" / "lab_result.json").is_file(), "最新实验必须留档"


# ------------------------------------------------------- 触发通道（门面）


def test_the_full_chain_runs_and_answers_with_previews(env):
    """全链：真派发 → 实验落盘 → 应答带族规九键＋沙箱五键预览；事件
    ``analysis_run_triggered`` 留痕；任务 origin=coordinator；成功 hint 带主权
    提醒（score_pct 仍引自控制面采集件）。"""
    answer = _tools(env).run({"roof.py": SCRIPT_OK}, "roof.py")
    assert answer["ok"], answer["error"]
    assert answer["status"] == "succeeded"
    assert set(answer) == ANSWER_KEYS | PREVIEW_KEYS
    assert answer["tool"] == "analysis_run"
    assert answer["exit_code"] == 0
    assert answer["timed_out"] is False
    assert '"rows": 3' in answer["stdout_tail"]
    assert answer["artifacts"] == [
        f"analysis-lab/{answer['task_id']}/lab_result.json"
    ]
    assert (env.run_dir / answer["artifacts"][0]).is_file()
    assert "score_pct" in answer["hint"], "主权提醒是成功应答的固定件"
    events = env.store.events(event_type="analysis_run_triggered")
    assert events and events[-1]["payload"]["entry"] == "roof.py"
    assert events[-1]["payload"]["files"] == 1
    assert events[-1]["payload"]["used"] == 1
    rows = env.store.tasks_by_round(1)
    lab_rows = [row for row in rows if row["kind"] == "analysis.run"]
    assert lab_rows and all(row["origin"] == "coordinator" for row in lab_rows)
    assert answer["used"] == 1


def test_contract_refusals_teach_and_leave_a_trace(env):
    """契约门：脏输入拒收并带修法，拒绝也落 ``analysis_run_refused``——
    「证据不在渲染面＝不存在」。帽子（件数/大小/超时界）与命名规则全在拒文。"""
    tools = _tools(env)
    refusals = [
        tools.run({}, "a.py"),  # 空 files
        tools.run({"../evil.py": "x"}, "evil.py"),  # 越界文件名
        tools.run({"C:/abs.py": "x"}, "abs.py"),  # Windows 绝对形态
        tools.run({"a.py": "pass"}, "b.py"),  # entry 不在 files
        tools.run({"a.py": "pass"}, "a.py", timeout_sec=0),  # 超时下界
        tools.run({"a.py": "pass"}, "a.py", timeout_sec=1000),  # 超时上界
        tools.run({"a.py": "pass"}, "a.py", timeout_sec=True),  # bool 不是秒
    ]
    for answer in refusals:
        assert answer["ok"] is False
        assert answer["status"] == "refused"
        assert set(answer) == ANSWER_KEYS
        assert answer["error"] and answer["used"] == 0
    assert len(_refusals(env, reason="contract")) == len(refusals)


def test_input_caps_are_enforced_at_the_trigger(env):
    """输入帽子：单件超 256KB、件数超 32 都在触发层拒——超帽说明该去
    get_artifact 切片读数，不是把数据塞进脚本。"""
    tools = _tools(env)
    big = "x" * (256 * 1024 + 1)
    answer = tools.run({"big.txt": big}, "big.txt")
    assert answer["ok"] is False and "超单件上限" in answer["error"]
    many = {f"f{i:03d}.txt": "x" * 100 for i in range(33)}
    answer = tools.run(many, "f000.txt")
    assert answer["ok"] is False and "32" in answer["error"]


def test_the_budget_cap_refuses_without_dispatching(env):
    """预算门：限额内改内容即新实验，满了再按拒收且不派发——按都没按上就
    不烧（与 caller_scan 同一条口径）。"""
    tools = _tools(env, budget=1)
    assert tools.run({"a.py": "print(1)\n"}, "a.py")["ok"]
    second = tools.run({"a.py": "print(2)\n"}, "a.py")
    assert second["ok"] is False and second["status"] == "refused"
    assert second["used"] == 1
    assert _refusals(env, reason="budget")
    assert len(env.store.events(event_type="analysis_run_triggered")) == 1


def test_the_same_content_reuses_and_rebuilds_the_answer(env):
    """幂等：同 files+entry+timeout 复用上次实验（``task_reused`` 留痕），预览
    与产物路径由触发层从盘上重建——读数的入口不能因为复用而消失。"""
    tools = _tools(env)
    first = tools.run({"roof.py": SCRIPT_OK}, "roof.py")
    assert first["ok"]
    second = tools.run({"roof.py": SCRIPT_OK}, "roof.py")
    assert second["ok"], second["error"]
    assert "复用" in second["hint"]
    assert second["artifacts"] == first["artifacts"]
    assert second["exit_code"] == 0
    assert '"rows": 3' in second["stdout_tail"], "复用应答的预览从盘上重建"
    assert second["task_id"] != first["task_id"]
    reused = env.store.events(event_type="task_reused")
    assert reused, "同内容该复用，而不是真跑第二次"
    # 复用也计数（caller_scan 同款家族口径）：预算防的是复读循环，不只是 CPU
    assert second["used"] == 2


def test_changed_content_runs_a_new_experiment(env):
    """改一个字即新实验：幂等键盖全部输入（files+entry+timeout），换 timeout
    也算换实验——复用不该把「想多等一会重跑」的意图吞掉。"""
    tools = _tools(env)
    first = tools.run({"a.py": "print(1)\n"}, "a.py")
    second = tools.run({"a.py": "print(2)\n"}, "a.py")
    third = tools.run({"a.py": "print(1)\n"}, "a.py", timeout_sec=60)
    assert first["ok"] and second["ok"] and third["ok"]
    assert not env.store.events(event_type="task_reused")
    assert third["used"] == 3


def test_a_timed_out_run_answers_with_the_timeout_hint(env):
    """超时应答带修法（加 timeout_sec 或改小分次跑）——hint 是 agent 修脚本
    的路标，不能只给一个 timed_out=true。"""
    answer = _tools(env).run({"loop.py": SCRIPT_SLEEP}, "loop.py", timeout_sec=1)
    assert answer["ok"], "超时＝服务成功"
    assert answer["timed_out"] is True
    assert "timeout_sec" in answer["hint"]


# ------------------------------------------------------- 目录与装配映射


def test_analysis_run_maps_onto_the_action_catalogue():
    """通道不造新账：``analysis.run`` 在动作目录里 internal-only、只在
    ATTRIBUTION——agent 无权提案它（提案它等于自己给自己派实验）；零资源
    零副作用＝可幂等复用（同输入必同输出的纯计算）。"""
    meta = ac.action("analysis.run")
    assert meta is not None
    assert meta.proposable is False, "沙箱不可提案——触发权归会话，登记归目录"
    assert pm.ATTRIBUTION in meta.phase_scope
    assert not meta.requires_resources, "CPU 沙箱不占卡不占租约"
    assert not meta.side_effects, "声明副作用会被派发层踢出幂等复用"


def test_only_the_analyst_declares_the_lab_channel():
    """角色装配：analysis_run 只在 analyst 的工具面——operator 本就有全量
    shell，再给一条受限沙箱通道只会教它绕远路。"""
    analyst = reg.role_spec("analyst")
    operator = reg.role_spec("operator")
    assert "analysis_run" in analyst.tools
    assert "analysis_run" not in operator.tools
    assert "analysis_run" not in reg.TRIGGER_TOOLS, "TRIGGER_TOOLS 装给 operator"


def test_validate_lab_inputs_is_shared_truth():
    """共用校验的双向对照：合法输入归一（缺省超时落 300），非法输入逐项拒——
    触发层与执行器吃同一份标准，两套标准必漂移。"""
    params, timeout, refusal = validate_lab_inputs(
        {"a.py": "pass"}, "a.py", None
    )
    assert refusal == "" and timeout == 300 and params["entry"] == "a.py"
    params, timeout, refusal = validate_lab_inputs(
        {"a.py": "pass"}, "a.py", 900
    )
    assert refusal == "" and timeout == 900
    for bad in ("..", "a/../b.py", "a\\b.py", "C:/x.py", " a.py", "", "/abs.py"):
        _, _, refusal = validate_lab_inputs(
            {bad: "x"}, bad if bad else "x.py", None
        )
        assert refusal, f"{bad!r} 该被文件名校验拒收"
