"""真机冒烟暴露的缺陷回归锁定。

2026-10-14 在昇腾 910B3（Qwen2.5-Coder-0.5B，TP=2）上用 `msagent tuner run` 跑第一次
冒烟，INIT→PREFLIGHT→BASELINE 推进正常，但在 BASELINE 判了阻塞。排查出三项缺陷，
本文件逐项锁定其修复后的行为，防止回归：

1. **BASELINE 被提前判死**：``service.start`` 成功后 BL-1 转真，而 golden 与三轮 perf
   此刻必然尚未执行，BL-2~BL-5 全假，出口谓词当即终止阶段，perf 一轮都没机会跑。
   与 PREFLIGHT 同属"尚未完成"被误读为"完成后不合格"。
2. **BL-5 无产出方**：``service_lease_registered`` 此前无任何代码写入，该门禁恒假，
   基线阶段即便工作全部完成也无法通过。现由 ``service.start`` 落盘服务登记。
   该登记同时记录 PID 命名空间——控制面在容器内运行时，PID 文件里的号码在宿主机
   上指向另一个进程甚至不存在，按它在宿主机终止会打错目标而显存不会释放。
3. **AISBench 检查形同虚设**：``env.check_aisbench`` 从未被派发，PREFLIGHT 就放行了，
   因为没有任何门禁依赖它。现以 PF-7 消费其结果。

另附两项同类修复：缺 golden 数据集提前到 PF-8 拦住（省去一次数分钟的服务启动）、
以及"显式空值被 ``or`` 吞掉"的工具核对参数。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task
from test_coordinator import (
    RESOLVED,
    FakeScripts,
    aisbench_behaviors,
    make_coordinator,
)

PREFLIGHT_BASE = {
    "phase": pm.PREFLIGHT,
    "round_no": 1,
    "resolved_present": True,
    "resolved_has_serve_command": True,
    "preflight_checked": True,
    "model_path_exists": True,
    "tools_available": True,
    "port_available": True,
    "resolved_npu_devices": "0,1",
    "profiler_enabled": True,
    "intent_mode": "full_loop",
}

BASELINE_DONE = {
    "phase": pm.BASELINE,
    "round_no": 1,
    "service_healthy": True,
    "serve_pid_present": True,
    "baseline_present": True,
    "baseline_perf_rounds": 3,
    "baseline_schema_ok": True,
    "baseline_has_bench_lock": True,
    "baseline_golden_consistency": 0.97,
    "service_lease_registered": True,
    "baseline_golden_present": True,
}


# ------------------------------------------------- 缺陷一：BASELINE 提前判死


def test_baseline_stays_while_measurement_in_progress():
    """服务起好但度量尚未跑完时停留本阶段，不得判阻塞。"""
    assert (
        decide_next_phase(
            {
                "phase": pm.BASELINE,
                "round_no": 1,
                "service_healthy": True,
                "serve_pid_present": True,
                "baseline_present": False,
            }
        )
        is None
    )


def test_baseline_passes_when_everything_ready():
    """全部门禁通过后迁往采集阶段。"""
    decision = decide_next_phase(dict(BASELINE_DONE))
    assert decision is not None and decision.target == pm.PROFILE


def test_baseline_blocks_once_work_done_but_gate_fails():
    """基线摘要已组装（工作已结束）而门禁未过时才判阻塞，并列出未过项。"""
    decision = decide_next_phase({**BASELINE_DONE, "baseline_golden_present": False})
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "BL-2" in decision.detail


def test_baseline_runs_perf_rounds_after_service_start(tmp_path):
    """服务起好后循环须继续派 golden 与 perf，而非在该 tick 终止阶段。

    从 INIT 正常驱动，使 resolved.json 等前置产物如实生成——这正是真机的路径。
    """
    coordinator = make_coordinator(tmp_path, scripts=FakeScripts(aisbench_behaviors()))
    try:
        for _ in range(12):
            if coordinator.tick().stop_reason:
                break
        kinds = [row["kind"] for row in coordinator.store.tasks_by_state("succeeded")]
        assert "service.start" in kinds, f"服务应已启动，实际：{kinds}"
        assert "bench.perf" in kinds, f"perf 应被派发，实际：{kinds}"
    finally:
        coordinator.close()


# ------------------------------------------------- 缺陷二：服务登记与 PID 命名空间


def test_service_lease_is_registered_for_bl5(tmp_path):
    """BL-5 的服务登记由 service.start 落盘，含进程、端口与卡；停止后清理。"""
    from msagent.tuner_orchestrator.resources.service import ServiceManager

    manager = ServiceManager(tmp_path / "tuner-demo")
    handle = manager.start(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        port=18981,
        env={"ASCEND_RT_VISIBLE_DEVICES": "0,1"},
    )
    try:
        lease = json.loads(manager.lease_path.read_text(encoding="utf-8"))
        assert lease["pid"] == handle.pid
        assert lease["port"] == 18981
        assert lease["npu_devices"] == "0,1"
        assert lease["stop_command"]
    finally:
        manager.stop(timeout_sec=5)
    assert not manager.lease_path.exists(), "停止后须清理登记，避免误判服务仍在"


def test_service_lease_records_pid_namespace(tmp_path):
    """服务登记须记录进程号所属的 PID 命名空间，供判断该号码在哪个视角下有效。"""
    from msagent.tuner_orchestrator.resources.service import ServiceManager

    manager = ServiceManager(tmp_path / "tuner-demo")
    manager.start([sys.executable, "-c", "import time; time.sleep(20)"], port=18982)
    try:
        namespace = json.loads(manager.lease_path.read_text(encoding="utf-8"))[
            "pid_namespace"
        ]
        assert "hostname" in namespace
        assert "in_container" in namespace
    finally:
        manager.stop(timeout_sec=5)


def test_stop_command_targets_container_when_in_container(tmp_path, monkeypatch):
    """容器内运行时给出的终止命令须经容器执行，而非直接在宿主机终止。"""
    import msagent.tuner_orchestrator.resources.service as service_module

    monkeypatch.setattr(
        service_module,
        "_pid_namespace",
        lambda: {"hostname": "c1", "in_container": True, "ns_inode": "pid:[4026]"},
    )
    manager = service_module.ServiceManager(tmp_path / "tuner-demo")
    manager.start([sys.executable, "-c", "import time; time.sleep(20)"], port=18983)
    try:
        lease = json.loads(manager.lease_path.read_text(encoding="utf-8"))
        assert "docker exec" in lease["stop_command"]
    finally:
        manager.stop(timeout_sec=5)


@pytest.mark.skipif(sys.platform == "win32", reason="PID 命名空间为 Linux 概念")
def test_pid_namespace_reports_inode_on_linux():
    """Linux 上须给出命名空间 inode，使不同命名空间可被区分。"""
    from msagent.tuner_orchestrator.resources.service import _pid_namespace

    assert "ns_inode" in _pid_namespace()


# ------------------------------------------------- 缺陷三：AISBench 检查未被消费


def test_aisbench_check_is_consumed_by_a_gate():
    """AISBench 检查结果须被门禁消费，否则该步形同虚设、永不被派发。"""
    assert decide_next_phase({**PREFLIGHT_BASE, "dataset_present": True}) is None, (
        "检查未做完时须停留，不得放行"
    )

    blocked = decide_next_phase(
        {**PREFLIGHT_BASE, "dataset_present": True, "aisbench_env_ok": False}
    )
    assert blocked is not None and blocked.target == pm.BLOCKED
    assert "PF-7" in blocked.detail

    passed = decide_next_phase(
        {**PREFLIGHT_BASE, "dataset_present": True, "aisbench_env_ok": True}
    )
    assert passed is not None and passed.target == pm.BASELINE


def test_aisbench_result_merges_into_shared_report(tmp_path):
    """检查结果并入预检报告而非覆盖：门禁从产物读事实，一个阶段共用一份报告。"""
    from msagent.tuner_orchestrator.executors import env

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "baseline").mkdir(parents=True)
    report_path = run_dir / "baseline" / "preflight_report.json"
    report_path.write_text(json.dumps({"model_path_exists": True}), encoding="utf-8")
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="env.check_aisbench", params={})
    env.check_aisbench(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["model_path_exists"] is True, "既有字段不得被覆盖"
    assert report["aisbench_env_ok"] is True


# ------------------------------------------------- 附带：数据集与空值


def test_missing_dataset_blocks_at_preflight_not_baseline():
    """缺 golden 数据集在预检即拦住，不让流程跑完数分钟的服务启动才失败。"""
    decision = decide_next_phase(
        {**PREFLIGHT_BASE, "aisbench_env_ok": True, "dataset_present": False}
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"
    assert "PF-8" in decision.detail and "--dataset" in decision.detail


def test_analysis_only_mode_needs_no_dataset():
    """``analysis_only`` 只出分析报告、不改代码，故无需精度底座。"""
    decision = decide_next_phase(
        {
            **PREFLIGHT_BASE,
            "intent_mode": "analysis_only",
            "aisbench_env_ok": True,
            "dataset_present": False,
        }
    )
    assert decision is not None and decision.target == pm.BASELINE


def test_preflight_check_judges_dataset_by_file_existence(tmp_path):
    """数据集以文件是否存在判断，而非参数是否非空——路径写错须被发现。"""
    from msagent.tuner_orchestrator.executors import env

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    present = env.preflight_check(
        RunnerContext(
            task=Task(
                task_id="t1",
                kind="env.preflight_check",
                params={"resolved": RESOLVED, "tools": [], "dataset": str(dataset)},
            ),
            run_dir=run_dir,
            extra={},
        ),
        deps,
    )
    assert present.metrics["dataset_present"] is True

    absent = env.preflight_check(
        RunnerContext(
            task=Task(
                task_id="t2",
                kind="env.preflight_check",
                params={
                    "resolved": RESOLVED,
                    "tools": [],
                    "dataset": str(tmp_path / "缺失.jsonl"),
                },
            ),
            run_dir=run_dir,
            extra={},
        ),
        deps,
    )
    assert absent.metrics["dataset_present"] is False


def test_empty_tools_list_disables_tool_check(tmp_path):
    """显式传空列表表示不核对工具，不得被默认工具集取代。

    与采集窗口的 0 同属一类缺陷：用 ``or`` 取默认值会吞掉显式给定的空值。
    """
    from msagent.tuner_orchestrator.executors import env

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    result = env.preflight_check(
        RunnerContext(
            task=Task(
                task_id="t1",
                kind="env.preflight_check",
                params={"resolved": RESOLVED, "tools": []},
            ),
            run_dir=run_dir,
            extra={},
        ),
        ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
    )
    assert result.metrics["tools_checked"] == []
    assert result.metrics["tools_available"] is True


def test_baseline_completes_and_advances_to_profile(tmp_path):
    """基线阶段整段跑完后迁往采集阶段。

    修复前此路径不可达：服务起好的那个 tick 阶段即被判死。本用例锁定完整序列
    （起服务 → golden → 三轮 perf → 汇总 → 摘要）与随后的迁移。
    """
    coordinator = make_coordinator(
        tmp_path, scripts=FakeScripts(aisbench_behaviors()), params={"ramp_up_sec": 0}
    )
    try:
        for _ in range(14):
            if coordinator.machine.phase == pm.PROFILE:
                break
            if coordinator.tick().stop_reason:
                break
        transitions = [(h["from"], h["to"]) for h in coordinator.machine.state.history]
        assert (pm.BASELINE, pm.PROFILE) in transitions, f"实际迁移：{transitions}"

        kinds = [row["kind"] for row in coordinator.store.tasks_by_state("succeeded")]
        for expected in (
            "service.start",
            "bench.golden",
            "bench.aggregate",
            "report.baseline_summary",
        ):
            assert expected in kinds, f"{expected} 应已执行，实际：{kinds}"
        assert kinds.count("bench.perf") == 3, "perf 须跑满三轮"

        summary = json.loads(
            (coordinator.run_dir / "baseline" / "baseline.json").read_text(
                encoding="utf-8"
            )
        )
        assert summary["throughput_median"] > 0
        assert summary["bench_lock"], "度量口径须在基线阶段完整锁定"
    finally:
        coordinator.close()


def test_orphan_reaping_clears_service_lease(tmp_path):
    """孤儿服务被回收时须一并清理服务登记，否则 BL-5 会据陈旧记录放行。"""
    from msagent.tuner_orchestrator.state.reconcile import Reconciler
    from msagent.tuner_orchestrator.state.store import StateStore

    run_dir = tmp_path / "tuner-demo"
    baseline = run_dir / "baseline"
    baseline.mkdir(parents=True)
    (baseline / "serve.pid").write_text("999999", encoding="utf-8")
    (baseline / "service_lease.json").write_text('{"pid": 999999}', encoding="utf-8")

    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    report = Reconciler(run_dir, store).run()
    store.close()

    assert 999999 in report.reaped_servers
    assert not (baseline / "serve.pid").exists()
    assert not (baseline / "service_lease.json").exists()


# ------------------------------------------- 第 9 轮：两条推理轨的产物格式差异


def test_golden_collects_jsonl_predictions(tmp_path):
    """API 轨的预测结果落盘为 .jsonl，须与本地轨的 .json 一并收集。

    glob 的后缀匹配不含前缀语义：``*.json`` 命中不了 ``.jsonl``。真机上 API 轨
    （服务型模型唯一可走的轨）产出 jsonl，只找 .json 会判"未找到预测结果文件"。
    """
    from msagent.tuner_orchestrator.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        pred = work_dir / "20261015_093828" / "predictions" / "vllm-api-general"
        pred.mkdir(parents=True, exist_ok=True)
        # 真机实测格式：逐行 JSON，含 id / prediction / gold
        pred.joinpath("golden.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "data_abbr": "golden",
                        "id": i,
                        "success": True,
                        "origin_prompt": f"Question: q{i}\nAnswer:",
                        "prediction": f" a{i}",
                        "gold": f"g{i}",
                    },
                    ensure_ascii=False,
                )
                for i in range(3)
            ),
            encoding="utf-8",
        )
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir, scripts=FakeScripts({"gen_aisbench_cmd.py": _gen})
    )
    task = Task(
        task_id="t1",
        kind="bench.golden",
        params={"resolved": RESOLVED, "custom_dataset_path": "qa.jsonl"},
    )
    result = benchmark.golden(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    assert result.metrics["prediction_files"] == 1
    index = json.loads(
        (run_dir / "baseline" / "e2e" / "accuracy" / "golden.json").read_text(
            encoding="utf-8"
        )
    )
    assert index["predictions"][0].endswith("golden.jsonl")


def test_golden_collects_both_extensions(tmp_path):
    """两种扩展名同时存在时都收集，且不重复计数。"""
    from msagent.tuner_orchestrator.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        pred = work_dir / "20261015_100000" / "predictions" / "abbr"
        pred.mkdir(parents=True, exist_ok=True)
        pred.joinpath("a.json").write_text("[]", encoding="utf-8")
        pred.joinpath("b.jsonl").write_text('{"id": 0}', encoding="utf-8")
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir, scripts=FakeScripts({"gen_aisbench_cmd.py": _gen})
    )
    task = Task(
        task_id="t1",
        kind="bench.golden",
        params={"resolved": RESOLVED, "custom_dataset_path": "qa.jsonl"},
    )
    result = benchmark.golden(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok
    assert result.metrics["prediction_files"] == 2
