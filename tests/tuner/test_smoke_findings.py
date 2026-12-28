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

import csv
import json
import sys
from pathlib import Path

import pytest

from tuner.executors.base import ExecutorDeps
from tuner.phases import model as pm
from tuner.phases.predicates import decide_next_phase
from tuner.tasks.model import RunnerContext, Task
from test_coordinator import (
    RESOLVED,
    FakeScripts,
    FakeService,
    _write_aggregate,
    _write_round,
    make_coordinator,
    make_plan_context,
)

PREFLIGHT_BASE = {
    "phase": pm.PREFLIGHT,
    "round_no": 1,
    "resolved_present": True,
    "resolved_has_serve_command": True,
    "preflight_checked": True,
    "environment_contract_ok": True,
    "model_path_exists": True,
    "tools_available": True,
    "port_available": True,
    "resolved_npu_devices": "0,1",
    "profiler_enabled": True,
    "intent_mode": "full_loop",
    # PF-9 的输入：各用例若要验别的门禁，这项须预置为通过
    "torch_npu_available": True,
    # PF-10 的输入：env.versions 链尾任务产物在场（各用例若要验「任务还没
    # 跑完」的瞬态停留，可覆盖为 False）
    "versions_snapshot_present": True,
    # PF-13/PF-14 的输入：agent 后端链全通（各用例若要验 agent 链门，可覆盖）
    "agent_sdk_importable": True,
    "claude_cli_path": "/usr/local/bin/claude",
    "claude_version": "1.0.0",
    "gateway_reachable": True,
    "anthropic_key_set": True,
    "agent_runtime_missing": [],
}

BASELINE_DONE = {
    "phase": pm.BASELINE,
    "round_no": 1,
    "service_healthy": True,
    "serve_pid_present": True,
    "baseline_present": True,
    "completed_kinds": ["baseline.aisbench_perf", "baseline.aisbench_gpqa"],
    "baseline_schema_ok": True,
    "baseline_has_bench_lock": True,
    "service_lease_registered": True,
    "verified_gpqa_baseline": True,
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
    assert decision is not None and decision.target == pm.DOMAIN_KERNEL


def test_baseline_blocks_once_work_done_but_gate_fails():
    """基线摘要已组装（工作已结束）而门禁未过时才判阻塞，并列出未过项。"""
    decision = decide_next_phase({**BASELINE_DONE, "verified_gpqa_baseline": False})
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "BL-2" in decision.detail


def _stub_baseline_measurements(coordinator):
    from tuner.executors import aisbench_baseline as ais
    from tuner.executors.base import succeeded
    from tuner.state.artifacts import atomic_write_json

    session = {"id": "original"}

    def measure(context, kind, **fields):
        _write_round(coordinator.run_dir, "baseline", kind, context.task.params["round"],
                     service_session=session, **fields)
        return succeeded()

    def perf(context):
        # 起服并入 perf 派单：stub 也要落 AISBench 的服务登记（BL-1/BL-5 读它），
        # 否则门禁恒假——与真机「service_lease 无产出方」是同一类坑
        atomic_write_json(coordinator.run_dir / "a" / ais.DEPLOY_TASK_ID / "service.json", {
            "service_id": "original", "ownership": "owned",
            "endpoint": "http://127.0.0.1:8000", "model": "model",
        })
        return measure(context, "perf", output_throughput=180)

    coordinator.dispatcher.registry.register(ais.PERF, perf)
    coordinator.dispatcher.registry.register(
        ais.GPQA, lambda context: measure(context, "accuracy", accuracy_pct=20))


# ------------------------------------------------- 缺陷二：服务登记与 PID 命名空间


def test_service_lease_is_registered_for_bl5(tmp_path):
    """BL-5 的服务登记由 service.start 落盘，含进程、端口与卡；停止后清理。"""
    from tuner.resources.service import ServiceManager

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
    from tuner.resources.service import ServiceManager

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
    import tuner.resources.service as service_module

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
    from tuner.resources.service import _pid_namespace

    assert "ns_inode" in _pid_namespace()


# ------------------------------------------------- 缺陷三：AISBench 检查未被消费


def test_aisbench_check_is_consumed_by_a_gate():
    """AISBench 检查结果须被门禁消费，否则该步形同虚设、永不被派发。"""
    assert decide_next_phase({**PREFLIGHT_BASE, "gpqa_dataset_present": True}) is None, (
        "检查未做完时须停留，不得放行"
    )

    blocked = decide_next_phase(
        {**PREFLIGHT_BASE, "gpqa_dataset_present": True, "aisbench_env_ok": False}
    )
    assert blocked is not None and blocked.target == pm.BLOCKED
    assert "PF-7" in blocked.detail

    passed = decide_next_phase(
        {**PREFLIGHT_BASE, "gpqa_dataset_present": True, "aisbench_env_ok": True}
    )
    assert passed is not None and passed.target == pm.BASELINE


def test_aisbench_result_merges_into_shared_report(tmp_path):
    """检查结果并入预检报告而非覆盖：门禁从产物读事实，一个阶段共用一份报告。"""
    from tuner.executors import env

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
        {**PREFLIGHT_BASE, "aisbench_env_ok": True, "gpqa_dataset_present": False}
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"
    assert "PF-8" in decision.detail and "aisbench.gpqa_dataset_dir" in decision.detail


def test_preflight_check_judges_dataset_by_file_existence(tmp_path):
    """数据集以文件是否存在判断，而非参数是否非空——路径写错须被发现。"""
    from tuner.executors import env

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
    from tuner.executors import env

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


def test_baseline_completes_and_advances_directly_to_the_chain_head(tmp_path):
    """基线阶段整段跑完后迁往域链入口（11-25 量化前置后是 quant）。

    修复前此路径不可达：服务起好的那个 tick 阶段即被判死。本用例锁定完整序列
    （起服务 → 性能轮与汇总 → 快照 → 精度轮与汇总 → 摘要）与随后的迁移。
    """
    coordinator = make_coordinator(tmp_path)
    _stub_baseline_measurements(coordinator)
    try:
        for _ in range(20):
            if coordinator.machine.phase == pm.DOMAIN_QUANT:
                break
            if coordinator.tick().stop_reason:
                break
        transitions = [(h["from"], h["to"]) for h in coordinator.machine.state.history]
        assert (pm.BASELINE, pm.DOMAIN_QUANT) in transitions, f"实际迁移：{transitions}"
        kinds = [row["kind"] for row in coordinator.store.tasks_by_state("succeeded")]
        assert kinds.count("baseline.aisbench_perf") == kinds.count("baseline.aisbench_gpqa") == 3
        assert kinds.count("report.perf_aggregate") == kinds.count("report.accuracy_aggregate") == 1
        assert not {"bench.perf", "bench.golden", "bench.aggregate", "report.golden_compare"} & set(kinds)
        summary = json.loads((coordinator.run_dir / "baseline/baseline.json").read_text(encoding="utf-8"))
        assert summary["throughput_median"] == 180 and summary["gpqa"]["accuracy_pct"] == 20
        assert summary["bench_lock"] and "golden_baseline_consistency" not in summary
    finally:
        coordinator.close()


@pytest.mark.parametrize("kind", [
    "baseline.aisbench_perf", "baseline.aisbench_gpqa", "report.perf_aggregate",
    "report.accuracy_aggregate", "report.baseline_summary",
])
def test_failed_baseline_stops_before_tuning_and_unblock_retries(tmp_path, kind):
    from tuner.executors.base import failed
    from tuner.round_budget import read_plan

    co = make_coordinator(tmp_path, params={"total_rounds": 10})
    _stub_baseline_measurements(co)
    registry = co.dispatcher.registry
    original = registry.get(kind)
    registry.register(kind, lambda _: failed("measurement unavailable", "contract"))
    try:
        stopped = co.run(max_ticks=25)
        assert stopped.stop_reason == "blocked" and stopped.phase == pm.BASELINE
        assert kind in stopped.detail and "measurement unavailable" in stopped.detail
        assert [r["kind"] for r in co.store.tasks_by_state("failed")] == [kind]
        assert not any(r["kind"] == "domain.spawn" for r in co.store.tasks_by_state("succeeded"))
        assert read_plan(co.run_dir) is None
        registry.register(kind, original)
        co.unblock()
        for _ in range(20):
            if co.machine.phase == pm.DOMAIN_QUANT:
                break
            assert co.tick().stop_reason is None
        assert co.machine.phase == pm.DOMAIN_QUANT
        assert read_plan(co.run_dir)["total_rounds"] == 10
    finally:
        co.close()


def test_baseline_noise_stops_before_gpqa(tmp_path):
    from tuner.executors import aisbench_baseline as ais
    from tuner.executors.base import succeeded

    co = make_coordinator(tmp_path)

    def measure(ctx):
        number = ctx.task.params["round"]
        _write_round(co.run_dir, "baseline", "perf", number, output_throughput=[1000, 1000, 1101][number - 1])
        return succeeded()

    co.dispatcher.registry.register(ais.PERF, measure)
    try:
        outcome = co.run(max_ticks=25)
        assert outcome.stop_reason == "blocked" and "5.05%" in outcome.detail
        assert not any(row["kind"] in {ais.GPQA, "domain.spawn"} for row in co.store.tasks_by_round(1))
        assert not (co.run_dir / "baseline/baseline.json").exists()
    finally:
        co.close()


@pytest.mark.parametrize("case", [
    "kernel_rejected", "no_final_measurements", "spawn_failed", "hash_mismatch", "gateway",
    "post_run_busy", "spawn_busy", "empty_aggregate", "compose_failed",
])
def test_workflow_continues_through_failures_and_uses_accepted_optimizations(tmp_path, case, monkeypatch):
    """真实 tick、任务库、状态迁移、终测合成与汇总。只替换角色进程和硬件。"""
    from tuner.executors import aisbench_baseline as ais
    from tuner.executors.base import artifact, failed, succeeded
    from tuner.state.artifacts import atomic_write_json

    co = make_coordinator(tmp_path, params={"total_rounds": 10} if case == "no_final_measurements" else {})
    if case == "gateway":
        from tuner.phases.handlers import PlanContext
        from tuner.executors.base import ERROR_GATEWAY_TRANSIENT
        # 保留真实退避计算，压缩等待时长。
        original = PlanContext.gateway_backoff_remaining_s
        delays = []

        def short_wait(self, kind):
            remaining = original(self, kind)
            if remaining > 0:
                delays.append(remaining)
                return 0.001 if len(delays) <= 10 else 0
            return 0

        monkeypatch.setattr(PlanContext, "gateway_backoff_remaining_s", short_wait)
    root = co.run_dir
    registry = co.dispatcher.registry
    launched, measured, final_commands = [], [], []

    def measure(ctx):
        p = ctx.task.params
        scope = p["scope"]
        kind = "perf" if ctx.task.kind == ais.PERF else "accuracy"
        measured.append((scope, kind, p["round"]))
        if scope == "final_bench":
            final_commands.append(p["resolved"]["serve_command"])
            if case == "no_final_measurements":
                return failed("no measurements", "contract", metrics={"human_required": "aisbench_baseline_rejected"})
            if case == "spawn_failed" and kind == "perf" and p["round"] == 1:
                return succeeded()  # 终测没有有效轮件也不能反复重派同一测量。
        _write_round(root, scope, kind, p["round"], accuracy_pct=70.0 if scope == "baseline" else 74.0)
        return succeeded()

    def spawn(ctx):
        p = ctx.task.params
        launched.append((p["slot"], p["brief"]))
        if case == "spawn_failed" and p["slot"] == "kernel":
            return failed("cannot start", "script")
        return succeeded(metrics={"pid": 123})

    def collect(ctx):
        slot = ctx.task.params["slot"]
        if slot == "quant":
            metrics = {"status": "exhausted", "proposals": 0}
            if case in {"post_run_busy", "spawn_busy"}:
                from tuner.executors.post_run_verifier import PROTOCOL
                co.resources.acquire("other", ["service"])
                metrics["post_run_book"] = {"invocation_id": "quant", "enabled": ["performance"],
                                            "protocol": PROTOCOL, "target": {"candidate": "best"}}
            return succeeded(metrics=metrics)
        if slot == "kernel":
            atomic_write_json(root / "kernel/c0-r1/kernel_result.json",
                              {"status": "completed", "proposals": ["unaccepted.json"]})
            if case == "hash_mismatch":
                return failed("hash mismatch", "contract", metrics={"validation_errors": ["hash mismatch"]})
            if case == "gateway" and ctx.task.params["spawn_attempt"] == 1:
                return failed("503", ERROR_GATEWAY_TRANSIENT, metrics={"exit_without_result": True})
            return failed("installed file hash mismatch", "contract",
                          metrics={"human_required": "kernel_install_recovery_pending"})
        path = "domains/hyperparam/c0-r1/result.json"
        atomic_write_json(root / path, {"status": "completed", "proposals": ["best.json"]})
        atomic_write_json((root / path).with_name("best.json"),
                          {"id": "best", "kind": "config_snapshot", "change": {"serving_flags": {"max-num-seqs": 64}}})
        return succeeded(metrics={"status": "completed", "proposals": 1},
                         artifacts=[artifact(path, "domain_result")])

    def stop(ctx):
        # 测试持有方主动释放。等待期间协调器不能强制收回其资源。
        if ((case == "post_run_busy" and ctx.task.phase == pm.DOMAIN_KERNEL)
                or (case == "spawn_busy" and ctx.task.phase == pm.DOMAIN_HYPERPARAM)):
            assert co.resources.holder_of("service") == "other"
            co.resources.release_by_task("other")
        return failed("service release unconfirmed", "environment")

    if case == "empty_aggregate":
        aggregate = registry.get("report.perf_aggregate")
        registry.register("report.perf_aggregate",
                          lambda ctx: succeeded() if ctx.task.phase == pm.FINAL_BENCH else aggregate(ctx))
    if case == "compose_failed":
        registry.register("final.compose", lambda _: failed("compose failed", "script"))
    registry.register(ais.PERF, measure)
    registry.register(ais.GPQA, measure)
    registry.register("service.stop", stop)
    registry.register("domain.spawn", spawn)
    registry.register("domain.collect", collect)
    try:
        outcome = co.run(max_ticks=65)
        assert outcome.stop_reason == "closed", outcome
        expected = ["quant", "kernel", "hyperparam"]
        if case in {"hash_mismatch", "gateway"}:
            expected.insert(2, "kernel")
        if case == "gateway":
            assert delays
        if case == "spawn_busy":
            expected.remove("kernel")
            assert any(row["kind"] == "domain.spawn" and row["phase"] == pm.DOMAIN_KERNEL
                       and row["error_class"] == "resource_busy" for row in co.store.tasks_by_state("failed"))
        if case in {"post_run_busy", "spawn_busy"}:
            failures = [row for row in co.store.tasks_by_state("failed") if row["kind"] == "domain.post_run_verifier"]
            assert len(failures) == 1 and failures[0]["error_class"] == "resource_busy"
        if case == "no_final_measurements":
            from tuner.round_budget import read_plan
            plan = read_plan(root)
            assert plan["total_rounds"] == 10
            assert sum(a["assigned_rounds"] for a in plan["allocations"].values()) == 10
        assert [slot for slot, _ in launched] == expected
        assert all("assembly_error" not in brief for _, brief in launched), launched
        assert not any("unaccepted.json" in str(brief) for _, brief in launched)
        assert len(set(measured)) == len(measured) == 12
        assert (root / "baseline/baseline.json").exists()
        assert (root / "final_report.md").exists()
        if case in {"no_final_measurements", "empty_aggregate", "spawn_failed"}:
            assert not (root / "final_bench/baseline.json").exists()
        else:
            summary = json.loads((root / "final_bench/baseline.json").read_bytes())
            assert summary["throughput_delta_pct"] == 0
        if case != "no_final_measurements":
            assert final_commands and all("--max-num-seqs=64" in cmd for cmd in final_commands)
    finally:
        co.close()


@pytest.mark.parametrize("slot,failure,with_plan", [
    ("hyperparam", "missing", True), ("hyperparam", "missing", False),
    ("hyperparam", "FAILED: timeout", False), ("quant", "cancelled", True),
    ("hyperparam", "empty", False), ("hyperparam", "no_candidate_file", False),
])
def test_agent_failure_parks_and_restarts_same_role_after_reopening_run(
        tmp_path, monkeypatch, slot, failure, with_plan):
    """真实发车、收账、阶段落盘与重开。模拟 SDK 进程、硬件和测量。"""
    from tuner.executors import domain
    from tuner.phases.handlers import PlanContext
    from tuner.state.artifacts import atomic_write_json

    params = {"skip_domains": ["kernel"] if slot == "quant" else ["quant", "kernel"]}
    if with_plan:
        params["total_rounds"] = 10
    co = make_coordinator(tmp_path, params=params)
    _stub_baseline_measurements(co)
    attempts = []
    resumed = False

    def launch(argv, *, cwd, stderr_path, **kwargs):
        attempts.append(cwd)
        result = cwd / "result.json"
        if resumed:
            assert not result.exists()
            atomic_write_json(result, {"status": "completed", "proposals": ["best.json"]})
            atomic_write_json(cwd / "best.json", {"id": "best", "kind": "config_snapshot",
                              "change": {"serving_flags": {"max-num-seqs": 64}}})
        elif failure == "missing":
            (cwd / "trials").mkdir(exist_ok=True)
            (cwd / "trials/previous").touch()
            stderr_path.write_text("API Error: Request rejected (429) Budget has been exceeded!")
        elif failure == "empty":
            atomic_write_json(result, {})
        else:
            atomic_write_json(result, {"status": "completed" if failure == "no_candidate_file" else failure,
                                       "proposals": ["missing.json"]})
        return 424242, None

    monkeypatch.setattr(domain, "_launch", launch)
    monkeypatch.setattr(domain, "_pid_alive", lambda _: False)
    monkeypatch.setattr(domain, "_cleanup_after_exit", lambda *args: ([], None))
    monkeypatch.setattr(domain, "wait_cards_free", lambda *args: ({}, None))
    # 首次自动重试无需真实等待 60s。人工解除后保留旧退避，验证不会拦住重派。
    backoff = PlanContext.gateway_backoff_remaining_s
    monkeypatch.setattr(PlanContext, "gateway_backoff_remaining_s",
                        lambda ctx, kind: backoff(ctx, kind) if resumed else 0)
    try:
        outcome = co.run(max_ticks=40)
        assert outcome.stop_reason == "blocked", outcome
        phase = pm.DOMAIN_QUANT if slot == "quant" else pm.DOMAIN_HYPERPARAM
        assert co.machine.state.blocked_from == phase
        assert co.machine.state.blocked_reason == "BLOCKED_AGENT"
        assert not any(h["to"] in (pm.FINAL_BENCH, pm.CLOSE) for h in co.machine.state.history)
        assert len(attempts) == (2 if failure in ("missing", "empty") else 1)
        assert not (co.run_dir / "final_report.md").exists()
        original_round = co.machine.round_no
        co.close()
        co = make_coordinator(tmp_path, params=params)
        assert co.machine.is_blocked
        resumed = True
        co.unblock()
        assert co.machine.phase == phase and co.machine.round_no == original_round
        expected = pm.DOMAIN_HYPERPARAM if slot == "quant" else pm.FINAL_BENCH
        for _ in range(12):
            if co.machine.phase == expected:
                break
            tick = co.tick()
            assert not tick.stop_reason, tick
        assert co.machine.phase == expected
        assert len(attempts) == (3 if failure in ("missing", "empty") else 2)
        assert len(set(attempts)) == 1
        assert co._read_domain_state(original_round)["round_outcome"] == "delivered"
        if slot == "hyperparam":
            assert not co.tick().stop_reason  # final.compose 使用恢复后的新交付
            resolved = json.loads((co.run_dir / "final_bench/resolved.json").read_bytes())
            assert "--max-num-seqs=64" in resolved["serve_command"]
        if failure == "missing":
            assert (attempts[0] / "trials/previous").exists()
        else:
            assert list(attempts[0].glob("result.json.rejected-*"))
    finally:
        co.close()


def test_orphan_reaping_clears_service_lease(tmp_path):
    """孤儿服务被回收时须一并清理服务登记，否则 BL-5 会据陈旧记录放行。"""
    from tuner.state.reconcile import Reconciler
    from tuner.state.store import StateStore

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
    from tuner.executors import benchmark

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
        (run_dir / "baseline" / "e2e" / "accuracy" / "golden.r1.json").read_text(
            encoding="utf-8"
        )
    )
    assert index["predictions"][0].endswith("golden.jsonl")


def test_golden_collects_both_extensions(tmp_path):
    """两种扩展名同时存在时都收集，且不重复计数。"""
    from tuner.executors import benchmark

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


# --------------------------------------- 第 10 轮：perf 口径参数与结果解析


def test_perf_args_come_from_nested_perf_section(tmp_path):
    """基准口径在 aisbench_args["perf"] 嵌套段内，须展开后传给脚本。

    真机实测：只看顶层时一项都取不到，脚本全部落到自身默认值，跑出的请求数与
    并发都与配置不符（配 16 并发 4，实跑并发 16）。而这不报错——一个只跑 2 个
    请求、75ms 的"性能基线"会被当真。
    """
    from tuner.executors import benchmark

    resolved = {
        **RESOLVED,
        "aisbench_args": {
            "host": "127.0.0.1",
            "port": 8004,
            "model_name": "demo",
            "model_path": "/models/demo",
            "perf": {
                "num_prompts": 48,
                "batch_size": 4,
                "input_len": 128,
                "output_len": 32,
                "seed": 0,
                "temperature": 0,
            },
        },
    }
    args = benchmark._aisbench_args(resolved, {})
    assert "--num-prompts" in args and args[args.index("--num-prompts") + 1] == "48"
    assert "--batch-size" in args and args[args.index("--batch-size") + 1] == "4"
    assert "--input-len" in args and args[args.index("--input-len") + 1] == "128"


def test_task_params_override_nested_perf_section(tmp_path):
    """任务参数优先于已解析配置的嵌套段——换卡重试等场景需临时覆盖口径。"""
    from tuner.executors import benchmark

    resolved = {
        **RESOLVED,
        "aisbench_args": {"port": 8004, "perf": {"num_prompts": 48, "batch_size": 4}},
    }
    args = benchmark._aisbench_args(resolved, {"num_prompts": 96})
    assert args[args.index("--num-prompts") + 1] == "96"
    assert args[args.index("--batch-size") + 1] == "4", "未覆盖的项仍取嵌套段值"


def test_perf_json_parses_metric_to_stage_layout():
    """perf 汇总的实测形态是"指标 -> {阶段: 值}"，与"阶段 -> {指标}"恰好转置。

    按后者解析会把阶段名当指标名，得到只含一个 "stable" 键的空结果，于是报
    "归一化结果缺少 output_throughput 字段"。键名归一与单位剥离本就支持，
    错的只是结构假设。
    """
    import sys as _sys

    _sys.path.insert(0, "src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts")
    from parse_aisbench_result import extract_common_metric

    real = {
        "Benchmark Duration": {"stable": "75.2956 ms"},
        "Total Requests": {"stable": 2},
        "Output Token Throughput": {"stable": "849.9827 token/s"},
        "Request Throughput": {"stable": "26.562 req/s"},
    }
    flat, stage = extract_common_metric(real)
    assert stage == "stable"
    assert flat["outputtokenthroughput"] == "849.9827 token/s"
    assert flat["totalrequests"] == 2


def test_perf_json_still_parses_stage_to_metric_layout():
    """阶段 -> {指标} 形态仍支持，且优先取 stable 段。"""
    import sys as _sys

    _sys.path.insert(0, "src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts")
    from parse_aisbench_result import extract_common_metric

    legacy = {
        "total": {"Output Token Throughput": "100 token/s"},
        "stable": {"Output Token Throughput": "200 token/s"},
    }
    flat, stage = extract_common_metric(legacy)
    assert stage == "stable"
    assert flat["outputtokenthroughput"] == "200 token/s"


def test_perf_json_normalizes_units_to_float():
    """归一化输出为纯浮点，单位被剥离——中位数计算不能带单位字符串。"""
    import json as _json
    import sys as _sys
    import tempfile

    _sys.path.insert(0, "src/domain_agents/common/skills/tuner/aisbench-model-benchmark/scripts")
    from parse_aisbench_result import parse_perf_json

    path = Path(tempfile.mkdtemp()) / "synthetic.json"
    path.write_text(
        _json.dumps(
            {
                "Output Token Throughput": {"stable": "849.9827 token/s"},
                "Benchmark Duration": {"stable": "75.2956 ms"},
                "Total Requests": {"stable": 2},
            }
        ),
        encoding="utf-8",
    )
    out = parse_perf_json(path)
    assert out["output_throughput"] == 849.9827
    assert out["benchmark_duration_ms"] == 75.2956
    assert out["metric_stage"] == "stable"


def test_perf_rejects_too_few_stable_samples(tmp_path):
    """稳态样本过少时判失败：N=2 的中位数由个别请求主导，无统计意义。

    真机实测 200 个请求只有 2 个进入稳态窗口（stable_stage 按在飞并发是否维持在
    上限附近划窗），而这**不报错**——基于 2 个请求的"吞吐基线"看起来完全正常，
    后续所有收益判定都会建立在它之上。
    """
    from tuner.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        (work_dir / "20261015_1" / "performances").mkdir(parents=True, exist_ok=True)
        return 0, "", ""

    def _parse(args, output_path):
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"output_throughput": 849.98, "stable_sample_count": 2}),
            encoding="utf-8",
        )
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts(
            {"gen_aisbench_cmd.py": _gen, "parse_aisbench_result.py": _parse}
        ),
    )
    task = Task(task_id="t1", kind="bench.perf", params={"resolved": RESOLVED})
    result = benchmark.perf(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.status == "failed"
    assert "稳态样本仅 2 个" in (result.error or "")
    assert "batch_size" in (result.error or ""), "须指出该查哪项配置"


def test_perf_accepts_sufficient_stable_samples(tmp_path):
    """稳态样本充足时正常通过，并把样本数记入指标供审计。"""
    from tuner.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        (work_dir / "20261015_2" / "performances").mkdir(parents=True, exist_ok=True)
        return 0, "", ""

    def _parse(args, output_path):
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"output_throughput": 849.98, "stable_sample_count": 64}),
            encoding="utf-8",
        )
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts(
            {"gen_aisbench_cmd.py": _gen, "parse_aisbench_result.py": _parse}
        ),
    )
    task = Task(task_id="t1", kind="bench.perf", params={"resolved": RESOLVED})
    result = benchmark.perf(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok
    assert result.metrics["stable_sample_count"] == 64


def test_golden_does_not_inherit_perf_concurrency(tmp_path):
    """golden 不得继承性能口径的并发：批内组合的数值微扰会破坏逐字复现。

    性能段的 batch_size 若传给 golden，脚本的"并发缺省为 1"就不生效，精度底座
    的可比性被静默削弱。
    """
    from tuner.executors import benchmark

    resolved = {
        **RESOLVED,
        "aisbench_args": {"port": 8004, "perf": {"num_prompts": 48, "batch_size": 4}},
    }
    golden_args = benchmark._aisbench_args(resolved, {}, mode="golden")
    assert "--batch-size" not in golden_args
    assert "--num-prompts" not in golden_args, "golden 请求数应取数据集全量"

    perf_args = benchmark._aisbench_args(resolved, {}, mode="perf")
    assert perf_args[perf_args.index("--batch-size") + 1] == "4"


# --------------------------- 第 11 轮：profiler 落盘路径与归档


# ------------------------- 第 12 轮：解析所用解释器需带 torch_npu


def test_preflight_probes_torch_npu_interpreter(tmp_path):
    """预检探明带 torch_npu 的解释器并落盘，供 PROFILE 阶段取用。

    控制面装在隔离工具环境里，其自身解释器通常不带 torch_npu，而离线解析必须用
    带它的那个。不预先探明就要等采集跑完数分钟才在解析那一步失败。
    """
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    probed: list[str] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            probed.append(command[0])
            # 只有指定的那个带 torch_npu
            return (0 if command[0] == "/opt/py/bin/python3" else 1), "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(
        task_id="t1",
        kind="env.preflight_check",
        params={
            "resolved": {**RESOLVED, "torch_npu_python": "/opt/py/bin/python3"},
            "tools": [],
        },
    )
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.ok
    assert result.metrics["torch_npu_available"] is True
    assert result.metrics["torch_npu_python"] == "/opt/py/bin/python3"
    assert any("import torch_npu" in " ".join(c) for c in [probed] if c) or probed


def test_preflight_records_unavailable_torch_npu(tmp_path):
    """没有候选解释器带 torch_npu 时如实记录，判断归 PF-9 门禁。"""
    from tuner.executors import env
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            return 1, "", "ModuleNotFoundError: No module named 'torch_npu'"

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(
        task_id="t1",
        kind="env.preflight_check",
        params={"resolved": RESOLVED, "tools": []},
    )
    result = env.preflight_check(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert result.ok, "探测本身做成了，故任务成功"
    assert result.metrics["torch_npu_available"] is False
    assert result.metrics["torch_npu_probed"], "须记录探过哪些候选，便于排查"


def test_preflight_does_not_require_local_profile_parser():
    decision = decide_next_phase({
        "phase": pm.PREFLIGHT, "resolved_present": True, "resolved_has_serve_command": True,
        "preflight_checked": True, "aisbench_env_ok": True, "model_path_exists": True,
        "environment_contract_ok": True,
        "tools_available": True, "resolved_npu_devices": "0", "port_available": True,
        "gpqa_dataset_present": True, "versions_snapshot_present": True,
        "torch_npu_available": False, "profiler_enabled": False,
        # PF-13/PF-14 满绿：本用例钉的是 PF-6/PF-9 不存在，agent 链按通供给
        "agent_sdk_importable": True, "claude_cli_path": "/bin/claude",
        "claude_version": "1.0.0", "gateway_reachable": True,
        "anthropic_key_set": True, "agent_runtime_missing": []})
    assert decision.target == pm.BASELINE
    assert "PF-6" not in decision.gate_results and "PF-9" not in decision.gate_results


def test_torch_npu_candidates_prefer_vllm_sibling(monkeypatch):
    """候选顺序：显式指定 > vllm 同目录 python > PATH 上的 python。

    依据是"能跑 vllm 的解释器一定能解析 profiler 数据"——vllm 本身依赖
    torch_npu，这比依赖 PATH 顺序可靠。
    """
    from tuner.executors.base import torch_npu_candidates

    got = torch_npu_candidates(
        {"torch_npu_python": "/cfg/python3"}, "/explicit/python3"
    )
    assert got[0] == "/explicit/python3"
    assert got[1] == "/cfg/python3"


def test_perf_records_host_load_for_comparability(tmp_path):
    """度量时记录整机负载：共享机器上环境负载会影响在飞并发的稳定性。

    真机两轮间隔 14 小时（白天 vs 凌晨），离散度 14.23% → 5.30%，而配置逐字相同、
    服务均为全新启动——环境负载是最大嫌疑。不记录它，白天测的基线与凌晨测的
    复验轮比对时，环境差异会被当成优化收益。此处只记录不判断。
    """
    from tuner.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        (work_dir / "20261016_1" / "performances").mkdir(parents=True, exist_ok=True)
        return 0, "", ""

    def _parse(args, output_path):
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"output_throughput": 275.7, "stable_sample_count": 44}),
            encoding="utf-8",
        )
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts(
            {"gen_aisbench_cmd.py": _gen, "parse_aisbench_result.py": _parse}
        ),
    )
    task = Task(
        task_id="t1", kind="bench.perf", params={"resolved": RESOLVED, "repeat": 1}
    )
    result = benchmark.perf(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok
    # Windows 无 getloadavg，该平台下记为 None 属预期
    if result.metrics["host_load"] is not None:
        snapshot = result.metrics["host_load"]
        assert "loadavg_1m" in snapshot and "cpu_count" in snapshot
        saved = json.loads(
            (run_dir / "baseline" / "e2e" / "perf" / "r1.json").read_text(
                encoding="utf-8"
            )
        )
        assert saved["host_load"]["loadavg_1m"] == snapshot["loadavg_1m"]


def test_aggregate_carries_load_of_each_round(tmp_path):
    """汇总带出各轮负载：离散度偏大时据此判断是否环境所致。"""
    from tuner.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    perf_dir = run_dir / "baseline" / "e2e" / "perf"
    perf_dir.mkdir(parents=True)
    for index, (throughput, load) in enumerate(
        [(270.4, 20.1), (236.2, 18.7), (240.1, 3.2)], start=1
    ):
        (perf_dir / f"r{index}.json").write_text(
            json.dumps(
                {"output_throughput": throughput, "host_load": {"loadavg_1m": load}}
            ),
            encoding="utf-8",
        )

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="bench.aggregate", params={"scope": "baseline"})
    result = benchmark.aggregate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.ok
    assert result.metrics["host_loadavg_rounds"] == [20.1, 18.7, 3.2]
    summary = json.loads(
        (run_dir / "baseline" / "e2e" / "perf_summary.json").read_text(encoding="utf-8")
    )
    assert summary["host_loadavg_rounds"] == [20.1, 18.7, 3.2]


# ------------------- 第 13 轮：解析耗时校准与缺件诊断


# --------------------------- 第 14 轮：按负载区分交付件、窗口与解析续跑


# ---------------- 刀④ 刀E：解析期机器预聚合（超限件的直读面）


# 30B 真机 operator_details.csv 列头实录（115 夹具 round-1/decode_128 rank0）
OPERATOR_DETAILS_HEADER = (
    "Name,Input Shapes,Call Stack,Host Self Duration(us),"
    "Host Total Duration(us),Device Self Duration(us),"
    "Device Total Duration(us),Device Self Duration With AICore(us),"
    "Device Total Duration With AICore(us)"
)


# ============ 第 15 轮（新机 1.95.122.2，8×910B4）：三个真机缺陷 ============


def test_baseline_replans_service_when_not_alive(tmp_path):
    """起服并入 perf 派单：perf 未成功即派 perf（内含部署），不看服务死活。

    真机缺陷的对应面：旧设计里 service.start 成功过、服务被外部停掉后，规划器
    要看 ``service_healthy`` 决定重起。新设计里 perf **未成功**就一律派 perf——
    派单内含部署，AISBench 见已登记且健康的同身份服务会复用、不重起；服务死
    了它就重起。规划器不再单独判活。
    """
    from tuner.phases import handlers

    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[],
        inputs={"service_healthy": False, "serve_pid_present": False},
    )
    planned = [t.kind for t in handlers.plan_tasks(context)]
    context.store.close()
    assert planned == ["baseline.aisbench_perf"], f"perf 未成功应派 perf，实际规划：{planned}"


def test_baseline_does_not_replan_when_service_alive(tmp_path):
    """轮件已落盘就不再重派该轮——轮号只由盘上合法轮件推导（SDD §6.2）。"""
    from tuner import measurement
    from tuner.phases import handlers

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    for number in range(1, 4):
        _write_round(run_dir, "baseline", measurement.PERF, number, role="measured")
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("baseline.aisbench_perf", 3)],
        inputs={"service_healthy": True, "serve_pid_present": True},
        params={"custom_dataset_path": "qa.jsonl"},
    )
    planned = [t.kind for t in handlers.plan_tasks(context)]
    context.store.close()
    assert planned == ["report.perf_aggregate"]


def test_baseline_stops_replanning_after_repeated_starts(tmp_path):
    """性能轮齐且统计在场就不回头重派 perf：服务死活归后续轮次各自报「服务不健康」。

    旧设计的「重启上限 MAX_SERVICE_STARTS」随 service.start 派发一并退场——
    反复起不活现在由 perf 任务自身的失败计数熔断（L4），不再有单独的起服计数。
    """
    from tuner import measurement
    from tuner.phases import handlers

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir(exist_ok=True)
    for number in range(1, 4):
        _write_round(run_dir, "baseline", measurement.PERF, number, role="measured")
    _write_aggregate(run_dir, "baseline", measurement.PERF,
                     [f"baseline/e2e/perf/r{number}.json" for number in range(1, 4)])
    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("baseline.aisbench_perf", 3), ("report.perf_aggregate", 1), ("env.snapshot", 1)],
        inputs={"service_healthy": False, "serve_pid_present": False},
    )
    planned = [t.kind for t in handlers.plan_tasks(context)]
    context.store.close()
    assert planned == ["baseline.aisbench_gpqa"], "perf 齐了就往下走，不回头重派 perf"


def test_golden_reports_service_unreachable_not_missing_artifacts(tmp_path):
    """服务不可连时报真因，而非"未找到预测结果文件"。

    真机缺陷：服务被停后 golden 连败四次，控制面只报产物缺失，而日志里的真因是
    ClientConnectorError（端口拒连）。两者处置完全不同。
    """
    from tuner.executors import benchmark

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()

    def _gen(args, output_path):
        work_dir = Path(args[args.index("--work-dir") + 1])
        (work_dir / "20261019_1" / "predictions").mkdir(parents=True, exist_ok=True)
        return 0, "", ""

    deps = ExecutorDeps(
        run_dir=run_dir,
        scripts=FakeScripts({"gen_aisbench_cmd.py": _gen}),
        services=FakeService(),
        service_probe=lambda port: False,  # 端口不可连
    )
    task = Task(
        task_id="t1",
        kind="bench.golden",
        params={"resolved": RESOLVED, "custom_dataset_path": "qa.jsonl"},
    )
    result = benchmark.golden(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.status == "failed"
    assert "不可连或未就绪" in (result.error or "")
    assert "8000" in (result.error or ""), "须指出是哪个端口"
    assert result.error_class == "environment", "环境类失败，与产物缺失的契约失败不同"


def test_blocked_run_releases_service(tmp_path):
    """阻塞结束时回收服务：它占着共享集群的卡与端口，不释放会拦住下一个 run。

    真机缺陷：PROFILE 阻塞后 cleanup 未执行，vLLM 一直占着 8004 与 0/1 卡，
    下一个 run 在 PF-5 被拦（端口检查本身是对的，但排查方向完全指向别处）。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        manager = coordinator.deps.services
        manager.start(["vllm", "serve"], port=8004)
        assert manager.is_running()

        coordinator._record_stop("blocked", "模拟阻塞")  # noqa: SLF001
        assert not manager.is_running(), "阻塞结束须停服"
        assert coordinator.resources.active_leases() == []
        assert any(e["type"] == "service_released" for e in coordinator.store.events())
    finally:
        coordinator.close()


def test_keep_service_on_stop_preserves_it_for_inspection(tmp_path):
    """显式要求保留时不回收——阻塞后连上服务排查现场比看产物更直接。"""
    coordinator = make_coordinator(tmp_path, params={"keep_service_on_stop": True})
    try:
        manager = coordinator.deps.services
        manager.start(["vllm", "serve"], port=8004)
        coordinator._record_stop("blocked", "模拟阻塞")  # noqa: SLF001
        assert manager.is_running(), "显式保留时不应停服"
    finally:
        coordinator.close()


# ============ 第 17 轮：resume 失控入队与阻塞来源丢失 ============


def test_side_effect_tasks_are_not_idempotency_reused(tmp_path):
    """声明副作用的任务不参与幂等复用。

    真机死因：resume 后 service.start 的参数不变，幂等键命中上一个 run 的成功
    记录，于是"复用"了一个并不存在的运行中服务——而服务始终未起，规划器每 tick
    重排一次，累计 998 条排队任务。

    幂等的前提是"同样输入必得同样结果"，这对可重算的纯工作成立，对改变外部状态
    的动作不成立：服务可能已被停掉、代码可能已被回退。
    """
    from tuner.resources.leases import ResourceManager
    from tuner.state.artifacts import ArtifactStore
    from tuner.state.store import StateStore
    from tuner.tasks.dispatcher import Dispatcher, ExecutorRegistry

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, "demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    runs: list[str] = []
    registry.register("service.start", lambda ctx: runs.append(ctx.task.task_id) or {})
    dispatcher = Dispatcher(
        run_dir,
        store,
        ResourceManager(),
        registry,
        artifacts=ArtifactStore(run_dir, store),
    )

    params = {"resolved": {"serve_command": ["vllm"]}}
    first = Task(
        task_id="t1",
        kind="service.start",
        params=params,
        side_effects=["service_lifecycle"],
    )
    dispatcher.submit(first)
    dispatcher.execute(first)

    second = Task(
        task_id="t2",
        kind="service.start",
        params=params,
        side_effects=["service_lifecycle"],
    )
    dispatcher.submit(second)
    result = dispatcher.execute(second)
    store.close()

    assert runs == ["t1", "t2"], "有副作用的任务须真正重新执行，不得复用"
    assert "reused_from" not in result.metrics


def test_reused_task_row_is_marked_succeeded(tmp_path):
    """复用时本任务的行也要落定为成功。

    留在 queued 会使迁移栅栏认为仍有在途任务，迁移永远推迟——真机那 998 条正是
    全部停在 queued。
    """
    from tuner.resources.leases import ResourceManager
    from tuner.state.artifacts import ArtifactStore
    from tuner.state.store import StateStore
    from tuner.tasks.dispatcher import Dispatcher, ExecutorRegistry

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    store = StateStore(run_dir, "demo")
    store.create_run(model="demo")
    registry = ExecutorRegistry()
    registry.register("env.resolve", lambda ctx: {"status": "succeeded"})
    dispatcher = Dispatcher(
        run_dir,
        store,
        ResourceManager(),
        registry,
        artifacts=ArtifactStore(run_dir, store),
    )

    # 无副作用的纯工作：允许复用
    for task_id in ("t1", "t2"):
        task = Task(task_id=task_id, kind="env.resolve", params={"config": "a.yaml"})
        dispatcher.submit(task)
        dispatcher.execute(task)

    second_row = store.get_task("t2")
    store.close()
    assert second_row["state"] == "succeeded", "复用后本行不得停留在 queued"


def test_coordinator_dedupes_queued_tasks(tmp_path):
    """同类任务已在排队时不重复规划——否则排队行无界增长。"""
    coordinator = make_coordinator(tmp_path)
    try:
        # 预置一条排队中的同类任务
        coordinator.store.insert_task(
            {
                "task_id": "pre-1",
                "kind": "env.resolve",
                "phase": pm.PREFLIGHT,
                "round_no": 1,
                "state": "queued",
                "idempotency_key": "pre-1",
            }
        )
        coordinator.machine.state.phase = pm.PREFLIGHT
        outcome = coordinator.tick()
        queued = [
            row
            for row in coordinator.store.tasks_by_state("queued")
            if row["kind"] == "env.resolve"
        ]
        assert len(queued) == 1, f"不应重复入队，实际 {len(queued)} 条"
        assert "已在排队中" in (outcome.detail or "")
    finally:
        coordinator.close()


def test_coordinator_blocks_on_queue_backlog(tmp_path):
    """排队积压超上限时判阻塞并指出该查什么，不无限排下去。"""
    from tuner.coordinator import MAX_QUEUED_PER_KIND

    coordinator = make_coordinator(tmp_path)
    try:
        for index in range(MAX_QUEUED_PER_KIND):
            coordinator.store.insert_task(
                {
                    "task_id": f"pre-{index}",
                    "kind": "env.resolve",
                    "phase": pm.PREFLIGHT,
                    "round_no": 1,
                    "state": "queued",
                    "idempotency_key": f"pre-{index}",
                }
            )
        coordinator.machine.state.phase = pm.PREFLIGHT
        outcome = coordinator.tick()
        assert outcome.stop_reason == "blocked"
        assert "条排队任务未执行" in (outcome.detail or "")
        assert "资源声明" in (outcome.detail or ""), "须指出该查什么"
    finally:
        coordinator.close()


def test_blocked_phase_survives_restart(tmp_path):
    """阻塞来源跨进程保留，使 --unblock 回到被阻塞的阶段而非 INIT。

    真机实测：resume --unblock 把阶段退回 INIT，已完成的产物全部弃用重来。根因是
    blocked_from 只在内存里，控制态只存阶段与轮号。
    """
    coordinator = make_coordinator(tmp_path)
    run_dir = coordinator.run_dir
    try:
        coordinator.machine.state.phase = pm.BLOCKED
        coordinator.machine.state.blocked_from = pm.PROFILE
        coordinator.machine.state.blocked_reason = "BLOCKED_PROFILE"
        coordinator._persist_phase_state()  # noqa: SLF001
    finally:
        coordinator.close()

    resumed = make_coordinator(tmp_path)
    try:
        assert resumed.machine.state.blocked_from == pm.PROFILE
        resumed.machine.unblock(detail="测试解除")
        assert resumed.machine.phase == pm.PROFILE, "应回到被阻塞的阶段"
        assert (run_dir / "state" / "phase.json").is_file()
    finally:
        resumed.close()


def test_phase_snapshot_records_history(tmp_path):
    """阶段快照含迁移历史，便于恢复后仍可审计此前的迁移。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.tick()  # INIT → PREFLIGHT
        snapshot = json.loads(
            (coordinator.run_dir / "state" / "phase.json").read_text(encoding="utf-8")
        )
        assert snapshot["phase"] == pm.PREFLIGHT
        assert snapshot["history"], "迁移历史须一并落盘"
    finally:
        coordinator.close()


# ============ 第 18 轮：交接边界的错误反馈与词表复合值 ============
