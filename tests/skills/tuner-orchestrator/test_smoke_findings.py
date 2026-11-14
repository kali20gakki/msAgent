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

from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task
from test_coordinator import (
    RESOLVED,
    FakeScripts,
    FakeService,
    aisbench_behaviors,
    make_coordinator,
    make_plan_context,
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
    # PF-9 的输入：各用例若要验别的门禁，这项须预置为通过
    "torch_npu_available": True,
    # PF-10 的输入：env.versions 链尾任务产物在场（各用例若要验「任务还没
    # 跑完」的瞬态停留，可覆盖为 False）
    "versions_snapshot_present": True,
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
    （起服务 → golden×3 → 快照 → 五轮 perf → 汇总 → 底座互比 → 摘要）与随后的
    迁移。golden 三轮是判读端底座法的输入（关联项 3）：清单逐轮落
    golden.r{N}.json 互不覆盖，采满后派底座互比（仅建底座），下沿喂基线摘要的
    golden_baseline_consistency。
    """
    coordinator = make_coordinator(
        tmp_path, scripts=FakeScripts(aisbench_behaviors()), params={"ramp_up_sec": 0}
    )
    try:
        for _ in range(20):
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
            "report.golden_compare",
            "report.baseline_summary",
        ):
            assert expected in kinds, f"{expected} 应已执行，实际：{kinds}"
        assert kinds.count("bench.perf") == 5, "perf 须跑满五轮（刀② b：弃 warmup 后四轮入统计）"
        assert kinds.count("bench.golden") == 3, "golden 须采满三轮（底座法输入）"

        summary = json.loads(
            (coordinator.run_dir / "baseline" / "baseline.json").read_text(
                encoding="utf-8"
            )
        )
        assert summary["throughput_median"] > 0
        assert summary["bench_lock"], "度量口径须在基线阶段完整锁定"
        # 底座一致率全链真跑：假件落真形态逐对明细（全 100.0）→ 执行器聚合下沿
        # 100.0 → 规划层 /100 边界换算 → 1.0（skill 线分数口径满分）——不再是
        # 无产出方的空转缺省
        assert summary["golden_baseline_consistency"] == 1.0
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
        (run_dir / "baseline" / "e2e" / "accuracy" / "golden.r1.json").read_text(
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


# --------------------------------------- 第 10 轮：perf 口径参数与结果解析


def test_perf_args_come_from_nested_perf_section(tmp_path):
    """基准口径在 aisbench_args["perf"] 嵌套段内，须展开后传给脚本。

    真机实测：只看顶层时一项都取不到，脚本全部落到自身默认值，跑出的请求数与
    并发都与配置不符（配 16 并发 4，实跑并发 16）。而这不报错——一个只跑 2 个
    请求、75ms 的"性能基线"会被当真。
    """
    from msagent.tuner_orchestrator.executors import benchmark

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
    from msagent.tuner_orchestrator.executors import benchmark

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

    _sys.path.insert(0, "skills/tuner/vllm-operator-e2e-test/scripts")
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

    _sys.path.insert(0, "skills/tuner/vllm-operator-e2e-test/scripts")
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

    _sys.path.insert(0, "skills/tuner/vllm-operator-e2e-test/scripts")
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
    from msagent.tuner_orchestrator.executors import benchmark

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
    from msagent.tuner_orchestrator.executors import benchmark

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
    from msagent.tuner_orchestrator.executors import benchmark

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


def test_profiler_output_dir_read_from_serve_command():
    """profiler 落盘目录取自 serve_command 的 --profiler-config——那是启动时实际生效的值。"""
    from msagent.tuner_orchestrator.executors.profiling import _profiler_output_dir

    resolved = {
        "serve_command": [
            "vllm",
            "serve",
            "/m",
            "--profiler-config",
            json.dumps({"profiler": "torch", "torch_profiler_dir": "/data/pf/e2e"}),
        ],
        "profiler_output_dir": "./should_not_be_used",
    }
    assert _profiler_output_dir(resolved) == "/data/pf/e2e"


def test_profiler_output_dir_falls_back_to_top_level():
    """serve_command 无 --profiler-config 时退回顶层 profiler_output_dir。"""
    from msagent.tuner_orchestrator.executors.profiling import _profiler_output_dir

    got = _profiler_output_dir({"serve_command": ["vllm"], "profiler_output_dir": "pf"})
    assert got is not None and got.endswith("pf")
    assert _profiler_output_dir({"serve_command": ["vllm"]}) is None


def test_collect_archives_all_ranks_into_per_load_dir(tmp_path):
    """采集后把服务侧落盘的全部 rank 数据归档到 round-N/profiling/<负载>/raw/。

    profiler 输出目录在服务启动时随 --profiler-config 固定，对整个 run 只有一处
    （轮号与负载名在启动时均未知），而阶段门禁扫 round-N/profiling/<负载>/。真机
    上数据采到了却被判"未出现原始数据目录"，正是两处路径不一致。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    profiler_dir = tmp_path / "model_profiler" / "e2e_pf"
    profiler_dir.mkdir(parents=True)

    def _post(url: str, timeout: float) -> int:
        if url.endswith("/stop_profile"):
            # 张量并行：每张卡各落一份
            for rank in (0, 1):
                target = profiler_dir / f"rank{rank}_34576_20261015112108_ascend_pt"
                target.mkdir(exist_ok=True)
                (target / "PROF_data").write_text("x", encoding="utf-8")
        return 200

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts(), http_post=_post)
    task = Task(
        task_id="t1",
        kind="profile.collect",
        params={
            "resolved": {
                "serve_command": ["vllm"],
                "profiler_output_dir": str(profiler_dir),
            },
            "port": 8004,
            "round_no": 1,
            "ramp_up_sec": 0,
            "flush_timeout_sec": 5,
            "load": {"name": "decode_128", "window_seconds": 0, "pressure_time": 1},
        },
    )
    result = profiling.collect(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.ok, result.error
    archive = run_dir / "round-1" / "profiling" / "decode_128" / "raw"
    assert result.metrics["raw_dir"] == str(archive)
    assert sorted(result.metrics["archived"]) == [
        "rank0_34576_20261015112108_ascend_pt",
        "rank1_34576_20261015112108_ascend_pt",
    ], "两张卡的数据都要归档，逐 rank 都需解析"
    assert (archive / "rank0_34576_20261015112108_ascend_pt" / "PROF_data").is_file()
    # 移动而非复制：原始数据可达数 GB，不应在磁盘上留两份
    assert not (profiler_dir / "rank0_34576_20261015112108_ascend_pt").exists()


def test_collect_fails_without_profiler_dir(tmp_path):
    """无法确定服务侧落盘目录时判契约失败，不猜路径。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    task = Task(
        task_id="t1",
        kind="profile.collect",
        params={
            "resolved": {"serve_command": ["vllm"]},
            "port": 8004,
            "load": {"name": "d", "window_seconds": 0},
        },
    )
    result = profiling.collect(
        RunnerContext(task=task, run_dir=run_dir, extra={}),
        ExecutorDeps(
            run_dir=run_dir, scripts=FakeScripts(), http_post=lambda u, t: 200
        ),
    )
    assert result.status == "failed"
    assert "profiler 落盘目录" in (result.error or "")


def test_parse_handles_each_rank_separately(tmp_path):
    """逐 rank 解析：解析函数只接受单个 ascend_pt 目录。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)
    for rank in (0, 1):
        pt = raw / f"rank{rank}_1_2_ascend_pt"
        out = pt / "ASCEND_PROFILER_OUTPUT"
        out.mkdir(parents=True)
        for name in profiling.DELIVERABLES:
            (out / name).write_text("data", encoding="utf-8")

    analysed: list[str] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            analysed.append(command[-1])
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    assert len(analysed) == 2, f"两个 rank 应各解析一次，实际 {len(analysed)}"
    assert all("ascend_pt" in c for c in analysed)


def test_parse_fails_when_no_ascend_pt(tmp_path):
    """归档目录下没有 ascend_pt 时判失败，而非对空目录调用解析。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(
        RunnerContext(task=task, run_dir=run_dir, extra={}),
        ExecutorDeps(run_dir=run_dir, scripts=FakeScripts()),
    )
    assert result.status == "failed"
    assert "未找到 ascend_pt 目录" in (result.error or "")


# ------------------------- 第 12 轮：解析所用解释器需带 torch_npu


def test_preflight_probes_torch_npu_interpreter(tmp_path):
    """预检探明带 torch_npu 的解释器并落盘，供 PROFILE 阶段取用。

    控制面装在隔离工具环境里，其自身解释器通常不带 torch_npu，而离线解析必须用
    带它的那个。不预先探明就要等采集跑完数分钟才在解析那一步失败。
    """
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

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
    from msagent.tuner_orchestrator.executors import env
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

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


def test_pf9_blocks_when_torch_npu_missing():
    """需采集的 run 若无带 torch_npu 的解释器，在预检即阻塞并列出已探候选。"""
    base = {
        **PREFLIGHT_BASE,
        "aisbench_env_ok": True,
        "dataset_present": True,
        "torch_npu_available": False,
        "torch_npu_probed": ["/a/python3", "/b/python3"],
    }
    decision = decide_next_phase(base)
    assert decision is not None and decision.target == pm.BLOCKED
    assert "PF-9" in decision.detail
    assert "/a/python3" in decision.detail


def test_pf9_not_required_without_profiling():
    """不采集的 run（operator_only）不受 PF-9 约束。"""
    decision = decide_next_phase(
        {
            **PREFLIGHT_BASE,
            "intent_mode": "operator_only",
            "aisbench_env_ok": True,
            "dataset_present": True,
            "torch_npu_available": False,
        }
    )
    assert decision is not None and decision.target == pm.BASELINE


def test_parse_uses_interpreter_from_preflight(tmp_path):
    """解析取用预检探明的解释器，而非控制面自身的。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "baseline").mkdir(parents=True)
    (run_dir / "baseline" / "preflight_report.json").write_text(
        json.dumps({"torch_npu_python": "/opt/py/bin/python3"}), encoding="utf-8"
    )
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    pt = raw / "rank0_1_2_ascend_pt"
    out = pt / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")

    used: list[str] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            used.append(command[0])
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok, result.error
    assert used == ["/opt/py/bin/python3"]


def test_torch_npu_candidates_prefer_vllm_sibling(monkeypatch):
    """候选顺序：显式指定 > vllm 同目录 python > PATH 上的 python。

    依据是"能跑 vllm 的解释器一定能解析 profiler 数据"——vllm 本身依赖
    torch_npu，这比依赖 PATH 顺序可靠。
    """
    from msagent.tuner_orchestrator.executors.base import torch_npu_candidates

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
    from msagent.tuner_orchestrator.executors import benchmark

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
    from msagent.tuner_orchestrator.executors import benchmark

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


def test_parse_timeout_scales_with_data_size(tmp_path):
    """解析超时按数据量计算，不用固定值。

    真机实测：prefill 1.4 MB/卡 用 30.9 s，decode 476 MB/卡 用 503.0 s——固定开销
    约 30 s、边际约 1 s/MB，以线性为主。固定 1 小时对 3 GB/卡（约 51 分钟）余量
    过薄，而真模型的量级比小模型高两个数量级。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    pt = raw / "rank0_1_2_ascend_pt"
    out = pt / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")
    # 约 3 MB 的原始数据
    (pt / "big.bin").write_bytes(b"x" * (3 * 1024 * 1024))

    timeouts: list[float] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            timeouts.append(timeout)
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    # 小数据量时取下限，不会低到不够固定开销
    assert timeouts[0] >= profiling.PARSE_MIN_TIMEOUT_SEC
    assert result.metrics["raw_size_mb"], "数据量须记录，供校准超时参数"
    assert "elapsed_sec" in result.metrics


def test_parse_timeout_can_be_overridden(tmp_path):
    """显式给定超时时以其为准——真模型的量级可能超出线性外推的适用范围。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "d" / "raw"
    out = raw / "rank0_1_2_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")

    seen: list[float] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            seen.append(timeout)
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(
        task_id="t1",
        kind="profile.parse",
        params={"raw_dir": str(raw), "timeout_sec": 99},
    )
    profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert seen == [99.0]


def test_validate_distinguishes_parsed_but_empty_from_unparsed(tmp_path):
    """区分"解析未完成"与"解析完成但无算子级统计"——两者缺件表现相同，处置不同。

    真机实测：prefill_2048 两 rank 各 6 个文件（analyse.done / analysis.db /
    api_statistic.csv / trace_view.json 等），而 decode_128 各 12 个（多出
    op_statistic / kernel_details / operator_details / step_trace_time 等算子级
    统计）。解析退出码正常、analyse.done 存在，故不是解析失败。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    profiling_dir = run_dir / "round-1" / "profiling"

    # decode：交付件齐备
    decode_out = (
        profiling_dir / "decode_128" / "raw" / "r0_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    )
    decode_out.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (decode_out / name).write_text("data", encoding="utf-8")

    # prefill：解析完成（analyse.done + trace_view）但无算子级统计
    prefill_out = (
        profiling_dir
        / "prefill_2048"
        / "raw"
        / "r0_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    prefill_out.mkdir(parents=True)
    (prefill_out / "analyse.done").write_text("ok", encoding="utf-8")
    (prefill_out / "trace_view.json").write_text("{}", encoding="utf-8")
    (prefill_out / "api_statistic.csv").write_text("a", encoding="utf-8")

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="profile.validate", params={"round_no": 1})
    result = profiling.validate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.status == "failed", "缺算子级统计仍须拦住——归因读的正是这些文件"
    assert "解析已完成但缺" in (result.error or "")
    assert "pressure_time" in (result.error or ""), "须给出可执行的处置方向"


def test_validate_reports_unparsed_differently(tmp_path):
    """解析未完成时给出不同诊断：该重采或重解析，而非加大窗口。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    out = (
        run_dir
        / "round-1"
        / "profiling"
        / "decode"
        / "raw"
        / "r0_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    out.mkdir(parents=True)
    (out / "api_statistic.csv").write_text("a", encoding="utf-8")

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="profile.validate", params={"round_no": 1})
    result = profiling.validate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )

    assert result.status == "failed"
    assert "解析未完成" in (result.error or "")


# --------------------------- 第 14 轮：按负载区分交付件、窗口与解析续跑


def test_prefill_load_requires_timeline_deliverables_only(tmp_path):
    """prefill 型负载只要求时间线级产物。

    真机实测（窗口 70s 与 200s 各验证一次）：prefill_2048 数据量 2.8MB → 2.5MB
    纹丝不动，各 rank 始终 6 个文件、无算子级统计——该负载类型天然如此，加大
    采集窗口无意义。归因的算子级热点从 decode 侧取得。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    out = (
        run_dir
        / "round-1"
        / "profiling"
        / "prefill_2048_512"
        / "raw"
        / "r0_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    out.mkdir(parents=True)
    for name in profiling.TIMELINE_ONLY_DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="profile.validate", params={"round_no": 1})
    result = profiling.validate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert result.ok, result.error


def test_decode_load_still_requires_operator_statistics(tmp_path):
    """decode 型负载仍要求算子级统计——归因读的正是这两个文件，缺则误拦。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    out = (
        run_dir
        / "round-1"
        / "profiling"
        / "decode_128_128"
        / "raw"
        / "r0_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    out.mkdir(parents=True)
    (out / "trace_view.json").write_text("{}", encoding="utf-8")

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="profile.validate", params={"round_no": 1})
    result = profiling.validate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert result.status == "failed"
    assert "op_statistic.csv" in (result.error or "")


def test_unparseable_load_name_defaults_to_strict():
    """目录名解析不出长度比时从严要求 decode 型——宁误拦不误放。"""
    from msagent.tuner_orchestrator.executors.profiling import required_deliverables

    assert required_deliverables("自定义负载") == required_deliverables(
        "decode_128_128"
    )


def test_plan_honors_per_load_window(tmp_path):
    """窗口可按负载单独配置：prefill 单请求耗时长，常需更长窗口。

    此前 plan 用全局 window_seconds 统一套用，per-load 配置不被采用——真机
    为此把全局窗口 30→170，decode 被连带放大到 15GB 数据。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    resolved = {
        **RESOLVED,
        "profiling": {
            "window_seconds": 30,
            "loads": [
                {"name": "decode_128_128", "input_len": 128, "output_len": 128},
                {
                    "name": "prefill_2048_512",
                    "input_len": 2048,
                    "output_len": 512,
                    "window_seconds": 100,
                },
            ],
        },
    }
    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(
        task_id="t1",
        kind="profile.plan",
        params={"resolved": resolved, "round_no": 1},
    )
    result = profiling.plan(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    plan = json.loads(
        (run_dir / "round-1" / "profiling" / "plan.json").read_text(encoding="utf-8")
    )
    by_name = {load["name"]: load for load in plan["loads"]}
    assert by_name["decode_128_128"]["window_seconds"] == 30
    assert by_name["prefill_2048_512"]["window_seconds"] == 100
    assert by_name["prefill_2048_512"]["pressure_time"] > 100


def test_parse_skips_completed_ranks(tmp_path):
    """重试跳过已有 analyse.done 的 rank：单 rank 解析可达 100 分钟，从头再来致命。

    真机实测：rank1 解析约 1.5 小时后进程消失，重试把已完成的 rank0 又解析了
    一遍——15GB 级数据上每次重试多耗数小时。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)

    # rank0 已完成（有完成标记与产物）
    done_out = raw / "rank0_1_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    done_out.mkdir(parents=True)
    (done_out / "analyse.done").write_text("ok", encoding="utf-8")
    for name in profiling.DELIVERABLES:
        (done_out / name).write_text("data", encoding="utf-8")

    # rank1 未完成（无标记）
    pending = raw / "rank1_2_2_ascend_pt"
    pending.mkdir()

    analysed: list[str] = []

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            analysed.append(command[-1])
            out = pending / "ASCEND_PROFILER_OUTPUT"
            out.mkdir(exist_ok=True)
            (out / "analyse.done").write_text("ok", encoding="utf-8")
            for name in profiling.DELIVERABLES:
                (out / name).write_text("data", encoding="utf-8")
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    assert len(analysed) == 1, "只应解析未完成的 rank1"
    assert "rank1_2_2_ascend_pt" in analysed[0]
    assert result.metrics["skipped_completed"] == ["rank0_1_1_ascend_pt"]


def test_parse_all_completed_short_circuits(tmp_path):
    """全部 rank 已完成时直接成功，不重复解析任何一个。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "d" / "raw"
    raw.mkdir(parents=True)
    out = raw / "rank0_1_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    (out / "analyse.done").write_text("ok", encoding="utf-8")
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            raise AssertionError("全部已完成时不应再调解析")

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok
    assert result.metrics["skipped_completed"] == ["rank0_1_1_ascend_pt"]


# ---------------- 刀④ 刀E：解析期机器预聚合（超限件的直读面）


# 30B 真机 operator_details.csv 列头实录（115 夹具 round-1/decode_128 rank0）
OPERATOR_DETAILS_HEADER = (
    "Name,Input Shapes,Call Stack,Host Self Duration(us),"
    "Host Total Duration(us),Device Self Duration(us),"
    "Device Total Duration(us),Device Self Duration With AICore(us),"
    "Device Total Duration With AICore(us)"
)


def test_parse_writes_op_shape_summary_per_rank(tmp_path):
    """【刀④ 刀E】解析期为每 rank 落 per-op×shape 预聚合摘要。

    动因＝30B analyst 末会话撞 14.3MB operator_details.csv 超 256KB 读取上限，
    拒文的「改用更有针对性的请求」是死路。聚合口径：(Name, Input Shapes) 组内
    计数与 Device Total Duration 求和、按总耗时降序；含逗号的 shape 经 CSV
    引号转义往返不破列。
    """
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode_128" / "raw"
    raw.mkdir(parents=True)
    rows = [
        # 同 (op, shape) 两行——聚合求和；shape 含逗号与分号（真机形态）
        'GroupedMatmul,"8,16;8,4096",,1.0,2.0,0,100.5,0,100.5',
        'GroupedMatmul,"8,16;8,4096",,1.0,2.0,0,50.5,0,50.5',
        "aten::slice,,,30.43,53.65,0,0,0,0",
        'FlashAttentionScore,"2,128;2,128",,5.0,6.0,0,80.0,0,80.0',
    ]
    detail = OPERATOR_DETAILS_HEADER + "\n" + "\n".join(rows) + "\n"
    for rank in (0, 1):
        out = raw / f"rank{rank}_1_2_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        out.mkdir(parents=True)
        (out / "operator_details.csv").write_text(detail, encoding="utf-8")
        for name in profiling.DELIVERABLES:
            (out / name).write_text("data", encoding="utf-8")

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)

    assert result.ok, result.error
    assert result.metrics["op_shape_summaries"] == [
        "rank0_1_2_ascend_pt",
        "rank1_1_2_ascend_pt",
    ]
    for rank in (0, 1):
        summary = (
            raw
            / f"rank{rank}_1_2_ascend_pt"
            / "ASCEND_PROFILER_OUTPUT"
            / profiling.OP_SHAPE_SUMMARY_NAME
        )
        assert summary.is_file(), f"rank{rank} 缺预聚合摘要"
        with summary.open("r", encoding="utf-8", newline="") as stream:
            table = list(csv.reader(stream))
    assert table[0] == [
        "Name",
        "Input Shapes",
        "Count",
        "Device Total Duration(us)",
        "Share(%)",
        "Avg Duration(us)",
    ]
    # 总耗时降序：GroupedMatmul(151) > FlashAttentionScore(80) > aten::slice(0)
    assert [row[0] for row in table[1:]] == [
        "GroupedMatmul",
        "FlashAttentionScore",
        "aten::slice",
    ]
    grouped = table[1]
    assert grouped[1] == "8,16;8,4096"  # 含逗号 shape 引号转义往返
    assert grouped[2] == "2"
    assert float(grouped[3]) == 151.0
    assert float(grouped[4]) == 65.368  # 151/231——组耗时占全表明细的比例
    assert float(grouped[5]) == 75.5
    assert float(table[2][3]) == 80.0


def test_parse_summary_backfills_completed_ranks_and_is_idempotent(tmp_path):
    """全跳过路径（重试/续跑）同样补摘要：本刀之前解析的 rank 此刻补上
    （不补的话旧 rank 的 analyst 还是死路）；非空摘要在场即跳过——幂等，
    重试不重算不覆盖。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)
    out = raw / "rank0_1_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    (out / "analyse.done").write_text("ok", encoding="utf-8")
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")
    (out / "operator_details.csv").write_text(
        OPERATOR_DETAILS_HEADER + "\naten::slice,,,1,1,0,9.5,0,9.5\n",
        encoding="utf-8",
    )

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            raise AssertionError("全部已完成时不应再调解析")

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok
    summary = out / profiling.OP_SHAPE_SUMMARY_NAME
    assert summary.is_file()  # 全跳过路径补上了摘要
    assert result.metrics["op_shape_summaries"] == ["rank0_1_1_ascend_pt"]

    # 幂等：非空摘要在场即跳过，不覆盖（覆盖＝重算浪费＋可能撕裂翻页中的一致性）
    tampered = "Name,Input Shapes,Count,Device Total Duration(us),Share(%),Avg Duration(us)\n"
    summary.write_text(tampered, encoding="utf-8")
    again = profiling.parse(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert again.ok
    assert again.metrics["op_shape_summaries"] == []
    assert summary.read_text(encoding="utf-8") == tampered


def test_parse_without_operator_details_has_no_summary(tmp_path):
    """原料缺席（旧解析/该工具链形态不产 operator_details）不产摘要也不失败
    ——get_artifact 切片参数仍是通用兜底，解析动作不因摘要不可产而失败。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)
    for rank in (0, 1):
        out = raw / f"rank{rank}_1_2_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        out.mkdir(parents=True)
        for name in profiling.DELIVERABLES:
            (out / name).write_text("data", encoding="utf-8")

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok, result.error
    assert result.metrics["op_shape_summaries"] == []
    assert not (
        raw / "rank0_1_2_ascend_pt" / "ASCEND_PROFILER_OUTPUT" / profiling.OP_SHAPE_SUMMARY_NAME
    ).exists()


def test_parse_summary_respects_byte_budget(tmp_path):
    """摘要表自身受 100KB 预算约束（工单红线「<100KB」）：行数帽之外字节帽
    先到即停在行边界——摘要表自己先超限等于把死路换个名字。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    raw = run_dir / "round-1" / "profiling" / "decode" / "raw"
    raw.mkdir(parents=True)
    out = raw / "rank0_1_1_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    out.mkdir(parents=True)
    # 400 组 × 长算子名（~270B/行）＝ ~110KB > 100KB 预算，且 400 < TOPN=500
    # ——先撞字节帽，恰好钉住「预算在行数帽之前生效」
    rows = [
        f"op_{i}_{'n' * 250},shape,1.0,2.0,0,{i + 1}.0,0,{i + 1}.0"
        for i in range(400)
    ]
    (out / "operator_details.csv").write_text(
        OPERATOR_DETAILS_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    for name in profiling.DELIVERABLES:
        (out / name).write_text("data", encoding="utf-8")

    class Scripts(FakeScripts):
        def _executor(self, command, *, cwd, env, timeout):
            return 0, "", ""

    deps = ExecutorDeps(run_dir=run_dir, scripts=Scripts())
    task = Task(task_id="t1", kind="profile.parse", params={"raw_dir": str(raw)})
    result = profiling.parse(RunnerContext(task=task, run_dir=run_dir, extra={}), deps)
    assert result.ok, result.error
    summary = out / profiling.OP_SHAPE_SUMMARY_NAME
    assert summary.stat().st_size <= profiling.OP_SHAPE_SUMMARY_BUDGET
    with summary.open("r", encoding="utf-8", newline="") as stream:
        data_rows = len(list(csv.reader(stream))) - 1
    assert 300 < data_rows < 400, data_rows  # 字节帽先到：少于组数、多于零


# ============ 第 15 轮（新机 1.95.122.2，8×910B4）：三个真机缺陷 ============


def test_load_type_uses_plan_lengths_not_name():
    """负载分型以 plan.json 的输入输出长度为准，不靠目录名编码。

    真机缺陷：负载名 prefill_2048 只含一个数字，名字解析不出长度比，落到严格
    分支，于是要求 prefill 产出它天然不产的算子级统计。而 plan.json 里
    input_len=2048 / output_len=512 记得很清楚——负载名是用户自由命名的文本，
    不该承载语义。
    """
    from msagent.tuner_orchestrator.executors.profiling import (
        DELIVERABLES,
        TIMELINE_ONLY_DELIVERABLES,
        required_deliverables,
    )

    # 同一负载，仅名字编码不同：长度给定时结论一致
    assert (
        required_deliverables("prefill_2048", input_len=2048, output_len=512)
        == TIMELINE_ONLY_DELIVERABLES
    )
    assert (
        required_deliverables("随便起的名字", input_len=2048, output_len=512)
        == TIMELINE_ONLY_DELIVERABLES
    )
    assert (
        required_deliverables("decode_128", input_len=128, output_len=128)
        == DELIVERABLES
    )
    # 长度取不到时才退回名字解析，仍解析不出则从严
    assert required_deliverables("prefill_2048") == DELIVERABLES
    assert required_deliverables("prefill_2048_512") == TIMELINE_ONLY_DELIVERABLES


def test_plan_load_lengths_reads_round_plan(tmp_path):
    """从 plan.json 读取各负载的输入输出长度；计划不可读时返回空而不抛错。"""
    from msagent.tuner_orchestrator.executors.profiling import plan_load_lengths

    run_dir = tmp_path / "tuner-demo"
    plan_path = run_dir / "round-1" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True)
    plan_path.write_text(
        json.dumps(
            {
                "round_no": 1,
                "loads": [
                    {"name": "prefill_2048", "input_len": 2048, "output_len": 512},
                    {"name": "decode_128", "input_len": 128, "output_len": 128},
                ],
            }
        ),
        encoding="utf-8",
    )
    lengths = plan_load_lengths(run_dir, 1)
    assert lengths["prefill_2048"] == (2048, 512)
    assert lengths["decode_128"] == (128, 128)
    assert plan_load_lengths(run_dir, 9) == {}, "无该轮计划时返回空"


def test_validate_passes_prefill_named_without_lengths(tmp_path):
    """真机场景直接回归：负载名 prefill_2048 + plan.json 有长度 → validate 通过。"""
    from msagent.tuner_orchestrator.executors import profiling

    run_dir = tmp_path / "tuner-demo"
    profiling_dir = run_dir / "round-1" / "profiling"
    profiling_dir.mkdir(parents=True)
    (profiling_dir / "plan.json").write_text(
        json.dumps(
            {
                "loads": [
                    {"name": "prefill_2048", "input_len": 2048, "output_len": 512},
                    {"name": "decode_128", "input_len": 128, "output_len": 128},
                ]
            }
        ),
        encoding="utf-8",
    )
    # prefill 只有时间线级产物（真机实测形态）
    prefill_out = (
        profiling_dir
        / "prefill_2048"
        / "raw"
        / "r0_ascend_pt"
        / "ASCEND_PROFILER_OUTPUT"
    )
    prefill_out.mkdir(parents=True)
    for name in profiling.TIMELINE_ONLY_DELIVERABLES:
        (prefill_out / name).write_text("data", encoding="utf-8")
    (prefill_out / "analyse.done").write_text("ok", encoding="utf-8")
    # decode 有算子级统计
    decode_out = (
        profiling_dir / "decode_128" / "raw" / "r0_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    )
    decode_out.mkdir(parents=True)
    for name in profiling.DELIVERABLES:
        (decode_out / name).write_text("data", encoding="utf-8")

    deps = ExecutorDeps(run_dir=run_dir, scripts=FakeScripts())
    task = Task(task_id="t1", kind="profile.validate", params={"round_no": 1})
    result = profiling.validate(
        RunnerContext(task=task, run_dir=run_dir, extra={}), deps
    )
    assert result.ok, result.error


def test_baseline_replans_service_when_not_alive(tmp_path):
    """服务不存活时重新规划启动，即使任务史中已成功过。

    真机缺陷：resume --unblock 后服务已被外部停掉（租约与 PID 文件被 Reconciler
    清理），但 service.start 在史中为成功，于是不重启，golden 直接打到没在监听
    的端口。
    """
    from msagent.tuner_orchestrator.phases import handlers

    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("service.start", 1)],
        inputs={"service_healthy": False, "serve_pid_present": False},
    )
    planned = [t.kind for t in handlers.plan_tasks(context)]
    context.store.close()
    assert planned == ["service.start"], f"服务已死应重启，实际规划：{planned}"


def test_baseline_does_not_replan_when_service_alive(tmp_path):
    """服务存活时不重复启动，继续推进度量。"""
    from msagent.tuner_orchestrator.phases import handlers

    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("service.start", 1)],
        inputs={"service_healthy": True, "serve_pid_present": True},
        params={"custom_dataset_path": "qa.jsonl"},
    )
    planned = [t.kind for t in handlers.plan_tasks(context)]
    context.store.close()
    assert planned == ["bench.golden"]


def test_baseline_stops_replanning_after_repeated_starts(tmp_path):
    """反复重启仍不存活时停止规划，交由 BL-1 门禁判阻塞而非无限重启。"""
    from msagent.tuner_orchestrator.phases import handlers

    context = make_plan_context(
        tmp_path,
        pm.BASELINE,
        done=[("service.start", handlers.MAX_SERVICE_STARTS)],
        inputs={"service_healthy": False, "serve_pid_present": False},
    )
    planned = handlers.plan_tasks(context)
    context.store.close()
    assert planned == []


def test_golden_reports_service_unreachable_not_missing_artifacts(tmp_path):
    """服务不可连时报真因，而非"未找到预测结果文件"。

    真机缺陷：服务被停后 golden 连败四次，控制面只报产物缺失，而日志里的真因是
    ClientConnectorError（端口拒连）。两者处置完全不同。
    """
    from msagent.tuner_orchestrator.executors import benchmark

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
    from msagent.tuner_orchestrator.resources.leases import ResourceManager
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry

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
    from msagent.tuner_orchestrator.resources.leases import ResourceManager
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry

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
    from msagent.tuner_orchestrator.coordinator import MAX_QUEUED_PER_KIND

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


def _candidate(**kw):
    """出：一条合规的候选记录，按需覆盖字段。"""
    base = {
        "op": "token_bin_counts_kernel",
        "source": "vllm-ascend",
        "dsl": "triton",
        "status": "pending",
        "score_pct": 13.3,
    }
    base.update(kw)
    return base


def test_pending_candidate_may_span_sources():
    """未选中候选可跨来源或跨 DSL：真实热点确实可能在两侧都有可改处。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_hotspots(
        {"round": 1, "candidates": [_candidate(source=["cann", "vllm-ascend"])]},
        path="round-1/hotspots.json",
    )
    assert errors == [], [str(e) for e in errors]


def test_selected_candidate_must_have_single_source():
    """选中候选的来源与 DSL 须单一：回灌要确定改哪个仓、编译要确定用哪条工具链。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_hotspots(
        {
            "round": 1,
            "candidates": [
                _candidate(
                    status="selected",
                    source=["cann", "vllm-ascend"],
                    source_path="/repo/a.py",
                    shapes_topn=[{"m": 1}],
                )
            ],
        },
        path="round-1/hotspots.json",
    )
    messages = [str(e) for e in errors]
    assert any("来源须单一" in m for m in messages), messages


def test_concatenated_string_is_still_rejected():
    """``'cann+vllm-ascend'`` 这类字符串拼接仍被拒——跨来源应写成列表。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_hotspots(
        {"round": 1, "candidates": [_candidate(source="cann+vllm-ascend")]},
        path="round-1/hotspots.json",
    )
    assert any("不在词表" in str(e) for e in errors)


def test_under_threshold_status_is_in_the_vocabulary():
    """2a 杠下不丢档：结转降级态 ``under_threshold`` 在候选状态词表内
    （结转写的池要在下一轮过 AT-1 的 schema 校验，词表缺词＝降级条目
    整池被判不合规），自造状态词仍拒。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_hotspots(
        {
            "round": 2,
            "candidates": [
                _candidate(
                    status="under_threshold",
                    rejected_in_round=1,
                    reject_reason="reject_below_threshold",
                    reject_facts={"speedup_pct": 10.318, "edit_round": 2},
                )
            ],
        },
        path="round-2/hotspots.json",
    )
    assert errors == [], [str(e) for e in errors]

    bogus, _ = schema.validate_hotspots(
        {"round": 2, "candidates": [_candidate(status="below_bar")]},
        path="round-2/hotspots.json",
    )
    assert any("不在词表" in str(e) for e in bogus)


def test_hotspots_notes_are_optional_but_typed():
    """【刀③ 刀D】notes 可选注记段：缺席不误（旧 run 兼容）、在场形态不对要拦。

    注记承载机器面事实的转录（如采集 rank 截断——谁被摘、依据是什么），是给
    后续轮次与终报读的；脏形态＝读的人拿到噪声。
    """
    from msagent.tuner_orchestrator.state import schema

    def errors_of(payload):
        errors, _ = schema.validate_hotspots(payload, path="round-1/hotspots.json")
        return [str(e) for e in errors]

    # 合法：非空字符串数组
    assert (
        errors_of(
            {
                "round": 1,
                "candidates": [_candidate()],
                "notes": ["采集截断：rank2/rank3 已摘出归因输入（计数分叉＝截断假象）"],
            }
        )
        == []
    )
    # 缺席＝旧 run 兼容，不误
    assert errors_of({"round": 1, "candidates": [_candidate()]}) == []
    # 脏形态拦下：单条字符串、对象、数组里混非串或空串
    for bogus in ("截断注记", {"note": "x"}, ["ok", 3], [""]):
        messages = errors_of(
            {"round": 1, "candidates": [_candidate()], "notes": bogus}
        )
        assert any("注记段" in m for m in messages), messages


def test_handoff_surfaces_schema_errors(tmp_path):
    """交接点的产物不合规时，校验错误须出现在提示文案与事件流里。

    27 条校验错误算出后被丢弃——命令行只说"仍在等你"，事件流
    grep 不到任何记录。AI 会话写了一份差几个字段的产物，无从知道差在哪。
    """
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.G_PLAN
        # 落回一份字段名写错的热点产物（用 name/round_no 而非 op/round）
        round_dir = coordinator.run_dir / "round-1"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "hotspots.json").write_text(
            json.dumps(
                {
                    "round_no": 1,
                    "candidates": [
                        {"name": "k1", "status": "selected", "source": "vllm-ascend"}
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        assert "校验未通过" in outcome.detail, outcome.detail
        assert "round" in outcome.detail, "须列出具体缺失字段"
        assert "resume" in outcome.detail, "须给出修正后的下一步命令"

        events = [
            e
            for e in coordinator.store.events()
            if e["type"] == "handoff_product_rejected"
        ]
        assert events, "错误清单须写入事件流，使其可被外部观测"
        assert events[0]["payload"]["errors"], "事件须携带具体错误"
        assert "hotspots.json" in events[0]["payload"]["product"]
    finally:
        coordinator.close()


def test_handoff_without_product_says_what_is_expected(tmp_path):
    """产物尚未落回时给出期望路径，而非只说"由 AI 会话接管"。"""
    coordinator = make_coordinator(tmp_path)
    try:
        coordinator.machine.state.phase = pm.G_PLAN
        outcome = coordinator.tick()
        assert outcome.stop_reason == "handoff"
        assert "hotspots.json" in outcome.detail, "须指明期望产物"
        assert "校验未通过" not in outcome.detail, "产物未落回不等于不合规"
        rejected = [
            e
            for e in coordinator.store.events()
            if e["type"] == "handoff_product_rejected"
        ]
        assert not rejected, "尚未落回时不应记为被拒"
    finally:
        coordinator.close()
