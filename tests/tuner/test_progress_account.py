"""RunProgress：进度账（run 根 state.json 顶层 ``stages`` 数组 + 指针，kernel
同构）的生命周期、重入语义与出口提取器。

`progress.py` 纯标准库、不拉 sdk 依赖，这里直接 import——不经过任何
bridge/watcher，也不起 run。
"""

from __future__ import annotations

import json
from pathlib import Path

from tuner.state.progress import (
    HOST_FILE,
    MAX_OUTPUTS,
    PHASE_CATALOG,
    RunProgress,
    build_catalog,
    output_text,
)


def _progress(tmp_path: Path) -> RunProgress:
    """A run the coordinator already opened: the snapshot host (state.json)
    holds its first frame before the progress account ever writes -- the
    account then lands in the host's top-level ``stages`` array."""
    _write_json(tmp_path / "run" / HOST_FILE, {"schema_version": 1})
    return RunProgress(tmp_path / "run", run_id="run-x", model="Qwen3-30B-A3B")


def _read(tmp_path: Path) -> dict:
    return json.loads(
        (tmp_path / "run" / HOST_FILE).read_text(encoding="utf-8")
    )


def _stage(host: dict, phase: str) -> dict:
    """stages 数组里按机器相位名（大写）找阶段项。"""
    return next(item for item in host["stages"] if item["id"] == phase)


def _step(stage: dict, kind: str) -> dict:
    """阶段项的 steps 子数组里按任务 kind 找步骤项。"""
    return next(item for item in stage["steps"] if item["id"] == kind)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class _FakeResult:
    """output_text 只读 status/metrics/error，一个直白的替身就够。"""

    def __init__(self, *, status: str = "succeeded", metrics: dict | None = None, error: str | None = None) -> None:
        self.status = status
        self.metrics = metrics or {}
        self.error = error


# ---------------------------------------------------------------- 生命周期


def test_enter_marks_the_stage_running_and_names_the_current(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("INIT")
    progress.enter("PREFLIGHT")

    host = _read(tmp_path)
    # 八个阶段一次预建（kernel agent initialize() 预建 stages 的外层对位）
    assert [item["id"] for item in host["stages"]] == [
        "INIT", "PREFLIGHT", "BASELINE", "PROFILE", "DOMAIN_QUANT",
        "DOMAIN_KERNEL", "DOMAIN_HYPERPARAM", "FINAL_BENCH", "CLOSE",
    ]
    assert host["current_stage"] == "PREFLIGHT"
    assert host["status"] == "running"
    stage = _stage(host, "PREFLIGHT")
    assert stage["status"] == "running"
    assert stage["visit"] == 1
    assert stage["summary"] is None
    assert stage["metrics"] is None
    assert _stage(host, "INIT")["status"] == "running"
    assert _stage(host, "BASELINE")["status"] == "pending"


def test_note_appends_outputs_to_the_current_step(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.note(
        "bench.perf",
        "perf 第 3 轮 · 1200 tok/s",
        {"repeat": 3, "throughput": 1200.5},
    )

    outputs = _stage(_read(tmp_path), "BASELINE")["outputs"]
    assert len(outputs) == 1
    assert outputs[0]["kind"] == "bench.perf"
    assert outputs[0]["text"] == "perf 第 3 轮 · 1200 tok/s"
    assert outputs[0]["data"] == {"repeat": 3, "throughput": 1200.5}
    assert outputs[0]["at"]


def test_note_keeps_only_the_last_max_outputs(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    for index in range(MAX_OUTPUTS + 10):
        progress.note("bench.perf", f"round {index}")

    outputs = _stage(_read(tmp_path), "BASELINE")["outputs"]
    assert len(outputs) == MAX_OUTPUTS
    assert outputs[0]["text"] == "round 10"
    assert outputs[-1]["text"] == f"round {MAX_OUTPUTS + 9}"


def test_note_without_text_is_skipped(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.note("service.start", "")

    assert _stage(_read(tmp_path), "BASELINE")["outputs"] == []


def test_finish_writes_summary_metrics_and_done(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "state" / "intent.json",
        {
            "user_goal": "TTFT ≤ 2500ms",
            "latency_slo": {"ttft_limit_ms": 2500, "tpot_limit_ms": 50},
            "budget_minutes": 180,
        },
    )
    progress = _progress(tmp_path)
    progress.enter("INIT")
    progress.finish("INIT", "intent_ready")

    stage = _stage(_read(tmp_path), "INIT")
    assert stage["status"] == "done"
    assert stage["reason"] == "intent_ready"
    assert stage["finished_at"]
    assert stage["summary"] == "目标：TTFT ≤ 2500ms"
    # 11-25 D5：吞吐目标指标（goal_throughput_pct）不再产生
    assert stage["metrics"] == {
        "ttft_limit_ms": 2500.0,
        "tpot_limit_ms": 50.0,
        "budget_minutes": 180.0,
    }


def test_reentry_resets_steps_and_keeps_outputs(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.note("bench.perf", "perf 第 3 轮")
    progress.finish("BASELINE", "preempted_retry")
    progress.enter("PROFILE")
    progress.enter("BASELINE")  # 抢占后重测：同 phase 重入

    host = _read(tmp_path)
    stage = _stage(host, "BASELINE")
    assert stage["visit"] == 2
    assert stage["status"] == "running"
    assert stage["summary"] is None
    assert stage["metrics"] is None
    assert [row["text"] for row in stage["outputs"]] == ["perf 第 3 轮"]
    assert host["current_stage"] == "BASELINE"
    assert _stage(host, "PROFILE")["status"] == "running"


def test_set_status_leaves_the_stage_in_place(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.set_status("blocked")

    host = _read(tmp_path)
    assert host["status"] == "blocked"
    assert host["current_stage"] == "BASELINE"


def test_finish_can_mark_the_step_blocked(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.finish("BASELINE", "BLOCKED_ENV", status="blocked")

    stage = _stage(_read(tmp_path), "BASELINE")
    assert stage["status"] == "blocked"
    assert stage["reason"] == "BLOCKED_ENV"
    assert stage["summary"]  # 提取器照跑（基线缺席→具名 summary），不炸


def test_load_resumes_and_appends_without_losing_outputs(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.note("service.start", "vLLM 服务已起")

    reloaded = RunProgress.load(
        tmp_path / "run", run_id="run-x", model="Qwen3-30B-A3B"
    )
    reloaded.note("bench.perf", "perf 第 1 轮")

    host = _read(tmp_path)
    outputs = _stage(host, "BASELINE")["outputs"]
    assert [row["text"] for row in outputs] == ["vLLM 服务已起", "perf 第 1 轮"]
    assert host["current_stage"] == "BASELINE"


def test_load_of_a_damaged_host_starts_fresh_and_rewrites_the_host(
    tmp_path: Path,
) -> None:
    damaged = tmp_path / "run" / HOST_FILE
    damaged.parent.mkdir(parents=True)
    damaged.write_text("{not json", encoding="utf-8")

    progress = RunProgress.load(tmp_path / "run")
    progress.enter("INIT")

    # 坏宿主不修：读不出 dict 即整档以进度四键重写（stages 形态），
    # 下次装载照旧能读
    doc = _read(tmp_path)
    stage = _stage(doc, "INIT")
    assert stage["status"] == "running"
    assert stage["visit"] == 1
    assert doc["current_stage"] == "INIT"


def test_load_of_a_run_from_before_the_move_starts_fresh(tmp_path: Path) -> None:
    """改道前起的 run：旧形态（progress 独占 state.json）没有顶层 ``stages``
    ——不回退、不翻译，读作「没写过账」的空文档。续写以新形态起账；宿主
    里的旧键不是进度账的键，照快照键同纪律原样保留、不洗。"""
    _write_json(
        tmp_path / "run" / HOST_FILE,
        {
            "schema": "tuner-progress/v1",
            "current_phase": "baseline",
            "status": "running",
            "steps": {
                "baseline": {"phase": "BASELINE", "status": "running", "outputs": []}
            },
        },
    )

    progress = RunProgress.load(tmp_path / "run")
    progress.enter("BASELINE")
    progress.note("bench.perf", "perf 第 1 轮")

    host = _read(tmp_path)
    # 新账从空文档起：BASELINE 首访，旧 outputs 不继承
    baseline = _stage(host, "BASELINE")
    assert baseline["status"] == "running"
    assert baseline["visit"] == 1
    assert [row["text"] for row in baseline["outputs"]] == ["perf 第 1 轮"]
    assert host["current_stage"] == "BASELINE"
    # 宿主里的旧键原样保留（不是账的键就不碰），也没有写穿 progress 键
    assert host["schema"] == "tuner-progress/v1"
    assert "progress" not in host


# ---------------------------------------------------------------- 步骤账本


def _checklist_of(tmp_path: Path, key: str) -> list:
    host = _read(tmp_path)
    phase = PHASE_CATALOG[key]["phase"]
    return _stage(host, phase)["steps"]


def _item_of(tmp_path: Path, key: str, kind: str) -> dict:
    return next(item for item in _checklist_of(tmp_path, key) if item["id"] == kind)


def test_enter_seeds_the_checklist_from_the_catalog(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    checklist = _checklist_of(tmp_path, "baseline")
    assert [item["id"] for item in checklist] == [
        "baseline.aisbench_perf", "report.perf_aggregate", "env.snapshot",
        "baseline.aisbench_gpqa", "report.accuracy_aggregate", "report.baseline_summary",
    ]
    assert all(item["status"] == "pending" and item["rounds"] is None for item in checklist)


def test_expect_seeds_rounds_and_labels(tmp_path: Path) -> None:
    """D4/G-07：相位入口预置轮数与标签，4 轮里首轮标「预热」；全轮收账后置 done。"""
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.expect("baseline.aisbench_perf", 4, ["预热", "计量1", "计量2", "计量3"])
    item = _item_of(tmp_path, "baseline", "baseline.aisbench_perf")
    assert item["rounds"] == 4
    assert [round_item["label"] for round_item in item["rounds_detail"]] == [
        "预热", "计量1", "计量2", "计量3",
    ]
    for number in range(1, 5):
        progress.begin_step("baseline.aisbench_perf", round_no=number)
        progress.finish_step("baseline.aisbench_perf", "done", f"第 {number} 轮", round_no=number)
    item = _item_of(tmp_path, "baseline", "baseline.aisbench_perf")
    assert item["rounds_done"] == 4
    assert item["status"] == "done"


def test_expect_shrinks_pending_rounds_when_final_closes(tmp_path: Path) -> None:
    """D13：终测先按 3 轮预置，首轮闭环后改 1 轮——多余的 pending 行要裁掉，
    否则界面显示「1 轮」却挂着 2 行空轮次；已完成的轮保留为审计痕迹。"""
    progress = _progress(tmp_path)
    progress.enter("FINAL_BENCH")
    progress.expect("baseline.aisbench_gpqa", 3, ["精度1", "精度2", "精度3"])
    progress.begin_step("baseline.aisbench_gpqa", round_no=1)
    progress.finish_step("baseline.aisbench_gpqa", "done", "精度 68.5", round_no=1)

    progress.expect("baseline.aisbench_gpqa", 1, ["精度1"])

    item = _item_of(tmp_path, "final_bench", "baseline.aisbench_gpqa")
    assert item["rounds"] == 1
    assert [round_item["no"] for round_item in item["rounds_detail"]] == [1]
    assert item["rounds_detail"][0]["status"] == "done"


def test_expect_keeps_finished_rounds_above_the_new_count(tmp_path: Path) -> None:
    """收缩只裁 pending：已经跑过的轮（补测到 3 轮后再判闭环）不能从账本消失。"""
    progress = _progress(tmp_path)
    progress.enter("FINAL_BENCH")
    progress.expect("baseline.aisbench_gpqa", 3)
    for number in (1, 2):
        progress.begin_step("baseline.aisbench_gpqa", round_no=number)
        progress.finish_step("baseline.aisbench_gpqa", "done", f"第 {number} 轮", round_no=number)

    progress.expect("baseline.aisbench_gpqa", 1)

    item = _item_of(tmp_path, "final_bench", "baseline.aisbench_gpqa")
    assert item["rounds"] == 1
    assert [round_item["no"] for round_item in item["rounds_detail"]] == [1, 2]


def _seed_round_catalog(monkeypatch):
    # Exercise generic repeated steps without requiring the retired baseline planner.
    from tuner.state import progress

    catalog = {**build_catalog(), "baseline": [*build_catalog()["baseline"],
               progress._fresh_item("bench.golden", rounds=3), progress._fresh_item("bench.perf", rounds=5)]}
    monkeypatch.setattr(progress, "build_catalog", lambda: catalog)


def test_begin_and_finish_step_track_rounds(tmp_path: Path, monkeypatch) -> None:
    _seed_round_catalog(monkeypatch)
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("service.start")
    progress.finish_step("service.start", "done", "vLLM 服务已起", metrics={"pid": 42})

    start = _item_of(tmp_path, "baseline", "service.start")
    assert start["status"] == "done"
    assert start["result"] == "vLLM 服务已起"
    assert start["metrics"] == {"pid": 42}

    progress.begin_step("bench.golden", round_no=1)
    assert _item_of(tmp_path, "baseline", "bench.golden")["rounds_detail"][0]["status"] == "running"
    progress.finish_step(
        "bench.golden", "done", "golden 第 1 轮 · 采样 240 条", round_no=1
    )
    golden = _item_of(tmp_path, "baseline", "bench.golden")
    assert golden["status"] == "running"  # 3 轮没齐，步骤保持 running
    assert golden["rounds_done"] == 1

    for number in (2, 3):
        progress.begin_step("bench.golden", round_no=number)
        progress.finish_step("bench.golden", "done", f"golden 第 {number} 轮", round_no=number)
    golden = _item_of(tmp_path, "baseline", "bench.golden")
    assert golden["status"] == "done"  # 全轮齐 → 步骤 done
    assert golden["rounds_done"] == 3


def test_failed_round_marks_the_item_failed_until_redone(tmp_path: Path, monkeypatch) -> None:
    _seed_round_catalog(monkeypatch)
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("bench.perf", round_no=2)
    progress.finish_step(
        "bench.perf", "failed", "perf 第 2 轮 失败：稳态样本不足", round_no=2
    )

    perf = _item_of(tmp_path, "baseline", "bench.perf")
    assert perf["status"] == "failed"
    assert perf["rounds_detail"][1]["status"] == "failed"

    # 重跑同一轮（失败轮不计数，规划器重派同号）：begin 幂等重置 running
    progress.begin_step("bench.perf", round_no=2)
    progress.finish_step("bench.perf", "done", "perf 第 2 轮 · 940 tok/s", round_no=2)
    perf = _item_of(tmp_path, "baseline", "bench.perf")
    assert perf["status"] == "running"
    assert perf["rounds_detail"][1]["status"] == "done"


def test_retries_count_attempts_on_the_same_round(tmp_path: Path, monkeypatch) -> None:
    # L4 3-strike 的每一击都要可见：同号重试不折叠，attempt 记第几次尝试
    _seed_round_catalog(monkeypatch)
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    for attempt in (1, 2, 3):
        progress.begin_step("bench.perf", round_no=5)
        progress.finish_step(
            "bench.perf", "failed", f"perf 第 5 轮 失败：原因（{attempt}）", round_no=5
        )

    perf = _item_of(tmp_path, "baseline", "bench.perf")
    assert perf["attempt"] == 3
    assert perf["rounds_detail"][4]["attempt"] == 3
    assert perf["rounds_detail"][4]["result"] == "perf 第 5 轮 失败：原因（3）"

    # 重跑成功：attempt 保留（历史事实），状态翻回
    progress.begin_step("bench.perf", round_no=5)
    assert _item_of(tmp_path, "baseline", "bench.perf")["attempt"] == 4
    progress.finish_step("bench.perf", "done", "perf 第 5 轮 · 900 tok/s", round_no=5)
    perf = _item_of(tmp_path, "baseline", "bench.perf")
    assert perf["attempt"] == 4  # 步骤级计数不随成功清零


def test_repeated_begin_of_a_running_round_is_one_attempt(tmp_path: Path, monkeypatch) -> None:
    # running 的重复 begin（重复调用/进程内重入）是同一次执行，不累加
    _seed_round_catalog(monkeypatch)
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("bench.perf", round_no=1)
    progress.begin_step("bench.perf", round_no=1)

    perf = _item_of(tmp_path, "baseline", "bench.perf")
    assert perf["attempt"] == 1
    assert perf["rounds_detail"][0]["attempt"] == 1


def test_attempt_survives_a_blocked_reentry(tmp_path: Path) -> None:
    # BLOCKED 往返后重跑：attempt 延续计数（记的是总尝试，不是熔断窗口内的）
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("service.start")
    progress.finish_step("service.start", "failed", "service.start 失败：端口占用")
    progress.finish("BASELINE", "BLOCKED_ENV", status="blocked")
    progress.enter("BASELINE")  # 解除回原相位，被中断的步骤回 pending

    start = _item_of(tmp_path, "baseline", "service.start")
    assert start["status"] == "failed"  # failed 是历史事实，重入不抹掉
    assert start["attempt"] == 1  # 计数随账本保留

    progress.begin_step("service.start")
    assert _item_of(tmp_path, "baseline", "service.start")["attempt"] == 2


def test_unknown_kind_is_appended_not_dropped(tmp_path: Path) -> None:
    # 目录漏项（解析没跟上/新 kind）：动态追加，事件不丢
    progress = _progress(tmp_path)
    progress.enter("PREFLIGHT")
    progress.begin_step("env.new_probe")
    progress.finish_step("env.new_probe", "done", "新探针完成")

    item = _item_of(tmp_path, "preflight", "env.new_probe")
    assert item["status"] == "done"
    assert item["id"] == "env.new_probe"  # 步骤名即任务 kind 原名


def test_task_result_routes_checklist_and_outputs(tmp_path: Path) -> None:
    # checklist 相位改步骤状态；agent 相位（无目录）落 outputs 事件流
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.task_result("bench.perf", "done", "perf 第 1 轮 · 900 tok/s", repeat=1)
    assert _item_of(tmp_path, "baseline", "bench.perf")["rounds_done"] == 1
    assert _stage(_read(tmp_path), "BASELINE")["outputs"] == []

    progress.enter("DOMAIN_KERNEL")
    progress.task_result("domain.spawn", "done", "domain.spawn 完成")
    outputs = _stage(_read(tmp_path), "DOMAIN_KERNEL")["outputs"]
    assert [row["text"] for row in outputs] == ["domain.spawn 完成"]


def test_finish_marks_untriggered_steps_skipped(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("service.start")
    progress.finish_step("service.start", "done", "vLLM 服务已起")
    progress.finish("BASELINE", "baseline_ready")

    checklist = _checklist_of(tmp_path, "baseline")
    assert _item_of_status(checklist, "service.start") == "done"
    assert _item_of_status(checklist, "baseline.aisbench_gpqa") == "skipped"
    assert _item_of_status(checklist, "baseline.aisbench_perf") == "skipped"


def _item_of_status(checklist: list, kind: str) -> str:
    return next(item["status"] for item in checklist if item["id"] == kind)


def test_blocked_exit_keeps_the_checklist_for_reentry(tmp_path: Path) -> None:
    # blocked 出口不动账本（重入续写）；重入时 done 保留、running 回 pending
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.begin_step("service.start")
    progress.finish_step("service.start", "done", "vLLM 服务已起")
    progress.begin_step("baseline.aisbench_gpqa")
    progress.finish("BASELINE", "BLOCKED_ENV", status="blocked")

    assert _item_of(tmp_path, "baseline", "service.start")["status"] == "done"
    assert _item_of(tmp_path, "baseline", "baseline.aisbench_gpqa")["status"] == "running"

    progress.enter("BASELINE")  # 解除回原相位
    assert _item_of(tmp_path, "baseline", "service.start")["status"] == "done"
    golden = _item_of(tmp_path, "baseline", "baseline.aisbench_gpqa")
    assert golden["status"] == "pending"  # 被打断的那步重跑


def test_agent_phase_keeps_outputs_account(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_KERNEL")
    progress.begin_step("domain.spawn")  # 无 checklist：no-op
    progress.finish_step("domain.spawn", "done", "domain.spawn 完成")  # 同上
    progress.task_result("domain.spawn", "done", "domain.spawn 完成")

    stage = _stage(_read(tmp_path), "DOMAIN_KERNEL")
    assert stage["steps"] == []
    assert [row["kind"] for row in stage["outputs"]] == ["domain.spawn"]


# ---------------------------------------------------------------- 提取器


def test_baseline_extractor_reads_the_summary_artifact(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "baseline" / "baseline.json",
        {
            "throughput_median": 1234.5,
            "latency": {
                "ttft_median_ms": 210,
                "tpot_median_ms": 45.5,
                "itl_median_ms": 30,
            },
            "golden_baseline_consistency": 0.97,
            "noise_band_pct": 3.2,
        },
    )
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.finish("BASELINE", "baseline_ready")

    entry = _stage(_read(tmp_path), "BASELINE")
    assert entry["metrics"]["throughput_median"] == 1234.5
    assert entry["metrics"]["ttft_median_ms"] == 210.0
    assert entry["metrics"]["tpot_median_ms"] == 45.5
    assert entry["metrics"]["itl_median_ms"] == 30.0
    assert entry["metrics"]["golden_consistency"] == 0.97
    assert entry["metrics"]["noise_band_pct"] == 3.2
    assert entry["summary"].startswith("基线：吞吐 1234.5 tok/s")
    assert "TTFT 210 ms" in entry["summary"]
    assert "TPOT 45.5 ms" in entry["summary"]
    assert "精度一致 97%" in entry["summary"]


def test_baseline_extractor_degrades_without_latency_block(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "baseline" / "baseline.json",
        {"throughput_median": 1000},
    )
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.finish("BASELINE", "baseline_ready")

    entry = _stage(_read(tmp_path), "BASELINE")
    assert "TTFT" not in entry["summary"]
    assert "ttft_median_ms" not in entry["metrics"]
    assert entry["metrics"]["throughput_median"] == 1000.0


def test_missing_artifact_degrades_to_a_named_summary(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("BASELINE")
    progress.finish("BASELINE", "baseline_ready")

    entry = _stage(_read(tmp_path), "BASELINE")
    assert "缺席" in entry["summary"]
    assert entry["metrics"] == {}


def test_kernel_extractor_reads_the_latest_workspace(tmp_path: Path) -> None:
    for name, proposals in (("c0-r1", []), ("c0-r2", ["a.json", "b.json"])):
        _write_json(
            tmp_path / "run" / "kernel" / name / "kernel_result.json",
            {
                "status": "completed",
                "proposals": proposals,
                "claimed_summary": {"claimed_e2e_delta_pct": 5.46},
            },
        )
    # 脊柱侧账本（measurements 列）：本轮实测与对基线累计
    _write_json(
        tmp_path / "run" / "round-2" / "round-2.json",
        {"e2e": {"gain_vs_baseline_pct": 4.2}},
    )
    _write_json(
        tmp_path / "run" / "state" / "verdict-2.json",
        {"derived_state": {"cumulative_gain_vs_baseline_pct": 9.9}},
    )
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_KERNEL")
    progress.finish("DOMAIN_KERNEL", "keep_continue", round_no=2)

    entry = _stage(_read(tmp_path), "DOMAIN_KERNEL")
    assert entry["metrics"]["status"] == "completed"
    assert entry["metrics"]["proposals"] == 2
    assert entry["metrics"]["claimed_e2e_delta_pct"] == 5.46
    assert entry["metrics"]["round_delta_pct"] == 4.2
    assert entry["metrics"]["cumulative_vs_session_baseline_pct"] == 9.9
    assert "实测 +4.20%" in entry["summary"]


def test_kernel_extractor_reads_the_proposals_own_measurements(tmp_path: Path) -> None:
    """优化后的绝对读数只落在提案的自测段（internal_validation.observed）里。"""
    _write_json(
        tmp_path / "run" / "kernel" / "c0-r1" / "kernel_result.json",
        {
            "status": "completed",
            # v1.3 交卷件的提案名是相对 workspace 的路径
            "proposals": ["proposals/candidate-a.json"],
            "claimed_summary": {
                "claimed_e2e_delta_pct": 2.66,
                "claimed_latency": {"ttft_ms": 1495.6, "tpot_ms": 10.2},
            },
        },
    )
    _write_json(
        tmp_path / "run" / "kernel" / "c0-r1" / "proposals" / "candidate-a.json",
        {
            "internal_validation": {
                "observed": {
                    "throughput_qps_pooled_median": 720.42,
                    "ttft_ms": 1495.6,
                    "tpot_ms": 10.2,
                }
            }
        },
    )
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_KERNEL")
    progress.finish("DOMAIN_KERNEL", "agent_done", round_no=1)

    entry = _stage(_read(tmp_path), "DOMAIN_KERNEL")
    assert entry["metrics"]["measured_throughput_median"] == 720.42
    assert entry["metrics"]["measured_ttft_ms"] == 1495.6
    assert entry["metrics"]["measured_tpot_ms"] == 10.2
    assert "吞吐 720.42 tok/s" in entry["summary"]
    assert "吞吐增量 +2.66%" in entry["summary"]
    # 交卷成功的行直接说数；过程账（agent 判词、提案数）不上这行
    assert "agent completed" not in entry["summary"]
    assert "提案" not in entry["summary"]


def test_kernel_extractor_falls_back_to_claimed_latency(tmp_path: Path) -> None:
    """提案没有自测段时，延迟读数退回 claimed_summary.claimed_latency。"""
    _write_json(
        tmp_path / "run" / "kernel" / "c0-r1" / "kernel_result.json",
        {
            "status": "completed",
            "proposals": ["candidate-a.json"],
            "claimed_summary": {
                "claimed_e2e_delta_pct": 2.66,
                "claimed_latency": {"ttft_ms": 1495.6, "tpot_ms": 10.2},
            },
        },
    )
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_KERNEL")
    progress.finish("DOMAIN_KERNEL", "agent_done", round_no=1)

    entry = _stage(_read(tmp_path), "DOMAIN_KERNEL")
    assert "measured_throughput_median" not in entry["metrics"]
    assert entry["metrics"]["measured_ttft_ms"] == 1495.6
    assert entry["metrics"]["measured_tpot_ms"] == 10.2
    assert "优化后" not in entry["summary"]
    assert "TTFT 1495.6 ms" in entry["summary"]


def test_profile_extractor_counts_hotspots(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "round-1" / "hotspots.json",
        {
            "candidates": [
                {"op": "op-b", "score_pct": 3.2},
                {"op": "op-a", "score_pct": 9.8},
            ]
        },
    )
    progress = _progress(tmp_path)
    progress.enter("PROFILE")
    progress.finish("PROFILE", "profile_ready", round_no=1)

    entry = _stage(_read(tmp_path), "PROFILE")
    assert entry["metrics"]["hotspot_count"] == 2
    assert entry["metrics"]["top_op"] == "op-a"
    assert entry["metrics"]["top_op_score_pct"] == 9.8
    assert "首要 op-a" in entry["summary"]


def test_domain_extractor_reads_the_verdict(tmp_path: Path) -> None:
    # 域回账件（v1.3 result.json）只带申报增量——这里验「域相位出口读交卷件」
    # 这一半。claims＋measurements 两列并进同一提取器的语义现在只剩 kernel
    # 出口（见 test_kernel_extractor_reads_the_latest_workspace）；hyperparam
    # 出口按设计不组脊柱实测键（实测增益由域的步骤账带着，见
    # _summarize_hyperparam docstring）——脊柱件在场也不读进来冒充搜索自己的
    # 终局读数。
    _write_json(
        tmp_path / "run" / "domains" / "hyperparam" / "c0-r1" / "result.json",
        {
            "status": "completed",
            "proposals": ["optix_flags.json"],
            "claimed_summary": {"claimed_e2e_delta_pct": 2.4},
        },
    )
    _write_json(
        tmp_path / "run" / "round-1" / "round-1.json",
        {"e2e": {"gain_vs_baseline_pct": 2.4}},
    )
    _write_json(
        tmp_path / "run" / "state" / "verdict-1.json",
        {"derived_state": {"cumulative_gain_vs_baseline_pct": 5.1}},
    )
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_HYPERPARAM")
    progress.finish("DOMAIN_HYPERPARAM", "switch_domain", round_no=1)

    entry = _stage(_read(tmp_path), "DOMAIN_HYPERPARAM")
    assert entry["metrics"]["status"] == "completed"
    assert entry["metrics"]["proposals"] == 1
    assert entry["metrics"]["claimed_e2e_delta_pct"] == 2.4
    assert "吞吐增量 +2.40%" in entry["summary"]
    # 脊柱实测键不组（设计如此）——两份脊柱件在盘上也不进这行读数
    assert "round_delta_pct" not in entry["metrics"]
    assert "cumulative_vs_session_baseline_pct" not in entry["metrics"]
    # 交卷成功的行直接说数；过程账（agent 判词、提案数）不上这行
    assert "agent completed" not in entry["summary"]
    assert "提案" not in entry["summary"]


def test_quant_extractor_reads_the_two_accuracies_its_protocol_keeps(tmp_path: Path) -> None:
    """量化的读数不是吞吐而是精度：基线（FP 阶段）与已跑到的最优一轮，两个数
    都取 agent 自己的 state.json（观察协议，与看板同源）；交卷成功的行直接说数，
    过程账不上这行。"""
    workspace = tmp_path / "run" / "domains" / "quant" / "c0-r0"
    _write_json(workspace / "result.json", {"status": "completed", "proposals": ["proposals/r1.json"]})
    _write_json(
        workspace / "state.json",
        {"workflow": "quant/v1", "metrics": {"baseline": 25.76, "score": 25.42, "best": 25.42}},
    )
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_QUANT")
    progress.finish("DOMAIN_QUANT", "switch_domain", round_no=0)

    entry = _stage(_read(tmp_path), "DOMAIN_QUANT")
    assert entry["metrics"]["status"] == "completed"
    assert entry["metrics"]["quant_baseline_accuracy_pct"] == 25.76
    assert entry["metrics"]["quant_best_accuracy_pct"] == 25.42
    assert "基线精度 25.76%" in entry["summary"]
    assert "优化后精度 25.42%" in entry["summary"]
    assert "agent completed" not in entry["summary"]
    assert "提案" not in entry["summary"]


def test_quant_extractor_without_numbers_says_the_process_it_has(tmp_path: Path) -> None:
    """state.json 缺席（或还没出分）：行退回交卷状态与提案数，不编数字。"""
    workspace = tmp_path / "run" / "domains" / "quant" / "c0-r0"
    _write_json(workspace / "result.json", {"status": "partial", "proposals": []})
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_QUANT")
    progress.finish("DOMAIN_QUANT", "switch_domain", round_no=0)

    entry = _stage(_read(tmp_path), "DOMAIN_QUANT")
    assert "quant_baseline_accuracy_pct" not in entry["metrics"]
    assert "提案 0 支" in entry["summary"]


def test_domain_extractor_without_delivery(tmp_path: Path) -> None:
    progress = _progress(tmp_path)
    progress.enter("DOMAIN_HYPERPARAM")
    progress.finish("DOMAIN_HYPERPARAM", "switch_domain", round_no=1)

    entry = _stage(_read(tmp_path), "DOMAIN_HYPERPARAM")
    assert "尚未交卷" in entry["summary"]
    assert entry["metrics"] == {}


def test_close_extractor_reads_verdict_and_report(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "state" / "verdict-2.json",
        {"derived_state": {"cumulative_gain_vs_baseline_pct": 12.3}},
    )
    (tmp_path / "run" / "final_report.md").write_text(
        "# report", encoding="utf-8"
    )
    progress = _progress(tmp_path)
    progress.enter("CLOSE")
    progress.finish("CLOSE", "target_reached", round_no=2)

    entry = _stage(_read(tmp_path), "CLOSE")
    assert entry["metrics"]["cumulative_gain_pct"] == 12.3
    assert "累计收益 +12.3%" in entry["summary"]
    assert "终报已生成" in entry["summary"]


def test_preflight_extractor_names_model_and_port(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "run" / "baseline" / "resolved.json",
        {"model_path": "/models/Qwen3-30B", "port": 18765},
    )
    progress = _progress(tmp_path)
    progress.enter("PREFLIGHT")
    progress.finish("PREFLIGHT", "env_ready")

    entry = _stage(_read(tmp_path), "PREFLIGHT")
    assert entry["summary"] == "环境就绪：Qwen3-30B · 端口 18765"
    assert entry["metrics"] == {}


# ---------------------------------------------------------------- 话术


def test_output_text_for_known_kinds() -> None:
    assert (
        output_text(
            "bench.perf", _FakeResult(metrics={"repeat": 3, "throughput": 1234.5})
        )
        == "perf 第 3 轮 · 1234.5 tok/s"
    )
    assert (
        output_text(
            "bench.golden",
            _FakeResult(metrics={"repeat": 2, "prediction_samples": 240}),
        )
        == "golden 第 2 轮 · 采样 240 条"
    )
    # 采样数缺了（旧产物/数不出）：行还在，只是少半边
    assert (
        output_text("bench.golden", _FakeResult(metrics={"repeat": 2}))
        == "golden 第 2 轮"
    )
    assert output_text("profile.collect", _FakeResult(metrics={"load": "gsm8k"})) == "采集 gsm8k"
    assert output_text("profile.parse", _FakeResult(metrics={"load": "gsm8k"})) == "解析 gsm8k"
    assert output_text("profile.plan", _FakeResult(metrics={"loads": 4})) == "规划 4 个负载"
    assert output_text("service.start", _FakeResult()) == "vLLM 服务已起"
    assert output_text("env.resolve", _FakeResult()) == "env.resolve 完成"
    # 底座互比完成即亮一致率：floor 是三轮两两互比的最低一致率
    assert (
        output_text(
            "report.golden_compare", _FakeResult(metrics={"baseline_floor": 100.0})
        )
        == "golden 一致率 100%"
    )
    assert (
        output_text("report.golden_compare", _FakeResult())
        == "golden 比对完成"
    )


def test_output_text_for_failed_and_blocked_results() -> None:
    # 失败行带轮次：哪一轮失败是行自己的事实，不靠读者从上下文数。
    assert (
        output_text(
            "bench.perf",
            _FakeResult(status="failed", error="端口 18765 already bound\n细节", metrics={"repeat": 2}),
        )
        == "perf 第 2 轮 失败：端口 18765 already bound"
    )
    # 失败的 TaskResult 不携带 metrics：轮次从任务参数（repeat=）兜底传入
    assert (
        output_text(
            "bench.perf",
            _FakeResult(status="failed", error="稳态样本仅 4 个（低于 10）"),
            repeat=2,
        )
        == "perf 第 2 轮 失败：稳态样本仅 4 个（低于 10）"
    )
    assert (
        output_text("bench.golden", _FakeResult(status="failed", error="稳态样本仅 5 个（低于 10）", metrics={"repeat": 1}))
        == "golden 第 1 轮 失败：稳态样本仅 5 个（低于 10）"
    )
    assert (
        output_text(
            "env.preflight_check",
            _FakeResult(status="failed", error="vllm 不可用"),
        )
        == "env.preflight_check 失败：vllm 不可用"
    )
    assert output_text("bench.perf", _FakeResult(status="failed")) == "perf 失败"
    assert output_text("bench.perf", _FakeResult(status="blocked")) == ""
