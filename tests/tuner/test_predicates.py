"""出口谓词测试：纯函数性、门禁编号、可重放。

覆盖 `phases/predicates.py` 的 `freeze_predicate_inputs`（唯一 IO 点）与
`decide_next_phase`（纯函数判定）。

谓词为纯函数，只接受冻结后的 dict，故用例无需准备产物目录——直接构造输入断言
Decision。这同时验证了可重放契约：把历史事件中的 `predicate_inputs` 重新喂入，
即可复算出当时的结论。
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from tuner.phases import model as pm
from tuner.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)


def _inputs(phase: str, **kw) -> dict:
    """构造谓词输入。

    入：``phase`` 当前阶段、``kw`` 覆盖或追加的输入项。
    出：含必备公共字段（阶段、轮号、run 目录存在）的输入字典。各用例只需写出
    与本次断言相关的字段，其余由本函数补齐。
    """
    base = {"phase": phase, "round_no": 1, "run_dir_exists": True}
    base.update(kw)
    return base


# ---------------------------------------------------------------- 纯函数性


def test_decide_performs_no_io(monkeypatch):
    """CONTROL 出口的相位判定不读取磁盘（control_decision 纯函数）。"""
    def _boom(*args, **kwargs):
        raise AssertionError("decide_next_phase 不得执行任何 IO")

    monkeypatch.setattr(builtins, "open", _boom)
    monkeypatch.setattr(Path, "read_text", _boom)
    monkeypatch.setattr(Path, "is_dir", _boom)
    decision = decide_next_phase(_inputs(
        pm.DOMAIN_KERNEL,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="completed",
        round_outcome="delivered",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
        cycle_gain_pct=None,
        remaining_budget_s=20_000.0,
        min_run_window_s=3600,
        max_rounds=None,
        search_space_remaining=True,
        next_domain_phase=None,
    ))
    assert decision is not None and decision.target == pm.FINAL_BENCH


def test_decide_is_deterministic():
    """同输入必同输出（含 gate_results 与 predicate_inputs）。"""
    inputs = _inputs(
        pm.PROFILE,
        profile_window_seconds=60,
        profile_loads={"d": True, "p": True},
        profile_loads_ok=2,
        profile_manifest_present=True,
        profile_code_state_matches=True,
    )
    first, second = decide_next_phase(inputs), decide_next_phase(inputs)
    assert first == second


def test_replay_from_event_payload_reproduces_decision():
    """用事件里的 predicate_inputs 重算，结论一致——tuner replay 的核心。"""
    inputs = _inputs(
        pm.BASELINE,
        service_healthy=True,
        serve_pid_present=True,
        verified_gpqa_baseline=True,
        completed_kinds=["baseline.aisbench_perf", "baseline.aisbench_gpqa"],
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        service_lease_registered=True,
    )
    original = decide_next_phase(inputs)
    assert original is not None
    payload = original.as_event_payload(pm.BASELINE)
    replayed = decide_next_phase(payload["predicate_inputs"])
    assert replayed is not None
    assert (replayed.target, replayed.reason) == (original.target, original.reason)


def test_unknown_phase_returns_none():
    """CLOSE（终态）与 BLOCKED（等外部解除）无出口谓词。"""
    assert decide_next_phase(_inputs(pm.CLOSE)) is None
    assert decide_next_phase(_inputs(pm.BLOCKED)) is None


# ---------------------------------------------------------------- 各阶段出口


def test_init_requires_all_gates():
    """INIT 出口须 IN-1 至 IN-4 全部通过：缺任一项则停留原阶段（返回 None），
    四项齐备后才迁往 PREFLIGHT，且 gate_results 须逐项记录通过情况。"""
    assert decide_next_phase(_inputs(pm.INIT, intent_present=True)) is None
    decision = decide_next_phase(
        _inputs(
            pm.INIT,
            intent_present=True,
            intent_mode="full_loop",
            intent_has_goal=True,
            user_goal_resolved=True,
        )
    )
    assert decision is not None
    assert decision.target == pm.PREFLIGHT
    assert decision.gate_results == {
        "IN-1": True,
        "IN-2": True,
        "IN-3": True,
        "IN-4": True,
    }


def test_init_advances_for_a_run_without_any_goal_declaration():
    """回归钉（11-25 D5）：删掉 --goal 后新 run 的 intent 不再带 ``goal`` 段。
    IN-2 若仍只认 resolved/intent_has_goal，就会死等 PREFLIGHT 才产出的
    resolved.json —— INIT 永远出不去。intent 在场即放行。"""
    decision = decide_next_phase(
        _inputs(
            pm.INIT,
            intent_present=True,
            intent_mode="full_loop",
            intent_has_goal=False,
            user_goal_resolved=True,
            resolved_present=False,
        )
    )
    assert decision is not None
    assert decision.target == pm.PREFLIGHT
    assert decision.gate_results["IN-2"] is True


def test_init_blocks_when_input_unavailable():
    """向用户索取必要输入的次数用尽后进入 BLOCKED，而非以默认值继续——
    目标与口径不明确时产出的结论无法采信。"""
    decision = decide_next_phase(_inputs(pm.INIT, input_request_exhausted=True))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_MISSING_INPUT"


def test_preflight_blocks_on_env_failure():
    """环境校验任一项不通过即进入 BLOCKED，且 detail 须指明未通过的门禁编号
    （本例为模型路径不存在，对应 PF-2），便于直接定位待修项。"""
    decision = decide_next_phase(
        _inputs(
            pm.PREFLIGHT,
            resolved_present=True,
            resolved_has_serve_command=True,
            preflight_checked=True,
            aisbench_env_ok=True,
        # PF-17 的满绿基线：cannbot 知识载荷就位。逐用例按需打掉一项。
        cannbot_skills_ok=True,
        cannbot_skills_root="/workspace/code/cannbot-skills",
        cannbot_resolve_level="default",
        cannbot_install_error=None,
            gpqa_dataset_present=True,
            model_path_exists=False,
            tools_available=True,
            resolved_npu_devices="0,1",
            port_available=True,
        )
    )
    assert decision is not None
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-2" in decision.detail


def test_baseline_requires_verified_performance_task():
    """BL-3 要求性能评测成功，GPQA 成功不能代替。"""
    common = dict(
        service_healthy=True,
        serve_pid_present=True,
        # baseline.json 已组装，表示本阶段工作已结束；缺它则按"度量尚未跑完"停留
        baseline_present=True,
        verified_gpqa_baseline=True,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        service_lease_registered=True,
    )
    incomplete = decide_next_phase(_inputs(pm.BASELINE, completed_kinds=["baseline.aisbench_gpqa"], **common))
    assert incomplete is not None and incomplete.target == pm.BLOCKED
    complete = decide_next_phase(_inputs(
        pm.BASELINE, completed_kinds=["baseline.aisbench_perf", "baseline.aisbench_gpqa"], **common
    ))
    assert complete is not None and complete.target == pm.DOMAIN_KERNEL


def test_baseline_closes_when_no_domain_remains():
    """基线完成且无后续域（baseline-only）→ CLOSE；不能因缺 CLOSE 常量崩溃。"""
    common = dict(
        service_healthy=True,
        serve_pid_present=True,
        baseline_present=True,
        verified_gpqa_baseline=True,
        baseline_schema_ok=True,
        baseline_has_bench_lock=True,
        service_lease_registered=True,
    )
    decision = decide_next_phase(_inputs(
        pm.BASELINE,
        completed_kinds=["baseline.aisbench_perf", "baseline.aisbench_gpqa"],
        domain_next_phase=None,
        **common,
    ))
    assert decision is not None and decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.BASELINE_READY


def test_baseline_retries_on_preemption_then_blocks():
    """卡被抢占：换卡重试 ≤2 次，超限 BLOCKED。"""
    args = dict(service_preempted=True, service_healthy=False)
    retry = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=1, **args))
    assert retry is not None and retry.target == pm.BASELINE
    assert retry.reason == pm.ExitReason.PREEMPTED_RETRY
    exhausted = decide_next_phase(_inputs(pm.BASELINE, baseline_retry_count=2, **args))
    assert exhausted is not None
    assert exhausted.blocked_reason == "BLOCKED_SERVICE_PREEMPTED"


def test_kernel_agent_needs_input_blocks_before_final_bench():
    decision = decide_next_phase(_inputs(
        pm.DOMAIN_KERNEL,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="needs_input",
        round_outcome="needs_input",
        status_detail="缺输入",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
    ))
    assert decision is not None and decision.target == pm.BLOCKED
    assert "缺输入" in decision.detail


def test_kernel_agent_partial_without_measurement_closes_as_no_gain():
    """缺乏实测增益时衰减闸关闭，不凭 agent 的 partial 声明无限重启。
    partial 不算完成（11-25 D6 只认 completed），故仍报首关闸 stop_no_gain。"""
    decision = decide_next_phase(_inputs(
        pm.DOMAIN_KERNEL,
        domain_state="DOMAIN_CONTROL",
        slot="kernel",
        result_status="partial",
        round_outcome="delivered",
        run_dir=str(Path(".")),
        macro_cycle=0,
        slot_invocation_no=1,
        cycle_gain_pct=None,
        remaining_budget_s=20_000.0,
        min_run_window_s=3600,
        max_rounds=None,
        search_space_remaining=True,
        next_domain_phase=None,
    ))
    assert decision is not None and decision.target == pm.FINAL_BENCH
    assert decision.reason == pm.ExitReason.STOP_NO_GAIN


def test_final_bench_gates_transition_to_close():
    """FINAL_BENCH 门禁全过时进 CLOSE（FINAL_BENCH_READY）。"""
    decision = decide_next_phase(_inputs(
        pm.FINAL_BENCH,
        service_healthy=True,
        serve_pid_present=True,
        verified_gpqa_final_bench=True,
        completed_kinds=("baseline.aisbench_gpqa", "baseline.aisbench_perf"),
        final_bench_schema_ok=True,
        final_bench_has_bench_lock=True,
        service_lease_registered=True,
    ))
    assert decision is not None
    assert decision.target == pm.CLOSE
    assert decision.reason == pm.ExitReason.FINAL_BENCH_READY


def test_schema_warnings_do_not_stall_baseline_or_final_bench():
    for phase, prefix, target in ((pm.BASELINE, "baseline", pm.DOMAIN_KERNEL),
                                 (pm.FINAL_BENCH, "final_bench", pm.CLOSE)):
        decision = decide_next_phase(_inputs(
            phase, completed_kinds=("baseline.aisbench_gpqa", "baseline.aisbench_perf"),
            **{f"{prefix}_present": True, f"verified_gpqa_{prefix}": True,
               f"{prefix}_schema_ok": False, f"{prefix}_has_bench_lock": False},
        ))
        assert decision.target == target


# ---------------------------------------------------------------- 冻结输入


def test_freeze_reads_products(tmp_path):
    """freeze 是唯一 IO 点：把产物状态收集成纯数据。"""
    import json

    run = tmp_path / "tuner-demo"
    (run / "baseline").mkdir(parents=True)
    (run / "state").mkdir()
    (run / "baseline" / "baseline.json").write_text(
        json.dumps(
            {
                "throughput_median": 100.0,
                "bench_lock": {"seed": 0},
                "baseline_protocol": "aisbench-subagent/v1",
                "gpqa": {"accuracy_pct": 10},
            }
        ),
        encoding="utf-8",
    )
    (run / "baseline" / "serve.pid").write_text("1234", encoding="utf-8")

    inputs = freeze_predicate_inputs(run, pm.BASELINE, 1)
    assert inputs["baseline_present"] is True
    assert inputs["baseline_schema_ok"] is True
    assert inputs["verified_gpqa_baseline"] is True
    assert inputs["serve_pid_present"] is True


def test_freeze_accepts_extra_runtime_facts(tmp_path):
    """运行期事实（重试次数、审批状态等）无法从产物推导，由 handler 注入。"""
    run = tmp_path / "tuner-demo"
    run.mkdir()
    inputs = freeze_predicate_inputs(
        run, pm.BASELINE, 1, extra={"service_healthy": True, "baseline_retry_count": 1}
    )
    assert inputs["service_healthy"] is True
    assert inputs["baseline_retry_count"] == 1


def test_freeze_marks_missing_products(tmp_path):
    """空 run 目录下 freeze 须给出"产物不存在"的确定结论（布尔 False、计数 0），
    而非抛错或留空——谓词据此判定门禁不通过，无需再做存在性判断。"""
    run = tmp_path / "empty"
    run.mkdir()
    inputs = freeze_predicate_inputs(run, pm.INIT, 1)
    assert inputs["intent_present"] is False
    assert inputs["baseline_present"] is False
    assert inputs["verified_gpqa_baseline"] is False


@pytest.mark.parametrize("legacy", [{}, {"profile_window_seconds": 9999, "profile_code_state_matches": False}])
def test_legacy_profile_checkpoint_enters_kernel_without_profile_requirements(legacy):
    decision = decide_next_phase(_inputs(pm.PROFILE, **legacy))
    assert decision.target == pm.DOMAIN_KERNEL
    assert decision.reason == pm.ExitReason.PROFILE_RETIRED
    assert decision.gate_results == {}


def _preflight_ready(**overrides):
    base = dict(
        resolved_present=True,
        resolved_has_serve_command=True,
        preflight_checked=True,
        aisbench_env_ok=True,
        environment_contract_ok=True,
        gpqa_dataset_present=True,
        model_path_exists=True,
        tools_available=True,
        resolved_npu_devices="0,1",
        port_available=True,
        versions_snapshot_present=True,
        msprof_mcp_available=True,
        msprof_analyze_available=True,
        hyperparam_env_ok=True,
        # PF-13/PF-14 的满绿基线：agent 后端链全通。逐用例按需打掉一项。
        agent_sdk_importable=True,
        claude_cli_path="/usr/local/bin/claude",
        claude_version="1.0.0 (Claude Code)",
        gateway_reachable=True,
        anthropic_key_set=True,
        agent_runtime_missing=[],
    )
    base.update(overrides)
    return _inputs(pm.PREFLIGHT, **base)


def test_preflight_blocks_when_msprof_missing():
    decision = decide_next_phase(_preflight_ready(msprof_mcp_available=False))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-11" in decision.detail
    assert "msprof-mcp" in decision.detail

    decision2 = decide_next_phase(_preflight_ready(msprof_analyze_available=False))
    assert decision2 is not None
    assert decision2.target == pm.BLOCKED
    assert "PF-11" in decision2.detail
    assert "msprof-analyze" in decision2.detail


def test_preflight_blocks_hyperparam_unless_skipped():
    decision = decide_next_phase(
        _preflight_ready(hyperparam_env_ok=False, hyperparam_missing=["MSMODELING_ROOT", "OPTIX_PYTHON"])
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-12" in decision.detail
    assert "MSMODELING_ROOT" in decision.detail

    skipped = decide_next_phase(
        _preflight_ready(hyperparam_env_ok=False, skip_domains=["hyperparam"])
    )
    assert skipped is not None
    assert skipped.target == pm.BASELINE
    assert skipped.gate_results["PF-12"] is True


def test_preflight_checks_only_deployed_domain_dependencies():
    ready = _preflight_ready(
        enabled_domains=["quant"], msprof_mcp_available=False,
        msprof_analyze_available=False, hyperparam_env_ok=False,
    )
    assert decide_next_phase(ready).target == pm.BASELINE
    ready["enabled_domains"] = ["kernel", "quant"]
    assert decide_next_phase(ready).target == pm.BLOCKED


def test_preflight_ready_with_agent_backend_green():
    """满绿基线（含 PF-13/PF-14）放行 BASELINE——新增门不许误伤既有绿面。"""
    decision = decide_next_phase(_preflight_ready())
    assert decision is not None
    assert decision.target == pm.BASELINE
    assert decision.gate_results["PF-13"] is True
    assert decision.gate_results["PF-14"] is True


def test_preflight_blocks_when_claude_and_node_missing():
    """claude+node 双缺失一轮全暴露（PF-13）：blocked detail 同时点名两项，
    不许「修一个烧一轮再撞下一个」。"""
    decision = decide_next_phase(
        _preflight_ready(
            agent_sdk_importable=True,
            claude_cli_path=None,
            claude_version=None,
            agent_runtime_missing=["claude", "node"],
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-13" in decision.detail
    assert "claude" in decision.detail
    assert "node" in decision.detail


def test_preflight_blocks_when_sdk_unimportable():
    """SDK 不可 import（裸 resume 丢 PYTHONPATH 的实锤形态）在预检拦下。"""
    decision = decide_next_phase(
        _preflight_ready(
            agent_sdk_importable=False,
            agent_runtime_missing=["claude_agent_sdk(PYTHONPATH)"],
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PF-13" in decision.detail
    assert "PYTHONPATH" in decision.detail


def test_preflight_blocks_when_claude_installed_but_smoke_fails():
    """装了但起不来（claude_version 空＝--version 冒烟失败）也是 PF-13 拦。"""
    decision = decide_next_phase(
        _preflight_ready(
            claude_cli_path="/usr/local/bin/claude",
            claude_version=None,
            agent_runtime_missing=["claude(version)"],
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PF-13" in decision.detail


def test_preflight_blocks_when_gateway_key_missing_or_unreachable():
    """PF-14 两形态：三键缺失与三键齐但网关 TCP 不可达，各拦一次并点名。"""
    decision = decide_next_phase(
        _preflight_ready(anthropic_key_set=False, gateway_reachable=None,
                         agent_runtime_missing=["ANTHROPIC_API_KEY/AUTH_TOKEN"])
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PF-14" in decision.detail
    assert "ANTHROPIC_API_KEY" in decision.detail

    decision2 = decide_next_phase(
        _preflight_ready(gateway_reachable=False,
                         agent_runtime_missing=["gateway(TCP)"])
    )
    assert decision2 is not None
    assert decision2.target == pm.BLOCKED
    assert "PF-14" in decision2.detail
    assert "不可达" in decision2.detail


def test_preflight_blocks_when_nodes_unreachable():
    """PF-15：多机部署节点间网络不通时，在 PREFLIGHT 阶段直接阻塞并点名链路。"""
    decision = decide_next_phase(
        _preflight_ready(
            node_connectivity_ok=False,
            node_connectivity_failures=[
                {
                    "from": "prefill-node",
                    "to": "decode-node",
                    "host": "192.168.0.11",
                    "method": "ping",
                    "error": "ping exited 1",
                }
            ],
        )
    )
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert "PF-15" in decision.detail
    assert "prefill-node -> decode-node (192.168.0.11)" in decision.detail

    ok_decision = decide_next_phase(_preflight_ready(node_connectivity_ok=True))
    assert ok_decision is not None
    assert ok_decision.target == pm.BASELINE
    assert ok_decision.gate_results["PF-15"] is True


def test_agent_runtime_facts_are_recorded_not_gated():
    """事实记录面（sonnet 回退/usage stats 开关）只进报告，不进任何门——
    两个门判读 agent_sdk_importable/claude/gateway，不读这两个键。"""
    decision = decide_next_phase(
        _preflight_ready(model_defaulted_sonnet=True, vllm_disable_usage_stats=False)
    )
    assert decision is not None
    assert decision.target == pm.BASELINE


def test_preflight_check_probes_agent_runtime(tmp_path, monkeypatch):
    """探针级验证：双缺失（claude+node+三键）一轮全枚举，不提前返回；
    sonnet 回退与 VLLM_DISABLE_USAGE_STATS 作为事实落盘。"""
    from types import SimpleNamespace
    from tuner.executors import env as env_exec
    from tuner.executors.base import ExecutorDeps
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    for name in ("TUNER_CLAUDE_EXE", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY",
                 "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL", "CLAUDE_MODEL",
                 "VLLM_DISABLE_USAGE_STATS"):
        monkeypatch.delenv(name, raising=False)
    # 全缺形态：which 恒 None——claude/node 都探不到，三键全空
    monkeypatch.setattr(env_exec.shutil, "which", lambda name: None)

    deps = ExecutorDeps(run_dir=run_dir, scripts=SimpleNamespace())
    ctx = RunnerContext(
        task=Task(
            task_id="t-agent",
            kind="env.preflight_check",
            params={
                "resolved": {"model_path": str(model_dir), "port": 0, "serve_command": ["vllm"]},
                "tools": [],
                "probe_torch_npu": False,
            },
        ),
        run_dir=run_dir,
        extra={},
    )
    res = env_exec.preflight_check(ctx, deps)
    assert res.ok  # 事实探明即成功，判断归谓词
    metrics = res.metrics
    # 双缺失一轮全出，不许短路
    assert "claude" in metrics["agent_runtime_missing"]
    assert "ANTHROPIC_API_KEY/AUTH_TOKEN" in metrics["agent_runtime_missing"]
    assert "ANTHROPIC_BASE_URL" in metrics["agent_runtime_missing"]
    # node 缺失在 claude 也缺失时被归并（npm 形态才必需），不双报
    assert metrics["claude_cli_path"] is None
    assert metrics["anthropic_key_set"] is False
    assert metrics["gateway_reachable"] is None  # 三键不在场不探连通
    assert metrics["model_defaulted_sonnet"] is True
    assert metrics["vllm_disable_usage_stats"] is False
    # 报告落盘面同样携带（PF-13/14 读产物，不读返回值）
    report = json.loads((run_dir / "baseline" / "preflight_report.json").read_text(encoding="utf-8"))
    assert report["agent_sdk_importable"] is not None
    assert "agent_runtime_missing" in report


def test_preflight_check_agent_runtime_all_green(tmp_path, monkeypatch):
    """满绿形态：claude 探到且 --version 成功、三键齐、网关 TCP 可达——
    missing 清单为空，sonnet 回退为 False。"""
    from types import SimpleNamespace
    from tuner.executors import env as env_exec
    from tuner.executors.base import ExecutorDeps
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8787")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "GLM-5.3-Flash")
    monkeypatch.setenv("VLLM_DISABLE_USAGE_STATS", "1")

    def fake_which(name):
        if name == "claude":
            return "/usr/local/bin/claude"
        if name == "node":
            return "/usr/local/bin/node"
        return None

    monkeypatch.setattr(env_exec.shutil, "which", fake_which)
    find_spec = env_exec.importlib.util.find_spec
    monkeypatch.setattr(env_exec.importlib.util, "find_spec",
                        lambda name: object() if name == "claude_agent_sdk" else find_spec(name))
    # claude --version 冒烟成功
    class _Completed:
        returncode = 0
        stdout = "1.0.0 (Claude Code)\n"
        stderr = ""
    monkeypatch.setattr(env_exec.subprocess, "run", lambda *a, **k: _Completed())
    # 网关探活：本进程真开一个监听口让 TCP connect 成功
    import socket as _socket
    listener = _socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")

    deps = ExecutorDeps(run_dir=run_dir, scripts=SimpleNamespace())
    ctx = RunnerContext(
        task=Task(
            task_id="t-agent-ok",
            kind="env.preflight_check",
            params={
                "resolved": {"model_path": str(model_dir), "port": 0, "serve_command": ["vllm"]},
                "tools": [],
                "probe_torch_npu": False,
            },
        ),
        run_dir=run_dir,
        extra={},
    )
    try:
        res = env_exec.preflight_check(ctx, deps)
        assert res.ok
        metrics = res.metrics
        assert metrics["agent_runtime_missing"] == []
        assert metrics["claude_cli_path"] == "/usr/local/bin/claude"
        assert metrics["claude_version"] == "1.0.0 (Claude Code)"
        assert metrics["node_cli_path"] == "/usr/local/bin/node"
        assert metrics["anthropic_key_set"] is True
        assert metrics["gateway_reachable"] is True
        assert metrics["model_defaulted_sonnet"] is False
        assert metrics["vllm_disable_usage_stats"] is True
    finally:
        listener.close()


def test_preflight_check_probes_msprof_and_hyperparam_env(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tuner.executors import env as env_exec
    from tuner.executors.base import ExecutorDeps
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    knowledge = tmp_path / "optix-knowledge"
    knowledge.mkdir()
    monkeypatch.setenv("TUNER_OPTIX_KNOWLEDGE", str(knowledge))
    monkeypatch.setattr(env_exec.shutil, "which", lambda name: f"/bin/{name}" if name == "msprof-mcp" else None)
    monkeypatch.setattr(env_exec.importlib.util, "find_spec", lambda name: object() if name == "msprof_analyze" else None)

    deps = ExecutorDeps(run_dir=run_dir, scripts=SimpleNamespace())
    ctx = RunnerContext(
        task=Task(
            task_id="t1",
            kind="env.preflight_check",
            params={
                "resolved": {"model_path": str(model_dir), "port": 0, "serve_command": ["vllm"]},
                "tools": [],
                "probe_torch_npu": False,
            },
        ),
        run_dir=run_dir,
        extra={},
    )
    res = env_exec.preflight_check(ctx, deps)
    assert res.ok
    assert res.metrics["msprof_mcp_available"] is True
    assert res.metrics["msprof_analyze_available"] is True
    assert res.metrics["hyperparam_env_ok"] is True
    assert res.metrics["hyperparam_missing"] == []

    monkeypatch.delenv("TUNER_OPTIX_KNOWLEDGE")
    monkeypatch.setattr(env_exec.shutil, "which", lambda name: None)
    monkeypatch.setattr(env_exec.importlib.util, "find_spec", lambda name: None)
    res_missing = env_exec.preflight_check(ctx, deps)
    assert res_missing.ok
    assert res_missing.metrics["msprof_mcp_available"] is False
    assert res_missing.metrics["msprof_analyze_available"] is False
    assert res_missing.metrics["hyperparam_env_ok"] is False
    assert set(res_missing.metrics["hyperparam_missing"]) == {"TUNER_OPTIX_KNOWLEDGE"}


def test_preflight_blocks_cannbot_unless_skipped():
    """PF-17：cannbot 知识载荷缺失拦在预检（静默劣化形态）；跳过 kernel 域
    或旧 run 报告缺席时放行；自愈失败原因进 blocked detail。"""
    decision = decide_next_phase(_preflight_ready(cannbot_skills_ok=False))
    assert decision is not None
    assert decision.target == pm.BLOCKED
    assert decision.blocked_reason == "BLOCKED_ENV"
    assert "PF-17" in decision.detail
    assert "cannbot" in decision.detail

    # 自愈已试且失败：失败原因点名，处置文案不再指「重跑触发安装」单行
    decision2 = decide_next_phase(
        _preflight_ready(cannbot_skills_ok=False,
                         cannbot_install_error="exit=128: network unreachable")
    )
    assert decision2 is not None
    assert decision2.target == pm.BLOCKED
    assert "自动安装已尝试且失败" in decision2.detail
    assert "network unreachable" in decision2.detail

    skipped = decide_next_phase(
        _preflight_ready(cannbot_skills_ok=False, skip_domains=["kernel"])
    )
    assert skipped is not None
    assert skipped.target == pm.BASELINE
    assert skipped.gate_results["PF-17"] is True

    # 旧 run 报告缺席：cannbot_skills_ok=None ＝不拦
    legacy = decide_next_phase(_preflight_ready(cannbot_skills_ok=None))
    assert legacy is not None
    assert legacy.target == pm.BASELINE
    assert legacy.gate_results["PF-17"] is True


def test_preflight_check_probes_cannbot_env(tmp_path, monkeypatch):
    """探针级：载荷缺失时自愈（clone→复验）走通；自愈失败保持缺失事实并带
    install_error。全程桩化 git，不碰真网。"""
    from types import SimpleNamespace
    from tuner.executors import env as env_exec
    from tuner.executors.base import ExecutorDeps
    from tuner.tasks.model import RunnerContext, Task

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    deps = ExecutorDeps(run_dir=run_dir, scripts=SimpleNamespace())
    ctx = RunnerContext(
        task=Task(
            task_id="t-cannbot",
            kind="env.preflight_check",
            params={
                "resolved": {"model_path": str(model_dir), "port": 0, "serve_command": ["vllm"]},
                "tools": [],
                "probe_torch_npu": False,
            },
        ),
        run_dir=run_dir,
        extra={},
    )

    # 桩 cannbot_mcp.ROOT 指向空目录（载荷缺失形态），桩 install 到 tmp 假装
    # clone 成功并造出 SKILL.md——探针应复验成功并把 ok 落 True
    import domain_agents.common.cannbot_mcp as cannbot_mcp
    empty_root = tmp_path / "cannbot-empty"
    empty_root.mkdir()
    monkeypatch.setattr(cannbot_mcp, "ROOT", empty_root)
    monkeypatch.setattr(env_exec.os, "environ", {**env_exec.os.environ, "CANNBOT_SKILLS_DIR": str(empty_root)})

    installed_root = tmp_path / "cannbot-installed"
    skill_dir = installed_root / "some-category" / "some-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# x", encoding="utf-8")

    def fake_install(target_dir=None):
        assert True  # 被调用即自愈路径生效
        return {"ok": True, "action": "clone", "dest": str(installed_root), "error": None}

    monkeypatch.setattr(env_exec, "install_cannbot_skills", fake_install)
    # 复验面也桩到 installed_root（真实实现重读 ROOT；桩 install 后手动把
    # ROOT 指到 installed_root 模拟「clone 落到解析位」）
    monkeypatch.setattr(cannbot_mcp, "ROOT", installed_root)
    monkeypatch.setattr(env_exec.os, "environ", {**env_exec.os.environ, "CANNBOT_SKILLS_DIR": str(installed_root)})

    res = env_exec.preflight_check(ctx, deps)
    assert res.ok
    metrics = res.metrics
    assert metrics["cannbot_skills_ok"] is True
    assert metrics["cannbot_skill_count"] >= 1
    assert metrics["cannbot_install_error"] is None

    # 形态 B：自愈失败——ok 保持 False，install_error 原样落盘（不掩盖事实）
    monkeypatch.setattr(cannbot_mcp, "ROOT", empty_root)
    monkeypatch.setattr(env_exec.os, "environ", {**env_exec.os.environ, "CANNBOT_SKILLS_DIR": str(empty_root)})
    monkeypatch.setattr(env_exec, "install_cannbot_skills", lambda target_dir=None: {
        "ok": False, "action": "clone", "dest": str(empty_root),
        "error": "exit=128: network unreachable",
    })
    res2 = env_exec.preflight_check(ctx, deps)
    assert res2.ok  # 事实探明即成功，拦不拦归谓词
    assert res2.metrics["cannbot_skills_ok"] is False
    assert res2.metrics["cannbot_install_error"] == "exit=128: network unreachable"
