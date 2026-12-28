"""SB2-4 参考插件（serving_config_stub）的测试——收口门「全链一弧」。

四面钉：

* **桩本体（进程内直调 main）**——确定性扫描的交付面：两轴齐＝三支
  §2.1 提案＋v1.2 回账，逐支过 ``validate_domain_proposal``、整份过
  ``verify_domain_result``（桩的输出必须过脊柱自己的验账——这就是契约）；
  诚实面钉死（self_tested=False、claims 全 null、runtime=python-stub、
  turns_used=0——参考插件的示范价值所在）；
* **合法负路径**——无可扫描轴＝exhausted 零提案（交付纪律「exhausted
  不得携带提案」的正形），status_detail 点名轴面；
* **证据引用纪律**——evidence_refs 只引真读过的面（prior_artifacts 读
  不出的不引——不冒充 consulted）＋ fail-closed（坏 brief 退出码 2、
  不写半份回账）；
* **全链一弧（中心钉）**——真注册件（invocation＝本 venv 的
  ``python -m …``，注册面真装载）→ 真装配（planner 从盘上 resolved
  装配 brief）→ 真子进程（``_launch`` **不 mock**）→ 真收账（collect
  验账＋路径制装载）→ 真吸收（``_advance_domain_state`` 走真实冻结读
  真 result.json，priority 序进账）。

接线家底（seed/coordinator/_seed_task 等）复用 wiring 家族同一份——本
文件是 wiring 家族的「真子进程腿」，夹具分叉会漂。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from tuner.domains import serving_config_stub as stub
from tuner.domains.brief import (
    DomainBriefSources,
    LeaseGrant,
    build_domain_brief,
)
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.result import validate_domain_proposal
from tuner.domains.verify import verify_domain_result
from tuner.executors import domain as domain_exec
from tuner.executors.base import ExecutorDeps
from tuner.phases import domain_machine as dm
from tuner.phases import model as pm
from tuner.tasks.model import RunnerContext, Task

from test_domain_wiring import (
    RESOLVED,
    _clean_builtin_table,  # noqa: F401 - restore the registered OptiX role after seed_run
    _planning_context,
    _read_state,
    _seed_task,
    _spawn_ready,
    _state,
    coordinator_for,
    seed_run,
)

# 两轴齐的 resolved（wiring 家族的 RESOLVED 只有批窗轴；这里补 maxlen）
RESOLVED_BOTH_AXES = dict(
    RESOLVED,
    serve_command=[
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "8008",
        "--max-num-batched-tokens",
        "8192",
        "--max-model-len",
        "32768",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "4",
    ],
)

# 无可扫描轴的 resolved（两旗标均缺席——exhausted 路径的盘面形态）
RESOLVED_NO_AXIS = dict(
    RESOLVED,
    serve_command=[
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "8008",
        "--enable-prefix-caching",
    ],
)

# 真实落盘形态（executors/env.py::versions() 的产物）：版本键嵌在 values
# 子层、带后缀（夹具此前喂顶层无后缀形态掩盖了生产面装配必炸的真 bug，
# 1114 外部复核定谳；brief.py 的 _versions_from_snapshot 现读侧容两形）。
ENV_VERSIONS_DISK = {
    "captured_at": "2026-11-14T00:00:00+00:00",
    "values": {
        "torch_npu_version": "2.5.1",
        "vllm_version": "0.10.1",
        "vllm_ascend_version": "0.10.1rc1",
        "cann_version": "8.2.RC1",
    },
    "unknown": [],
}


def _sources(
    run_dir: Path, resolved: dict[str, Any], **overrides: Any
) -> DomainBriefSources:
    """出：一份齐备的单源输入（进程内桩测试的装配面——租借型缺省，
    分型退役后 brief 恒带租借凭证）。"""
    defaults = dict(
        run_dir=run_dir,
        slot="hyperparam",
        macro_cycle=0,
        round_no=1,
        resolved=dict(resolved),
        env_versions=dict(ENV_VERSIONS_DISK),
        npu_type="Ascend910B4",
        baseline_metrics={"throughput_qps": 4012.3},
        noise_band_pct=0.76,
        deadline_wall_clock_s=7200,
        max_turns=80,
        code_id="cafe42",
        grant=LeaseGrant(
            cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=7200
        ),
    )
    defaults.update(overrides)
    return DomainBriefSources(**defaults)


def _workspace(run_dir: Path) -> Path:
    return run_dir / "domains" / "hyperparam" / "c0-r1"


def _run_stub(run_dir: Path, brief: dict[str, Any]) -> int:
    """把 brief 落盘、进程内直调桩入口。出：退出码。"""
    brief_path = run_dir / "handoff_brief.json"
    brief_path.parent.mkdir(parents=True, exist_ok=True)
    brief_path.write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    return stub.main(["--brief", str(brief_path)])


def _load(run_dir: Path, rel: str) -> dict[str, Any]:
    return json.loads((_workspace(run_dir) / rel).read_text(encoding="utf-8"))


# ------------------------------------------------- 桩本体（进程内）


def test_stub_sweeps_both_axes_and_delivers_valid_artifacts(tmp_path):
    """两轴齐＝一份累积快照提案＋v1.2 回账：产物件过 §2.1、整份过 §3——
    桩的输出必须过脊柱自己的验账（参考插件的第一义务；租借型交付单元＝
    恰一支完整生效面快照）。"""
    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES))
    assert validate_domain_brief(brief, path="handoff_brief.json") == []

    assert _run_stub(tmp_path, brief) == 0

    result = _load(tmp_path, "result.json")
    assert result["status"] == "completed"
    assert result["proposals"] == ["proposals/stub-serving-snapshot.json"]
    for rel in result["proposals"]:
        proposal = _load(tmp_path, rel)
        assert validate_domain_proposal(proposal, path=rel) == []
        # 诚实面：桩没自测，不冒充
        assert proposal["internal_validation"] == {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        }
        assert proposal["reversible"] is True
        assert proposal["evidence_refs"] == ["brief.baseline_reference.launch.argv"]

    # 回账过验账（对账基准＝同一份 brief）
    assert verify_domain_result(brief, result) == []
    # 诚实面：claims 全 null（双锚记账——claims 列归脊柱实测）、无迭代账
    assert result["claimed_summary"] == {
        "best_proposal_id": None,
        "claimed_e2e_delta_pct": None,
        "claimed_vs": None,
        "best_round": None,
    }
    assert result["iteration_log"] is None
    assert result["provenance"]["agent"]["runtime"] == "python-stub"
    assert result["provenance"]["timing"]["turns_used"] == 0
    assert result["provenance"]["budget_exhausted"] is False

    # 快照内容面：三面全在场空面写空（apply 面不猜）＋倍率算术＋同旗标
    # 取更大倍率（×4 覆盖 ×2）＋**基线全量旗标为底**。
    # 最后这条是真机 115 实锤的坑：config_snapshot 的语义是整体替换，只交
    # 扫描增量会把 --port/--tensor-parallel-size 等整体摘掉——服务用缺省值
    # 在 0.0.0.0:8000 起来了而探测打 127.0.0.1:8004，900s 超时确定性重试。
    snapshot = _load(tmp_path, "proposals/stub-serving-snapshot.json")
    assert snapshot["kind"] == "config_snapshot"
    assert snapshot["change"] == {
        "serving_flags": {
            # 扫描增量（×4 覆盖 ×2）
            "max-num-batched-tokens": 32768,
            "max-model-len": 24576,
            # 基线原样带出的旗标——缺一个，落面时就被摘掉一个
            "port": 8008,
            "enable-prefix-caching": True,
            "tensor-parallel-size": 4,
        },
        "env": {},
        "files": [],
    }
    # 快照完整性（基线全量旗标为底——115 真机坑的桩侧纪律）：脊柱 apply 面
    # 已随三态退役（11-19 定谳：测量在 agent 单元内），完整性门不再由脊柱
    # 把——快照须自证覆盖基线全部旗标（缺一个＝agent 拿它当生效面就毁面）
    baseline_flags = {
        token.lstrip("-").split("=", 1)[0]
        for token in RESOLVED_BOTH_AXES["serve_command"]
        if token.startswith("--")
    }
    assert baseline_flags <= set(snapshot["change"]["serving_flags"]), (
        f"快照缺基线旗标：{sorted(baseline_flags - set(snapshot['change']['serving_flags']))}"
    )
    # 预期取最强单轴（×4 的 7.0），组合收益不宣称（声明面诚实）
    assert snapshot["expected_effect"]["delta_pct"] == 7.0
    assert "组合收益不宣称" in snapshot["expected_effect"]["conditions"]


def test_stub_reports_exhausted_when_no_axis_is_sweepable(tmp_path):
    """合法负路径：两轴全缺＝exhausted 零提案（「exhausted 不得携带提案」
    的正形）＋status_detail 点名轴面——确定性扫描面穷尽也是一次交付。"""
    brief = build_domain_brief(_sources(tmp_path, RESOLVED_NO_AXIS))
    assert _run_stub(tmp_path, brief) == 0

    result = _load(tmp_path, "result.json")
    assert result["status"] == "exhausted"
    assert result["proposals"] == []
    assert "--max-num-batched-tokens" in result["status_detail"]
    assert "--max-model-len" in result["status_detail"]
    # exhausted 零提案＝合法交付（负结果豁免快照纪律，与「exhausted 带提案」
    # 的 schema 拒收形态相对）
    assert verify_domain_result(brief, result) == []


def test_stub_cites_only_prior_artifacts_it_actually_read(tmp_path):
    """证据引用纪律（§2.1 evidence_refs）：prior_artifacts 读得出的引
    （shared_evidence.prior_artifacts[i] 惯例形）、读不出的不引——不冒充
    consulted。"""
    readable = tmp_path / "prior-result.json"
    readable.write_text(
        json.dumps({"status": "completed", "proposals": ["p/x.json"]}),
        encoding="utf-8",
    )
    gone = tmp_path / "gone.json"  # 在场登记、盘上缺席

    brief = build_domain_brief(
        _sources(tmp_path, RESOLVED_BOTH_AXES, prior_artifacts=(str(readable), str(gone)))
    )
    assert _run_stub(tmp_path, brief) == 0

    proposal = _load(tmp_path, "proposals/stub-serving-snapshot.json")
    assert proposal["evidence_refs"] == [
        "brief.baseline_reference.launch.argv",
        "shared_evidence.prior_artifacts[0]",
    ]


def test_stub_fails_closed_on_a_broken_brief(tmp_path):
    """fail-closed：brief 读不出/关键面缺失＝退出码 2＋不写 result——
    半份回账比没有回账危险（spawn/collect 侧按无卷退出处置）。"""
    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": "1.3"}', encoding="utf-8")
    assert stub.main(["--brief", str(broken)]) == 2

    garbage = tmp_path / "garbage.json"
    garbage.write_text('{"status": "parti', encoding="utf-8")
    assert stub.main(["--brief", str(garbage)]) == 2

    assert not _workspace(tmp_path).exists()  # 没有半份回账落盘


# ------------------------------------------------- 全链一弧（真子进程）


def test_full_chain_registered_stub_through_a_real_process(tmp_path):
    """SB2 收口门「参考插件全链一弧」：注册件真装载（invocation＝本 venv
    的 python -m …）→ planner 真装配 brief → spawn 真子进程（_launch 不
    mock）→ collect 真验账 → _advance 真吸收——priority 序进 proposal_ids。
    唯一不真是插件内容（确定性桩），这正是「伪件」端的定义。"""
    plugins = {
        "hyperparam": {
            "entry": "serving-config-stub",
            "invocation": [
                sys.executable,
                "-m",
                "tuner.domains.serving_config_stub",
                "--brief",
                "{brief}",
            ],
        }
    }
    run_dir = seed_run(tmp_path, plugins=plugins, state=_state(), resolved=True)
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir)
    try:
        # 链序 kernel→hyperparam：kernel 已访之后，链上下一域才是 hyperparam
        # （本用例要真调起桩，故把 kernel 的进槽边先记进历史）
        coordinator.machine.state.history.extend(
            [
                {"from": pm.PROFILE, "to": pm.DOMAIN_QUANT},
                {"from": pm.DOMAIN_QUANT, "to": pm.DOMAIN_KERNEL},
            ]
        )

        # ── 注册面：真装载零错，路由三键指向 hyperparam
        assert coordinator._domain_routing_keys() == {  # noqa: SLF001
            "domain_registry_active": True,
            "domain_registry_errors": [],
            "domain_next_phase": pm.DOMAIN_HYPERPARAM,
        }

        # ── 装配面：planner 出 domain.spawn——brief 从盘上 resolved 真装配
        from tuner.phases import handlers

        tasks = handlers.plan_tasks(_planning_context(coordinator))
        assert [task.kind for task in tasks] == ["domain.spawn"]
        task = tasks[0]
        assert task.params["invocation"] == plugins["hyperparam"]["invocation"]
        assert task.params["brief"]["brief_id"] == "brief-hyperparam-c0-r1"

        # ── 调起面：真执行器、真子进程（_launch 不 mock——argv 首项即本
        # venv 的 python）
        deps = ExecutorDeps(run_dir=run_dir)
        spawn_result = domain_exec.spawn(
            RunnerContext(task=task, run_dir=run_dir, extra={}), deps
        )
        assert spawn_result.ok, spawn_result.error
        assert spawn_result.metrics["pid"] > 0
        _seed_task(
            coordinator,
            "domain.spawn",
            {"slot": "hyperparam", "spawn_attempt": 1},
            metrics={"pid": spawn_result.metrics["pid"]},
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        assert _read_state(run_dir)["domain_state"] == dm.DOMAIN_COLLECT

        # ── 等真子进程交卷（桩亚秒级；60s 上限防挂死拖 CI）
        result_path = _workspace(run_dir) / "result.json"
        deadline = time.monotonic() + 60.0
        while not result_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert result_path.is_file(), (
            "参考插件子进程 60s 内未交卷（spawn.stderr.log 排障）"
        )

        # ── 回账面：真收账——验账＋路径制装载（坏一支拒一支不拦整轮）
        collect_result = domain_exec.collect(
            RunnerContext(
                task=Task(
                    task_id="t-collect",
                    kind="domain.collect",
                    params={
                        "slot": "hyperparam",
                        "macro_cycle": 0,
                        "round_no": 1,
                        "max_wait_s": 0.0,
                    },
                ),
                run_dir=run_dir,
                extra={},
            ),
            deps,
        )
        assert collect_result.ok, collect_result.error
        assert collect_result.metrics["status"] == "completed"
        # wiring RESOLVED 只有批窗轴（×2/×4 同旗标取更大倍率）＝一份快照
        assert collect_result.metrics["proposals"] == 1
        assert collect_result.metrics["proposals_rejected"] == []

        # ── 脊柱判读：真实吸收——真 result.json 过 ordered_proposals，
        # priority 序进 proposal_ids/kinds（A8 修复面的活体再钉）
        _seed_task(
            coordinator,
            "domain.collect",
            {"slot": "hyperparam", "spawn_attempt": 1},
            metrics={
                "status": collect_result.metrics["status"],
                "proposals": collect_result.metrics["proposals"],
            },
        )
        coordinator._advance_domain_state(1, pm.DOMAIN_HYPERPARAM)  # noqa: SLF001
        state = _read_state(run_dir)
        # 11-19 定谳：交卷直通 CONTROL（三态退役——脊柱不再逐提案起服复测）
        assert state["domain_state"] == dm.DOMAIN_CONTROL
        assert state["result_status"] == "completed"
        assert state["round_outcome"] == "delivered"
        payload = coordinator.store.events(event_type="domain_decision")[-1][
            "payload"
        ]
        assert payload["reason"] == dm.DomainReason.RESULT_DELIVERED
        assert payload["result_absorbed"] == ["result_json"]
    finally:
        coordinator.close()
