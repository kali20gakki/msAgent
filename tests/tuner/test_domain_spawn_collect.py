"""域代理 spawn/collect 执行器的测试（SB2-3 ⑥：契约 §3.1 调用与回收纪律）。

四面钉：

* **发车前三闸**（§3.1-2）——崩溃恢复优先（盘上已有 result 不盲目重跑）×
  卡忙拒发（``gpus_busy_at_handoff``，探不出＝警告后继续的 GEAK 态度）×
  预算门（租约小于最小可跑窗不发车）；
* **三层超时梯的记账面**（§3.1-1）——env 自停预算＝租约−flush 让位、
  spawn.json 记 pid/租约/收割标记/归因标记（跨重启的挂钩）、collect 按
  deadline 走 TERM→宽限→KILL 收队梯；
* **collect 终态三分**——交卷验账进场（metrics 带四动映射的原料）／无卷
  退出带 stdout 尾（排障不猜）／租约到期收队＋REAP；仍在跑＝
  ``still_running`` 交还机器层（tick 有界才能响应 pause/stop）；
* **纯函数面**——argv 占位替换（占位不在场＝装配期拦）、env **整表替换**
  语义（operator._device_env 教训：只回增量会让插件在空环境里跑）、
  npu-smi 忙闲三判（复用 health.parse_npu_smi 单源，不另立第二份）、REAP
  按标记只收割带标的脱管进程。
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tuner.domains.brief import (
    DomainBriefSources,
    LeaseGrant,
    build_domain_brief,
)
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.registry import DomainRegistry, builtin_registry
from tuner.executors import domain as domain_exec
from tuner.executors.base import ExecutorDeps
from tuner.executors.script import ScriptRunner
from tuner.tasks.model import RunnerContext, Task

RESOLVED = {
    "serve_command": [
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "8008",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "4",
    ],
    "port": 8008,
    "npu_devices": "4,5,6,7",
    "model_path": "/data/models/Qwen3-30B-A3B",
    "served_model_name": "Qwen3-30B-A3B",
    "env": {"VLLM_USE_V1": "1"},
    "aisbench_args": {
        "perf": {
            "num_prompts": 512,
            "batch_size": 32,
            "input_len": 8192,
            "output_len": 1024,
            "seed": 42,
            "temperature": 0,
        }
    },
}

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

# npu-smi info 的两行制表格（health._DEVICE_HEAD/_DEVICE_BODY 锚定前几列）：
# 卡 4 HBM 52200/65536＝忙、卡 5 100/65536＝闲、卡 9 只有头行无读数＝探不出
SMI_TEXT = """
+--------------------------------------------------------------------------------+
| NPU     Name    | Health  | Power(W)     Temp(C)           Hugepages-Usage(page |
| Chip    | Bus-Id | AICore(%)  Memory-Usage(MB)  HBM-Usage(MB)                    |
==================================================================================
| 4       910B4   | OK      | 96.0         42                                          |
| 0       | 0000:C1:00.0 | 12.0         1234 / 15171    52200 / 65536             |
| 5       910B4   | OK      | 97.0         43                                          |
| 0       | 0000:C2:00.0 | 0.0          10 / 15171       100 / 65536              |
| 9       910B4   | OK      | 95.0         41                                          |
==================================================================================
"""

# 卡面干净的 smi 输出（租借缺省面：分型退役后卡忙闸恒跑，测试缺省给
# 空卡；忙卡形态由卡忙专用测试自带 SMI_TEXT 显式喂）
SMI_TEXT_FREE = """
+--------------------------------------------------------------------------------+
| NPU     Name    | Health  | Power(W)     Temp(C)           Hugepages-Usage(page |
| Chip    | Bus-Id | AICore(%)  Memory-Usage(MB)  HBM-Usage(MB)                    |
==================================================================================
| 4       910B4   | OK      | 96.0         42                                          |
| 0       | 0000:C1:00.0 | 12.0         1234 / 15171    100 / 65536             |
| 5       910B4   | OK      | 97.0         43                                          |
| 0       | 0000:C2:00.0 | 0.0          10 / 15171       100 / 65536              |
| 6       910B4   | OK      | 96.0         43                                          |
| 0       | 0000:C3:00.0 | 0.0          10 / 15171       100 / 65536              |
| 7       910B4   | OK      | 95.0         41                                          |
| 0       | 0000:C4:00.0 | 0.0          10 / 15171       100 / 65536              |
==================================================================================
"""


def _sources(run_dir: Path, **overrides) -> DomainBriefSources:
    """出：一份齐备的单源输入（工作区落在本测试的 run 目录下；租借型
    缺省——分型退役后 brief 恒带租借凭证）。"""
    defaults = dict(
        run_dir=run_dir,
        slot="hyperparam",
        macro_cycle=0,
        round_no=3,
        resolved=dict(RESOLVED),
        env_versions=dict(ENV_VERSIONS_DISK),
        npu_type="Ascend910B4",
        baseline_metrics={"throughput_qps": 4012.3},
        noise_band_pct=0.76,
        deadline_wall_clock_s=7200,
        max_turns=80,
        code_id="ecf43482",
        grant=LeaseGrant(
            cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=3600
        ),
    )
    defaults.update(overrides)
    return DomainBriefSources(**defaults)


class _FakeLaunch:
    """_launch seam：不真起进程，记录调用面、返回 ``(pid, None)``。

    第二元＝Popen 收尸句柄（真面由 _launch 返回，本 seam 无真进程故为
    None——spawn 侧按「无收尸权」降级登记）。"""

    def __init__(self, pid: int = 424242) -> None:
        self.pid = pid
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        argv: list[str],
        *,
        env: dict[str, str],
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
    ) -> tuple[int, Any]:
        self.calls.append(
            {
                "argv": list(argv),
                "env": dict(env),
                "cwd": cwd,
                "stdout": stdout_path,
                "stderr": stderr_path,
            }
        )
        return self.pid, None


def _fake_scripts(smi_text: str | None = None, rc: int = 0) -> ScriptRunner:
    """npu-smi 探测的注入面（rc≠0＝整次探测没跑成）。"""

    def executor(command, *, cwd, env, timeout):
        return (rc, smi_text or "", "probe-stderr" if rc else "")

    return ScriptRunner(executor=executor)


def _deps(
    tmp_path: Path, *, scripts: ScriptRunner | None = None
) -> tuple[ExecutorDeps, Path]:
    run_dir = tmp_path / "tuner-demo"
    deps = ExecutorDeps(
        run_dir=run_dir, scripts=scripts or _fake_scripts(SMI_TEXT_FREE)
    )
    return deps, run_dir


def _ctx(task_id: str, kind: str, params: dict[str, Any], run_dir: Path) -> RunnerContext:
    return RunnerContext(
        task=Task(task_id=task_id, kind=kind, params=params), run_dir=run_dir, extra={}
    )


def _spawn_params(brief: dict[str, Any], **overrides) -> dict[str, Any]:
    params: dict[str, Any] = dict(
        slot="hyperparam",
        macro_cycle=0,
        round_no=3,
        brief=brief,
        invocation=["plugin-runner", "--brief", "{brief}", "--mode", "serve"],
        lease_window_s=3600,
        entry="demo-plugin",
        grant_cards=[4, 5, 6, 7],
    )
    params.update(overrides)
    return params


def _spawned_workspace(run_dir: Path) -> Path:
    return run_dir / "domains" / "hyperparam" / "c0-r3"


def _result_from_brief(brief: dict, *, status: str = "partial") -> dict:
    """出：与 brief 对得上账的合法 v1.2 回账件（路径制——提案产物件写进
    brief 自己的 workspace，result 只带相对路径；验账面取最小合法形态）。"""
    identity = brief["identity"]
    proposal = {
        "id": "prop-001",
        "priority": 1,
        "title": "max-num-batched-tokens 8192→16384",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": {"max-num-batched-tokens": 16384},
            "env": {},
            "files": [],
        },
        "rationale": "decode 侧带宽瓶颈",
        "evidence_refs": ["shared_evidence.prior_artifacts[0]"],
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 3.0,
            "confidence": "medium",
            "conditions": "",
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,
        "artifacts": [],
    }
    workspace = Path(brief["process"]["workspace_dir"])
    proposals_dir = workspace / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    (proposals_dir / "prop-001.json").write_text(
        json.dumps(proposal, ensure_ascii=False), encoding="utf-8"
    )
    node = identity["hardware"]["nodes"][0]
    return {
        "schema_version": "1.3",
        "brief_id": brief["brief_id"],
        "status": status,
        "identity_echo": {
            "model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": node["host"], "cards": list(node["cards"])}],
        },
        "proposals": ["proposals/prop-001.json"],
        "iteration_log": None,
        "claimed_summary": {
            "best_proposal_id": "prop-001",
            "claimed_e2e_delta_pct": 3.0,
            "claimed_vs": "baseline_reference",
            "best_round": None,
        },
        "provenance": {
            "agent": {
                "name": "serving-config-plugin",
                "version": "0.1.0",
                "runtime": "claude-code-plugin",
            },
            "timing": {
                "started": "2026-11-12T09:00:00Z",
                "ended": "2026-11-12T10:41:00Z",
                "wall_clock_s": 6060,
                "turns_used": 78,
            },
            "budget_exhausted": False,
        },
    }


# ---------------------------------------------------------------- 纯函数面


def test_resolve_invocation_substitutes_the_placeholder(tmp_path):
    """占位替换：{brief} → 落盘路径（多参数各归各位）；占位不在场＝装配期拦
    （插件收不到委任状＝调起即白跑）。"""
    argv = domain_exec.resolve_invocation(
        ["run-plugin", "--brief", "{brief}", "--mode", "serve"], tmp_path / "b.json"
    )
    assert argv == [
        "run-plugin",
        "--brief",
        str(tmp_path / "b.json"),
        "--mode",
        "serve",
    ]

    with pytest.raises(ValueError, match="占位"):
        domain_exec.resolve_invocation(["run-plugin"], tmp_path / "b.json")


def test_resolve_invocation_substitutes_optional_run_root(tmp_path):
    """{run_root} 可选占位：在场且给了 run_root＝替换；在场没给＝装配期拦
    （缺参＝调起即白跑）；缺席＝零行为差异（域插件 argv 不受影响）。"""
    argv = domain_exec.resolve_invocation(
        ["kernel-entry", "--brief", "{brief}", "--run-root", "{run_root}"],
        tmp_path / "b.json",
        run_root=tmp_path / "run",
    )
    assert argv == [
        "kernel-entry",
        "--brief",
        str(tmp_path / "b.json"),
        "--run-root",
        str(tmp_path / "run"),
    ]

    with pytest.raises(ValueError, match="run_root"):
        domain_exec.resolve_invocation(
            ["kernel-entry", "--brief", "{brief}", "--run-root", "{run_root}"],
            tmp_path / "b.json",
        )

    untouched = domain_exec.resolve_invocation(
        ["domain-plugin", "--brief", "{brief}"], tmp_path / "b.json"
    )
    assert untouched == ["domain-plugin", "--brief", str(tmp_path / "b.json")]


def test_spawn_env_table_is_a_complete_table_not_a_delta():
    """env 整表替换语义（operator._device_env 教训）：底表全保留＋注入面齐全；
    设备面双键只钉租借卡集；自停预算非正＝不注入（只靠外层梯）。"""
    base = {"PATH": "/usr/bin", "HOME": "/root", "LD_LIBRARY_PATH": "/usr/lib"}
    table = domain_exec.spawn_env_table(
        self_stop_s=3420,
        reap_mark="m1",
        component="domain:hyperparam:c0-r3",
        cards=(4, 5),
        base=base,
    )
    # 底表不丢——只回增量会让插件在空环境里跑
    assert table["PATH"] == "/usr/bin" and table["HOME"] == "/root"
    # 设备面双键（开放点七）
    assert table["NPU_VISIBLE_DEVICES"] == "4,5"
    assert table["ASCEND_RT_VISIBLE_DEVICES"] == "4,5"
    # 三层超时梯的内层＋收割标记＋归因标记
    assert domain_exec.ENV_SELF_STOP_S not in table
    assert table[domain_exec.ENV_REAP_MARK] == "m1"
    assert table[domain_exec.ENV_COMPONENT] == "domain:hyperparam:c0-r3"

    no_cards = domain_exec.spawn_env_table(
        self_stop_s=3420, reap_mark="m1", component="c", base=base
    )
    assert "NPU_VISIBLE_DEVICES" not in no_cards
    assert "ASCEND_RT_VISIBLE_DEVICES" not in no_cards

    zero_stop = domain_exec.spawn_env_table(
        self_stop_s=0, reap_mark="m1", component="c", base=base
    )
    assert domain_exec.ENV_SELF_STOP_S not in zero_stop


def test_spawn_env_table_passes_the_pinned_cli_through():
    """TUNER_CLAUDE_EXE 钉非缺省 CLI 时同值透传给 CC 运行时发现面
    （SDK 弹头与老弧 runner 跑同一份 claude）；显式给过
    CLAUDE_CODE_EXECUTABLE 的机器不被覆盖；两键都不在＝不臆造。"""
    base = {"PATH": "/usr/bin", "TUNER_CLAUDE_EXE": "/opt/claude/claude"}
    table = domain_exec.spawn_env_table(
        self_stop_s=100, reap_mark="m1", component="c", base=base
    )
    assert table["CLAUDE_CODE_EXECUTABLE"] == "/opt/claude/claude"

    explicit = domain_exec.spawn_env_table(
        self_stop_s=100,
        reap_mark="m1",
        component="c",
        base={
            "PATH": "/usr/bin",
            "TUNER_CLAUDE_EXE": "/opt/claude/claude",
            "CLAUDE_CODE_EXECUTABLE": "/elsewhere/claude",
        },
    )
    assert explicit["CLAUDE_CODE_EXECUTABLE"] == "/elsewhere/claude"

    plain = domain_exec.spawn_env_table(
        self_stop_s=100, reap_mark="m1", component="c", base={"PATH": "/usr/bin"}
    )
    assert "CLAUDE_CODE_EXECUTABLE" not in plain


def test_busy_cards_on_a_multichip_board_use_the_runtime_device_id():
    """多 chip 机按 runtime 设备号（Phy-ID）对表，不按 NPU 板卡号。

    一板两 chip 时 NPU 号 0-7 而 Phy-ID 0-15，而租借卡号
    （NPU_VISIBLE_DEVICES／ASCEND_RT_VISIBLE_DEVICES）走后者——按板卡号对表
    会查到另一批硬件上去（查卡 4 实际看的是板 4＝Phy-ID 8/9），且同板两 chip
    的板号相同、后写覆盖前写，忙闲读数张冠李戴。
    """
    from test_health import NPU_SMI_MULTICHIP_OUT

    # Phy-ID 0/1（板 0 两 chip）占 33172/31519MB＝忙；Phy-ID 3/4/5 阈下＝闲
    verdict = domain_exec.busy_cards_from_smi(
        NPU_SMI_MULTICHIP_OUT, [0, 1, 2, 3, 4, 5]
    )
    assert verdict == {0: True, 1: True, 2: True, 3: False, 4: False, 5: False}
    # 占着的是 Phy-ID 0-2（msmodelslim，19-33GB），其余阈下＝闲
    assert domain_exec.busy_cards_from_smi(
        NPU_SMI_MULTICHIP_OUT, [6, 7, 14, 15]
    ) == {6: False, 7: False, 14: False, 15: False}
    # 超出 Phy-ID 面（本机只有 0-15）＝探不出，不猜成闲
    assert domain_exec.busy_cards_from_smi(NPU_SMI_MULTICHIP_OUT, [16, 99]) == {
        16: None,
        99: None,
    }


def test_busy_cards_from_smi_three_verdicts():
    """忙闲三判：占用超阈＝忙、阈下＝闲、无读数＝None（探不出不是闲——
    调用方按 unverified 处置）；解析面复用 health.parse_npu_smi 单源。"""
    verdict = domain_exec.busy_cards_from_smi(SMI_TEXT, [4, 5, 9])
    assert verdict == {4: True, 5: False, 9: None}

    # 阈值边界：恰等于阈值不算忙（> threshold）
    edge = domain_exec.busy_cards_from_smi(SMI_TEXT, [4], threshold_mb=52200)
    assert edge == {4: False}

    # 格式不认得＝全 None，不猜
    garbage = domain_exec.busy_cards_from_smi("not an smi table", [4])
    assert garbage == {4: None}


def test_check_cards_busy_probe_failure_is_reported_not_guessed(tmp_path):
    """探测没跑成（npu-smi 非零退出）＝判定表全 None＋异常说明在场——
    unverified 的机器面，不是「全闲」的假阴性。"""
    deps = ExecutorDeps(run_dir=tmp_path, scripts=_fake_scripts(rc=1))
    verdict, probe_error = domain_exec.check_cards_busy(deps, [4, 5])
    assert verdict == {4: None, 5: None}
    assert probe_error is not None and "1" in probe_error


def test_reap_by_mark_kills_only_marked_detached_processes(monkeypatch):
    """REAP 按标记收割：只杀带本次标记的（「however it detached」），别家的
    标记、读不出环境面的不碰；收割失败的进程不进收割名单（尽力而为不虚报）。"""
    killed: list[int] = []
    monkeypatch.setattr(
        domain_exec, "_reap_candidate_pids", lambda: [111, 222, 333]
    )
    monkeypatch.setattr(
        domain_exec,
        "_proc_environ",
        lambda pid: {
            111: {domain_exec.ENV_REAP_MARK: "m1"},
            222: {domain_exec.ENV_REAP_MARK: "someone-else"},
        }.get(pid),  # 333 → None（环境面读不出）
    )
    monkeypatch.setattr(domain_exec, "_reap_kill", lambda pid: killed.append(pid) or True)
    assert domain_exec.reap_by_mark("m1") == [111]
    assert killed == [111]

    # 收不动（权限面）＝不虚报进名单
    monkeypatch.setattr(domain_exec, "_reap_kill", lambda pid: False)
    assert domain_exec.reap_by_mark("m1") == []

    # 空标记＝无事可做
    assert domain_exec.reap_by_mark("") == []


# ---------------------------------------------------------------- spawn


def test_spawn_writes_brief_record_and_launches_detached(tmp_path):
    """发车主径：三闸全过 → brief 落盘（单点写盘）→ argv 占位替换 → env
    注入（自停＝租约−180、收割标记、归因标记）→ 脱管起进程 → spawn.json
    记账（跨重启的挂钩面）→ 产物声明走 run 目录相对路径。"""
    launch = _FakeLaunch(pid=424242)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        result = domain_exec.spawn(
            _ctx(
                "t1",
                "domain.spawn",
                _spawn_params(brief),
                run_dir,
            ),
            deps,
        )
    finally:
        monkey.undo()

    assert result.ok, result.error
    workspace = _spawned_workspace(run_dir)
    brief_path = workspace / "handoff_brief.json"

    # brief 落盘且过词表门（交付即合法件）
    on_disk = json.loads(brief_path.read_text(encoding="utf-8"))
    assert validate_domain_brief(on_disk, path=str(brief_path)) == []

    # 脱管起进程的调用面
    assert len(launch.calls) == 1
    call = launch.calls[0]
    assert call["argv"] == ["plugin-runner", "--brief", str(brief_path), "--mode", "serve"]
    assert call["cwd"] == workspace
    assert call["stdout"] == workspace / "spawn.stdout.log"
    assert call["stderr"] == workspace / "spawn.stderr.log"
    # 租借型恒钉设备面（分型退役后唯一形态）；三层超时梯内层＝租约−flush
    # 让位；标记两枚在场
    assert call["env"]["NPU_VISIBLE_DEVICES"] == "4,5,6,7"
    assert domain_exec.ENV_SELF_STOP_S not in call["env"]
    assert call["env"][domain_exec.ENV_REAP_MARK] == result.metrics["reap_mark"]
    assert call["env"][domain_exec.ENV_COMPONENT] == "domain:hyperparam:c0-r3"

    # spawn.json 记账（崩恢复的挂钩）
    record = json.loads((workspace / "spawn.json").read_text(encoding="utf-8"))
    assert record["pid"] == 424242
    assert record["reap_mark"] == result.metrics["reap_mark"]
    assert record["component"] == "domain:hyperparam:c0-r3"
    assert record["lease_window_s"] is None
    assert record["self_stop_s"] is None
    assert record["result_path"] == str(workspace / "result.json")
    assert record["deadline_epoch"] is None

    # 产物声明＝run 目录相对路径（ArtifactStore 按 run_dir 拼接登记哈希）
    assert [a["path"] for a in result.artifacts] == [
        "domains/hyperparam/c0-r3/handoff_brief.json",
        "domains/hyperparam/c0-r3/spawn.json",
    ]
    for declared in result.artifacts:
        assert (run_dir / declared["path"]).is_file()


def test_spawn_crash_recovery_gate_does_not_rerun(tmp_path):
    """三闸①崩溃恢复优先：盘上已有**过验账的**回账件（上次被杀遗留）不盲目
    重跑——spawn 短路返回 already_finished，收账归 collect。验账刀后空卷/
    坏卷不再短路（见下方隔离三钉）。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        workspace = _spawned_workspace(run_dir)
        workspace.mkdir(parents=True)
        (workspace / "result.json").write_text(
            json.dumps(_result_from_brief(brief)), encoding="utf-8"
        )

        result = domain_exec.spawn(
            _ctx("t1", "domain.spawn", _spawn_params(brief), run_dir), deps
        )
    finally:
        monkey.undo()

    assert result.ok
    assert result.metrics["already_finished"] is True
    assert result.metrics["gate"] == "crash_recovery"
    assert launch.calls == []


@pytest.mark.parametrize("raw", ['{"status": "parti', '{}', ''])
def test_spawn_quarantines_unparseable_result(tmp_path, raw):
    """闸①隔离（半写卷）：盘上 result.json 不是合法 JSON（被杀在 flush 中途）
    不短路 already_finished——隔离改名留证、发新车（重试环解封：此前
    retry spawn→闸①见卷→collect 验账拒→retry……插件从未真重跑）。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        workspace = _spawned_workspace(run_dir)
        workspace.mkdir(parents=True)
        (workspace / "result.json").write_text(
            raw, encoding="utf-8"
        )

        result = domain_exec.spawn(
            _ctx("t1", "domain.spawn", _spawn_params(brief), run_dir), deps
        )
    finally:
        monkey.undo()

    assert result.ok
    assert "already_finished" not in result.metrics
    assert result.metrics["pid"] == launch.pid
    assert len(launch.calls) == 1  # 真重跑
    quarantined = [
        p
        for p in workspace.iterdir()
        if p.name.startswith("result.json.rejected-")
    ]
    assert len(quarantined) == 1  # 证据留盘
    # 指标记的是改名后的证据件路径（审计面跟指标走得到证据）
    assert Path(result.metrics["quarantined_result"]).name.startswith(
        "result.json.rejected-"
    )
    assert result.metrics["quarantine_reasons"]


def test_spawn_keeps_readable_result_for_collect(tmp_path):
    """Schema drift does not move a delivery or trigger another SDK call."""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        stale = _result_from_brief(brief)
        stale["status"] = "exhausted"  # 带提案的 exhausted＝交付纪律矛盾
        workspace = _spawned_workspace(run_dir)
        workspace.mkdir(parents=True, exist_ok=True)  # 夹具已铺 proposals/
        (workspace / "result.json").write_text(json.dumps(stale), encoding="utf-8")

        result = domain_exec.spawn(
            _ctx("t1", "domain.spawn", _spawn_params(brief), run_dir), deps
        )
    finally:
        monkey.undo()

    assert result.ok and result.metrics["already_finished"]
    assert not launch.calls
    assert json.loads((workspace / "result.json").read_text(encoding="utf-8")) == stale
    assert not list(workspace.glob("result.json.rejected-*"))


def test_spawn_refuses_busy_grant_cards(tmp_path):
    """三闸②卡忙：租借卡 HBM 占用超阈＝gpus_busy_at_handoff 拒发（卡面未
    清零不交割），忙卡点名进 metrics；不起进程。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path, scripts=_fake_scripts(SMI_TEXT))
        brief = build_domain_brief(
            _sources(
                run_dir,
                grant=LeaseGrant(
                    cards=(4, 5), service_ports=(8008,), lease_window_s=14400
                ),
            )
        )
        result = domain_exec.spawn(
            _ctx(
                "t1",
                "domain.spawn",
                _spawn_params(
                    brief, form="leased", grant_cards=[4, 5], lease_window_s=14400
                ),
                run_dir,
            ),
            deps,
        )
    finally:
        monkey.undo()

    assert result.status == "failed"
    assert result.error_class == "gpus_busy_at_handoff"
    assert result.metrics["gpus_busy_at_handoff"] == [4]
    assert launch.calls == []


def test_spawn_unverified_cards_warn_but_continue(tmp_path):
    """三闸②的 unverified 面：探不出忙闲（格式不认）＝警告后继续（GEAK 态度，
    §3.2-2「无法确认占用＝警告后继续」）——警告进 metrics 留痕。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path, scripts=_fake_scripts("garbage output"))
        brief = build_domain_brief(
            _sources(
                run_dir,
                grant=LeaseGrant(
                    cards=(4, 5), service_ports=(8008,), lease_window_s=14400
                ),
            )
        )
        result = domain_exec.spawn(
            _ctx(
                "t1",
                "domain.spawn",
                _spawn_params(
                    brief, form="leased", grant_cards=[4, 5], lease_window_s=14400
                ),
                run_dir,
            ),
            deps,
        )
    finally:
        monkey.undo()

    assert result.ok, result.error
    assert "unverified" in result.metrics["busy_probe_note"]
    assert len(launch.calls) == 1
    # 租借型设备面照钉（grant 卡集是事实，探不出不推翻它）
    assert launch.calls[0]["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "4,5"


@pytest.mark.parametrize("lease", [599, "unknown"])
def test_legacy_short_lease_does_not_gate_execution(tmp_path, lease):
    """旧版短租约或坏值均不限制执行。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        result = domain_exec.spawn(
            _ctx(
                "t1",
                "domain.spawn",
                _spawn_params(
                    brief, lease_window_s=lease, min_run_window_s=600
                ),
                run_dir,
            ),
            deps,
        )
    finally:
        monkey.undo()

    assert result.ok, result.error
    assert result.metrics["lease_window_s"] is None
    assert len(launch.calls) == 1


def test_spawn_without_lease_has_no_deadline_and_collect_does_not_expire(
    tmp_path, monkeypatch
):
    """不设租约上限（lease_window_s=None）：spawn 不报缺参、不算
    ``deadline_epoch``、不注入自停预算；记账两键为 None；collect 不因租约
    缺失报错/判到期（活着没卷＝still_running）。"""
    launch = _FakeLaunch(pid=424242)
    monkeypatch.setattr(domain_exec, "_launch", launch)
    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(
        _sources(
            run_dir,
            deadline_wall_clock_s=None,
            grant=LeaseGrant(
                cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=None
            ),
        )
    )
    result = domain_exec.spawn(
        _ctx(
            "t1",
            "domain.spawn",
            _spawn_params(brief, lease_window_s=None),
            run_dir,
        ),
        deps,
    )
    assert result.ok, result.error

    # 不注入自停预算；记账与回执两处 deadline/self_stop 均为 None
    assert domain_exec.ENV_SELF_STOP_S not in launch.calls[0]["env"]
    workspace = _spawned_workspace(run_dir)
    record = json.loads((workspace / "spawn.json").read_text(encoding="utf-8"))
    assert record["lease_window_s"] is None
    assert record["deadline_epoch"] is None
    assert record["self_stop_s"] is None
    assert result.metrics["lease_window_s"] is None
    assert result.metrics["deadline_epoch"] is None
    assert result.metrics["self_stop_s"] is None

    # brief 侧两键保留、值为 null（契约形状不变）
    on_disk = json.loads(
        (workspace / "handoff_brief.json").read_text(encoding="utf-8")
    )
    assert on_disk["resource_grant"]["lease_window_s"] is None
    assert on_disk["process"]["deadline_wall_clock_s"] is None

    # collect：活着、没卷、max_wait 尽 → still_running，不判到期、不报错
    collected = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True)
    assert collected.ok, collected.error
    assert collected.metrics["still_running"] is True
    assert collected.metrics["lease_remaining_s"] is None


def test_spawn_without_grant_cards_is_refused(tmp_path):
    """租借凭证（spawn 侧自核）：发车必须带卡——设备 env 无从钉＝租借
    边界的机器面落空（分型退役后恒租借型，无「没租就不带卡」的对偶形态）。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        brief = build_domain_brief(_sources(run_dir))
        no_cards = domain_exec.spawn(
            _ctx(
                "t1",
                "domain.spawn",
                _spawn_params(brief=brief, lease_window_s=14400, grant_cards=[]),
                run_dir,
            ),
            deps,
        )
        assert no_cards.status == "failed"
        assert no_cards.error_class == "contract_violation"
        assert "grant_cards" in no_cards.error
    finally:
        monkey.undo()
    assert launch.calls == []


def test_spawn_rejects_brief_that_fails_the_vocabulary(tmp_path):
    """brief 不过词表门＝生成面 bug，契约失败点名（校验器会拒的件就不该
    派到 spawn）；不起进程。"""
    launch = _FakeLaunch()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    try:
        deps, run_dir = _deps(tmp_path)
        result = domain_exec.spawn(
            _ctx("t1", "domain.spawn", _spawn_params(brief={"schema_version": "1.0"}), run_dir),
            deps,
        )
    finally:
        monkey.undo()

    assert result.status == "failed"
    assert result.error_class == "contract_violation"
    assert result.metrics["validation_errors"]
    assert launch.calls == []


# ---------------------------------------------------------------- collect


def _spawn_for_collect(
    tmp_path: Path, *, launch: _FakeLaunch | None = None, smi_text: str | None = SMI_TEXT_FREE
) -> tuple[Path, Path, _FakeLaunch]:
    """走真 spawn（mock 起进程面）铺盘上事实，出 ``(deps, run_dir, launch)``。

    spawn 里的后置验证开关读注册角色的 agent-sdk.yaml（`snapshot`）——
    hyperparam 槽的配置按 env 指到一份最小合法件（与 test_post_run_verifier
    同一手法），skill 段缺席即不加载 skill 面，世界面确定性。"""
    launch = launch or _FakeLaunch()
    entry = builtin_registry().entry_for("hyperparam")
    assert entry is not None and entry.sdk_config_env
    config = tmp_path / "agent-sdk-minimal.yaml"
    config.write_text(
        "version: 1\nbackends: {claude: {}}\nroles:\n  "
        f"{entry.sdk_role}:\n    system_prompt: {{inline: Test}}\n",
        encoding="utf-8",
    )
    monkey = pytest.MonkeyPatch()
    monkey.setattr(domain_exec, "_launch", launch)
    monkey.setenv(entry.sdk_config_env, str(config))
    try:
        deps, run_dir = _deps(tmp_path, scripts=_fake_scripts(smi_text))
        brief = build_domain_brief(_sources(run_dir))
        result = domain_exec.spawn(
            _ctx("t1", "domain.spawn", _spawn_params(brief), run_dir), deps
        )
        assert result.ok, result.error
    finally:
        monkey.undo()
    return deps, run_dir, launch


@pytest.mark.parametrize("corrupt", [False, True])
def test_optix_spawn_binds_inline_load_without_rewriting_run_spec(tmp_path, corrupt):
    from domain_agents.optix.trial import authorized
    from tuner.domains.bench_spec import sha256_of

    original = tmp_path / "tuner-demo" / "bench_spec.json"
    if corrupt:
        original.parent.mkdir()
        original.write_bytes(b"{broken")
    _, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_bytes())
    ref = brief["measurement_protocol"]["bench_protocol"]["spec_file"]
    path = authorized(brief, ref["path"])
    assert path == workspace.resolve() / "bench_spec.json"
    assert sha256_of(path) == ref["sha256"]
    perf = json.loads(path.read_bytes())["perf"]
    assert (perf["concurrency"], perf["input_tokens"], perf["formal_requests"]) == (32, 8192, 512)
    if corrupt:
        assert original.read_bytes() == b"{broken"
    else:
        assert not original.exists()


def _collect(
    deps: ExecutorDeps,
    run_dir: Path,
    *,
    monkeypatch: pytest.MonkeyPatch,
    pid_alive: bool,
    reaped: list[int] | None = None,
    **param_overrides: Any,
) -> Any:
    """collect 的测试面：判活/收割注入，其余走盘上事实。"""
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: pid_alive)
    monkeypatch.setattr(
        domain_exec, "reap_by_mark", lambda mark: list(reaped or [])
    )
    params: dict[str, Any] = dict(
        slot="hyperparam",
        macro_cycle=0,
        round_no=3,
        max_wait_s=0.0,
    )
    params.update(param_overrides)
    return domain_exec.collect(
        _ctx("t2", "domain.collect", params, run_dir), deps
    )


def test_collect_recovers_optional_spawn_and_proposal_metadata(tmp_path, monkeypatch):
    calls = []

    def snapshot(entry):
        calls.append(entry)
        if len(calls) == 1:
            raise ValueError("temporary post-run configuration error")
        return {"enabled": ["performance"]}

    monkeypatch.setattr("tuner.executors.post_run_verifier.snapshot", snapshot)
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    ws = _spawned_workspace(run_dir)
    record = domain_exec.read_spawn_record(ws)
    record.pop("result_path")
    record["spawn_attempt"] = "unknown"
    (ws / "spawn.json").write_text(json.dumps(record), encoding="utf-8")
    brief = json.loads((ws / "handoff_brief.json").read_bytes())
    result = _result_from_brief(brief, status="completed")
    ref = result["proposals"][0]
    proposal = json.loads((ws / ref).read_bytes())
    proposal["change"].update(env="not supplied", files=None)
    (ws / ref).write_text(json.dumps(proposal), encoding="utf-8")
    result["proposals"] = [{"path": " " + ref + " "}, ref]
    (ws / "result.json").write_text(json.dumps(result), encoding="utf-8-sig")
    collected = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert collected.ok and collected.metrics["proposals"] == 1
    assert len(calls) == 2 and collected.metrics["post_run_book"]["enabled"] == ["performance"]
    assert collected.metrics["warnings"]


def test_collect_budget_and_workload_errors_do_not_discard_service_delta(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    result = _result_from_brief(brief)
    (workspace / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (workspace / "hyperparam-resolved.json").write_text('{"serve_command":["vllm"]}', encoding="utf-8")

    def invalid(*args, **kwargs):
        raise ValueError("quota mismatch")

    monkeypatch.setattr("tuner.round_budget.verify_usage", invalid)
    monkeypatch.setattr(domain_exec, "_delivery_validation", lambda *_: ("invalid recommendation", None))
    collected = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert collected.ok and collected.metrics["proposals"] == 1
    assert collected.metrics["effective_recipe"]["promoted"]
    assert (run_dir / "state/hyperparam-resolved.json").exists()
    assert "quota mismatch" in str(collected.metrics["warnings"])
    assert "invalid recommendation" in str(collected.metrics["warnings"])


def test_optix_completed_delivery_survives_shared_aisbench_cleanup(tmp_path, monkeypatch):
    """GLM-4.7-PD: 18 released tasks and 2 verified cancellations, one before service creation."""
    from types import SimpleNamespace
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2 import task_snapshot
    from domain_agents.common.model_service.aisbench_cleanup import DELIVERY, DISPATCH, kernel_task_id
    from tuner.final_compose import compose_final_resolved
    from tuner.phases.handlers import _accepted_deliveries
    from tuner.resources import aisbench_release
    from tuner.state.artifacts import atomic_write_json

    deps, run, _ = _spawn_for_collect(tmp_path)
    ws = _spawned_workspace(run)
    brief = json.loads((ws / "handoff_brief.json").read_bytes())
    atomic_write_json(ws / "result.json", _result_from_brief(brief, status="completed"))
    checked = set()

    def identity(runtime):
        checked.add(runtime.name)
        return {"task_id": runtime.name, "bundle_sha256": "b", "runtime_sha256": "r"}

    monkeypatch.setattr(aisbench_release, "_identity", identity)
    monkeypatch.setattr(aisbench_release, "_events", lambda _: [
        {"type": "command.accepted", "data": {"kind": "deploy"}},
        {"type": "operation.cancelled", "data": {"cleanup_status": "VERIFIED"}},
    ])
    monkeypatch.setattr(task_snapshot, "runtime_stopped", lambda _: True)
    monkeypatch.setattr(aisbench_release, "stop", lambda *a, **kw: pytest.fail("already released"))
    for i in range(20):
        sequence = f"s{i:02d}"
        task_id = kernel_task_id(ws, sequence, shared=True)
        runtime = run.parent / "a" / task_id
        delivery = ws / DELIVERY / task_id
        atomic_write_json(ws / DISPATCH / sequence / "top_input.json", {
            "task": {"id": task_id, "action": "deploy_and_eval", "control_node": "c"},
            "nodes": {"c": {"host": "local", "allowed_root": str(runtime.parent),
                            "container": {"id": "c", "self": True}}},
            "deliverables": {"local_dir": str(delivery.parent)},
        })
        atomic_write_json(delivery / "control.json", {"tasks": {task_id: {
            "self": True, "host": "local", "root": str(runtime),
            "allowed_root": str(runtime.parent), "task_root": str(delivery),
        }}})
        atomic_write_json(runtime / "state.json", {
            "state": "CANCELLED" if i in (4, 5) else "RELEASED",
            "task_id": task_id, "service_id": "svc",
        })
        if i != 4:
            atomic_write_json(runtime / "service.json", {
                "task_id": task_id, "bundle_sha256": "b", "runtime_sha256": "r",
                "service_id": "svc", "ownership": "owned", "containers": {"c": {"container_id": "c"}},
            })

    out = _collect(deps, run, monkeypatch=monkeypatch, pid_alive=False)
    assert out.ok and out.metrics["status"] == "completed" and len(checked) == 20
    # Lose the optional artifact index, and leave an unrelated newer result on disk.
    atomic_write_json(ws.parent / "c0-r4/result.json", {"status": "failed"})
    store = SimpleNamespace(
        run_dir=run, all_artifacts=lambda: [], task_metrics=lambda _: out.metrics,
        tasks_by_state=lambda _: [dict(task_id="t2", kind="domain.collect", params_json={
            "slot": "hyperparam", "macro_cycle": 0, "round_no": 3,
        })],
    )
    accepted = _accepted_deliveries(store)
    assert accepted["hyperparam"]["path"] == out.artifacts[0]["path"]
    resolved, summary = compose_final_resolved(run, RESOLVED, accepted=accepted)
    assert summary["roles"]["hyperparam"]["status"] == "applied"
    assert "16384" in " ".join(resolved["serve_command"])


def test_collect_verified_result_enters(tmp_path, monkeypatch):
    """交卷路径：验账过＝进场，metrics 带收账原料（status/proposals 好支数/
    proposals_rejected 坏支账/best/claimed delta——五裁① 后无控制面申报）
    ＋收割名单；产物声明走 run 目录相对路径。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    (workspace / "result.json").write_text(
        json.dumps(_result_from_brief(brief), ensure_ascii=False), encoding="utf-8"
    )

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, reaped=[999])
    assert result.ok, result.error
    assert result.metrics["status"] == "partial"
    assert result.metrics["proposals"] == 1
    assert result.metrics["proposals_rejected"] == []
    assert result.metrics["best_proposal_id"] == "prop-001"
    assert result.metrics["claimed_e2e_delta_pct"] == 3.0
    assert result.metrics["reaped_pids"] == [999]
    assert [a["path"] for a in result.artifacts] == [
        "domains/hyperparam/c0-r3/result.json"
    ]


def test_collect_waits_for_live_role_even_if_result_already_written(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    (workspace / "result.json").write_text(json.dumps(_result_from_brief(brief)), encoding="utf-8")
    monkeypatch.setattr(domain_exec, "reap_by_mark", lambda _: pytest.fail("live role must not be reaped"))
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda _: True)
    result = domain_exec.collect(_ctx("wait", "domain.collect", {
        "slot": "hyperparam", "macro_cycle": 0, "round_no": 3, "max_wait_s": 0}, run_dir), deps)
    assert result.ok
    assert result.metrics["still_running"] is True
    assert "status" not in result.metrics


def test_collect_honors_negative_status_and_warns_about_proposals(tmp_path, monkeypatch):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    stale = _result_from_brief(brief)
    stale["status"] = "exhausted"  # 带提案＝交付纪律矛盾
    (workspace / "result.json").write_text(
        json.dumps(stale, ensure_ascii=False), encoding="utf-8"
    )

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.ok
    assert result.metrics["status"] == "exhausted"
    assert not result.metrics["proposals"]
    assert any("proposals" in line for line in result.metrics["warnings"])


@pytest.mark.parametrize("status, expected", [
    ("FAILED: timeout", "failed"), ("stopped", "failed"), ("unsuccessful", "failed"),
    ("execution_failed", "failed"), ("error: bad request", "failed"), ("cancelled", "failed"),
    ("取消", "failed"), ("已超时", "failed"),
    ("partial: last trial failed", "partial"), ("needs_input: path", "needs_input"),
    ("exhausted", "exhausted"), ("completed", "completed"), ("unknown", "partial"), (None, "partial"),
])
def test_delivery_status_keeps_failure_separate_from_proposal_presence(status, expected):
    from tuner.domains.result import delivery_status

    assert delivery_status({"status": status, "proposals": ["leftover.json"]}) == expected
    if expected == "failed":
        assert delivery_status({"status": status}) == "failed"


@pytest.mark.parametrize("status", ["completed", "failed", " PARTIAL "])
def test_collect_tolerates_drift_and_keeps_business_status(tmp_path, monkeypatch, status):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    result = _result_from_brief(brief)
    ref = result["proposals"][0]
    path = workspace / ref
    proposal = json.loads(path.read_text(encoding="utf-8"))
    proposal.pop("rationale", None)
    proposal["priority"] = "1"
    path.write_text(json.dumps(proposal), encoding="utf-8")
    result.update(status=status, proposals=ref, identity_echo={"framework_version": "unknown"},
                  claimed_summary="n/a", round_usage={"info": True}, elapsed_s=1.5)
    raw = json.dumps(result)
    (workspace / "result.json").write_text(raw, encoding="utf-8")
    collected = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert collected.ok and collected.metrics["warnings"]
    assert collected.metrics["status"] == status.strip().lower()
    assert collected.metrics["proposals"] == (0 if status == "failed" else 1)
    assert (workspace / "result.json").read_text(encoding="utf-8") == raw


@pytest.mark.parametrize("payload,recipe,delivered", [
    ({"note": "no output"}, False, False),
    ({"status": "completed", "proposals": []}, False, False),
    ({"status": "exhausted"}, False, True),
    ({"status": "exhausted", "provenance": {"agent": {"runtime": "launcher:max_turns_exhausted"}}}, False, False),
    ({"status": "partial"}, True, True),
    ({"status": "failed"}, True, False),
])
def test_collect_distinguishes_no_delivery_from_negative_search_or_recipe(
        tmp_path, monkeypatch, payload, recipe, delivered):
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    if recipe:
        (workspace / "hyperparam-resolved.json").write_text('{"model": "candidate"}', encoding="utf-8")
    collected = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert collected.metrics["has_delivery"] is delivered
    assert bool(collected.artifacts) is delivered


def test_collect_unparseable_result_fails_with_tail(tmp_path, monkeypatch):
    """半写的卷（插件被杀在 flush 中途）＝失败带文件尾，机器层裁重跑或换轮。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "result.json").write_text('{"status": "part', encoding="utf-8")

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.status == "failed"
    assert result.error_class == "script_failed"
    assert result.metrics["result_unparseable"] is True


def test_collect_exit_without_result_carries_stdout_tail(tmp_path, monkeypatch):
    """无卷退出：插件崩了/被外部收割没写卷＝失败带 stdout 尾（排障不用猜，
    完整日志在 spawn.stdout.log）。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "spawn.stdout.log").write_text(
        "Traceback (most recent call last):\nRuntimeError: boom\n", encoding="utf-8"
    )

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, reaped=[777])
    assert result.status == "failed"
    assert result.error_class == "script_failed"
    assert result.metrics["exit_without_result"] is True
    assert "Traceback" in result.metrics["stdout_tail"]
    assert result.metrics["reaped_pids"] == [777]


def test_collect_still_running_hands_control_back_to_machine(tmp_path, monkeypatch):
    """仍在跑（活着、没卷、没到期、max_wait 尽）＝succeeded 带 still_running
    ——tick 有界（max_wait 封顶）才能响应 pause/stop，机器层下 tick 再派。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)

    result = _collect(
        deps, run_dir, monkeypatch=monkeypatch, pid_alive=True, max_wait_s=0.05
    )
    assert result.ok, result.error
    assert result.metrics["still_running"] is True
    assert result.metrics["pid"] == 424242
    assert result.metrics["lease_remaining_s"] is None


def test_collect_expired_budget_waits_without_signalling_live_role(tmp_path, monkeypatch):
    """旧记账里的租约到期不得终止仍在工作的角色。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)

    # 把记账的租约改成已过期（collect 只认盘上事实——墙钟不随重启漂）
    record_path = workspace / "spawn.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["deadline_epoch"] = time.time() - 10.0
    record_path.write_text(json.dumps(record), encoding="utf-8")

    terminated: list[int] = []
    killed: list[int] = []
    reaped_marks: list[str] = []
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: True)  # 全程赖着不走
    monkeypatch.setattr(
        domain_exec, "_terminate_spawned", lambda pid: terminated.append(pid)
    )
    monkeypatch.setattr(
        domain_exec, "_final_kill_spawned", lambda pid: killed.append(pid)
    )
    monkeypatch.setattr(
        domain_exec, "reap_by_mark", lambda mark: reaped_marks.append(mark) or [555]
    )
    monkeypatch.setattr(domain_exec, "KILL_GRACE_S", 0.05)

    params: dict[str, Any] = dict(
        slot="hyperparam", macro_cycle=0, round_no=3, max_wait_s=0.0
    )
    result = domain_exec.collect(
        _ctx("t2", "domain.collect", params, run_dir), deps
    )

    assert result.ok
    assert result.metrics["still_running"] is True
    assert result.metrics["budget_observation_only"] is True
    assert terminated == killed == reaped_marks == []


def test_collect_missing_facts_is_contract_failure(tmp_path, monkeypatch):
    """收账前提缺失＝契约失败点名（先 spawn 后 collect）：无 spawn.json／无
    brief。记账 ``deadline_epoch=null``（不设租约上限）是合法形态——不报错、
    不判到期；旧记账的坏值也不得拦收账。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)

    # 无 spawn.json（工作区整个不在场）
    nothing = domain_exec.collect(
        _ctx(
            "t2",
            "domain.collect",
            dict(slot="quant", macro_cycle=0, round_no=3),
            run_dir,
        ),
        deps,
    )
    assert nothing.status == "failed"
    assert nothing.error_class == "contract_violation"

    # 有 brief 无 spawn.json
    workspace = _spawned_workspace(run_dir)
    (workspace / "spawn.json").unlink()
    no_record = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True)
    assert no_record.status == "failed"
    assert "spawn.json" in no_record.error

    # 记账 deadline_epoch=null（不设租约上限）＝合法：不报错、不判到期
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    record_path = workspace / "spawn.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["deadline_epoch"] = None
    record_path.write_text(json.dumps(record), encoding="utf-8")

    terminated: list[int] = []
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        domain_exec, "_terminate_spawned", lambda pid: terminated.append(pid)
    )
    no_lease = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True)
    assert no_lease.ok, no_lease.error
    assert no_lease.metrics["still_running"] is True
    assert no_lease.metrics["lease_remaining_s"] is None
    assert terminated == []

    # 退役字段不决定是否收账，活进程等待，退出后使用现有交付。
    for deadline in (-5.0, "3600", False, 10**400):
        record["deadline_epoch"] = deadline
        record_path.write_text(json.dumps(record), encoding="utf-8")
        waiting = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True)
        assert waiting.ok and waiting.metrics["still_running"]
        assert waiting.metrics["lease_remaining_s"] is None
    assert terminated == []
    (workspace / "result.json").write_text("{}", encoding="utf-8")
    empty = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert not empty.ok and empty.metrics["result_unparseable"]
    (workspace / "result.json").write_text('{"status":"completed"}', encoding="utf-8")
    done = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert done.ok and done.metrics["status"] == "completed"


def test_collect_survives_a_spine_restart_from_disk_facts(tmp_path, monkeypatch):
    """崩恢复形态：脊柱死过重启，collect 只凭盘上事实收账（brief/spawn.json/
    result.json），不依赖内存态——进程判活走 pid。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    (workspace / "result.json").write_text(
        json.dumps(_result_from_brief(brief), ensure_ascii=False), encoding="utf-8"
    )

    # 新构造的 deps＝新进程视角（零内存态，一切从盘上读）
    fresh_deps, _ = _deps(tmp_path)
    result = _collect(fresh_deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.ok, result.error
    assert result.metrics["status"] == "partial"
    assert result.metrics["proposals"] == 1


# ---------------------------------------------------------------- 运行态账


def _runtime_entry(run_dir: Path, slot: str) -> dict:
    """出：``state/agent-runtime.json`` 里某 slot 的最新条目（缺席断言用）。"""
    data = json.loads(
        (run_dir / "state/agent-runtime.json").read_text(encoding="utf-8")
    )
    return data["slots"][slot]


def test_runtime_log_delivered_entry_carries_claimed_gain(tmp_path, monkeypatch):
    """交卷路径写运行态账：phase=delivered、agent 申报态＋提案数＋**申报**
    收益随条目落盘（claimed_summary 是 agent 自报——字段语义在渲染面钉死）；
    spawn 发车时该 slot 先置 running。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    running = _runtime_entry(run_dir, "hyperparam")
    assert running["phase"] == "running"

    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    (workspace / "result.json").write_text(
        json.dumps(_result_from_brief(brief), ensure_ascii=False), encoding="utf-8"
    )
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, reaped=[999])
    assert result.ok, result.error

    entry = _runtime_entry(run_dir, "hyperparam")
    assert entry["phase"] == "delivered"
    assert entry["agent_status"] == "partial"
    assert entry["proposals"] == 1
    assert entry["claimed_e2e_delta_pct"] == 3.0
    assert entry["workspace"] == "domains/hyperparam/c0-r3"
    assert (run_dir / "agent_runtime.md").is_file()
    text = (run_dir / "agent_runtime.md").read_text(encoding="utf-8")
    assert "声明" in text and "未经脊柱判定" in text
    assert "hyperparam" in text


def test_runtime_log_exit_without_result_fails_entry_with_tail(tmp_path, monkeypatch):
    """无卷退出写运行态账：phase=failed＋错误类＋日志尾（截断）随条目落盘
    ——异常退出也有一条可实时查看的记录，不用翻事件流。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "spawn.stderr.log").write_text(
        "Traceback (most recent call last):\nRuntimeError: boom\n", encoding="utf-8"
    )

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, reaped=[777])
    assert result.status == "failed"

    entry = _runtime_entry(run_dir, "hyperparam")
    assert entry["phase"] == "failed"
    assert entry["error_class"] == "script_failed"
    assert "RuntimeError: boom" in entry["stderr_tail"]
    text = (run_dir / "agent_runtime.md").read_text(encoding="utf-8")
    assert "异常退出" in text and "RuntimeError: boom" in text


def test_runtime_log_survives_a_spine_restart(tmp_path, monkeypatch):
    """崩恢复形态：新进程视角（零内存态）collect 交卷后账面照写——账的
    事实全在盘上，upsert 不依赖内存态。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    (workspace / "result.json").write_text(
        json.dumps(_result_from_brief(brief), ensure_ascii=False), encoding="utf-8"
    )

    fresh_deps, _ = _deps(tmp_path)
    result = _collect(fresh_deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert result.ok, result.error
    entry = _runtime_entry(run_dir, "hyperparam")
    assert entry["phase"] == "delivered"


def test_runtime_log_needs_input_carries_status_detail(tmp_path, monkeypatch):
    """needs_input 交卷入账带具体因：result 的 status_detail（缺什么依赖/
    卡占用…）入 error 字段——pane 问题行 ⎿ 行直接显示，用户不用开文件。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    brief = json.loads((workspace / "handoff_brief.json").read_text(encoding="utf-8"))
    result = _result_from_brief(brief)
    result["status"] = "needs_input"
    result["status_detail"] = "needs_input：量化流程引擎 agfsm 不可用，model_quantization 流无法启动"
    result["proposals"] = []
    (workspace / "result.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8"
    )
    fresh_deps, _ = _deps(tmp_path)
    out = _collect(fresh_deps, run_dir, monkeypatch=monkeypatch, pid_alive=False)
    assert out.ok, out.error

    entry = _runtime_entry(run_dir, "hyperparam")
    assert entry["agent_status"] == "needs_input"
    assert "agfsm 不可用" in entry["error"]


def test_runtime_log_failed_entry_carries_agent_progress_scene(tmp_path, monkeypatch):
    """异常退出带 agent 内部死时现场：无卷退出时账面从工作区 ``state.json``
    （观察协议，agent 边干边写）读出死时做到第几段——「退出时 agent 做到了
    哪一步」。文件缺席（非观察协议域）如实不渲染该面。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)
    (workspace / "state.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "execution_status": "running",
            "current_stage": "quantize",
            "stages": [
                {"id": "goal", "status": "completed", "visit": 1},
                {"id": "fp_eval", "status": "completed", "visit": 1},
                {"id": "quantize", "status": "running", "visit": 1},
                {"id": "evaluate", "status": "pending", "visit": 0},
            ],
            "message": "第 2 段量化进行到第 6 层",
            "metrics": {"baseline": 24.75, "layers_total": 24},
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    (workspace / "spawn.stderr.log").write_text(
        "RuntimeError: NPU OOM\n", encoding="utf-8"
    )

    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, reaped=[555])
    assert result.status == "failed"

    entry = _runtime_entry(run_dir, "hyperparam")
    assert entry["phase"] == "failed"
    text = (run_dir / "agent_runtime.md").read_text(encoding="utf-8")
    # 死时现场三面齐：段进度＋自述＋读数
    assert "进度 2/4 段" in text and "当前段 quantize" in text
    assert "第 2 段量化进行到第 6 层" in text
    assert "baseline=24.75" in text


def test_runtime_log_still_running_refreshes_progress(tmp_path, monkeypatch):
    """running 态账面刷新：collect 有界等待尽而进程仍活时，账面从工作区
    ``state.json`` 重渲染——长流程期间用户实时看到 agent 干到第几段。"""
    deps, run_dir, _ = _spawn_for_collect(tmp_path)
    workspace = _spawned_workspace(run_dir)

    class _DeadlineExhausted:
        """让 collect 的有界等待立即到期（进程仍活）。"""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: True)
    params_extra = {"max_wait_s": 0.0}
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True,
                      **params_extra)
    assert result.ok, result.error
    assert result.metrics.get("still_running") is True
    before = (run_dir / "agent_runtime.md").read_text(encoding="utf-8")
    assert "已发车" in before  # running 条原样

    # agent 推进了一段进度 → 再一次 still_running collect 刷新账面
    (workspace / "state.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "execution_status": "running",
            "current_stage": "quantize",
            "stages": [
                {"id": "goal", "status": "completed", "visit": 1},
                {"id": "quantize", "status": "running", "visit": 1},
                {"id": "evaluate", "status": "pending", "visit": 0},
            ],
            "message": "量化进行中",
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True,
                      **params_extra)
    assert result.ok, result.error
    after = (run_dir / "agent_runtime.md").read_text(encoding="utf-8")
    assert "进度 1/3 段" in after and "当前段 quantize" in after
    assert "量化进行中" in after


# ---------------------------------------------------------------- 配额崩溃重试


def _round_registry() -> DomainRegistry:
    """Give quant/hyperparam the round protocol so a frozen plan can allocate them."""
    kernel = builtin_registry().entry_for("kernel")
    return DomainRegistry(
        {slot: replace(kernel, slot=slot, round_unit=f"{slot}/v1")
         for slot in ("kernel", "quant", "hyperparam")}
    )


def _freeze_quant_plan(run_dir: Path) -> None:
    from tuner.budget import ensure_plan as unified_plan

    now = time.time()
    unified_plan(
        run_dir,
        {"total_rounds": 4, "exact_rounds": {"quant": 4}},
        {"total_minutes": 180},
        _round_registry(),
        started_epoch=now - 600,
        now=now,
    )


def _quant_round_brief(run_dir: Path, *, elapsed_s: float, round_no: int = 1) -> dict:
    return build_domain_brief(
        _sources(
            run_dir,
            slot="quant",
            round_no=round_no,
            time_budget={
                "total_s": 7200.0,
                "elapsed_s": elapsed_s,
                "remaining_disposable_s": 5400.0 - elapsed_s,
            },
        )
    )


def _spawn_quant(deps, run_dir: Path, brief: dict, *, attempt: int = 1):
    return domain_exec.spawn(
        _ctx(
            f"quant-round-{attempt}",
            "domain.spawn",
            _spawn_params(
                brief,
                slot="quant",
                round_no=1,
                min_run_window_s=1,
                spawn_attempt=attempt,
            ),
            run_dir,
        ),
        deps,
    )


def test_spawn_accepts_crash_retry_when_only_volatile_brief_fields_change(tmp_path, monkeypatch):
    """A crash retry re-assembles the brief with a later time_budget.elapsed_s.

    The old guard compared whole briefs and rejected every such retry as a
    different frozen invocation (11-24 defect report: quant crashed once and
    the run was unrecoverable). Only the frozen invocation identity may decide.
    """
    deps, run_dir = _deps(tmp_path, scripts=_fake_scripts(SMI_TEXT_FREE))
    _freeze_quant_plan(run_dir)
    launch = _FakeLaunch()
    monkeypatch.setattr(domain_exec, "_launch", launch)

    first = _quant_round_brief(run_dir, elapsed_s=100.0)
    spawned = _spawn_quant(deps, run_dir, first)
    assert spawned.ok, spawned.error
    saved = json.loads(
        (run_dir / "domains/quant/c0-r1/handoff_brief.json").read_text(encoding="utf-8")
    )

    retry = _quant_round_brief(run_dir, elapsed_s=160.0)
    assert retry["brief_id"] == saved["brief_id"]
    assert retry["process"]["time_budget"] != saved["process"]["time_budget"]
    repeated = _spawn_quant(deps, run_dir, retry, attempt=2)
    assert repeated.ok, repeated.error
    assert len(launch.calls) == 2


def test_spawn_rejects_the_same_allocation_for_another_round(tmp_path, monkeypatch):
    deps, run_dir = _deps(tmp_path, scripts=_fake_scripts(SMI_TEXT_FREE))
    _freeze_quant_plan(run_dir)
    monkeypatch.setattr(domain_exec, "_launch", _FakeLaunch())
    assert _spawn_quant(deps, run_dir, _quant_round_brief(run_dir, elapsed_s=100.0)).ok

    other_round = _quant_round_brief(run_dir, elapsed_s=120.0, round_no=2)
    rejected = _spawn_quant(deps, run_dir, other_round, attempt=2)
    assert rejected.status == "failed"
    assert rejected.error_class == "contract_violation"
    assert "different frozen invocation" in rejected.error


def test_spawn_rejects_a_redirected_workspace_for_the_same_allocation(tmp_path, monkeypatch):
    deps, run_dir = _deps(tmp_path, scripts=_fake_scripts(SMI_TEXT_FREE))
    _freeze_quant_plan(run_dir)
    monkeypatch.setattr(domain_exec, "_launch", _FakeLaunch())
    assert _spawn_quant(deps, run_dir, _quant_round_brief(run_dir, elapsed_s=100.0)).ok

    redirected = _quant_round_brief(run_dir, elapsed_s=120.0)
    redirected["process"]["workspace_dir"] = str(run_dir / "domains/quant/c0-r9")
    rejected = _spawn_quant(deps, run_dir, redirected, attempt=2)
    assert rejected.status == "failed"
    assert rejected.error_class == "contract_violation"
    assert "different frozen invocation" in rejected.error


# ------------------------------------------------- 121 刀 1a/2d/3


def _kernel_collect_facts(run_dir: Path, *, registry_content: str | None = None) -> Path:
    """手铺 kernel 收账的盘上事实（supervised 失败出口用）。

    brief/spawn.json 按最小契约面手写（collect 只消费这几键）；退出报告由
    用例注入 `_kernel_exit`，registry_content 控制 `_stop_domain_services`
    的回执方向（None＝不落注册表、其他＝照写）。
    """
    workspace = run_dir / "kernel" / "c0-r1"
    workspace.mkdir(parents=True, exist_ok=True)
    brief = {
        "domain": "kernel",
        "process": {
            "workspace_dir": str(workspace),
            "result_path": str(workspace / "result.json"),
        },
    }
    (workspace / "handoff_brief.json").write_text(
        json.dumps(brief, ensure_ascii=False), encoding="utf-8"
    )
    record = {
        "pid": 4242,
        "reap_mark": "k-mark",
        "slot": "kernel",
        "kernel_exit_protocol": 1,
        "started_epoch": time.time(),
        "deadline_epoch": time.time() + 600,
        "result_path": str(workspace / "result.json"),
        "stdout_log": str(workspace / "spawn.stdout.log"),
        "stderr_log": str(workspace / "spawn.stderr.log"),
    }
    (workspace / "spawn.json").write_text(
        json.dumps(record, ensure_ascii=False), encoding="utf-8"
    )
    (workspace / "spawn.stdout.log").write_text("out-tail", encoding="utf-8")
    (workspace / "spawn.stderr.log").write_text("err-tail", encoding="utf-8")
    if registry_content is not None:
        registry = workspace / "evidence" / "model-service"
        registry.mkdir(parents=True, exist_ok=True)
        (registry / "service.json").write_text(registry_content, encoding="utf-8")
    return workspace


def _kernel_failed_exit_report() -> dict[str, Any]:
    return {
        "state": "failed",
        "reason": "signal",
        "message": "kernel agent killed by SIGTERM",
        "pid": 4242,
        "attempt_id": "k-mark",
    }


def _collect_kernel_exit_case(deps, run_dir, *, monkeypatch):
    """kernel supervised 失败出口的测试面：判活注入死、退出报告注入 failed。"""
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(domain_exec, "reap_by_mark", lambda mark: [])
    monkeypatch.setattr(
        domain_exec,
        "_kernel_exit",
        lambda record, brief_path, deps_: _kernel_failed_exit_report(),
    )
    params: dict[str, Any] = {
        "slot": "kernel",
        "macro_cycle": 0,
        "round_no": 1,
        "max_wait_s": 0.0,
    }
    return domain_exec.collect(_ctx("k1", "domain.collect", params, run_dir), deps)


def test_kernel_cleanup_without_service_record_preserves_delivery_and_verification(tmp_path, monkeypatch):
    from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError
    from tuner.state.artifacts import atomic_write_json

    deps, run_dir = _deps(tmp_path)
    ws = _kernel_collect_facts(run_dir)
    record = json.loads((ws / "spawn.json").read_bytes())
    record["post_run_verification"] = {"enabled": ["performance"]}
    atomic_write_json(ws / "spawn.json", record)
    atomic_write_json(ws / "result.json", {"status": "completed", "proposals": ["best.json"]})
    atomic_write_json(ws / "best.json", {"id": "best", "kind": "config_snapshot", "change": {}})
    calls = []

    def cleanup(*_):
        calls.append("cleanup")
        raise AISBenchCleanupError("AISBench deployment has no service record or verified cleanup: k2a09e82923dd")

    monkeypatch.setattr("domain_agents.common.model_service.manager.cleanup_workspace", cleanup)
    monkeypatch.setattr(domain_exec, "_pid_alive", lambda _: False)
    monkeypatch.setattr(domain_exec, "_kernel_exit", lambda *_: {"state": "succeeded"})
    monkeypatch.setattr(domain_exec, "reap_by_mark", lambda *_: pytest.fail("unknown service owner"))
    monkeypatch.setattr(domain_exec, "_delivery_validation", lambda *_: (None, None))
    params = {"slot": "kernel", "macro_cycle": 0, "round_no": 1, "max_wait_s": 0}
    result = domain_exec.collect(_ctx("k1", "domain.collect", params, run_dir), deps)
    assert result.ok and result.metrics["status"] == "completed"
    assert result.metrics["service_cleanup"]["stopped"] is False and calls == ["cleanup"]
    assert "k2a09e82923dd" in str(result.metrics["warnings"])
    assert result.metrics["post_run_book"]["enabled"] == ["performance"]


def test_collect_kernel_supervised_failure_cleans_model_services(tmp_path, monkeypatch):
    """121 刀 1a：kernel supervised 失败出口（agent 被杀/崩走的那条）补服务
    清理——回执 service_cleanup 进 metrics；这是此前 collect 三路里唯一
    没挂清理的（重派即 gpus_busy 连撞的机制面）。"""
    deps, run_dir = _deps(tmp_path)
    workspace = _kernel_collect_facts(
        run_dir, registry_content=json.dumps({"state": "stopped"})
    )
    result = _collect_kernel_exit_case(deps, run_dir, monkeypatch=monkeypatch)
    assert result.status == "failed"
    assert result.metrics["kernel_exit"]["reason"] == "signal"
    assert result.metrics["service_cleanup"] == {"stopped": True}
    # 清理的对象就是该工作区自己的注册表（evidence/model-service）
    assert (workspace / "evidence" / "model-service" / "service.json").is_file()


def test_collect_kernel_supervised_failure_survives_cleanup_error(tmp_path, monkeypatch):
    """fail-soft 双向对照：清理失败（注册表烂账读炸）不吞 kernel 失败本体
    ——kernel_exit 指标面与成功方向一致，回执带错误留痕。"""
    deps, run_dir = _deps(tmp_path)
    _kernel_collect_facts(run_dir, registry_content='{"state": "run')
    result = _collect_kernel_exit_case(deps, run_dir, monkeypatch=monkeypatch)
    assert result.status == "failed"
    assert result.metrics["kernel_exit"]["reason"] == "signal"
    assert result.metrics["service_cleanup"]["stopped"] is False
    assert result.metrics["service_cleanup"]["error"]


def test_kernel_poll_error_reuses_one_normal_install_review(tmp_path, monkeypatch):
    deps, run_dir = _deps(tmp_path)
    workspace = _kernel_collect_facts(run_dir)
    (workspace / "result.json").write_text('{"status":"completed"}', encoding="utf-8")
    reviews = []

    def review(brief, result, deps):
        reviews.append(result)
        return None, None

    def poll_error(*args):
        raise RuntimeError("poll interrupted")

    monkeypatch.setattr(domain_exec, "_poll_agent", poll_error)
    monkeypatch.setattr(domain_exec, "_kernel_exit", lambda *_: {"state": "succeeded"})
    monkeypatch.setattr(domain_exec, "_delivery_validation", review)
    pending = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=True, slot="kernel", round_no=1)
    assert pending.metrics["still_running"] and not reviews
    result = _collect(deps, run_dir, monkeypatch=monkeypatch, pid_alive=False, slot="kernel", round_no=1)
    assert result.ok and result.metrics["degraded_collect"]
    assert reviews == [{"status": "completed"}]


def test_kernel_runtime_install_gate_rejects_uninstalled_delivery(tmp_path, monkeypatch):
    from types import SimpleNamespace as _SimpleNamespace

    from domain_agents.kernel import runtime_install
    from domain_agents.kernel.context import KernelContext
    from domain_agents.kernel.contracts import ContractError

    deps, run_dir = _deps(tmp_path)
    workspace = run_dir / "kernel" / "c0-r1"
    (workspace / "proposals").mkdir(parents=True)
    (workspace / "proposals" / "final.json").write_text(
        json.dumps({"change": {"files": [{"path": "carrier/vllm_ascend/op.py",
                                          "sha256": "a" * 64}]}}),
        encoding="utf-8",
    )
    brief = {"domain": "kernel", "process": {"workspace_dir": str(workspace)}}
    result = {"status": "completed", "proposals": ["proposals/final.json"]}

    monkeypatch.setattr(
        KernelContext, "from_brief",
        classmethod(lambda cls, _brief, _root: _SimpleNamespace(workspace=workspace)),
    )
    monkeypatch.setattr(
        runtime_install, "verify_installed",
        lambda *_args: (_ for _ in ()).throw(
            ContractError("kernel delivery has file changes but workflow/runtime-install.json is missing")
        ),
    )
    error, _ = domain_exec._delivery_validation(brief, result, deps)
    assert error and "runtime-install.json" in error

    monkeypatch.setattr(runtime_install, "verify_installed", lambda *_args: {})
    assert domain_exec._delivery_validation(brief, result, deps) == (None, None)


def test_spawn_duplicate_with_live_pid_returns_still_running_for_domain_slot(
    tmp_path, monkeypatch
):
    """121 刀 2d：域槽判活守卫（此前只给 kernel）——重复发车不抹活 child 的
    pid/REAP 记账，fast-path 交 still_running；双向对照——死 pid 不挡重发
    （崩溃重试照常真发车）。"""
    launch = _FakeLaunch(pid=246810)
    monkeypatch.setattr(domain_exec, "_launch", launch)
    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(_sources(run_dir))
    params = _spawn_params(brief)

    first = domain_exec.spawn(_ctx("t1", "domain.spawn", params, run_dir), deps)
    assert first.ok, first.error
    assert len(launch.calls) == 1

    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: True)
    duplicate = domain_exec.spawn(_ctx("t2", "domain.spawn", params, run_dir), deps)
    assert duplicate.ok
    assert duplicate.metrics["still_running"] is True
    assert duplicate.metrics["pid"] == 246810
    assert len(launch.calls) == 1  # 没有第二次真发车

    monkeypatch.setattr(domain_exec, "_pid_alive", lambda pid: False)
    retry = domain_exec.spawn(_ctx("t3", "domain.spawn", params, run_dir), deps)
    assert retry.ok, retry.error
    assert len(launch.calls) == 2  # 死 pid＝崩溃重试形态，照常发车


def test_spawn_refuses_while_workspace_lock_held(tmp_path, monkeypatch):
    """121 刀 2d 的互斥面：域工作区锁被占（他方正在同一工作区发车）＝
    failed 留痕、不动盘面——双驱动即便绕过上层守卫并发到场，后到者也被
    拦在锁上。"""
    from domain_agents.kernel.lifecycle import exclusive_lock

    launch = _FakeLaunch()
    monkeypatch.setattr(domain_exec, "_launch", launch)
    deps, run_dir = _deps(tmp_path)
    brief = build_domain_brief(_sources(run_dir))
    params = _spawn_params(brief)
    workspace = run_dir / "domains" / "hyperparam" / "c0-r3"
    workspace.mkdir(parents=True, exist_ok=True)

    with exclusive_lock(workspace / ".domain-spawn.lock"):
        result = domain_exec.spawn(_ctx("t1", "domain.spawn", params, run_dir), deps)
    assert result.status == "failed"
    assert launch.calls == []  # 没碰盘面、没起进程


def _recipe_with_multi_target_deployment(run_dir: Path) -> None:
    """让 brief.recipe_ref 指向一个带 deployment 的 recipe（多目标探针分支
    的进入条件）。"""
    run_dir.joinpath("baseline").mkdir(parents=True, exist_ok=True)
    run_dir.joinpath("baseline", "resolved.json").write_text(
        json.dumps(
            {
                "deployment": {
                    "mechanism": "pd_disaggregated",
                    "nodes": [
                        {"id": "prefill", "host": "npu-a", "cards": [4, 5],
                         "runtime_device_ids": [4, 5], "ports": [8001], "workspace": "/ws"},
                        {"id": "decode", "host": "npu-b", "cards": [6, 7],
                         "runtime_device_ids": [6, 7], "ports": [8002], "workspace": "/ws"},
                    ],
                    "services": [],
                }
            }
        ),
        encoding="utf-8",
    )


class _BusyProbeManager:
    """DeploymentManager 的探针替身：prefill 首卡忙（SMI_TEXT 形）、decode
    全闲——不动远端、按 node 键回探针报告。"""

    def __init__(self, directory):
        self.directory = directory

    def probe(self, plan):
        nodes = {}
        by_id = {n["id"]: n for n in plan["nodes"]}
        for key, node in by_id.items():
            busy_text = SMI_TEXT if key == "prefill" else SMI_TEXT_FREE
            nodes[key] = {"npu_smi": busy_text, "ports": {str(p): True for p in node["ports"]}}
        return {"deployment": plan, "nodes": nodes}


def test_spawn_multinode_busy_probe_carries_metrics(tmp_path, monkeypatch):
    """121 刀 3：多目标部署探针的卡忙出口带 gpus_busy_at_handoff metrics
    （忙卡点名＋per-node verdict＋目标名）——_spawn_outcome_of 只认
    metrics，此前 busy 形态落普通失败重派三连撞熔断，机器层的
    SPAWN_BUSY_REFUSED→BLOCKED（可解除）从不触发。"""
    monkeypatch.setattr(
        "domain_agents.common.model_service.DeploymentManager", _BusyProbeManager
    )
    launch = _FakeLaunch()
    monkeypatch.setattr(domain_exec, "_launch", launch)
    deps, run_dir = _deps(tmp_path)
    _recipe_with_multi_target_deployment(run_dir)
    brief = build_domain_brief(_sources(run_dir))
    params = _spawn_params(brief)

    result = domain_exec.spawn(_ctx("t1", "domain.spawn", params, run_dir), deps)
    assert result.status == "failed"
    assert result.error_class == "gpus_busy_at_handoff"
    assert result.metrics["gpus_busy_at_handoff"] == [4]
    assert result.metrics["target"] == "prefill"
    assert result.metrics["hbm_verdict"]["4"] is True
    assert launch.calls == []

    # 分型面：机器层据此走 busy→BLOCKED（可解除），不再走熔断
    from tuner.phases.domain_machine import _spawn_outcome_of

    row = {
        "kind": "domain.spawn",
        "state": "failed",
        "params": {},
        "metrics": dict(result.metrics),
    }
    assert _spawn_outcome_of(row) == "busy"
