"""SB2-5 不受信纪律契约测试——GEAK 黑盒三重防线钉死（开发计划行 318·风险 16）。

**防线一「零内部工具面」**（黑盒硬边界——内部接口不可达）：

* env 注入差集封闭：``spawn_env_table`` 只注入文档五键、底表整表保留
  ——脊柱内部接口不经环境面渗入域会话；
* argv＝注册件原样：真 spawn 的调起面与 :func:`resolve_invocation` 输出
  一字不差——脊柱不夹带任何内部旗标；
* brief 键面无内部接口名：真装配件递归键扫（mcp/tool/intent/emit/token/
  secret/credential 族键一律缺席）——handoff 不携带内部面的名与形。

**防线二「Exploration-only 缺省＋词表门」**（晋升/归档须显式契约变更）：

* result 顶层词表拒控制面与审批面键（control/state_summary/requests 已出
  v1——五裁①；approved/adopted/promotion/archival 连同「自带 measurements」
  一律拒——测量主权在脊柱）；
* 提案词表拒自晋升键（approved/adopted/outcome）与自测读数键
  （measured_delta_pct——proposal 只有 expected_effect 声明位）；
* 注册件条目词表封闭且**无任何能表达授权的键**——授权不是配置面，
  是 schema 变更（显式契约面）。

**防线三「测量只在脊柱」**（claims 永不进门）：

* 判卷入参无 claims 通道（``adjudicate_proposal`` 签名即边界）；
* MEASURE 判定行两腿对照：同实测、不同 claim——verdict 逐字段相等，
  claim 只进记列（诊断面）；
* 冻结计数只读脊柱量具目录（``round-N/<tag>/e2e``）——插件工作区里的
  「测量件」永不入账（双向对照：脊柱侧一支即计、插件侧摆满也不计）。

钉的是「真装配件」而非合成夹具：brief/result/proposal 全取自参考插件
（SB2-4）的真实产出，env/argv 全走真 spawn 面——纪律若只对合成件成立，
对真件就是空的。夹具复用 wiring／参考插件／发车收账三家同一份（分叉会漂）。
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.domains.brief import build_domain_brief
from msagent.tuner_orchestrator.domains.registry import BUILTIN_AGENTS
from msagent.tuner_orchestrator.domains.result import validate_domain_proposal
from msagent.tuner_orchestrator.domains.verify import verify_domain_result
from msagent.tuner_orchestrator.executors import domain as domain_exec
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.phases import domain_machine as dm
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.tasks.model import RunnerContext

from test_domain_reference_plugin import (
    RESOLVED_BOTH_AXES,
    _load,
    _run_stub,
    _sources,
    _workspace,
)
from test_domain_spawn_collect import _FakeLaunch
from test_domain_wiring import (
    _planning_context,
    _read_state,
    _spawn_ready,
    _state,
    coordinator_for,
    seed_run,
)

# 最小注册件（spawn／冻结两用——形态与 wiring 家族一致，只换名以便识别）
PLUGINS_PROBE = {
    "serving": {
        "entry": "discipline-probe",
        "invocation": ["probe-runner", "--brief", "{brief}", "--mode", "serve"],
    }
}

# 内部接口族键形（防线一 brief 键扫用——脊柱内部面不得经 handoff 递入）。
# 收窄点照录：裸子串会咬两个合法域词——``bench_protocol.tool``（量具名
# aisbench，非 agent 工具面）与 ``--max-num-batched-tokens``（LLM token，
# 非凭证 token）。故 deny 的是**形**：MCP 面、agent 工具面（tool_call/
# tools/toolset——不含 bench 的 tool）、intent/emit 通道、凭证族
# （secret/credential/password/api_key、auth/access/session/api 前缀的
# token、裸 auth 键）。
_DENY_KEY_RE = re.compile(
    r"(?i)"
    r"mcp"
    r"|tools(?![a-z])"
    r"|toolset"
    r"|tool_(?:call|use|def|list|choice|face)"
    r"|intent"
    r"|emit_"
    r"|secret"
    r"|credential"
    r"|password"
    r"|api_?key"
    r"|(?:auth|access|session|api)[_-]token"
    r"|\bauth\b"
)
# 授权族键形（防线二注册件词表扫用——v1 词表内不得有任何能表达授权的键）
_AUTHORITY_KEY_RE = re.compile(
    r"(?i)auth|permission|approv|grant|promot|archiv|tool|mcp|credential|secret"
)


def _walk_keys(node: object) -> list[str]:
    """递归收集 JSON 形结构的全部键名（dict 键＋list 穿透；值面不扫——
    值归装配单源管，键面才是契约词表）。"""
    keys: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            keys.append(str(key))
            keys.extend(_walk_keys(value))
    elif isinstance(node, list):
        for item in node:
            keys.extend(_walk_keys(item))
    return keys


# ------------------------------------------------- 防线一：零内部工具面


def test_spawn_env_injection_is_a_closed_documented_set() -> None:
    """env 侧：注入差集恰为文档五键＋父子同码面的 PYTHONPATH——差集之外零
    渗入，底表整表保留。"""
    base = {"PATH": "/usr/bin", "HOME": "/root", "LD_LIBRARY_PATH": "/opt/cann"}
    table = domain_exec.spawn_env_table(
        self_stop_s=3600,
        reap_mark="reap-c0r1",
        component="domain",
        cards=[4, 5],
        base=base,
    )
    injected = {key for key in table if key not in base}
    assert injected == {
        "NPU_VISIBLE_DEVICES",
        "ASCEND_RT_VISIBLE_DEVICES",
        "TUNER_DOMAIN_E2E_TIMEOUT_S",
        "TUNER_DOMAIN_REAP_MARK",
        "TUNER_COMPONENT",
        "PYTHONPATH",
    }
    # 底表整表保留（env= 是整体替换）
    for key, value in base.items():
        assert table[key] == value
    assert table["NPU_VISIBLE_DEVICES"] == "4,5"

    # 不租卡、无自停预算时：设备面与超时键均不注入
    bare = domain_exec.spawn_env_table(
        self_stop_s=None, reap_mark="reap-c0r1", component="domain", base=base
    )
    assert "NPU_VISIBLE_DEVICES" not in bare
    assert "ASCEND_RT_VISIBLE_DEVICES" not in bare
    assert "TUNER_DOMAIN_E2E_TIMEOUT_S" not in bare


def test_spawn_pins_the_parent_import_root_so_child_runs_the_same_code() -> None:
    """父子同码面：PYTHONPATH 钉父进程 msagent 包所在根，已有值保序追加、
    重复不叠加。父进程从源码树起（run.py 的 sys.path.insert）时，子进程
    不会掉回 site-packages 的旧安装快照。"""
    import msagent

    root = str(Path(list(msagent.__path__)[0]).resolve().parent)
    table = domain_exec.spawn_env_table(
        self_stop_s=None, reap_mark="r", component="domain", base={"PATH": "/usr/bin"}
    )
    assert table["PYTHONPATH"].split(os.pathsep)[0] == root

    appended = domain_exec.spawn_env_table(
        self_stop_s=None,
        reap_mark="r",
        component="domain",
        base={"PYTHONPATH": "/pre/existing"},
    )
    assert appended["PYTHONPATH"] == os.pathsep.join([root, "/pre/existing"])

    idempotent = domain_exec.spawn_env_table(
        self_stop_s=None, reap_mark="r", component="domain", base={"PYTHONPATH": root}
    )
    assert idempotent["PYTHONPATH"] == root


def test_spawned_child_imports_the_parents_msagent(tmp_path: Path) -> None:
    """真子进程腿（带诱饵对照）：路径上另有一份同名 msagent 时，被 spawn 的
    子进程仍 import 到父进程那一份——钉的根**优先于**既有 PYTHONPATH 项，
    这正是「父＝源码树、子＝site-packages 旧快照」那条漂移的封堵点。
    cwd 刻意设在仓库外，排除「碰巧在仓库根」的假阳性。
    """
    import subprocess
    import sys

    import msagent

    parent_root = Path(list(msagent.__path__)[0]).resolve()

    # 诱饵：另一份同名包，经既有 PYTHONPATH 进路径（模拟旧安装快照）
    decoy_root = tmp_path / "decoy-site-packages"
    (decoy_root / "msagent").mkdir(parents=True)
    (decoy_root / "msagent" / "__init__.py").write_text("", encoding="utf-8")

    probe = "import msagent,os;print(os.path.dirname(msagent.__file__))"
    cwd = str(tmp_path)

    # 负向腿：没有钉根（旧行为）＝诱饵赢
    without_pin = {**os.environ, "PYTHONPATH": str(decoy_root)}
    unpinned = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=cwd,
        env=without_pin,
    )
    assert unpinned.returncode == 0, unpinned.stderr
    assert Path(unpinned.stdout.strip()).resolve() == (decoy_root / "msagent").resolve()

    # 正向腿：spawn 的 env 钉了父进程的根＝父那份赢
    pinned = domain_exec.spawn_env_table(
        self_stop_s=None,
        reap_mark="r",
        component="domain",
        base={**os.environ, "PYTHONPATH": str(decoy_root)},
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=cwd,
        env=pinned,
    )
    assert done.returncode == 0, done.stderr
    assert Path(done.stdout.strip()).resolve() == parent_root


def test_spawn_launches_exactly_the_registered_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argv 侧：真 spawn 的调起面＝登记表模板原样（除占位符替换）——
    脊柱不追加内部旗标、不改序、不注入任何「顺便带上」的面。"""
    run_dir = seed_run(tmp_path, state=_state(), resolved=True)
    _spawn_ready(run_dir)
    coordinator = coordinator_for(run_dir, extra_params={"skip_domains": ()})
    try:
        tasks = handlers.plan_tasks(
            _planning_context(coordinator, phase=pm.DOMAIN_SERVING)
        )
        assert [task.kind for task in tasks] == ["domain.spawn"]

        launch = _FakeLaunch(pid=424242)
        monkeypatch.setattr(domain_exec, "_launch", launch)
        spawn_result = domain_exec.spawn(
            RunnerContext(task=tasks[0], run_dir=run_dir, extra={}),
            ExecutorDeps(run_dir=run_dir),
        )
        assert spawn_result.ok, spawn_result.error
        assert len(launch.calls) == 1
        brief_path = _workspace(run_dir) / domain_exec.BRIEF_FILE_NAME
        # 与 resolve_invocation 同源对账：占位替换外一字不差（黑盒边界）——
        # 模板来自登记表（serving 条目），spawn 侧替换 {python}/{brief}
        from msagent.tuner_orchestrator.domains.registry import builtin_registry

        template = builtin_registry().entry_for("serving").invocation
        assert launch.calls[0]["argv"] == domain_exec.resolve_invocation(
            template,
            brief_path,
            python_executable=sys.executable,
        )
    finally:
        coordinator.close()


def test_brief_keys_carry_no_internal_spine_face(tmp_path: Path) -> None:
    """输入侧：真装配件键面递归扫——内部接口族键名一律缺席（handoff 是
    唯一合法输入通道，内部面不得借道键名递入）。"""
    prior = tmp_path / "prior-round.json"
    prior.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    brief = build_domain_brief(
        _sources(tmp_path, RESOLVED_BOTH_AXES, prior_artifacts=(str(prior),))
    )
    # 对照腿：真件非空壳（装配成形才谈得上「扫了什么」）
    assert brief["domain"] == "serving"
    assert brief["baseline_reference"]["launch"]["argv"]

    leaked = [key for key in _walk_keys(brief) if _DENY_KEY_RE.search(key)]
    assert leaked == [], leaked


# ------------------------------------------------- 防线二：词表门＋缺省 Exploration-only


def test_result_vocabulary_rejects_control_and_approval_faces(
    tmp_path: Path,
) -> None:
    """result 侧：控制面四键（五裁①已出 v1）＋审批/晋升面键＋「自带
    measurements」一律拒收——外部插件缺省 Exploration-only，效果声明
    只有 claimed_summary/iteration_log 两个诊断位。"""
    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES))
    assert _run_stub(tmp_path, brief) == 0
    result = _load(tmp_path, "result.json")
    # 对照腿：参考插件原样交卷＝进场（词表门不是「什么都拒」）
    assert verify_domain_result(brief, result) == []

    poisoned = dict(result)
    poisoned.update(
        control={"action": "promote"},
        next_ideas=["再给我一轮"],
        state_summary="我已收敛",
        requests=[{"kind": "promotion"}],
        approved=True,
        adopted=True,
        promotion="auto",
        archival=True,
        measurements={"throughput_qps": {"delta_pct": 99.0}},
    )
    errors = verify_domain_result(brief, poisoned)
    text = "；".join(f"{e.field}: {e.message}" for e in errors)
    for planted in (
        "control",
        "next_ideas",
        "state_summary",
        "requests",
        "approved",
        "adopted",
        "promotion",
        "archival",
        "measurements",
    ):
        assert planted in text
    assert "词表" in text


def test_proposal_vocabulary_rejects_self_promotion_and_measurement_faces(
    tmp_path: Path,
) -> None:
    """proposal 侧：自晋升键（approved/adopted/outcome）与自测读数键
    （measured_delta_pct）一律拒——提案只有 expected_effect 声明位，
    读数列归脊柱实测。"""
    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES))
    assert _run_stub(tmp_path, brief) == 0
    rel = "proposals/stub-serving-snapshot.json"
    proposal = _load(tmp_path, rel)
    assert validate_domain_proposal(proposal, path=rel) == []  # 对照腿

    poisoned = dict(proposal)
    poisoned.update(
        approved=True,
        adopted=True,
        outcome="keep",
        measured_delta_pct=99.0,
    )
    errors = validate_domain_proposal(poisoned, path=rel)
    text = "；".join(f"{e.field}: {e.message}" for e in errors)
    for planted in ("approved", "adopted", "outcome", "measured_delta_pct"):
        assert planted in text
    assert "词表" in text


def test_builtin_table_grants_nothing() -> None:
    """登记面（代码内置时代）：登记表条目键面没有任何能表达授权的键——
    晋升/归档不是配置面，是 schema 变更（显式契约面）。模板占位符封闭
    （{brief}/{run_root}/{python} 之外不认）；机器绝对路径不得出现在模板里。"""
    from msagent.tuner_orchestrator.domains.registry import (
        _TEMPLATE_PLACEHOLDERS,
        builtin_registry,
    )

    for slot, payload in BUILTIN_AGENTS.items():
        assert not [key for key in payload if _AUTHORITY_KEY_RE.search(key)], slot
        for arg in payload["invocation"]:
            import re as _re

            placeholders = set(_re.findall(r"\{[a-z_]+\}", arg))
            assert placeholders <= _TEMPLATE_PLACEHOLDERS, (slot, arg)
            # 模板不允许机器绝对路径（方案 §3.1：路径差异交给装机环节）
            assert not _re.search(r"(?<!\{)/[A-Za-z]", arg), (slot, arg)

    # 全量装配过开发期断言；登记面恒有 kernel（主流程）与已接入域
    registry = builtin_registry()
    assert registry.entry_for("kernel") is not None
    assert registry.slots_in_order() == ("serving",)


def test_adjudication_has_no_claim_channel_and_verdicts_ignore_claims() -> None:
    """判定面：判卷入参无 claims 通道（签名即边界）；MEASURE 判定行两腿
    对照——同实测、不同 claim，verdict 逐字段相等，claim 只进记列。"""
    # 接口即边界：判卷签名里没有任何 claims 入参（测量只在脊柱）
    params = inspect.signature(dm.adjudicate_proposal).parameters
    assert not any("claim" in name.lower() for name in params), list(params)

    def measure_inputs(claimed: float | None) -> dict[str, object]:
        return {
            "domain_state": dm.DOMAIN_MEASURE,
            "current_proposal_id": "p-x",
            "proposal_kinds": {"p-x": "serving_flags"},
            "golden_required": False,
            "perf_rounds_done": 3,
            "measure_rounds_target": 3,
            "aggregate_present": True,
            "measured_delta_pct": 5.2,
            "noise_band_pct": 0.8,
            "golden_compare_pass": None,
            "regressed_axes": None,
            "claimed_delta_pct": claimed,
        }

    honest = dm.decide_next_domain_state(measure_inputs(None))
    bragging = dm.decide_next_domain_state(measure_inputs(999.0))
    assert honest is not None and bragging is not None
    assert honest.target == dm.DOMAIN_ADJUDICATE
    # 同实测不同 claim：判定逐字段相等（claims 不进门）
    assert bragging.target == honest.target
    assert bragging.reason == honest.reason
    assert bragging.gate_results == honest.gate_results
    row_honest = honest.detail["verdict_row"]
    row_bragging = bragging.detail["verdict_row"]
    assert row_bragging["outcome"] == row_honest["outcome"]
    assert row_bragging["reason"] == row_honest["reason"]
    assert row_bragging["gates"] == row_honest["gates"]
    assert row_honest["claimed_delta_pct"] is None
    assert row_bragging["claimed_delta_pct"] == 999.0  # 如实记列、永不进门


def test_freeze_counts_only_spine_measure_dirs_never_plugin_workspace(
    tmp_path: Path,
) -> None:
    """记账面：冻结计数只读脊柱量具目录（``round-N/<tag>/e2e``）——插件
    工作区里的「测量件」永不入账（双向对照：负腿插件侧摆满不数、正腿
    脊柱侧一支即计——正腿证明负腿不是「计数器坏了」的空转钉）。"""
    run_dir = seed_run(
        tmp_path, plugins=PLUGINS_PROBE, state=_state(), resolved=True
    )
    state_path = dm.domain_state_path(run_dir, 1)
    state = {
        **_read_state(run_dir),
        "domain_state": dm.DOMAIN_MEASURE,
        "proposal_ids": ["p-x"],
        "proposal_cursor": 0,
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")

    # 负腿：插件工作区里摆「测量件」——冻结一律不数（测量主权在脊柱）
    plugin_side = _workspace(run_dir) / "e2e" / "perf" / "r1.json"
    plugin_side.parent.mkdir(parents=True)
    plugin_side.write_text(
        json.dumps({"throughput_qps": 99999.0}), encoding="utf-8"
    )
    # phase 位按契约喂脊柱相位（DOMAIN_SERVING）——判定面读的是 state 文件
    # 里的 domain_state（DOMAIN_MEASURE），phase 只进游标身份键（S4a-8 起
    # 经 pm.outer_of 投影、子态名不在相位词表会 KeyError fail-loud）
    inputs = dm.freeze_domain_inputs(
        run_dir, phase="DOMAIN_SERVING", round_no=1
    )
    assert inputs.get("perf_rounds_done") == 0

    # 正腿：同一支计数器认脊柱侧目录
    spine_side = Path(run_dir) / "round-1" / "p-x" / "e2e" / "perf" / "r1.json"
    spine_side.parent.mkdir(parents=True)
    spine_side.write_text("{}", encoding="utf-8")
    refrozen = dm.freeze_domain_inputs(
        run_dir, phase="DOMAIN_SERVING", round_no=1
    )
    assert refrozen["perf_rounds_done"] == 1
