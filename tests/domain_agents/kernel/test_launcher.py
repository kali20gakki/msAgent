"""T9：外层编排契约冒烟——Mock SDK 驱动状态机全闭环（设计文档 §10.1）。

FakeSDK 模拟 Agent 用 status/check/next 走完 setup→plan→implement(defer)
→plan→implement(ready_for_verify)→verify(keep)→deliver，断言：
kernel_result.json 过 verify_domain_result、state.json 监控投影、
round_budget.verify_usage 独立验账一致、未达终态报 --resume 重入。
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from domain_agents.kernel.contracts import ContractError, read_json
from domain_agents.kernel.launcher import invoke_kernel
from domain_agents.kernel.round_budget import verify_usage
from tuner.domains.verify import verify_domain_result

from fixture_support import create_fixture
from test_state_machine import (ISOLATED, SRC_A, SRC_B, A_V1, A_V2, B_V1, B_V2,
                                cli, do_implement, do_plan, do_verify, ev, fill,
                                meta_of, snap_manifest)


def make_launcher_ws(tmp_path, *, assigned=5):
    brief_path, _ = create_fixture(tmp_path)
    ws = tmp_path / "domains/kernel/c0-r1"
    isolated = ws / ISOLATED
    (isolated / "vllm_ascend/ops").mkdir(parents=True)
    (isolated / SRC_A).write_text(A_V1)
    (isolated / SRC_B).write_text(B_V1)
    (ws / "evidence").mkdir(parents=True, exist_ok=True)
    brief = json.loads(brief_path.read_text())
    brief["schema_version"] = "1.5"  # round_budget 授权要求 1.5
    brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [0]}],
                               "service_ports": {"localhost": [8000]},
                               "ownership": "leased", "release_terms": "stop services",
                               "self_test": "none"}  # deliver 校验器要求租借凭证在场
    brief["process"]["workspace_dir"] = str(ws)  # 生产为绝对路径；夹具对齐
    brief["process"]["evidence_dir"] = str(ws / "evidence")
    brief["process"]["round_budget"] = {"plan_id": "p", "plan_sha256": "s",
                                        "allocation_id": "a1", "unit": "kernel_operator_e2e/v1",
                                        "assigned_rounds": assigned, "attempt_limit": 3}
    brief_path.write_text(json.dumps(brief))
    return ws, brief_path, brief


def _setup_sections(ws):
    return {"thinking": {"objective_understanding": "吞吐最大化，延迟 SLO 不破",
                         "environment_assessment": "单机夹具，容器版本已核对",
                         "baseline_strategy_rationale": "无 PRELUDE 基线，重新实测 3 样本"},
            "results": {"brief_verified": True, "isolated_source_root": ISOLATED,
                        "tracked_source_package": "vllm_ascend", "original_fingerprint": "",
                        "baseline_source_mode": "measured_fresh",
                        "baseline_metrics": {"throughput_qps_median": 218.5,
                                             "throughput_samples": [217.9, 218.5, 219.1],
                                             "ttft_ms_median": 42.3, "tpot_ms_median": 18.7,
                                             "noise_band_pct": 2.0},
                        "evidence_refs": [ev(ws, "evidence/setup/env.log"),
                                          ev(ws, "evidence/setup/baseline.json")]},
            "decision": {"next_state": "plan", "handoff_notes": "首轮关注通信占比"}}


def _kernel_result(brief, *, completed, assigned):
    identity = brief["identity"]
    return {"schema_version": "1.4", "brief_id": brief["brief_id"], "status": "completed",
            "status_detail": "2 轮累积 +6.18%，已整网验收",
            "identity_echo": {"model_name": identity["model"]["name"],
                              "framework_name": identity["framework"]["name"],
                              "framework_version": identity["framework"]["versions"]["vllm_ascend"],
                              "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                                        for n in identity["hardware"]["nodes"]]},
            "proposals": ["proposals/final_snapshot.json"], "iteration_log": None,
            "private_state": None,
            "claimed_summary": {"best_proposal_id": "p1", "claimed_e2e_delta_pct": 6.18,
                                "claimed_vs": "baseline"},
            "provenance": {"agent": {"name": "kernel", "version": "0.1", "runtime": "test"},
                           "timing": {"started": "2026-12-12T00:00:00Z",
                                      "ended": "2026-12-12T00:10:00Z",
                                      "wall_clock_s": 600, "turns_used": 7},
                           "budget_exhausted": False},
            "round_usage": {"allocation_id": "a1", "assigned_rounds": assigned,
                            "completed_rounds": completed,
                            "quota_status": "fulfilled" if completed == assigned else "unfulfilled",
                            "shortfall_reason": None if completed == assigned else "candidates_exhausted",
                            "state_ref": "states/"}}


def _drive_full(capsys, ws, brief_path, brief, *, assigned=5, result_mutator=None, proposal_mutator=None):
    """模拟 Agent：setup(launcher 已 init draft) → 两轮迭代 → 末轮强制 E2E → deliver。"""
    fill(ws, "setup.json", **_setup_sections(ws))
    code, out = cli(capsys, ws, "next", "--to", "plan", brief=brief_path)
    assert code == 0, out
    do_plan(capsys, ws, brief_path, "r01_plan.json", opp_id="op1", target=SRC_A)
    do_implement(capsys, ws, brief_path, "r01_implement.json", opp_id="op1",
                 outcome="local_accepted_defer_e2e", changes={SRC_A: A_V2}, next_state="plan")
    do_plan(capsys, ws, brief_path, "r02_plan.json", opp_id="op2", target=SRC_B,
            profiling="reused_previous_profile")
    do_implement(capsys, ws, brief_path, "r02_implement.json", opp_id="op2",
                 outcome="ready_for_verify", changes={SRC_B: B_V2}, next_state="verify")
    do_verify(capsys, ws, brief_path, "r02_verify.json", outcome="keep",
              covered=[1, 2], opp_ids=("op1", "op2"))
    # deliver（与 do_deliver 同构，identity/brief_id 取夹具真值）
    meta = meta_of(ws, "deliver.json")
    _, out = cli(capsys, ws, "status", brief=brief_path)
    completed = out["ledger"]["completed_rounds"]
    manifest = snap_manifest(ws, "verified_best")
    ev(ws, "evidence/deliver/cleanup.log")
    ev(ws, "evidence/final_report.md")
    changed = [SRC_A, SRC_B]
    proposal = {"id": "p1", "priority": 1, "title": "最终源码快照", "kind": "config_snapshot",
                "change": {"serving_flags": {}, "env": {},
                           "files": [{"path": rel, "sha256": manifest[rel]} for rel in changed]},
                "rationale": "整网验收通过的累积改动",
                "evidence_refs": ["evidence/final_report.md"],
                "expected_effect": {"metric": "throughput_qps", "delta_pct": 6.18,
                                    "confidence": "high", "conditions": ""},
                "internal_validation": {"self_tested": True, "protocol": "AISBench 3 轮",
                                        "observed": "+6.18%"},
                "reversible": True, "artifacts": ["final_report.md"]}  # artifacts 相对 evidence/
    if proposal_mutator:
        proposal_mutator(proposal)
    ev(ws, "proposals/final_snapshot.json", json.dumps(proposal))
    result = _kernel_result(brief, completed=completed, assigned=assigned)
    if result_mutator is not None:
        result_mutator(result)
    ev(ws, "kernel_result.json", json.dumps(result))
    fill(ws, "deliver.json",
         thinking={"executive_summary": "2 轮累积 +6.18%，已整网验收",
                   "remaining_opportunities_for_other_domains": "量化空间未探索",
                   "limitations_and_disclosures": ["仅单并发档实测"]},
         results={"cleanup": {"services_released": True, "background_processes_stopped": True,
                              "evidence_ref": "evidence/deliver/cleanup.log"},
                  "final_fingerprint": meta["verified_best_fingerprint"],
                  "final_e2e_verify_ref": "states/r02_verify.json",
                  "has_retained_changes": True, "delivered_files": changed,
                  "kernel_result_ref": "kernel_result.json",
                  "proposal_ref": "proposals/final_snapshot.json",
                  "final_report_ref": "evidence/final_report.md",
                  "final_e2e_delta_vs_original_pct": 6.18},
         decision={"domain_status": "completed", "stop_reason": "candidates_exhausted"})
    code, out = cli(capsys, ws, "next", "--to", "deliver", brief=brief_path)
    assert code == 0, out
    return completed


class FakeSDK:
    """Mock AgentSDK：run_role 内以状态机 CLI 模拟 Agent 全程。"""

    def __init__(self, capsys, ws, brief_path, brief, *, drive=None, turns=7):
        self.drive = drive
        self.prompts = []
        self.max_turns = []
        self._args = (capsys, ws, brief_path, brief)
        self.turns = turns

    async def run_role(self, role, **kwargs):
        assert role == "kernel"
        self.prompts.append(kwargs["prompt"])
        self.max_turns.append(kwargs.get("max_turns"))
        if self.drive is not None:
            self.drive(*self._args)
        return SimpleNamespace(status="completed", error=None, data=None,
                               usage={"num_turns": self.turns}, invocation_id="inv-t9")

    async def aclose(self):
        raise AssertionError("外部注入的 SDK 不应由 launcher 关闭")


async def _approve(context, result, check):
    return {"verdict": "approve", "findings": []}


async def _noop_cleanup(context):
    return None


@pytest.mark.parametrize("cleanup_error", [None, "AISBench deployment has no service record or verified cleanup"])
def test_t9_full_loop_outer_contracts(tmp_path, capsys, monkeypatch, cleanup_error):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    events = []

    # runtime_install 的真机 RPC 面不在本冒烟范围；桩住并断言交付后置钩子被调用
    def install_stub(context, result, *, completion=None):
        events.append("install")
        return completion

    async def cleanup(context):
        events.append("cleanup")
        if cleanup_error:
            from domain_agents.common.model_service.aisbench_cleanup import AISBenchCleanupError
            raise AISBenchCleanupError(cleanup_error)

    async def approve(context, result, check):
        events.append("review")
        return {"verdict": "approve", "findings": []}

    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best", install_stub)
    sdk = FakeSDK(capsys, ws, brief_path, brief, drive=lambda *a: _drive_full(*a))
    result = asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                       config_path=None, run_dir=tmp_path, cleanup=cleanup,
                                       sdk=sdk, review=approve))
    assert result.status == "completed"
    assert "状态机 Resume Digest" in sdk.prompts[0]
    assert "Kernel 有效配置" in sdk.prompts[0]
    effective = read_json(ws / "evidence/workflow/effective-kernel-config.json")
    assert effective["options"]["no_gain_pct"] == 0
    assert sdk.max_turns == [10]
    # 交付纪律：agent → cleanup → 独立 review → install_best（顺序钉死）
    assert events == ["cleanup", "review", "install"]

    # ① kernel_result.json（result_path）通过外层 tuner 正式验收
    delivered = read_json(ws / "result.json")
    assert delivered["status"] == "completed"
    assert verify_domain_result(brief, delivered) == []

    # ② round_budget.verify_usage 独立验账与申报一致（外层 registry 同签名）
    assert verify_usage(brief, tmp_path, delivered["round_usage"]) == delivered["round_usage"]

    # ③ state.json 监控投影：delivery 收口 + 生命周期 completed
    projection = read_json(ws / "state.json")
    assert projection["current_stage"] == "delivery"
    assert projection["finalization"]["cleanup"] == ("failed" if cleanup_error else "completed")
    assert projection["execution_status"] == "completed"
    assert projection["domain_status"] == "completed"
    assert projection["stages"][-1]["status"] == "completed"

    # ④ 状态链终态与宿主回执
    deliver = read_json(ws / "states/deliver.json")
    assert deliver["meta"]["status"] == "committed"
    receipt = read_json(ws / "evidence/invocation_receipt.json")
    assert receipt["domain_status"] == "completed"
    launcher_receipt = read_json(ws / "evidence/workflow/launcher-delivery.json")
    assert launcher_receipt["framework_accepted"] is True
    assert launcher_receipt["sdk_status"] == "completed"
    assert launcher_receipt["domain_status"] == "completed"


def test_t9_identity_mismatch_warns_but_still_installs(tmp_path, capsys, monkeypatch):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    events = []

    def install_stub(context, result, *, completion=None):
        events.append("install")
        return {"state": "installed"}

    async def cleanup(context):
        events.append("cleanup")

    async def approve(context, result, check):
        assert any("identity_echo differs" in w for w in check["warnings"])
        events.append("review")
        return {"verdict": "approve", "findings": []}

    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best", install_stub)

    def mutate(result):
        result["identity_echo"]["framework_version"] = "wrong-version"

    sdk = FakeSDK(capsys, ws, brief_path, brief,
                  drive=lambda *a: _drive_full(*a, result_mutator=mutate))
    result = asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                       config_path=None, run_dir=tmp_path, cleanup=cleanup,
                                       sdk=sdk, review=approve))
    assert result.status == "completed"
    assert events == ["cleanup", "review", "install"]
    receipt = read_json(ws / "evidence/workflow/launcher-delivery.json")
    assert receipt["framework_accepted"] is True
    assert any("identity_echo differs" in w for w in receipt["contract_warnings"])


def test_deliver_hash_drift_reaches_install_and_host_collection(tmp_path, capsys, monkeypatch, caplog):
    import hashlib
    import shutil
    import subprocess
    import sys

    from domain_agents.kernel import runtime_install
    from domain_agents.kernel.contracts import atomic_json
    from domain_agents.kernel.kernel_agent_entry import spine_review
    from tuner.executors import domain
    from tuner.executors.base import ExecutorDeps

    ws, brief_path, brief = make_launcher_ws(tmp_path)
    # Run the real worker against a private, disposable vllm_ascend package.
    node = tmp_path / "node"
    shutil.copytree(ws / ISOLATED, node)
    (node / "vllm_ascend/__init__.py").write_text("")
    actions = []

    def rpc(context, target, request):
        actions.append(request["action"])
        response = subprocess.run([sys.executable, "-B", "-S", "-c", runtime_install.WORKER],
                                  input=json.dumps(request), text=True, cwd=node,
                                  capture_output=True, check=True)
        return json.loads(response.stdout)

    monkeypatch.setattr(runtime_install, "_plan", lambda _: [{"id": "model", "workspace": str(node)}])
    monkeypatch.setattr(runtime_install, "_rpc", rpc)

    def mutate(proposal):
        (ws / ISOLATED / SRC_A).write_text("VALUE = 3\n")
        a, b = proposal["change"]["files"]
        a.update(content="VALUE = 3\n", sha256="bad")
        b.pop("sha256")
        b["content"] = B_V2

    async def cleanup(context):
        pass

    async def approve(context, result, check):
        assert check["contract_validated"] and any("sha256 mismatch" in w for w in check["warnings"])
        return await spine_review(context.brief, result)

    sdk = FakeSDK(capsys, ws, brief_path, brief,
                  drive=lambda *a: _drive_full(*a, proposal_mutator=mutate))
    asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path, config_path=None, run_dir=tmp_path,
                              cleanup=cleanup, sdk=sdk, review=approve))
    assert (node / SRC_A).read_bytes() == b"VALUE = 3\n" and (node / SRC_B).read_text() == B_V2
    assert "verified_best" in caplog.text
    path = ws / "evidence/workflow/runtime-install.json"
    receipt = read_json(path)
    assert receipt["nodes"]["model"]["files"][SRC_A] == hashlib.sha256(b"VALUE = 3\n").hexdigest()
    receipt.pop("proposal_sha256")
    atomic_json(path, receipt)
    collected = domain._collect_result(brief, ws / "result.json", pid=42, record={}, reaped=[],
                                       deps=ExecutorDeps(run_dir=tmp_path, scripts=None))
    assert collected.ok and collected.metrics["status"] == "completed"
    assert collected.metrics["proposals"] == 1 and not collected.metrics["proposals_rejected"]
    assert any("sha256" in warning for warning in collected.metrics["warnings"])
    assert actions == ["capture", "prepare", "install", "capture"]


def test_kernel_brief_version_drift_does_not_block_context(tmp_path):
    from domain_agents.kernel.context import KernelContext
    from domain_agents.kernel.artifacts import identity_echo

    ws, path, brief = make_launcher_ws(tmp_path)
    brief["identity"]["framework"]["versions"].pop("vllm_ascend")
    path.write_text(json.dumps(brief), encoding="utf-8")
    context = KernelContext.load(path, tmp_path)
    assert identity_echo(context)["framework_version"] == "unknown"
    assert any("versions" in warning for warning in context.warnings)

    # A version warning must not hide a real routing error later in the brief.
    brief["identity"]["hardware"]["nodes"] = []
    path.write_text(json.dumps(brief), encoding="utf-8")
    with pytest.raises(ValueError, match="hardware.nodes"):
        KernelContext.load(path, tmp_path)


@pytest.mark.parametrize("refs", ["proposals/final_snapshot.json",
                                   ["proposals/final_snapshot.json", "./proposals/final_snapshot.json"]])
def test_real_review_preserves_raw_delivery_and_reaches_install(tmp_path, monkeypatch, refs):
    from domain_agents.kernel.context import KernelContext, digest
    from domain_agents.kernel.kernel_agent_entry import spine_review
    from domain_agents.kernel.launcher import _finish_delivery

    ws, path, brief = make_launcher_ws(tmp_path)
    context = KernelContext.load(path, tmp_path)
    proposal = {"kind": "config_snapshot", "change": {"files": [], "env": {},
                "serving_flags": {"max-num-seqs": "64"}}, "artifacts": ["missing.log"]}
    ev(ws, "proposals/final_snapshot.json", json.dumps(proposal))
    result = _kernel_result(brief, completed=5, assigned=5)
    result.update(proposals=refs, round_usage={"unexpected": 1},
                  elapsed_s=1.5, claimed_summary=["unstructured"])
    result["identity_echo"]["framework_version"] = "unknown"
    expected_digest = digest(result)
    calls = []

    async def review(context, result, check):
        return await spine_review(context.brief, result)

    def install(context, raw, *, completion):
        assert digest(raw) == expected_digest == completion["result_sha256"]
        calls.append("install")
        return {"state": "installed"}

    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best", install)
    asyncio.run(_finish_delivery(context, result, 5, "completed", review))
    assert calls == ["install"]
    receipt = read_json(context.evidence / "workflow/launcher-delivery.json")
    assert receipt["runtime_install"] == "installed"
    assert receipt["contract_warnings"] and digest(read_json(context.result_path)) == expected_digest
    async def unexpected_review(*args):
        pytest.fail("a failed delivery must never enter install review")

    for status in ("failed", "FAILED: timeout", "unsuccessful", "stopped", "timed out", "执行失败：编译错误"):
        result["status"] = status
        asyncio.run(_finish_delivery(context, result, 5, "completed", unexpected_review))
        assert calls == ["install"]
        assert read_json(context.result_path)["status"] == status
        receipt = read_json(context.evidence / "workflow/launcher-delivery.json")
        assert receipt["domain_status"] == "failed"
        assert receipt["runtime_install"] == "not_required"


def test_t9_field_validation_warnings_do_not_block_install(tmp_path):
    from domain_agents.kernel.artifacts import inspect_output
    from domain_agents.kernel.context import KernelContext

    ws, brief_path, brief = make_launcher_ws(tmp_path)
    context = KernelContext.load(brief_path, tmp_path)
    proposal = {
        "id": "p1", "priority": 1, "title": "最终源码快照", "kind": "config_snapshot",
        "change": {"serving_flags": {"max-num-seqs": "64"}, "env": {}, "files": []},
        "rationale": "整网验收通过的累积改动", "evidence_refs": [],
        "expected_effect": {"metric": "throughput_qps", "delta_pct": 1.0,
                            "confidence": "high", "conditions": ""},
        "internal_validation": {"self_tested": False, "protocol": None, "observed": None},
        "reversible": True, "artifacts": [],
    }
    ev(ws, "proposals/final_snapshot.json", json.dumps(proposal))
    result = _kernel_result(brief, completed=5, assigned=5)
    del result["provenance"]
    result["brief_id"] = "wrong-brief"
    result["identity_echo"]["framework_name"] = "other-framework"
    result["claimed_summary"]["best_proposal_id"] = "missing-proposal"
    check = inspect_output(context, result)
    assert check["contract_validated"] is True
    assert any("result field validation failed" in w for w in check["warnings"])
    assert any("brief_id differs" in w for w in check["warnings"])
    assert any("identity_echo differs" in w for w in check["warnings"])
    assert any("best_proposal_id" in w for w in check["warnings"])


def test_stale_extra_ref_cannot_hide_unique_declared_kernel_winner(tmp_path):
    from domain_agents.kernel.artifacts import inspect_output
    from domain_agents.kernel.context import KernelContext

    ws, path, brief = make_launcher_ws(tmp_path)
    context = KernelContext.load(path, tmp_path)
    result = _kernel_result(brief, completed=5, assigned=5)
    result["proposals"].insert(0, "proposals/stale.json")
    proposal = {"id": "p1", "kind": "config_snapshot",
                "change": {"files": None, "serving_flags": {"max-num-seqs": 64}}}
    ev(ws, "proposals/final_snapshot.json", json.dumps(proposal))
    assert inspect_output(context, result)["contract_validated"]
    result["claimed_summary"]["best_proposal_id"] = "unidentified"
    assert not inspect_output(context, result)["contract_validated"]
    ev(ws, "proposals/stale.json", json.dumps(proposal))
    result["claimed_summary"]["best_proposal_id"] = "p1"
    assert not inspect_output(context, result)["contract_validated"]


def test_t9_unusable_proposal_still_blocks_delivery(tmp_path):
    from domain_agents.kernel.artifacts import inspect_output
    from domain_agents.kernel.context import KernelContext

    ws, brief_path, brief = make_launcher_ws(tmp_path)
    context = KernelContext.load(brief_path, tmp_path)
    result = _kernel_result(brief, completed=5, assigned=5)
    check = inspect_output(context, result)
    assert check["contract_validated"] is False
    assert any("readable proposal" in e for e in check["errors"])


def test_delivery_committed_requires_launcher_receipt(tmp_path):
    from domain_agents.kernel import lifecycle
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.contracts import atomic_json

    evidence = tmp_path / "evidence"
    result_path = tmp_path / "result.json"
    context = SimpleNamespace(
        brief={"brief_id": "brief"},
        workspace=tmp_path,
        evidence=evidence,
        result_path=result_path,
    )
    result = {"status": "completed"}
    atomic_json(result_path, result)
    atomic_json(evidence / "invocation_receipt.json", {"state": "deliver"})
    assert lifecycle._delivery_committed(context, "attempt") is False
    atomic_json(evidence / lifecycle.DELIVERY_RECEIPT, {
        "brief_sha256": digest(context.brief),
        "result_sha256": digest(result),
        "attempt_id": "attempt",
        "sdk_status": "completed",
        "framework_accepted": True,
    })
    assert lifecycle._delivery_committed(context, "attempt") is True
    assert lifecycle._delivery_committed(context, "other") is False
    atomic_json(result_path, {"status": "changed"})
    assert lifecycle._delivery_committed(context, "attempt") is False
    receipt = read_json(evidence / lifecycle.DELIVERY_RECEIPT)
    atomic_json(result_path, result)
    atomic_json(evidence / lifecycle.DELIVERY_RECEIPT, {**receipt, "runtime_install": "installed",
                                                       "brief_sha256": "stale", "result_sha256": "stale"})
    assert lifecycle._delivery_committed(context, "attempt") is True
    assert lifecycle._delivery_committed(context, "other") is False


def test_resolve_artifact_rejects_evidence_prefix(tmp_path):
    from domain_agents.kernel.artifacts import resolve_artifact

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    artifact = evidence / "final_report.md"
    artifact.write_text("report", encoding="utf-8")
    assert resolve_artifact(evidence, "final_report.md") == artifact
    with pytest.raises(ContractError, match="relative to evidence/"):
        resolve_artifact(evidence, "evidence/final_report.md")


def test_t9_non_terminal_exit_asks_resume(tmp_path, capsys):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    sdk = FakeSDK(capsys, ws, brief_path, brief)  # Agent 什么都没做
    with pytest.raises(ContractError, match="--resume"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                  sdk=sdk, review=_approve))
    assert not (ws / "result.json").exists()


def test_t9_review_rejection_blocks_delivery(tmp_path, capsys):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    sdk = FakeSDK(capsys, ws, brief_path, brief, drive=lambda *a: _drive_full(*a))

    async def reject(context, result, check):
        return {"verdict": "reject", "findings": ["proposal 与实测不符"]}

    with pytest.raises(ContractError, match="independent review"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                  sdk=sdk, review=reject))


def test_t9_leased_invocation_requires_cleanup(tmp_path, capsys):
    ws, brief_path, brief = make_launcher_ws(tmp_path)  # 夹具自带 resource_grant
    sdk = FakeSDK(capsys, ws, brief_path, brief)
    with pytest.raises(ContractError, match="cleanup"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, sdk=sdk))
    assert sdk.prompts == []  # 闸门前置，SDK 未被拉起


def test_t9_effective_kernel_config_reaches_prompt_and_evidence(tmp_path, capsys):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    brief["process"].pop("round_budget", None)  # 无全局配额时才允许 kernel 内部轮次/无增益旋钮
    brief_path.write_text(json.dumps(brief))
    (tmp_path / "inputs/resolved.json").write_text(json.dumps({
        "fixture": True,
        "kernel": {"max_rounds": 3, "no_gain_rounds": 2, "no_gain_pct": 0.5,
                   "cann_auto_clone": True, "goal_throughput_pct": 50},
    }), encoding="utf-8")
    sdk = FakeSDK(capsys, ws, brief_path, brief)
    with pytest.raises(ContractError, match="--resume"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                  sdk=sdk, review=_approve))
    config = read_json(ws / "evidence/workflow/effective-kernel-config.json")
    assert config["options"]["max_rounds"] == 3
    assert config["options"]["no_gain_rounds"] == 2
    assert config["options"]["no_gain_pct"] == 0.5
    assert "goal_throughput_pct" not in config["options"]
    assert '"max_rounds": 3' in sdk.prompts[0]


@pytest.mark.parametrize("turns", [None, "7", 11])
def test_sdk_usage_drift_does_not_suppress_install(tmp_path, capsys, monkeypatch, turns):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    calls = []
    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best",
                        lambda *args, **kwargs: calls.append("install"))
    sdk = FakeSDK(capsys, ws, brief_path, brief, drive=lambda *a: _drive_full(*a), turns=turns)
    asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path, config_path=None,
                              run_dir=tmp_path, cleanup=_noop_cleanup, sdk=sdk, review=_approve))
    assert calls == ["install"]
    assert "warning" in capsys.readouterr().err


def test_t9_turn_budget_is_cumulative_across_resume(tmp_path, capsys, monkeypatch):
    ws, brief_path, brief = make_launcher_ws(tmp_path)
    from domain_agents.kernel.turn_usage import read_turns

    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best",
                        lambda context, result, *, completion=None: completion)
    first = FakeSDK(capsys, ws, brief_path, brief, turns=6)
    with pytest.raises(ContractError, match="--resume"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                  sdk=first, review=_approve))
    assert first.max_turns == [10]
    assert read_turns(ws) == 6

    second = FakeSDK(capsys, ws, brief_path, brief, drive=lambda *a: _drive_full(*a), turns=4)
    result = asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                       config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                       sdk=second, review=_approve, resume=True))
    assert result.status == "completed"
    assert second.max_turns == [4]
    assert read_turns(ws) == 10

    third = FakeSDK(capsys, ws, brief_path, brief, turns=1)
    with pytest.raises(ContractError, match="turn budget exhausted"):
        asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                  config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                  sdk=third, review=_approve, resume=True))
    assert third.prompts == []


def test_t9_max_turns_fallback_writes_negative_result(tmp_path, capsys):
    ws, brief_path, brief = make_launcher_ws(tmp_path)

    class TruncatedSDK(FakeSDK):
        async def run_role(self, role, **kwargs):
            return SimpleNamespace(status="failed", data=None, invocation_id="inv-t9b",
                                   error={"code": "error_max_turns", "message": "cap"},
                                   usage={"num_turns": 10, "total_tokens": 0})

    result = asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                       config_path=None, run_dir=tmp_path, cleanup=_noop_cleanup,
                                       sdk=TruncatedSDK(capsys, ws, brief_path, brief)))
    assert result.status == "failed"
    delivered = read_json(ws / "result.json")
    assert delivered["status"] == "failed"
    assert delivered["round_usage"]["completed_rounds"] == 0
    assert verify_usage(brief, tmp_path, delivered["round_usage"]) == delivered["round_usage"]


@pytest.mark.parametrize("interruption", ["sdk", "ledger", "review", "install"])
def test_resume_terminal_delivery_finishes_missing_launcher_steps(tmp_path, capsys, monkeypatch, interruption):
    from domain_agents.kernel.context import KernelContext
    from domain_agents.kernel.lifecycle import DELIVERY_RECEIPT, REPORT_NAME, run_attempt, _delivery_committed, _validate_attempt
    from domain_agents.kernel.launcher import FINALIZATION_CHECKPOINT
    from domain_agents.kernel.turn_usage import read_turns, record_turns

    ws, brief_path, brief = make_launcher_ws(tmp_path)
    context = KernelContext.load(brief_path, tmp_path)
    events = []
    interrupted = True

    def drive(*args):
        _drive_full(*args)
        if interruption == "sdk" and interrupted:
            raise RuntimeError("interrupted after state deliver")

    async def review(context, result, check):
        events.append("review")
        if interruption == "review" and interrupted:
            raise RuntimeError("interrupted before review completion")
        return {"verdict": "approve"}

    def install(context, result, *, completion=None):
        events.append("install")
        if interruption == "install" and interrupted:
            raise RuntimeError("interrupted before install completion")
        return {"state": "installed"}

    async def cleanup(context):
        events.append("cleanup")
        if not interrupted:
            raise RuntimeError("INVALID_INPUT: unmanifested runtime content")

    def persist_turns(workspace, total):
        if interruption == "ledger" and interrupted:
            raise RuntimeError("interrupted after finalization checkpoint")
        record_turns(workspace, total)

    monkeypatch.setattr("domain_agents.kernel.launcher.record_turns", persist_turns)
    monkeypatch.setattr("domain_agents.kernel.runtime_install.install_best", install)
    first = FakeSDK(capsys, ws, brief_path, brief, drive=drive, turns=10)
    second = FakeSDK(capsys, ws, brief_path, brief, turns=1)

    def invoke(sdk, resume):
        return asyncio.run(invoke_kernel(brief_path=brief_path, run_root=tmp_path,
                                        config_path=None, run_dir=tmp_path, cleanup=cleanup,
                                        sdk=sdk, review=review, resume=resume))

    assert run_attempt(context, lambda resume: invoke(first, resume), resume=False) == 1
    assert read_json(ws / "states/deliver.json")["meta"]["status"] == "committed"
    assert (ws / "evidence/invocation_receipt.json").is_file()
    assert not (ws / "evidence" / DELIVERY_RECEIPT).exists()
    assert (ws / "evidence" / FINALIZATION_CHECKPOINT).is_file() == (interruption != "sdk")
    assert not _delivery_committed(context, read_json(ws / REPORT_NAME)["attempt_id"])
    interrupted = False
    assert run_attempt(context, lambda resume: invoke(second, resume), resume=True) == 0
    assert len(second.prompts) == (1 if interruption == "sdk" else 0)
    if interruption == "sdk":
        assert "不再启动寻优或改写交付" in second.prompts[0]
    assert read_turns(ws) == (1 if interruption == "sdk" else 10)
    assert events[-3:] == ["cleanup", "review", "install"]
    assert _delivery_committed(context, read_json(ws / REPORT_NAME)["attempt_id"])
    with pytest.raises(ContractError, match="already delivered"):
        _validate_attempt(context, resume=True)
