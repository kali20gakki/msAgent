"""Standalone invocation lifecycle tests without a model or old Coordinator."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.delivery import negative_result
from domain_agents.kernel.launcher import invoke_kernel
from test_support import create_fixture


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.brief, _ = create_fixture(self.root)
        self.context = KernelContext.load(self.brief, self.root)
        self.events = []

    def sdk(self, *, status="completed", mismatch=False, crash=False, positive=False, record_source=True, measured=True):
        owner = self

        class FakeSDK:
            async def run_role(self, role, **kwargs):
                owner.events.append(kwargs)
                owner.assertTrue((owner.context.workspace / ".kernel-local-session.json").is_file())
                if crash:
                    raise RuntimeError("native failure")
                if positive:
                    import hashlib

                    from domain_agents.kernel.delivery import result_object
                    from domain_agents.kernel.source_git import SourceGit
                    if record_source:
                        history = SourceGit(owner.context, "source", ["kernel.py"])
                        history.init()
                        (history.source / "kernel.py").write_bytes(b"fixture")
                        history.attempt("candidate-001")
                        history.accept("candidate-001")
                    proposal = {"id": "p1", "priority": 1, "title": "fixture", "kind": "files",
                        "change": {"serving_flags": {}, "env": {}, "files": [{"path": "kernel.py", "sha256": hashlib.sha256(b"fixture").hexdigest(), "content": "fixture"}]},
                        "rationale": "fixture", "evidence_refs": [], "expected_effect": {"metric": "latency", "delta_pct": -1, "confidence": "low", "conditions": "fixture"},
                        "internal_validation": {"self_tested": False, "protocol": None, "observed": None}, "reversible": True, "artifacts": []}
                    atomic_json(owner.context.workspace / "proposal.json", proposal)
                    if measured:
                        sha = hashlib.sha256(b"fixture").hexdigest()
                        base = {"brief_id": owner.context.brief["brief_id"], "ok": True,
                                "precision_pass": True, "plan_sha256": "plan", "measurement_protocol": {"repeat": 3},
                                "kernel_avg_us": 10, "source_files": {"kernel.py": "original"}}
                        atomic_json(owner.context.evidence / "tests/baseline/validation.json", base)
                        directory = owner.context.evidence / "tests/candidate-001"
                        atomic_json(directory / "validation.json", {**base, "label": "candidate-001",
                                    "kernel_avg_us": 8, "source_files": {"kernel.py": sha}})
                        (directory / "files").mkdir()
                        (directory / "files/kernel.py").write_bytes(b"fixture")
                        atomic_json(owner.context.evidence / "selection.json", {"best_label": "candidate-001"})
                    data = result_object(owner.context, status="completed", detail="fixture", proposals=["proposal.json"], turns_used=0, runtime="fixture", budget_exhausted=False)
                    atomic_json(owner.context.result_path, data)
                else:
                    data = negative_result(owner.context, status="needs_input", detail="fixture",
                                           turns_used=0, runtime="fixture")
                return SimpleNamespace(status=status, data={} if mismatch else data, error=None,
                                       usage={"num_turns": 3}, invocation_id="fixture")

        return FakeSDK()

    def run_launcher(self, sdk, cleanup=None, review=None):
        return asyncio.run(invoke_kernel(brief_path=self.brief, run_root=self.root,
                          config_path=self.root / "explicit.yaml", run_dir=self.root / "run",
                          cleanup=cleanup, review=review, sdk=sdk))

    def test_positive_result_requires_independent_review(self):
        with self.assertRaisesRegex(ContractError, "independent review"):
            self.run_launcher(self.sdk(positive=True))

    def test_review_receives_evidence_without_transcript(self):
        async def review(context, result, check):
            self.assertEqual(check["readable_proposal_count"], 1)
            self.assertNotIn("messages", result)
            return {"verdict": "approve", "reason": "fixture review only"}
        result = self.run_launcher(self.sdk(positive=True), review=review)
        self.assertEqual(result.status, "completed")

    def test_sdk_code_delivery_requires_measured_source(self):
        with self.assertRaisesRegex(ContractError, "measured candidate"):
            self.run_launcher(self.sdk(positive=True, record_source=False, measured=False), review=lambda *_: None)

    def test_missing_git_uses_measured_snapshot_and_delivers_partial(self):
        async def review(*args):
            return {"verdict": "approve"}
        result = self.run_launcher(self.sdk(positive=True, record_source=False), review=review)
        self.assertEqual(result.data["status"], "partial")
        receipt = read_json(self.context.evidence / "invocation_receipt.json")
        self.assertEqual(receipt["process_check"]["warnings"][0]["code"], "source_history_incomplete")

    def test_checkpoint_lag_does_not_prevent_install_of_verified_partial(self):
        from domain_agents.kernel import runtime_install
        sdk = self.sdk(positive=True, record_source=False)
        run = sdk.run_role
        async def deliver(*args, **kwargs):
            result = await run(*args, **kwargs)
            atomic_json(self.context.workspace / 'rounds.json', {'rounds': [{'round': 1}]})
            result.data['iteration_log'] = 'rounds.json'
            atomic_json(self.context.result_path, result.data)
            return result
        sdk.run_role = deliver
        async def review(*args):
            return {'verdict': 'approve'}
        installed = []
        def install(context, result, *, completion):
            self.assertEqual(result['status'], 'partial')
            self.assertEqual(read_json(context.result_path), result)
            installed.append(completion)
        with patch.object(runtime_install, 'install_best', install):
            result = self.run_launcher(sdk, review=review)
        self.assertEqual(result.data['status'], 'partial')
        warnings = installed[0]['process_check']['warnings']
        self.assertIn('checkpoint_incomplete', {row['code'] for row in warnings})

    def test_cancellation_still_calls_cleanup(self):
        owner = self
        class CancelSDK:
            async def run_role(self, *args, **kwargs):
                raise asyncio.CancelledError()
        async def cleanup(context):
            owner.events.append("cleanup")
        with self.assertRaises(asyncio.CancelledError):
            self.run_launcher(CancelSDK(), cleanup)
        self.assertEqual(self.events, ["cleanup"])

    def test_budget_starts_before_call_and_receipt_uses_actual_usage(self):
        result = self.run_launcher(self.sdk())
        call = self.events[0]
        self.assertEqual(call["max_turns"], 10)
        self.assertIsNone(call["timeout_sec"])
        self.assertEqual(result.data, read_json(self.context.result_path))
        self.assertEqual(read_json(self.context.evidence / "invocation_receipt.json")["turns_used"], 3)

    def test_invalid_sdk_result_is_rejected_by_schema_after_cleanup(self):
        async def cleanup(context):
            self.events.append("cleanup")
        with self.assertRaisesRegex(ContractError, "invalid domain delivery"):
            self.run_launcher(self.sdk(mismatch=True), cleanup)
        self.assertEqual(self.events[-1], "cleanup")

    def test_cleanup_runs_when_sdk_raises(self):
        async def cleanup(context):
            self.events.append("cleanup")
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.run_launcher(self.sdk(crash=True), cleanup)
        self.assertEqual(self.events[-1], "cleanup")

    def test_sdk_construction_failure_still_calls_cleanup(self):
        async def cleanup(context):
            self.events.append("cleanup")
        with patch("domain_agents.common.agent_sdk.AgentSDK", side_effect=RuntimeError("bad configuration")):
            with self.assertRaisesRegex(RuntimeError, "bad configuration"):
                self.run_launcher(None, cleanup)
        self.assertEqual(self.events, ["cleanup"])

    def test_default_sdk_construction_leaves_budget_for_native_spawns(self):
        """真机实锤（profile-agent 首验）：缺省构造面曾设 max_calls=1——
        sdk._run 对根调用也扣一次预算，Agent 调用全部 "Subagent call
        budget exhausted"、生产入口结构性调不起子代理。本钉锁缺省构造
        面：max_depth=1 封顶不变，max_calls 必须为原生 spawn 留出预算。"""
        owner = self
        captured = {}

        class FakeSDK:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            async def run_role(self, role, **kwargs):
                data = negative_result(owner.context, status="needs_input", detail="fixture",
                                       turns_used=0, runtime="fixture")
                return SimpleNamespace(status="completed", data=data, error=None,
                                       usage={"num_turns": 3}, invocation_id="fixture")

            async def aclose(self):
                pass

        with patch("domain_agents.common.agent_sdk.AgentSDK", FakeSDK):
            self.run_launcher(None)
        self.assertEqual(captured["max_depth"], 1)
        self.assertEqual(captured["max_calls"], 32)

    def test_sdk_failure_cannot_be_overridden_by_domain_status(self):
        with self.assertRaisesRegex(ContractError, "did not complete"):
            self.run_launcher(self.sdk(status="timed_out"))

    def test_leased_call_requires_cleanup_before_model_starts(self):
        brief = read_json(self.brief)
        brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [0]}],
            "service_ports": {"localhost": [8008]}, "lease_window_s": 60,
            "ownership": "fixture", "release_terms": "fixture", "self_test": "claim"}
        atomic_json(self.brief, brief)
        with self.assertRaisesRegex(ContractError, "cleanup"):
            self.run_launcher(self.sdk())
        self.assertEqual(self.events, [])

    def _max_turns_sdk(self, *, num_turns=7):
        class MaxTurnsSDK:
            async def run_role(self, role, **kwargs):
                return SimpleNamespace(
                    status="failed", data=None,
                    error={"code": "error_max_turns", "message": "Claude execution did not succeed"},
                    usage={"num_turns": num_turns} if num_turns is not None else {},
                    invocation_id="fixture-max-turns",
                )

        return MaxTurnsSDK()

    def test_max_turns_exhaustion_writes_an_exhausted_result_instead_of_crashing(self):
        """B29 真机实锤：max_turns 硬截断不该看起来像进程崩溃——host 侧兜底
        落一份 status=exhausted 的 result.json，collect 当成功交卷收账，
        不进熔断计数。
        """
        result = self.run_launcher(self._max_turns_sdk(num_turns=7))
        self.assertEqual(result.status, "failed")  # SDK 执行态如实保留
        written = read_json(self.context.result_path)
        self.assertEqual(written["status"], "exhausted")
        self.assertEqual(written["provenance"]["timing"]["turns_used"], 7)
        self.assertTrue(written["provenance"]["budget_exhausted"])
        receipt = read_json(self.context.evidence / "invocation_receipt.json")
        self.assertEqual(receipt["turns_used"], 7)
        self.assertIsNone(receipt["independent_review"])

    def test_max_turns_exhaustion_falls_back_to_budget_when_usage_missing(self):
        """运行时没给实际轮次时，不猜一个假数——退到预算上限（仍是已知量，
        不是编造值）。
        """
        result = self.run_launcher(self._max_turns_sdk(num_turns=None))
        self.assertEqual(result.status, "failed")
        written = read_json(self.context.result_path)
        self.assertEqual(written["provenance"]["timing"]["turns_used"], 10)  # 夹具 max_turns=10

    def test_max_turns_exhaustion_does_not_overwrite_an_existing_result(self):
        """负腿：模型其实已经落过卷（哪怕是别的负结果）——host 不代为覆盖，
        仍走原有的 "did not complete" 失败路径（宁可失败响亮，不猜哪份数据
        是对的）。
        """
        negative_result(self.context, status="needs_input", detail="fixture partial",
                        turns_used=5, runtime="fixture")
        with self.assertRaisesRegex(ContractError, "did not complete"):
            self.run_launcher(self._max_turns_sdk(num_turns=10))
