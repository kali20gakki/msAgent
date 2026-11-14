"""Standalone invocation lifecycle tests without a model or old Coordinator."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from msagent.kernel_agent.context import KernelContext
from msagent.kernel_agent.contracts import ContractError, atomic_json, read_json
from msagent.kernel_agent.delivery import negative_result
from msagent.kernel_agent.launcher import invoke_kernel
from test_support import create_fixture


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.brief, _ = create_fixture(self.root)
        self.context = KernelContext.load(self.brief, self.root)
        self.events = []

    def sdk(self, *, status="completed", mismatch=False, crash=False, positive=False):
        owner = self

        class FakeSDK:
            async def run_role(self, role, **kwargs):
                owner.events.append(kwargs)
                owner.assertTrue((owner.context.workspace / ".kernel-local-session.json").is_file())
                if crash:
                    raise RuntimeError("native failure")
                if positive:
                    import hashlib

                    from msagent.kernel_agent.delivery import result_object
                    proposal = {"id": "p1", "priority": 1, "title": "fixture", "kind": "files",
                        "change": {"serving_flags": {}, "env": {}, "files": [{"path": "kernel.py", "sha256": hashlib.sha256(b"fixture").hexdigest(), "content": "fixture"}]},
                        "rationale": "fixture", "evidence_refs": [], "expected_effect": {"metric": "latency", "delta_pct": -1, "confidence": "low", "conditions": "fixture"},
                        "internal_validation": {"self_tested": False, "protocol": None, "observed": None}, "reversible": True, "artifacts": []}
                    atomic_json(owner.context.workspace / "proposal.json", proposal)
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
        self.assertLessEqual(call["timeout_sec"], 60)
        self.assertEqual(result.data, read_json(self.context.result_path))
        self.assertEqual(read_json(self.context.evidence / "invocation_receipt.json")["turns_used"], 3)

    def test_mirror_mismatch_is_rejected_after_cleanup(self):
        async def cleanup(context):
            self.events.append("cleanup")
        with self.assertRaisesRegex(ContractError, "differs"):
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
        with patch("msagent.agent_sdk.AgentSDK", side_effect=RuntimeError("bad configuration")):
            with self.assertRaisesRegex(RuntimeError, "bad configuration"):
                self.run_launcher(None, cleanup)
        self.assertEqual(self.events, ["cleanup"])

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
