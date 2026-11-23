"""Exercise the production launcher and local-measurement checkpoint boundaries."""

import asyncio
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel import checkpoints, cli
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.delivery import negative_result
from domain_agents.kernel.launcher import invoke_kernel
from domain_agents.kernel.lifecycle import exclusive_lock
from domain_agents.kernel.testing import prepare, self_test
from test_support import create_fixture


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.brief, self.plan = create_fixture(self.root)
        self.ctx = KernelContext.load(self.brief, self.root)

    def command(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["--brief", str(self.brief), "--run-root", str(self.root), *args]), 0)

    def launch(self, run_role, *, resume=False):
        return asyncio.run(invoke_kernel(brief_path=self.brief, run_root=self.root,
            config_path=self.root / "role.yaml", run_dir=self.root,
            sdk=SimpleNamespace(run_role=run_role), resume=resume))

    def test_sdk_resume_after_rollback_four_and_partial_five(self):
        ctx = self.ctx
        source = ctx.workspace / "source/kernel.py"
        baseline_manifest = ctx.scratch / "baseline-source/manifest.json"

        async def interrupted(role, **kwargs):
            self.command("track-source", "--source-dir", "source")
            ctx.evidence.mkdir(exist_ok=True)
            ctx.scratch.mkdir()
            atomic_json(baseline_manifest, {"files": {"kernel.py": "baseline"}})
            for number, decision in enumerate(["baseline", "keep", "keep", "keep", "rollback"]):
                selected = min(number, 3)
                source.write_text(f"best={selected}")
                evidence = f"round-{number}.json"
                measurement = f"test-{number}.log"
                (ctx.evidence / measurement).write_text(f"synthetic latency {10 - selected}")
                atomic_json(ctx.evidence / evidence, {"round": number, "best_round": selected,
                            "decision": decision, "artifacts": [measurement]})
                (ctx.scratch / "loaded.bin").write_bytes(bytes([selected]))
                self.command("checkpoint", "--round", str(number), "--decision", decision,
                             "--evidence", evidence, "--summary", f"best={selected}")
            source.write_text("half-finished-5")
            (ctx.evidence / "round-5.json").write_text("partial")
            (ctx.workspace / "proposals").mkdir()
            (ctx.workspace / "proposals/partial.json").write_text("partial")
            (ctx.scratch / "loaded.bin").unlink()
            baseline_manifest.write_text("interrupted manifest write", encoding="utf-8")
            ctx.result_path.write_text("partial")
            raise RuntimeError("power interruption")

        with self.assertRaisesRegex(RuntimeError, "power interruption"):
            self.launch(interrupted)
        self.assertEqual(checkpoints.last_completed_round(ctx), 4)
        # This is a new lease/window. Time spent waiting for the caller is not SDK time.
        session = ctx.workspace / ".kernel-local-session.json"
        timing = read_json(session)
        timing["started_epoch"] -= 86400
        atomic_json(session, timing)

        async def resumed(role, **kwargs):
            self.assertIn("从第 5 轮开始", kwargs["prompt"])
            self.assertIn("best=3", kwargs["prompt"])
            self.assertGreater(kwargs["timeout_sec"], 0)
            self.assertEqual(source.read_text(), "best=3")
            self.assertEqual(read_json(baseline_manifest), {"files": {"kernel.py": "baseline"}})
            self.assertEqual((ctx.scratch / "loaded.bin").read_bytes(), b"\x03")
            self.assertEqual(read_json(ctx.evidence / "round-4.json")["decision"], "rollback")
            self.assertFalse((ctx.evidence / "round-5.json").exists())
            self.assertFalse((ctx.workspace / "proposals/partial.json").exists())
            self.assertFalse(ctx.result_path.exists())
            data = negative_result(ctx, status="exhausted", detail="fixture", turns_used=1,
                                   runtime="test", budget_exhausted=True)
            return SimpleNamespace(status="completed", data=data, error=None,
                                   usage={"num_turns": 1}, invocation_id="fixture")

        self.launch(resumed, resume=True)
        with self.assertRaisesRegex(ContractError, "final invocation receipt"):
            self.launch(resumed, resume=True)

    def test_model_rollback_uses_model_anchor_after_operator_keep(self):
        ctx = self.ctx
        ctx.scratch.mkdir()
        code = ctx.scratch / "implementation"
        code.write_text("model baseline")
        checkpoints.begin_attempt(ctx, resume=False)
        ctx.evidence.mkdir()

        def publish(number, decision, best_round, scope=None):
            log = f"trace-{number}.log"
            (ctx.evidence / log).write_text("measurement and implementation check")
            ref = f"decision-{number}.json"
            receipt = {"round": number, "decision": decision, "best_round": best_round, "artifacts": [log]}
            if scope is not None:
                receipt["scope"] = scope
            atomic_json(ctx.evidence / ref, receipt)
            return checkpoints.complete_round(ctx, number, decision, "settled", ref)

        publish(0, "baseline", 0)
        code.write_text("local gain")
        publish(1, "keep", 1)
        code.write_text("model baseline")
        publish(2, "rollback", 0, "model")
        code.write_text("interrupted round 3")
        restored = checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual((restored["round"], restored["best_round"], restored["model_best_round"]), (2, 0, 0))
        self.assertEqual(code.read_text(), "model baseline")

        code.write_text("integrated improvement")
        publish(3, "keep", 3, "model")
        code.write_text("second local gain")
        publish(4, "keep", 4, "operator")
        code.write_text("integrated improvement")
        with self.assertRaisesRegex(ContractError, "selected best_round"):
            publish(5, "rollback", 4, "model")
        publish(5, "rollback", 3, "model")
        code.write_text("interrupted round 6")
        restored = checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual((restored["round"], restored["best_round"], restored["model_best_round"]), (5, 3, 3))
        self.assertEqual(code.read_text(), "integrated improvement")

    def test_local_harness_restores_plan_and_best_after_rejected_round(self):
        ctx = self.ctx
        ctx.evidence.mkdir()
        plan_path = ctx.evidence / "plan.json"
        atomic_json(plan_path, read_json(self.root / self.plan))
        brief = read_json(self.brief)
        brief["shared_evidence"]["prior_artifacts"].append(str(plan_path))
        atomic_json(self.brief, brief)
        ctx = KernelContext.load(self.brief, self.root)
        prepare(ctx, str(plan_path))
        def measure(label):
            return self_test(ctx, str(plan_path), label, allow_execution=True)

        self.assertTrue(measure("baseline")["ok"])
        source = ctx.workspace / "source/kernel.py"
        source.write_text("FACTOR = 2\n")
        self.assertTrue(measure("candidate-001")["selection"]["kept"])
        source.write_text("FACTOR = 1.5\n")
        self.assertFalse(measure("candidate-002")["selection"]["kept"])
        self.assertEqual(checkpoints.last_completed_round(ctx), 2)
        plan_path.write_text("partially overwritten")
        source.write_text("interrupted change")
        (ctx.evidence / "tests/candidate-003").mkdir()
        checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual(source.read_text(), "FACTOR = 2\n")
        self.assertEqual(read_json(ctx.evidence / "selection.json")["best_label"], "candidate-001")
        source.write_text("FACTOR = 3\n")
        self.assertTrue(measure("candidate-003")["selection"]["kept"])
        self.assertEqual(checkpoints.last_completed_round(ctx), 3)

    def test_failed_publication_does_not_advance_or_destroy_snapshot(self):
        ctx = self.ctx
        checkpoints.begin_attempt(ctx, resume=False)
        ctx.evidence.mkdir()
        evidence = ctx.evidence / "result.json"
        (ctx.evidence / "perf.log").write_text("synthetic: 10 us")
        baseline = {"round": 0, "best_round": 0, "decision": "baseline", "artifacts": ["perf.log"]}
        atomic_json(evidence, baseline)
        checkpoints.complete_round(ctx, 0, "baseline", "tested", "result.json")
        atomic_json(evidence, {**baseline, "round": 1, "best_round": 1, "decision": "keep"})
        with patch.object(checkpoints, "atomic_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                checkpoints.complete_round(ctx, 1, "keep", "new best", "result.json")
        self.assertEqual(checkpoints.last_completed_round(ctx), 0)
        with self.assertRaisesRegex(ContractError, "expected round 1"):
            checkpoints.complete_round(ctx, 2, "keep", "gap", "result.json")
        checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual(read_json(evidence), baseline)

    def test_expired_rollback_retains_evidence_without_finishing_round(self):
        from domain_agents.kernel.iterations import restore
        ctx = self.ctx
        prepare(ctx, self.plan)
        self.assertTrue(self_test(ctx, self.plan, "baseline", allow_execution=True)["ok"])
        (ctx.workspace / "source/kernel.py").write_text("FACTOR = 0.75\n")

        def restore_without_time(context, plan, *args, **kwargs):
            with patch.object(context, "remaining", side_effect=ContractError("expired")):
                return restore(context, plan, *args, **kwargs)
        with patch("domain_agents.kernel.testing.restore", restore_without_time):
            measured = self_test(ctx, self.plan, "candidate-001", allow_execution=True)
        self.assertTrue(measured["restore"]["runtime_revalidation_required"])
        self.assertTrue((ctx.evidence / "tests/candidate-001/validation.json").is_file())
        self.assertEqual(checkpoints.last_completed_round(ctx), 0)
        result = negative_result(ctx, status="exhausted", detail="expired", turns_used=1,
                                 runtime="test", budget_exhausted=True)
        self.assertIsNone(result["iteration_log"])

    def test_rejects_wrong_brief_corruption_and_parallel_publication(self):
        ctx = self.ctx
        ctx.scratch.mkdir()
        source = ctx.scratch / "op.py"
        source.write_text("good")
        checkpoints.begin_attempt(ctx, resume=False)
        store = ctx.workspace / ".kernel-checkpoints"
        with exclusive_lock(store / "write.lock"), self.assertRaises(ContractError):
            checkpoints.begin_attempt(ctx, resume=True)
        ctx.brief["brief_id"] += "-different"
        with self.assertRaisesRegex(ContractError, "different frozen brief"):
            checkpoints.begin_attempt(ctx, resume=True)
        ctx = KernelContext.load(self.brief, self.root)
        source.write_text("active")
        next((store / "objects").iterdir()).write_text("corruption")
        with self.assertRaisesRegex(ContractError, "object is corrupt"):
            checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual(source.read_text(), "active")

    def test_rejects_missing_measurements_and_wrong_best(self):
        ctx = self.ctx
        checkpoints.begin_attempt(ctx, resume=False)
        ctx.evidence.mkdir()
        proof = ctx.evidence / "decision.json"
        receipt = {"round": 0, "decision": "baseline", "best_round": 1, "artifacts": ["missing.log"]}
        atomic_json(proof, receipt)
        with self.assertRaisesRegex(ContractError, "selected best_round"):
            checkpoints.complete_round(ctx, 0, "baseline", "measured", proof.name)
        atomic_json(proof, {**receipt, "best_round": 0})
        with self.assertRaisesRegex(ContractError, "missing or empty"):
            checkpoints.complete_round(ctx, 0, "baseline", "measured", proof.name)
        self.assertIsNone(checkpoints.last_completed_round(ctx))

    def test_resume_can_retry_after_interrupted_restore(self):
        ctx = self.ctx
        ctx.evidence.mkdir()
        ctx.scratch.mkdir()
        for root in (ctx.evidence, ctx.scratch):
            (root / "value").write_text("original")
        checkpoints.begin_attempt(ctx, resume=False)
        for root in (ctx.evidence, ctx.scratch):
            (root / "value").write_text("partial")
        replace = os.replace
        def interrupted(src, dest):
            if Path(src) == ctx.scratch:
                raise OSError("restore interrupted")
            return replace(src, dest)
        with patch.object(os, "replace", interrupted), self.assertRaisesRegex(OSError, "restore interrupted"):
            checkpoints.begin_attempt(ctx, resume=True)
        checkpoints.begin_attempt(ctx, resume=True)
        self.assertEqual([(r / "value").read_text() for r in (ctx.evidence, ctx.scratch)],
                         ["original", "original"])


def test_preflight_state_gate_records_its_own_death(tmp_path):
    """恢复前的状态门拒收也要留死因（真机首验挂账件，11-18）。

    `_resume_mode`→`validate_attempt`→`_read` 在报告创建之前跑：检查点
    checksum 不对就原地抛 ContractError，此前一路抛到进程壳——只打一行
    stderr、不落 kernel_exit.json，收账只能判 process_lost，真因埋在日志里
    （而 `_round` 那条「检查点损坏不许盖住死因」的腿只覆盖 invoke 之后）。
    判据＝终态记录在场、reason=invalid_state、原文带 ContractError；
    对照半边＝invoke 从未被调用（状态门在它之前）。
    """
    import json

    from domain_agents.kernel.lifecycle import REPORT_NAME, run_attempt

    root = tmp_path.resolve()
    brief, _ = create_fixture(root)
    context = KernelContext.load(brief, root)
    store = context.workspace / ".kernel-checkpoints"
    store.mkdir(parents=True, exist_ok=True)
    (store / "latest.json").write_text(
        json.dumps({"version": 1, "round": 2, "checksum": "坏了"}), encoding="utf-8"
    )
    called = []

    code = run_attempt(context, lambda resume: called.append(resume), resume=True)

    assert code == 1
    assert called == [], "状态门在 invoke 之前——拒收时不该已经开跑"
    report = json.loads((context.workspace / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["state"] == "failed"
    assert report["reason"] == "invalid_state"
    assert "ContractError" in report["message"]
    assert report["pid"] == os.getpid()


def test_rejected_fresh_attempt_still_leaves_history_alone(tmp_path):
    """对照半边：非续跑的尝试被状态门拒收时不写死因——那是误发的车，
    不许覆盖上一次尝试的终态记录（覆盖了，上次的真死因就只剩归档件）。"""
    import json

    from domain_agents.kernel.lifecycle import REPORT_NAME, run_attempt

    root = tmp_path.resolve()
    brief, _ = create_fixture(root)
    context = KernelContext.load(brief, root)
    report_path = context.workspace / REPORT_NAME
    previous = {"version": 1, "state": "failed", "reason": "exception",
                "pid": 1, "attempt_id": "earlier"}
    atomic_json(report_path, previous)
    store = context.workspace / ".kernel-checkpoints"
    store.mkdir(parents=True, exist_ok=True)
    (store / "latest.json").write_text(json.dumps({"version": 1, "round": 2}), encoding="utf-8")

    with contextlib.suppress(ContractError):
        run_attempt(context, lambda resume: None, resume=False)

    assert read_json(report_path) == previous
