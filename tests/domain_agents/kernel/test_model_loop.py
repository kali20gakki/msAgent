"""Model-loop regressions with recorded files and a fake SDK, without NPU/API calls."""

import asyncio
import contextlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel.artifacts import commit_result
from domain_agents.kernel.cli import main
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.delivery import negative_result, result_object
from domain_agents.kernel.launcher import invoke_kernel
from domain_agents.kernel.model_loop import evaluate_model_loop, validate_model_stop, start_operator, finish_operator, request_handoff, delivery_stop_report
from domain_agents.kernel.config import load_config, check_cann_source
from test_support import create_fixture


class ModelLoopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.brief_path, _ = create_fixture(self.root)
        brief = read_json(self.brief_path)
        brief["process"]["deadline_wall_clock_s"] = 3600
        brief["baseline_reference"]["metrics"] = {"throughput_qps": 100}
        brief["baseline_reference"]["noise_band_pct"] = 1
        brief["measurement_protocol"]["judge"]["value"] = 105
        atomic_json(self.brief_path, brief)
        self.context = KernelContext.load(self.brief_path, self.root)
        self.directory = self.context.evidence / "workflow"
        self.ledger = {"schema_version": 1, "implementation": "actual-code-sha256",
                       "coverage": [{"host": "localhost", "cards": [0], "status": "profiled",
                                     "evidence": ["workflow/profile.md"]}],
                       "candidates": [{"id": "H1", "status": "pending", "reason": "small expected gain"}]}
        self.directory.mkdir(parents=True)
        (self.directory / "profile.md").write_text("actual profiling evidence", encoding="utf-8")
        self.history = []
        self.save()

    def save(self):
        atomic_json(self.directory / "candidates.json", self.ledger)
        atomic_json(self.directory / "model-history.json", self.history)

    def test_fusion_assessment_checked_before_operator_attempt_is_started(self):
        from domain_agents.kernel.model_loop import FUSION_EVALUATOR

        candidate = self.ledger["candidates"][0]
        candidate["pre_edit_analysis"] = {
            "route": "fusion",
            "implementation": self.ledger["implementation"],
            "source_evidence": "workflow/profile.md",
            "development_brief": "workflow/brief.md",
            "chain": "workflow/chain.json",
            "assessment": "workflow/candidate.json",
        }
        (self.directory / "brief.md").write_text("source and replacement plan", encoding="utf-8")
        evaluator = runpy.run_path(str(FUSION_EVALUATOR))
        chain = {"operators": [{"name": "producer"}, {"name": "consumer"}]}
        atomic_json(self.directory / "chain.json", chain)
        assessment = evaluator["analyze"](chain)
        assessment["evidence_files"] = {}
        self.save()
        with self.assertRaisesRegex(ContractError, "missing or empty"):
            start_operator(self.context, "H1")
        atomic_json(self.directory / "candidate.json", {**assessment, "decision": "high-priority"})
        with self.assertRaisesRegex(ContractError, "does not match"):
            start_operator(self.context, "H1")
        atomic_json(self.directory / "candidate.json", assessment)
        with self.assertRaisesRegex(ContractError, "assessment is needs-evidence"):
            start_operator(self.context, "H1")
        self.assertFalse((self.directory / "operator-attempts.json").exists())

    def test_verified_fusion_assessment_is_recorded_at_operator_start(self):
        self._start_verified_fusion(omit_measurements=False)

    def test_feasible_fusion_without_benefit_measurements_can_start_prototype(self):
        self._start_verified_fusion(omit_measurements=True)

    def test_non_fusion_candidate_does_not_require_fusion_analysis(self):
        self.ledger["candidates"][0]["pre_edit_analysis"] = {"route": "cache"}
        self.save()
        entry = start_operator(self.context, "H1")
        self.assertNotIn("pre_edit_analysis", entry)

    def test_fusion_no_gain_requires_paired_measurement(self):
        self._start_verified_fusion(omit_measurements=True)
        trial=self.trial("H1")
        self.save()
        with self.assertRaisesRegex(ContractError,"evidence path"):
            finish_operator(self.context,trial["evidence"][0],[])

    def test_fusion_completion_and_replay_reject_cross_protocol_measurement(self):
        self._start_verified_fusion(omit_measurements=True)
        trial_ref = self.trial("H1")["evidence"][0]
        trial = read_json(self.context.evidence / trial_ref)
        protocol = {"hardware":"910B4/device0", "software":"CANN9.1",
                    "shape":[8,5120], "dtype":"bf16", "stride":[8192,1],
                    "graph_mode":"graph", "timing_method":"npu_event",
                    "scope":"full chain", "warmup":10, "repeats":100,
                    "allocation":"capture", "synchronization":"same stream events"}
        spec = {"schema_version":1,"candidate_id":"H1"}
        for name in ("baseline", "candidate"):
            spec[name] = {"implementation":name,"protocol":dict(protocol),
                          "samples_us":[10,11],"evidence_refs":["workflow/H1.log"]}
        trial["paired_performance"]="workflow/paired.json"
        trial["artifacts"].append("workflow/paired.json")
        atomic_json(self.directory / "H1.json",trial)
        spec["candidate"]["protocol"]["timing_method"]="msprof_op"
        atomic_json(self.directory / "paired.json",spec)
        with self.assertRaisesRegex(ContractError,"protocols differ"):
            finish_operator(self.context,trial_ref,[])
        spec["candidate"]["protocol"]["timing_method"]="npu_event"
        atomic_json(self.directory / "paired.json",spec)
        finish_operator(self.context,trial_ref,[])
        evaluate_model_loop(self.context)
        spec["candidate"]["protocol"]["timing_method"]="msprof_op"
        atomic_json(self.directory / "paired.json",spec)
        with self.assertRaisesRegex(ContractError,"protocols differ"):
            evaluate_model_loop(self.context)

    def _start_verified_fusion(self, *, omit_measurements):
        from domain_agents.kernel.model_loop import FUSION_EVALUATOR

        chain = read_json(FUSION_EVALUATOR.parents[1] / "assets/chain.example.json")
        if omit_measurements:
            chain.pop("baseline")
            chain.pop("estimate")
        for name in ("baseline.json", "cost-model.md", "source-and-tiling-review.md"):
            path = self.context.evidence / "example-only" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("fixture evidence", encoding="utf-8")
        evaluator = runpy.run_path(str(FUSION_EVALUATOR))
        assessment = evaluator["analyze"](chain)
        assessment["evidence_files"] = evaluator["check_evidence_files"](chain, self.context.evidence)
        atomic_json(self.directory / "chain.json", chain)
        atomic_json(self.directory / "candidate.json", assessment)
        (self.directory / "brief.md").write_text("source and replacement plan", encoding="utf-8")
        self.ledger["candidates"][0]["pre_edit_analysis"] = {
            "route": "fusion",
            "implementation": self.ledger["implementation"],
            "source_evidence": "example-only/source-and-tiling-review.md",
            "development_brief": "workflow/brief.md",
            "chain": "workflow/chain.json",
            "assessment": "workflow/candidate.json",
        }
        self.save()
        entry = start_operator(self.context, "H1")
        self.assertEqual(entry["pre_edit_analysis"]["decision"],
                         "measure-first" if omit_measurements else "high-priority")
        if omit_measurements:
            self.assertIsNone(assessment["score"])
        self.assertIn("workflow/candidate.json", entry["pre_edit_analysis"]["evidence_sha256"])

    def trial(self, candidate_id):
        (self.directory / f"{candidate_id}.log").write_text("raw measurement", encoding="utf-8")
        atomic_json(self.directory / f"{candidate_id}.json", {
            "candidate_id": candidate_id, "outcome": "no_gain",
            "artifacts": [f"workflow/{candidate_id}.log"]})
        return {"id": candidate_id, "status": "tested", "reason": "measured no gain",
                "evidence": [f"workflow/{candidate_id}.json"]}

    def record(self, metric=100):
        self.history.append({"round": len(self.history) + 1, "metrics": {"throughput_qps": metric},
                             "precision_pass": True, "service_stable": True,
                             "comparable": True, "load_verified": True,
                             # Regression: claimed zero and budget true must not be trusted.
                             "candidates_remaining": 0, "budget_exhausted": True})

    def output(self):
        return result_object(self.context, status="exhausted", detail="fixture", proposals=[],
                             turns_used=1, runtime="fixture", budget_exhausted=False)

    def configure(self, options, section="kernel"):
        path = Path(self.context.brief["baseline_reference"]["launch"]["recipe_ref"])
        atomic_json(path, {section: options})

    def complete_operator(self, candidate_id, metrics=()):
        if not any(c["id"] == candidate_id for c in self.ledger["candidates"]):
            self.ledger["candidates"].append({"id": candidate_id, "status": "pending", "reason": "next hotspot"})
        self.save()
        start_operator(self.context, candidate_id)
        numbers = []
        for metric in metrics:
            self.record(metric)
            numbers.append(len(self.history))
        trial = self.trial(candidate_id)
        self.ledger["candidates"] = [trial if c["id"] == candidate_id else c for c in self.ledger["candidates"]]
        self.save()
        finish_operator(self.context, trial["evidence"][0], numbers)

    def block_remaining(self):
        self.ledger["candidates"].append({"id": "H2", "status": "blocked",
            "reason": "missing source dependency", "evidence": ["workflow/profile.md"]})
        self.save()

    def test_evidenced_handoff_stops_without_exhausting_clock(self):
        self.complete_operator("H1")
        self.block_remaining()
        with patch.object(KernelContext, "remaining", return_value=3600):
            verdict = request_handoff(self.context, "source unavailable", ["workflow/profile.md"])
            self.assertEqual(verdict["stop_reason"], "blocked_candidates")
            self.assertFalse(verdict["search_complete"])
            receipt = read_json(self.directory / "decision-receipt.json")
            self.assertFalse(receipt["budget_exhausted"])
            self.assertEqual(receipt["remaining_s"], 3600)
            validate_model_stop(self.context, {"status": "partial"})
            for status in ("completed", "exhausted"):
                with self.assertRaisesRegex(ContractError, "never completed"):
                    validate_model_stop(self.context, {"status": status})

    def test_handoff_rejects_zero_work_pending_and_missing_evidence(self):
        with self.assertRaisesRegex(ContractError, "completed operator"):
            request_handoff(self.context, "estimated time low", ["workflow/profile.md"])
        self.ledger["candidates"].append({"id": "H2", "status": "pending", "reason": "hotspot"})
        self.complete_operator("H1")
        with self.assertRaisesRegex(ContractError, "pending candidates"):
            request_handoff(self.context, "estimated time low", ["workflow/profile.md"])
        self.ledger["candidates"][1].update(status="blocked", evidence=[])
        self.save()
        with self.assertRaisesRegex(ContractError, "nonempty evidence"):
            request_handoff(self.context, "source missing", ["workflow/profile.md"])

    def test_handoff_rejects_changed_candidate_ledger(self):
        self.complete_operator("H1")
        self.block_remaining()
        request_handoff(self.context, "source unavailable", ["workflow/profile.md"])
        self.ledger["candidates"][1]["status"] = "pending"
        self.save()
        with self.assertRaisesRegex(ContractError, "handoff is stale"):
            evaluate_model_loop(self.context)

    def test_kernel_goal_overrides_brief_and_is_frozen_in_receipt(self):
        self.configure({"goal_throughput_pct": 10})
        self.record(106)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["action"], "continue")
        effective = read_json(self.directory / "effective-kernel-config.json")
        self.assertAlmostEqual(effective["judge"]["value"], 110)
        self.assertEqual(self.context.brief["measurement_protocol"]["judge"]["value"], 105)
        self.history[0]["metrics"]["throughput_qps"] = 111
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "goal_reached")
        self.configure({"goal_throughput_pct": 20})
        with self.assertRaisesRegex(ContractError, "stale"):
            validate_model_stop(self.context, self.output())

    def test_yaml_resolution_reaches_kernel_policy_and_clone_authorization(self):
        resolver = (Path(__file__).resolve().parents[3] / "src/domain_agents/common/skills/tuner/"
                    "vllm-model-service/scripts/resolve_e2e_config.py")
        resolve = runpy.run_path(str(resolver))["main"]
        model = self.root / "model"
        model.mkdir()
        yaml = self.root / "e2e_config.yaml"
        recipe = Path(self.context.brief["baseline_reference"]["launch"]["recipe_ref"])
        for maximum, no_gain, metric, reason in ((2, 1, 100, "no_gain"),
                                                (1, 3, 100, "max_rounds"),
                                                (2, 3, 111, "goal_reached")):
            with self.subTest(reason=reason):
                yaml.write_text(f"model_path: '{model.as_posix()}'\nnpu_devices: '0'\n"
                                f"kernel:\n  max_rounds: {maximum}\n  no_gain_rounds: {no_gain}\n"
                                "  goal_throughput_pct: 10\n  no_gain_pct: 0.5\n  cann_auto_clone: false\n",
                                encoding="utf-8")
                with patch.object(sys, "argv", ["resolve", "--config", str(yaml), "--output", str(recipe)]), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(resolve(), 0)
                self.assertNotIn("tuning", read_json(recipe))
                self.assertEqual(load_config(self.context)["options"]["max_rounds"], maximum)
                with self.assertRaisesRegex(ContractError, "not authorized"):
                    check_cann_source(self.context, "ops-nn", "fixture")
                (self.directory / "operator-attempts.json").unlink(missing_ok=True)
                self.history = []
                self.ledger["candidates"] = [{"id": candidate, "status": "pending", "reason": "hotspot"}
                                             for candidate in ("H1", "H2")]
                self.complete_operator("H1", [metric])
                verdict = evaluate_model_loop(self.context)
                self.assertEqual(verdict["stop_reason"], reason)
                validate_model_stop(self.context, self.output())

    def test_max_rounds_counts_operator_tasks_not_repeated_model_measurements(self):
        self.configure({"max_rounds": 2, "no_gain_rounds": None})
        self.ledger["candidates"].append({"id": "H2", "status": "pending", "reason": "next"})
        self.complete_operator("H1", [99, 100, 100.5])
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["action"], "continue")
        self.assertEqual(verdict["operator_attempts"], 1)
        self.complete_operator("H2", [100])
        # Another pending candidate ensures this stops on the operator cap.
        self.ledger["candidates"].append({"id": "H3", "status": "pending", "reason": "next"})
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "max_rounds")
        with self.assertRaisesRegex(ContractError, "cannot start another"):
            start_operator(self.context, "H3")

    def test_failed_local_trial_counts_toward_limit_without_model_measurement(self):
        self.configure({"max_rounds": 1})
        self.ledger["candidates"].append({"id": "H2", "status": "pending", "reason": "next"})
        self.complete_operator("H1")
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "max_rounds")

    def test_no_gain_is_per_operator_and_resets_only_on_reliable_model_gain(self):
        self.configure({"goal_throughput_pct": 50, "no_gain_rounds": 2, "no_gain_pct": 2})
        self.ledger["candidates"].append({"id": "remaining", "status": "pending", "reason": "later"})
        self.complete_operator("H1", [99, 100])
        self.assertEqual(evaluate_model_loop(self.context)["consecutive_no_gain_operators"], 1)
        self.complete_operator("H2", [104])
        self.assertEqual(evaluate_model_loop(self.context)["consecutive_no_gain_operators"], 0)
        self.complete_operator("H3")  # no model gain despite completed operator testing
        self.complete_operator("H4", [104.5])
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["stop_reason"], "no_gain")
        self.assertEqual(verdict["consecutive_no_gain_operators"], 2)

    def test_no_gain_uses_net_retained_gain_across_the_whole_task(self):
        self.configure({"goal_throughput_pct": 50, "no_gain_rounds": 1, "no_gain_pct": 2})
        self.ledger["candidates"].append({"id": "H2", "status": "pending", "reason": "next"})
        # Each retained step is below 2%, but this task improves best by 3%.
        self.complete_operator("H1", [101.5, 103])
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["action"], "continue")
        self.assertEqual(verdict["consecutive_no_gain_operators"], 0)

    def test_unaccounted_model_measurements_and_running_operator_block_delivery(self):
        self.configure({"max_rounds": 3})
        start_operator(self.context, "H1")
        with self.assertRaisesRegex(ContractError, "running operator"):
            evaluate_model_loop(self.context)
        trial = self.trial("H1")
        finish_operator(self.context, trial["evidence"][0], [])
        self.record()
        self.save()
        with self.assertRaisesRegex(ContractError, "exactly one"):
            evaluate_model_loop(self.context)

    def test_cann_clone_permission_and_exact_version_are_checked(self):
        self.configure({"cann_auto_clone": False})
        with self.assertRaisesRegex(ContractError, "not authorized"):
            check_cann_source(self.context, "ops-nn", "fixture")
        self.configure({"cann_auto_clone": True})
        with self.assertRaisesRegex(ContractError, "exact frozen"):
            check_cann_source(self.context, "ops-nn", "different")
        receipt = check_cann_source(self.context, "ops-nn", "fixture")
        self.assertTrue(receipt["authorized"])
        self.assertEqual(receipt["url"], "https://gitcode.com/cann/ops-nn.git")

    def test_legacy_config_and_conflicting_sections_are_rejected(self):
        self.configure({"max_rounds": 4}, section="tuning")
        with self.assertRaisesRegex(ContractError, "legacy tuning is removed"):
            load_config(self.context)
        path = Path(self.context.brief["baseline_reference"]["launch"]["recipe_ref"])
        atomic_json(path, {"kernel": {}, "tuning": {}})
        with self.assertRaisesRegex(ContractError, "legacy tuning is removed"):
            load_config(self.context)

    def test_bad_kernel_config_is_rejected(self):
        for options in ({"max_rounds": True}, {"no_gain_rounds": 0}, {"cann_auto_clone": "false"},
                        {"goal_throughput_pct": -1}, {"no_gain_pct": None}):
            with self.subTest(options=options):
                self.configure(options)
                with self.assertRaises(ContractError):
                    load_config(self.context)

    def test_rollback_and_blocked_or_small_gain_candidates_require_continue(self):
        self.record(99)
        for status in ("pending", "blocked"):
            with self.subTest(status=status):
                self.ledger["candidates"][0]["status"] = status
                self.save()
                verdict = evaluate_model_loop(self.context)
                self.assertEqual(verdict["action"], "continue")
                self.assertEqual(verdict["directive"], "rollback")
                with self.assertRaisesRegex(ContractError, "requires continue"):
                    commit_result(self.context, self.output())
                self.assertFalse(self.context.result_path.exists())

    def test_complete_search_can_stop_after_one_test(self):
        self.ledger["candidates"] = [self.trial("H1")]
        self.record()
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["stop_reason"], "candidates_exhausted")
        result = negative_result(self.context, status="exhausted", detail="tested all", turns_used=1, runtime="fixture")
        self.assertEqual(result, read_json(self.context.result_path))

    def test_prefill_or_card_without_profile_is_unknown_not_exhausted(self):
        brief = self.context.brief
        brief["identity"]["hardware"]["nodes"].append({"host": "prefill", "cards": [1]})
        self.ledger["candidates"] = []
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["action"], "continue")
        self.assertIsNone(read_json(self.directory / "decision-receipt.json")["candidates_remaining"])

    def test_prose_estimate_is_not_test_evidence(self):
        self.ledger["candidates"][0].update(status="tested", evidence=["workflow/profile.md"])
        self.save()
        with self.assertRaisesRegex(ContractError, "trial JSON"):
            evaluate_model_loop(self.context)

    def test_missing_trial_raw_artifact_is_rejected(self):
        self.ledger["candidates"] = [self.trial("H1")]
        (self.directory / "H1.log").unlink()
        self.save()
        with self.assertRaisesRegex(ContractError, "missing or empty"):
            evaluate_model_loop(self.context)

    def test_candidate_cannot_disappear_between_decisions(self):
        evaluate_model_loop(self.context)
        self.ledger["candidates"] = []
        self.save()
        with self.assertRaisesRegex(ContractError, "remove previously registered"):
            evaluate_model_loop(self.context)

    def test_goal_reached_can_stop_with_other_candidates(self):
        self.record(106)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "goal_reached")
        validate_model_stop(self.context, self.output())

    def test_budget_uses_context_clock_and_reserves_cleanup(self):
        with patch.object(KernelContext, "remaining", return_value=100):
            self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "budget")
            validate_model_stop(self.context, self.output())
        with self.assertRaisesRegex(ContractError, "actual deadline"):
            validate_model_stop(self.context, self.output())

    def test_budget_receipt_remains_valid_after_cleanup_crosses_deadline(self):
        state = self.context.start()
        self.context.brief["process"]["budget_control"] = {
            "version": 2, "plan_id": "plan", "allocation_id": "kernel",
            "max_rounds": 3, "max_s": 3600, "started_epoch": state["started_epoch"],
            "deadline_epoch": state["started_epoch"] + 3600}
        # Freeze the changed explicit business budget before opening its session.
        (self.context.workspace / ".kernel-local-session.json").unlink()
        self.context.start()
        self.context.brief["process"]["round_budget"] = {
            "plan_id": "plan", "plan_sha256": "a" * 64, "allocation_id": "kernel",
            "unit": "kernel_operator_e2e/v1",
            "assigned_rounds": 3, "attempt_limit": 6}
        (self.context.workspace / ".kernel-local-session.json").unlink()
        from domain_agents.kernel.checkpoints import begin_attempt
        begin_attempt(self.context, resume=False)
        with patch("domain_agents.kernel.context.time.time", return_value=state["started_epoch"] + 3601):
            self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "budget")
            validate_model_stop(self.context, self.output())
            self.assertLess(self.context.remaining(allow_expired=True), 0)
            self.assertEqual(self.context.remaining(), 120)

    def test_changed_evidence_or_history_or_decision_invalidates_stop(self):
        self.ledger["candidates"] = [self.trial("H1")]
        self.save()
        evaluate_model_loop(self.context)
        (self.directory / "H1.log").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stale"):
            validate_model_stop(self.context, self.output())
        evaluate_model_loop(self.context)
        self.record()
        self.save()
        with self.assertRaisesRegex(ContractError, "stale"):
            validate_model_stop(self.context, self.output())
        evaluate_model_loop(self.context)
        atomic_json(self.directory / "decision.json", {"action": "stop"})
        with self.assertRaisesRegex(ContractError, "replay"):
            validate_model_stop(self.context, self.output())

    def test_paths_outside_evidence_are_rejected(self):
        self.ledger["coverage"][0]["evidence"] = ["../escape.md"]
        self.save()
        with self.assertRaisesRegex(ContractError, "relative"):
            evaluate_model_loop(self.context)

    def test_ceiling_status_cannot_close_candidate(self):
        self.ledger["candidates"][0]["status"] = "REJECTED_BY_CEILING"
        self.save()
        with self.assertRaisesRegex(ContractError, "invalid candidate status"):
            evaluate_model_loop(self.context)

    def test_real_scope_or_source_exclusion_can_close_candidate(self):
        for status in ("out_of_scope", "unavailable_source"):
            self.ledger["candidates"][0].update(status=status, evidence=["workflow/profile.md"])
            self.save()
            self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "candidates_exhausted")

    def test_exceptional_delivery_does_not_require_stop(self):
        result = negative_result(self.context, status="needs_input", detail="source permission missing",
                                 turns_used=1, runtime="fixture")
        self.assertEqual(result["status"], "needs_input")

    def test_leased_model_cannot_skip_receipt_even_without_workflow_files(self):
        self.context.brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [0]}]}
        (self.directory / "candidates.json").unlink()
        (self.directory / "model-history.json").unlink()
        with self.assertRaisesRegex(ContractError, "workflow-evaluate stop"):
            validate_model_stop(self.context, {"status": "exhausted"})

    def test_incomparable_measurement_blocks_normal_delivery(self):
        self.record()
        self.history[0]["comparable"] = False
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["action"], "blocked")
        with self.assertRaises(ContractError):
            validate_model_stop(self.context, self.output())

    def test_cli_records_verified_continue(self):
        self.assertEqual(main(["--brief", str(self.brief_path), "--run-root", str(self.root), "workflow-evaluate"]), 0)
        self.assertEqual(read_json(self.directory / "decision.json")["action"], "continue")

    def test_positive_delivery_can_report_continue_and_stale_stop_as_process_gaps(self):
        evaluate_model_loop(self.context)
        for mutate in (False, True):
            if mutate:
                self.ledger['candidates'][0]['reason'] = 'updated search plan'
                self.save()
            warning = delivery_stop_report(self.context, {'status': 'partial'})
            self.assertEqual(warning[0]['code'], 'search_incomplete')
            with self.assertRaises(ContractError):
                delivery_stop_report(self.context, {'status': 'exhausted'})

    def test_launcher_continues_second_hotspot_in_same_session_and_shared_budget(self):
        owner, calls, cleanup_events = self, [], []
        self.ledger["candidates"] = [self.trial("H1"), {
            "id": "H2", "status": "pending", "reason": "small but editable"}]

        class FakeSDK:
            async def run_role(self, role, **kwargs):
                calls.append(kwargs)
                if len(calls) == 2:
                    owner.assertEqual(kwargs["resume"], "native-session")
                    owner.assertEqual(kwargs["max_turns"], 7)
                    owner.assertIsNone(kwargs["timeout_sec"])
                    owner.assertIsNone(calls[0]["timeout_sec"])
                    owner.ledger["candidates"][1] = owner.trial("H2")
                owner.record()
                owner.save()
                evaluate_model_loop(owner.context)
                # Simulate bypassing the CLI and writing an early result.
                data = owner.output()
                atomic_json(owner.context.result_path, data)
                return SimpleNamespace(status="completed", data=data, error=None,
                                       usage={"num_turns": 3 if len(calls) == 1 else 2},
                                       invocation_id=f"call-{len(calls)}", backend_session_id="native-session")

        async def cleanup(context):
            cleanup_events.append(len(calls))

        result = asyncio.run(invoke_kernel(brief_path=self.brief_path, run_root=self.root,
                             config_path=self.root / "fixture.yaml", run_dir=self.root / "run",
                             sdk=FakeSDK(), cleanup=cleanup))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.history), 2)
        self.assertEqual(cleanup_events, [2])
        self.assertEqual(result.usage["num_turns"], 5)
        receipt = read_json(self.context.evidence / "invocation_receipt.json")
        self.assertEqual(receipt["turns_used"], 5)
        self.assertEqual(len(receipt["invocations"]), 2)
        self.assertTrue((self.directory / "rejected-deliveries/001.json").is_file())

    def test_launcher_fails_without_session_or_remaining_turns_and_cleans_once(self):
        owner = self
        for session, turns in ((None, 3), ("native-session", 10)):
            with self.subTest(session=session, turns=turns), tempfile.TemporaryDirectory() as temp:
                brief_path, _ = create_fixture(Path(temp).resolve())
                context = KernelContext.load(brief_path, Path(temp).resolve())
                atomic_json(context.evidence / "workflow/model-history.json", [])
                events = []

                class FakeSDK:
                    async def run_role(self, role, **kwargs):
                        events.append("call")
                        data = result_object(context, status="exhausted", detail="too early", proposals=[],
                                             turns_used=1, runtime="fixture", budget_exhausted=False)
                        atomic_json(context.result_path, data)
                        return SimpleNamespace(status="completed", data=data, error=None,
                                               usage={"num_turns": turns}, invocation_id="early",
                                               backend_session_id=session)

                async def cleanup(context):
                    events.append("cleanup")

                with owner.assertRaisesRegex(ContractError, "premature model delivery"):
                    asyncio.run(invoke_kernel(brief_path=brief_path, run_root=Path(temp),
                                config_path=self.root / "fixture.yaml", run_dir=self.root / "run",
                                sdk=FakeSDK(), cleanup=cleanup))
                self.assertEqual(events, ["call", "cleanup"])
                self.assertFalse((context.evidence / "invocation_receipt.json").exists())
