"""Model-loop regressions with recorded files and a fake SDK, without NPU/API calls."""

import asyncio
import contextlib
import hashlib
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
from domain_agents.kernel.model_loop import evaluate_model_loop, validate_model_stop, start_operator, finish_operator, request_handoff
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
        self.write_anchor()
        self.history = []
        self.save()

    def write_anchor(self, metrics=None, accuracy=60.0, validity="VERIFIED", noise=None, samples=198,
                     max_out_len=3072, truncated=0):
        """D 段自测锚：aisbench-agent 同量具测得的 original 性能与 GPQA 准确率。"""
        (self.directory / "baseline").mkdir(exist_ok=True)
        (self.directory / "baseline/perf-report.json").write_text('{"perf": "raw"}', encoding="utf-8")
        (self.directory / "baseline/acc-report.json").write_text('{"accuracy": "raw"}', encoding="utf-8")
        anchor = {"schema_version": 1, "tool": "deploy-eval-v2",
                  "metrics": metrics or {"throughput_qps": 100},
                  "accuracy": {"value": accuracy, "num_samples": samples, "max_out_len": max_out_len,
                               "truncated_samples": truncated, "validity": validity,
                               "evidence": ["workflow/baseline/acc-report.json"]},
                  "evidence": ["workflow/baseline/perf-report.json"]}
        if noise is not None:
            anchor["noise_band_pct"] = noise
        atomic_json(self.directory / "baseline/anchor.json", anchor)

    def anchor_sha256(self):
        return hashlib.sha256((self.directory / "baseline/anchor.json").read_bytes()).hexdigest()

    def save(self):
        atomic_json(self.directory / "candidates.json", self.ledger)
        atomic_json(self.directory / "model-history.json", self.history)

    def trial(self, candidate_id):
        (self.directory / f"{candidate_id}.log").write_text("raw measurement", encoding="utf-8")
        atomic_json(self.directory / f"{candidate_id}.json", {
            "candidate_id": candidate_id, "outcome": "no_gain",
            "artifacts": [f"workflow/{candidate_id}.log"]})
        return {"id": candidate_id, "status": "tested", "reason": "measured no gain",
                "evidence": [f"workflow/{candidate_id}.json"]}

    def record(self, metric=100, accuracy=60.0, validity="VERIFIED", samples=198, max_out_len=3072, truncated=0):
        number = len(self.history) + 1
        (self.directory / f"acc-{number}.json").write_text('{"accuracy": "raw"}', encoding="utf-8")
        self.history.append({"round": number, "metrics": {"throughput_qps": metric},
                             "precision_pass": True, "service_stable": True,
                             "comparable": True, "load_verified": True,
                             "anchor_sha256": self.anchor_sha256(),
                             "accuracy": {"value": accuracy, "num_samples": samples, "max_out_len": max_out_len,
                                          "truncated_samples": truncated, "validity": validity,
                                          "evidence": [f"workflow/acc-{number}.json"]},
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

    def test_legacy_config_is_supported_but_conflicting_sections_are_rejected(self):
        self.configure({"max_rounds": 4}, section="tuning")
        self.assertEqual(load_config(self.context)["options"]["max_rounds"], 4)
        path = Path(self.context.brief["baseline_reference"]["launch"]["recipe_ref"])
        atomic_json(path, {"kernel": {}, "tuning": {}})
        with self.assertRaisesRegex(ContractError, "cannot coexist"):
            load_config(self.context)

    def test_accuracy_gate_boundary_keeps_at_threshold_and_rolls_back_beyond(self):
        # 双向对照：下降恰为阈值（3.0pp）保留；超阈值即便吞吐超噪声也按精度失败回退。
        self.record(103, accuracy=57.0)
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["directive"], "keep")
        self.assertEqual(verdict["best_round"], 1)
        self.assertEqual(verdict["accuracy_gate"]["rounds"][0]["pass"], True)
        self.assertAlmostEqual(verdict["accuracy_gate"]["rounds"][0]["drop_pp"], 3.0)
        self.history[0]["accuracy"]["value"] = 56.5
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["directive"], "rollback")
        self.assertEqual(verdict["best_round"], 0)
        self.assertEqual(verdict["accuracy_gate"]["rounds"][0]["pass"], False)
        self.assertEqual(verdict["consecutive_no_gain"], 1)

    def test_unverified_candidate_accuracy_fails_the_gate(self):
        self.record(110, accuracy=60.0, validity="UNVERIFIED")
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["directive"], "rollback")
        self.assertNotEqual(verdict["stop_reason"], "goal_reached")

    def test_accuracy_threshold_is_configurable_and_validated(self):
        self.configure({"accuracy_max_drop_pp": 5})
        self.record(103, accuracy=56.0)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "keep")
        self.configure({"accuracy_max_drop_pp": 0})
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "rollback")
        for value in (-1, None, "3", True):
            with self.subTest(value=value):
                self.configure({"accuracy_max_drop_pp": value})
                with self.assertRaises(ContractError):
                    load_config(self.context)
        self.configure({})
        self.assertEqual(load_config(self.context)["options"]["accuracy_max_drop_pp"], 3.0)

    def test_passing_precision_record_requires_whole_network_accuracy(self):
        self.record(103)
        del self.history[0]["accuracy"]
        self.save()
        with self.assertRaisesRegex(ContractError, "accuracy"):
            evaluate_model_loop(self.context)
        # 算子/集成精度已失败的轮不必再测整网精度（不部署 candidate）。
        self.history[0]["precision_pass"] = False
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "rollback")

    def test_model_measurements_require_a_verified_anchor(self):
        self.record(103)
        self.save()
        (self.directory / "baseline/anchor.json").unlink()
        with self.assertRaisesRegex(ContractError, "anchor"):
            evaluate_model_loop(self.context)
        self.write_anchor(validity="UNVERIFIED")
        with self.assertRaisesRegex(ContractError, "VERIFIED"):
            evaluate_model_loop(self.context)
        self.write_anchor(metrics={"request_throughput": 3.2})
        with self.assertRaisesRegex(ContractError, "judge metric"):
            evaluate_model_loop(self.context)
        # history 为空（F 段首次登记候选）时尚无测量，不要求锚。
        (self.directory / "baseline/anchor.json").unlink()
        self.history = []
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["action"], "continue")

    def test_truncated_anchor_is_rejected_and_threshold_is_inclusive(self):
        # 真机 Qwen3-0.6B GPQA 实例：max_out_len=512 时 194/198 截断在思考中途，读数为随机水平。
        self.record(103)
        self.save()
        self.write_anchor(truncated=194, max_out_len=512)
        with self.assertRaisesRegex(ContractError, "truncated"):
            evaluate_model_loop(self.context)
        # 双向对照：恰为阈值（缺省 5%）可作锚，超出一个样本即拒收。
        limit = 198 * 5 // 100  # 9 个样本＝4.55% ≤ 5%
        self.write_anchor(truncated=limit)
        self.history[0]["anchor_sha256"] = self.anchor_sha256()
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "keep")
        self.configure({"accuracy_max_truncated_pct": 4})
        with self.assertRaisesRegex(ContractError, "truncated"):
            evaluate_model_loop(self.context)

    def test_truncated_candidate_fails_the_gate_instead_of_blocking(self):
        # 候选输出失控写满长度是劣化症状：按精度失败回退，不拒收（拒收会让这类失败无法记账）。
        self.record(110, truncated=50)
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["directive"], "rollback")
        self.assertEqual(verdict["accuracy_gate"]["rounds"][0]["pass"], False)
        self.assertAlmostEqual(verdict["accuracy_gate"]["rounds"][0]["truncated_pct"], 50 / 198 * 100)
        self.assertNotEqual(verdict["stop_reason"], "goal_reached")
        self.history[0]["accuracy"]["truncated_samples"] = 0
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["accuracy_gate"]["rounds"][0]["pass"], True)

    def test_accuracy_requires_matching_max_out_len_and_valid_truncation_count(self):
        self.record(103, max_out_len=1024)
        self.save()
        with self.assertRaisesRegex(ContractError, "max_out_len"):
            evaluate_model_loop(self.context)
        for field, value in (("max_out_len", None), ("max_out_len", 0), ("truncated_samples", None),
                             ("truncated_samples", -1), ("truncated_samples", 199), ("truncated_samples", 1.0)):
            with self.subTest(**{field: value}):
                self.history[0]["accuracy"].update(max_out_len=3072, truncated_samples=0)
                self.history[0]["accuracy"][field] = value
                self.save()
                with self.assertRaisesRegex(ContractError, field):
                    evaluate_model_loop(self.context)
        for value in (-1, 101, None, "5"):
            with self.subTest(accuracy_max_truncated_pct=value):
                self.configure({"accuracy_max_truncated_pct": value})
                with self.assertRaises(ContractError):
                    load_config(self.context)

    def test_anchor_replaces_spine_baseline_and_rescales_judge(self):
        # 自测锚 200（脊柱基线 100、judge 105）：目标等比换算为 210，收益相对锚计算。
        self.write_anchor(metrics={"throughput_qps": 200}, noise=2)
        self.record(206)
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertEqual(verdict["action"], "continue")
        self.assertEqual(verdict["directive"], "keep")
        self.assertAlmostEqual(verdict["cumulative_gain_pct"], 3.0)
        effective = read_json(self.directory / "effective-kernel-config.json")
        self.assertAlmostEqual(effective["judge"]["value"], 210)
        self.assertEqual(self.context.brief["baseline_reference"]["metrics"]["throughput_qps"], 100)
        # 锚噪声 2 大于 brief 噪声 1：1.5% 的增益落在噪声内，只能暂留。
        self.history[0]["metrics"]["throughput_qps"] = 203
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "tentative")
        self.history[0]["metrics"]["throughput_qps"] = 211
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "goal_reached")
        validate_model_stop(self.context, self.output())

    def test_changed_anchor_or_accuracy_evidence_invalidates_stop(self):
        self.record(106)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "goal_reached")
        validate_model_stop(self.context, self.output())
        (self.directory / "acc-1.json").write_text('{"accuracy": "edited"}', encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stale"):
            validate_model_stop(self.context, self.output())
        evaluate_model_loop(self.context)
        validate_model_stop(self.context, self.output())
        # 就地重建锚：既有记录绑定的是旧锚，判定与交卷核验都拒绝（不止于 receipt 过期）。
        self.write_anchor(accuracy=61.0)
        with self.assertRaisesRegex(ContractError, "anchor_sha256"):
            validate_model_stop(self.context, self.output())
        with self.assertRaisesRegex(ContractError, "anchor_sha256"):
            evaluate_model_loop(self.context)

    def test_history_records_are_bound_to_the_anchor_they_were_measured_against(self):
        self.record(106)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "goal_reached")
        for value in (None, "0" * 64):
            with self.subTest(anchor_sha256=value):
                self.history[0]["anchor_sha256"] = value
                self.save()
                with self.assertRaisesRegex(ContractError, "frozen"):
                    evaluate_model_loop(self.context)
        # 未过算子/集成精度的轮也属于该锚下的历史，同样绑定。
        self.history[0].update(anchor_sha256=self.anchor_sha256(), precision_pass=False)
        self.save()
        self.assertEqual(evaluate_model_loop(self.context)["directive"], "rollback")

    def test_accuracy_gate_tolerates_float_error_and_requires_matching_sample_count(self):
        # 64.4 与 61.4 落在不同二进制阶，舍入误差不抵消：差值比 3.0 大一个 ulp，
        # 恰在阈值上的下降仍应通过。
        self.write_anchor(accuracy=64.4)
        self.record(103, accuracy=61.4)
        self.save()
        verdict = evaluate_model_loop(self.context)
        self.assertTrue(64.4 - 61.4 > 3.0)
        self.assertEqual(verdict["accuracy_gate"]["rounds"][0]["pass"], True)
        self.assertEqual(verdict["directive"], "keep")
        # 子集或不同样本数的读数不可比：拒绝判定而不是计入精度门。
        self.history[0]["accuracy"]["num_samples"] = 100
        self.save()
        with self.assertRaisesRegex(ContractError, "not comparable"):
            evaluate_model_loop(self.context)
        for value in (None, 0, 198.0, True):
            with self.subTest(num_samples=value):
                self.history[0]["accuracy"]["num_samples"] = value
                self.save()
                with self.assertRaisesRegex(ContractError, "num_samples"):
                    evaluate_model_loop(self.context)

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
        self.context.start()
        with patch("domain_agents.kernel.context.time.time", return_value=self.context.start()["started_epoch"] + 3601):
            self.assertEqual(evaluate_model_loop(self.context)["stop_reason"], "budget")
            validate_model_stop(self.context, self.output())
            with self.assertRaisesRegex(ContractError, "expired"):
                self.context.remaining()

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
                    owner.assertLessEqual(kwargs["timeout_sec"], calls[0]["timeout_sec"])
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
