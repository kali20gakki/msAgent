"""Standalone support tests; no SDK, NPU or orchestrator fixture required."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from domain_agents.kernel.artifacts import inspect_output, pack
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import (
    ContractError,
    atomic_json,
    check_brief,
    read_json,
)
from domain_agents.kernel.delivery import (
    baseline_files,
    deliver,
    negative_result,
    result_object,
)
from domain_agents.kernel.iterations import best_label, restore
from domain_agents.kernel.package import apply_package
from domain_agents.kernel.source_git import BEST, SourceGit, tag
from domain_agents.kernel.testing import prepare, self_test


def create_fixture(root: Path) -> tuple[Path, str]:
    workspace = root / "domains/kernel/c0-r1"
    source = workspace / "source"
    source.mkdir(parents=True)
    (source / "kernel.py").write_text("FACTOR = 1\n", encoding="utf-8")
    worker = source / "fixture_test.py"
    reference = root / "inputs/reference.py"
    reference.parent.mkdir(parents=True)
    reference.write_text("# Independent golden fixture\n", encoding="utf-8")
    reference_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    worker.write_text(
        "import argparse,hashlib,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('result');a=p.parse_args()\n"
        "scope={};exec(Path('kernel.py').read_text(),scope)\n"
        "files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').iterdir() if p.is_file()}\n"
        "impl={'source_files':files,'loaded_files':{str(Path('kernel.py').resolve()):files['kernel.py']},'fallback':False}\n"
        "value={'implementation':impl}\n"
        "case={'id':'case-1','shape':[4],'dtype':'fixture'}\n"
        "if a.kind=='accuracy':\n"
        f" value.update(precision='pass', reference_sha256={reference_sha!r}, cases=[dict(case,precision='pass',max_abs_error=0,reference_abs_max=1)])\n"
        "if a.kind=='perf':\n"
        " value['cases']=[dict(case,warmup_runs=1,samples_us=[100.0/scope['FACTOR']]*3,paired_baseline_samples_us=[100.0]*3)]\n"
        " base=Path('../evidence/tests/baseline/source.json')\n"
        " if base.is_file(): value['baseline_source_files']=json.loads(base.read_text())\n"
        "Path(a.result).write_text(json.dumps(value))\n", encoding="utf-8")
    ref = "inputs/kernel_context.json"
    plan = {"local_profile": "kernel-local-v0.2", "execution_mode": "cpu_fixture",
            "source_dir": "source", "files": ["kernel.py", "fixture_test.py", "new.py"],
            "implementation_kind": "python", "runtime_files": ["source/kernel.py"],
            "reference_file": str(reference), "reference_sha256": reference_sha,
            "cases": [{"id": "case-1", "shape": [4], "dtype": "fixture", "atol": 0, "rtol": 0}],
            "command_timeout_sec": 5,
            "measurement_protocol": {"unit": "us", "metric": "kernel_avg_us", "synthetic": True,
                                     "shape": [4], "dtype": "fixture", "warmup": 1, "repeat": 3},
            "effective": {"argv": [sys.executable, "fixture_test.py", "effective", "{result_path}"]},
            "accuracy": {"argv": [sys.executable, "fixture_test.py", "accuracy", "{result_path}"]},
            "perf": {"argv": [sys.executable, "fixture_test.py", "perf", "{result_path}"]}}
    atomic_json(root / ref, plan)
    prefix = "domains/kernel/c0-r1"
    resolved = root / "inputs/resolved.json"
    atomic_json(resolved, {"fixture": True})
    brief = {"schema_version": "1.4", "brief_id": "brief-KERNEL-c0-r1", "run_id": "kernel-cpu-demo",
             "domain": "kernel", "entry": "first", "cycle": {"macro_cycle": 0, "round": 1},
             "caller": "spine:tuner_orchestrator@cpu-fixture", "identity": {
                 "model": {"name": "cpu-fixture", "path": str(root / "model")},
                 "framework": {"name": "vllm-ascend", "versions": {
                     "vllm": "fixture", "vllm_ascend": "fixture", "torch_npu": "fixture", "cann": "fixture"}},
                 "hardware": {"topology": "single_node", "nodes": [
                     {"host": "localhost", "role": "head", "npu": "synthetic-not-present", "cards": [0]}]}},
             "objective": {"user_goal": {"declared": False}, "maximize": "throughput_qps",
                           "constraints": {"golden_pass_required": True,
                                           "no_regression_axes": [], "forbidden_changes": ["tp_degree"],
                                           "latency_slo": {}}},
             "workload": {"isl": 1, "osl": 1, "conc": 1, "anchor_point": "localhost:cards-0"},
             "baseline_reference": {"effective_config": {"serving_flags": {}, "env": {},
                 "launch_recipe": str(resolved), "code_edits": []},
                 "launch": {"argv": ["fixture-only"], "env": {}, "recipe_ref": str(resolved), "multi_node": None},
                 "metrics": {"synthetic_fixture_axis": 1.0}, "noise_band_pct": 0, "artifacts_dir": str(root / "baseline")},
             "measurement_protocol": {"judge": {"metric": "throughput_qps", "op": ">=", "value": 0},
                 "scoring": "same-window same-machine pair, median of 3", "warmup_runs": 1,
                 "measure_runs": 3, "golden_check": True, "bench_protocol": {"tool": "synthetic-fixture"},
                 "note": "synthetic CPU fixture, not E2E/NPU"},
             "resource_grant": None, "shared_evidence": {"prior_artifacts": [str(root / ref), str(reference)]},
             "process": {"workspace_dir": prefix, "result_path": f"{prefix}/result.json",
                         "scratch_dir": f"{prefix}/scratch", "evidence_dir": f"{prefix}/evidence",
                         "read_only_paths": [str(root / "inputs")], "deadline_wall_clock_s": 60,
                         "budget": {"max_turns": 10}, "time_budget": None,
                         "prior_state": None}}
    path = root / "handoff_brief.json"
    atomic_json(path, brief)
    return path, ref


class KernelSupportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # resolve() 先行：Windows 的 8.3 短路径形态与 KernelContext 内部的
        # resolve() 结果不一致会让路径断言恒假
        self.root = Path(self.tmp.name).resolve()
        self.brief_path, self.ref = create_fixture(self.root)
        self.context = KernelContext.load(self.brief_path, self.root)

    def change(self):
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 2\n", encoding="utf-8")

    def measure_pair(self):
        prepare(self.context, self.ref)
        self.assertTrue(self_test(self.context, self.ref, "baseline", allow_execution=True)["ok"])
        self.change()
        self.assertTrue(self_test(self.context, self.ref, "candidate-001", allow_execution=True)["ok"])

    def test_brief_and_paths(self):
        self.assertEqual(self.context.workspace, self.root / "domains/kernel/c0-r1")
        self.assertTrue(check_brief(self.context.brief))
        with self.assertRaises(ContractError):
            self.context.writable("../../../escape")

    def test_strict_json(self):
        path = self.root / "bad.json"
        for text in ("[]", '{"x": NaN}', '{"x": Infinity}'):
            path.write_text(text)
            with self.assertRaises(ContractError):
                read_json(path)

    def test_escape_and_readonly(self):
        for key, value in (("workspace_dir", "../outside"),
                           ("evidence_dir", "outside"),
                           ("read_only_paths", ["domains"])):
            brief = read_json(self.brief_path)
            brief["process"][key] = value
            atomic_json(self.brief_path, brief)
            with self.assertRaises(ContractError):
                KernelContext.load(self.brief_path, self.root)
            self.brief_path, self.ref = self._reset()

    def _reset(self):
        # Restore only this test's owned fixture, never production files.
        brief = dict(self.context.brief)
        atomic_json(self.brief_path, brief)
        return self.brief_path, self.ref

    def test_context_must_be_referenced(self):
        with self.assertRaises(ContractError):
            self.context.plan("elsewhere.json")

    def test_requires_execution_opt_in(self):
        with self.assertRaises(ContractError):
            self_test(self.context, self.ref, "baseline")

    def test_hardware_requires_grant(self):
        plan = read_json(self.root / self.ref)
        plan["execution_mode"] = "single_node_npu"
        atomic_json(self.root / self.ref, plan)
        with self.assertRaises(ContractError):
            self_test(self.context, self.ref, "baseline", allow_execution=True, host="localhost")

    def test_prepare_is_not_overwritten(self):
        prepare(self.context, self.ref)
        with self.assertRaises(ContractError):
            prepare(self.context, self.ref)

    def test_baseline_source_cannot_change(self):
        prepare(self.context, self.ref)
        self.change()
        with self.assertRaises(ContractError):
            self_test(self.context, self.ref, "baseline", allow_execution=True)

    def test_candidate_needs_baseline(self):
        prepare(self.context, self.ref)
        with self.assertRaises(ContractError):
            self_test(self.context, self.ref, "candidate-001", allow_execution=True)

    def test_plan_change_invalidates_snapshot(self):
        prepare(self.context, self.ref)
        plan = read_json(self.root / self.ref)
        plan["measurement_protocol"]["shape"] = [8]
        atomic_json(self.root / self.ref, plan)
        with self.assertRaises(ContractError):
            self_test(self.context, self.ref, "baseline", allow_execution=True)

    def test_successful_package(self):
        self.measure_pair()
        measured = read_json(self.context.evidence / "tests/candidate-001/validation.json")
        self.assertEqual(measured["stop_evaluation"]["action"], "continue")
        raw = read_json(self.context.evidence / "tests/candidate-001/stop-skill-verdict.json")
        self.assertEqual(raw["action"], "stop")
        report = pack(self.context, self.ref, "candidate-001", summary="fixture change")
        self.assertEqual(report["internal_validation"]["latency_reduction_pct"], 50)
        self.assertEqual(report["internal_validation"]["latency_speedup_pct"], 100)
        self.assertFalse(report["internal_validation"]["e2e_measured"])
        self.assertEqual([f["path"] for f in report["files"]], ["kernel.py"])
        self.assertFalse(self.context.result_path.exists())
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "candidate-001", summary="duplicate")

    def test_restore_uses_measured_copy_when_git_is_missing(self):
        self.measure_pair()
        measured = read_json(self.context.evidence / "tests/candidate-001/validation.json")
        self.assertIn("source_commit", measured)
        # Retain the history for diagnosis, but make it unavailable to restore.
        (self.context.evidence / "operator.git").rename(self.context.evidence / "operator.git.saved")
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 3\n")
        recovered = restore(self.context, self.ref, "candidate-001")
        self.assertFalse(recovered["runtime_revalidation_required"])
        self.assertIn("FACTOR = 2", (self.context.workspace / "source/kernel.py").read_text())
        self.assertNotIn("source_commit", recovered)

    def test_negative_gain_restores_baseline_and_cannot_deliver(self):
        prepare(self.context, self.ref)
        self_test(self.context, self.ref, "baseline", allow_execution=True)
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 0.5\n")
        result = self_test(self.context, self.ref, "candidate-001", allow_execution=True)
        self.assertTrue(result["ok"])
        self.assertFalse(result["selection"]["kept"])
        self.assertEqual(best_label(self.context), "baseline")
        self.assertIn("FACTOR = 1", (self.context.workspace / "source/kernel.py").read_text())
        self.assertFalse(result["restore"]["runtime_revalidation_required"])
        self.assertNotIn("error", result["stop_evaluation"])
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "candidate-001", summary="regression")

    def test_later_regression_restores_previous_best(self):
        self.measure_pair()
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 1.5\n")
        result = self_test(self.context, self.ref, "candidate-002", allow_execution=True)
        self.assertFalse(result["selection"]["kept"])
        self.assertEqual(best_label(self.context), "candidate-001")
        self.assertIn("FACTOR = 2", (self.context.workspace / "source/kernel.py").read_text())
        history = SourceGit.open(self.context)
        self.assertEqual(result["source_commit"], history.oid(tag("candidate-002")))
        self.assertEqual(result["restore"]["rollback_commit"], history.oid("HEAD"))
        self.assertEqual(history.oid("HEAD^"), result["source_commit"])
        self.assertEqual(history.oid(BEST), history.oid(tag("candidate-001")))
        report = pack(self.context, self.ref, "candidate-001", summary="retained best")
        self.assertTrue((self.context.workspace / report["evidence"][-1]).is_file())

    def test_accuracy_failure_restores_best_and_skips_performance(self):
        self.measure_pair()
        worker = self.context.workspace / "source/fixture_test.py"
        worker.write_text(worker.read_text().replace("precision='pass'", "precision='fail'"))
        result = self_test(self.context, self.ref, "candidate-002", allow_execution=True)
        self.assertFalse(result["ok"])
        self.assertNotIn("perf", [s["stage"] for s in result["steps"]])
        self.assertEqual(best_label(self.context), "candidate-001")
        self.assertNotIn("precision='fail'", worker.read_text())

    def test_small_positive_gain_is_retained_without_stability_claim(self):
        brief = read_json(self.brief_path)
        brief["baseline_reference"]["noise_band_pct"] = 5
        atomic_json(self.brief_path, brief)
        self.context = KernelContext.load(self.brief_path, self.root)
        prepare(self.context, self.ref)
        self_test(self.context, self.ref, "baseline", allow_execution=True)
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 1.001\n")
        result = self_test(self.context, self.ref, "candidate-001", allow_execution=True)
        self.assertTrue(result["selection"]["kept"])
        self.assertFalse(result["selection"]["stable_gain"])
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 1.002\n")
        second = self_test(self.context, self.ref, "candidate-002", allow_execution=True)
        self.assertTrue(second["selection"]["kept"])
        self.assertEqual(second["stop_evaluation"]["action"], "rollback_and_stop")
        self.assertEqual(best_label(self.context), "candidate-002")

    def test_explicit_candidate_exhaustion_still_stops_after_gain(self):
        self.measure_pair()
        from domain_agents.kernel.stopping import evaluate
        plan = self.context.plan(self.ref)
        plan["candidates"] = {"remaining": [], "exhausted": ["tested mechanism"]}
        summary = read_json(self.context.evidence / "tests/candidate-001/validation.json")
        self.assertEqual(evaluate(self.context, plan, summary)["action"], "rollback_and_stop")

    def test_harness_cannot_omit_cases_or_runtime_fingerprint(self):
        # A new workspace is required after changing the frozen baseline.
        for original, replacement in (("cases=[dict(case,", "cases=[dict(case,id='wrong',"),
                                      ("'fallback':False", "'fallback':True")):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                path, ref = create_fixture(root)
                target = root / "domains/kernel/c0-r1/source/fixture_test.py"
                target.write_text(target.read_text().replace(original, replacement))
                context = KernelContext.load(path, root)
                prepare(context, ref)
                result = self_test(context, ref, "baseline", allow_execution=True)
                self.assertFalse(result["ok"])

    def test_new_files_are_in_cumulative_package_and_restored(self):
        self.measure_pair()
        new = self.context.workspace / "source/new.py"
        new.write_text("VALUE = 1\n")
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 3\n")
        result = self_test(self.context, self.ref, "candidate-002", allow_execution=True)
        self.assertTrue(result["selection"]["kept"])
        report = pack(self.context, self.ref, "candidate-002", summary="new source")
        self.assertEqual({f["path"] for f in report["files"]}, {"kernel.py", "new.py"})
        restore(self.context, self.ref, "baseline")
        self.assertFalse(new.exists())
        directory = self.context.evidence / "packages/candidate-002"
        apply_package(directory, self.context.workspace / "source")
        self.assertTrue(new.exists())
        apply_package(directory, self.context.workspace / "source", reverse=True)
        self.assertFalse(new.exists())

    def test_deleted_and_binary_files_roundtrip_without_changing_domain_schema(self):
        plan = read_json(self.root / self.ref)
        plan["files"].extend(["old.bin", "new.bin"])
        atomic_json(self.root / self.ref, plan)
        source = self.context.workspace / "source"
        (source / "old.bin").write_bytes(b"\xff\x00before")
        self.measure_pair()
        (source / "old.bin").unlink()
        (source / "new.bin").write_bytes(b"\xff\x00after")
        (source / "kernel.py").write_text("FACTOR = 3\n")
        self.assertTrue(self_test(self.context, self.ref, "candidate-002", allow_execution=True)["ok"])
        report = pack(self.context, self.ref, "candidate-002", summary="binary and delete")
        self.assertEqual({f["operation"] for f in report["files"]}, {"modify", "delete", "add"})
        directory = self.context.evidence / "packages/candidate-002"
        restore(self.context, self.ref, "baseline")
        apply_package(directory, source)
        self.assertFalse((source / "old.bin").exists())
        self.assertEqual((source / "new.bin").read_bytes(), b"\xff\x00after")
        apply_package(directory, source, reverse=True)
        self.assertEqual((source / "old.bin").read_bytes(), b"\xff\x00before")
        self.assertFalse((source / "new.bin").exists())

    def test_missing_build_alignment_and_changed_reference_are_rejected(self):
        plan = read_json(self.root / self.ref)
        plan["implementation_kind"] = "compiled"
        atomic_json(self.root / self.ref, plan)
        with self.assertRaisesRegex(ContractError, "build"):
            prepare(self.context, self.ref)

        plan["build"] = {"argv": [sys.executable, "-c", "pass"]}
        plan["runtime_files"] = ["runtime/kernel.so"]
        atomic_json(self.root / self.ref, plan)
        with self.assertRaisesRegex(ContractError, "alignment"):
            prepare(self.context, self.ref)
        plan["implementation_kind"] = "python"
        (self.root / "inputs/reference.py").write_text("changed")
        atomic_json(self.root / self.ref, plan)
        with self.assertRaisesRegex(ContractError, "reference"):
            prepare(self.context, self.ref)

    def test_compiled_pipeline_binds_build_load_and_alignment(self):
        plan = read_json(self.root / self.ref)
        plan.update(implementation_kind="compiled", runtime_files=["runtime/kernel.so"])
        plan["build"] = {"argv": [sys.executable, "fixture_test.py", "build", "{result_path}"]}
        plan["align"] = {"argv": [sys.executable, "fixture_test.py", "align", "{result_path}"]}
        atomic_json(self.root / self.ref, plan)
        worker = self.context.workspace / "source/fixture_test.py"
        code = worker.read_text().replace(
            "scope={};exec", "runtime=Path('../runtime/kernel.so');runtime.parent.mkdir(exist_ok=True)\n"
            "if a.kind=='build': runtime.write_bytes(Path('kernel.py').read_bytes())\n"
            "scope={};exec")
        code = code.replace("{str(Path('kernel.py').resolve()):files['kernel.py']}",
                            "{str(runtime.resolve()):hashlib.sha256(runtime.read_bytes()).hexdigest()}")
        code = code.replace("if a.kind=='accuracy':", "if a.kind in ('accuracy','align'):")
        code = code.replace("Path(a.result).write_text", "if a.kind=='build': value={'source_files':files,'artifacts':impl['loaded_files']}\nPath(a.result).write_text")
        worker.write_text(code)
        self.measure_pair()
        measured = read_json(self.context.evidence / "tests/candidate-001/validation.json")
        self.assertEqual([s["stage"] for s in measured["steps"]], ["build", "effective", "align", "accuracy", "perf"])
        self.assertIn("align", measured)
        pack(self.context, self.ref, "candidate-001", summary="compiled fixture")

    def test_prior_edit_inventory_is_complete_and_hash_bound(self):
        self.measure_pair()
        self.context.brief["baseline_reference"]["effective_config"]["code_edits"] = [
            {"path": "prior.py", "sha256": hashlib.sha256(b"prior").hexdigest()}]
        plan = self.context.plan(self.ref)
        with self.assertRaisesRegex(ContractError, "baseline_inventory_file"):
            baseline_files(self.context, plan)
        inventory = self.root / "inputs/inventory.json"
        atomic_json(inventory, {"files": [{"path": "prior.py", "sha256": hashlib.sha256(b"prior").hexdigest(), "content": "prior"}]})
        self.context.brief["shared_evidence"]["prior_artifacts"].append(str(inventory))
        plan["baseline_inventory_file"] = str(inventory)
        self.assertEqual(baseline_files(self.context, plan)[0]["content"], "prior")
        atomic_json(inventory, {"files": []})
        with self.assertRaisesRegex(ContractError, "exactly cover"):
            baseline_files(self.context, plan)

    def test_accuracy_tolerances_and_sample_count_are_enforced(self):
        for original, replacement in (("max_abs_error=0", "max_abs_error=2"),
                                      ("files['kernel.py']},'fallback'", "'0'*64},'fallback'"),
                                      ("samples_us=[100.0/scope['FACTOR']]*3", "samples_us=[100.0/scope['FACTOR']]")):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                path, ref = create_fixture(root)
                worker = root / "domains/kernel/c0-r1/source/fixture_test.py"
                worker.write_text(worker.read_text().replace(original, replacement))
                context = KernelContext.load(path, root)
                prepare(context, ref)
                self.assertFalse(self_test(context, ref, "baseline", allow_execution=True)["ok"])

    def test_same_window_baseline_drift_rejects_candidate(self):
        self.measure_pair()
        worker = self.context.workspace / "source/fixture_test.py"
        worker.write_text(worker.read_text().replace("paired_baseline_samples_us=[100.0]", "paired_baseline_samples_us=[120.0]"))
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 3\n")
        measured = self_test(self.context, self.ref, "candidate-002", allow_execution=True)
        self.assertFalse(measured["ok"])
        self.assertIn("baseline drift", measured["error"])
        self.assertEqual(best_label(self.context), "candidate-001")

    def test_bad_template_cannot_publish_unrelated_patch(self):
        self.measure_pair()
        proposal = self.proposal()
        result = result_object(self.context, status="completed", detail="bad template",
            proposals=["evidence/packages/candidate-001/proposal.json"], turns_used=0,
            runtime="unit-test", budget_exhausted=False)
        atomic_json(self.context.workspace / "proposal-template.json", proposal)
        atomic_json(self.context.workspace / "result-template.json", result)
        with self.assertRaisesRegex(ContractError, "measured source"):
            pack(self.context, self.ref, "candidate-001", summary="mismatch",
                 proposal_template="proposal-template.json", result_template="result-template.json")
        self.assertFalse(self.context.result_path.exists())

    def test_unsafe_proposal_path_is_rejected(self):
        proposal = self.proposal()
        proposal["change"]["files"][0]["path"] = "../outside.py"
        atomic_json(self.context.workspace / "proposal.json", proposal)
        result = result_object(self.context, status="completed", detail="bad path", proposals=["proposal.json"],
                               turns_used=0, runtime="unit-test", budget_exhausted=False)
        self.assertFalse(inspect_output(self.context, result)["contract_validated"])

    def test_all_unreadable_proposals_fail_validation_and_cli(self):
        result = result_object(self.context, status="completed", detail="missing", proposals=["missing.json"],
                               turns_used=0, runtime="unit-test", budget_exhausted=False)
        atomic_json(self.context.result_path, result)
        check = inspect_output(self.context)
        self.assertFalse(check["contract_validated"])
        self.assertEqual(check["readable_proposal_count"], 0)
        p = subprocess.run([sys.executable, "-m", "domain_agents.kernel", "--brief", str(self.brief_path),
                            "--run-root", str(self.root), "validate-output"], capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 1, p.stderr)

    def test_stale_source_rejected(self):
        self.measure_pair()
        (self.context.workspace / "source/kernel.py").write_text("FACTOR = 3\n")
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "candidate-001", summary="stale")

    def test_accuracy_failure_skips_perf(self):
        plan = read_json(self.root / self.ref)
        plan["accuracy"]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]
        atomic_json(self.root / self.ref, plan)
        prepare(self.context, self.ref)
        result = self_test(self.context, self.ref, "baseline", allow_execution=True)
        self.assertFalse(result["ok"])
        self.assertEqual([s["stage"] for s in result["steps"]], ["effective", "accuracy"])

    def test_timeout_failure(self):
        plan = read_json(self.root / self.ref)
        plan["command_timeout_sec"] = 0.15
        plan["accuracy"]["argv"] = [sys.executable, "-c", "import time;time.sleep(5)"]
        atomic_json(self.root / self.ref, plan)
        prepare(self.context, self.ref)
        result = self_test(self.context, self.ref, "baseline", allow_execution=True)
        self.assertFalse(result["ok"])
        self.assertTrue(result["steps"][-1]["timed_out"])

    def test_legacy_elapsed_deadline_does_not_limit_execution(self):
        state = self.context.start()
        state["started_epoch"] -= 1000
        atomic_json(self.context.workspace / ".kernel-local-session.json", state)
        self.assertEqual(self.context.remaining(), float("inf"))

    def proposal(self):
        return {"id": "p1", "priority": 1, "title": "fixture", "kind": "files",
                "change": {"serving_flags": {}, "env": {},
                           "files": [{"path": "kernel.py", "sha256": "a"*64}]},
                "rationale": "fixture", "evidence_refs": [],
                "expected_effect": {"metric": "kernel_avg_us", "delta_pct": -1,
                                    "confidence": "low", "conditions": "fixture"},
                "internal_validation": {"self_tested": False, "protocol": None, "observed": None},
                "reversible": True, "artifacts": []}

    def test_partial_proposals_and_bad_iteration_nonblocking(self):
        atomic_json(self.context.workspace / "good.json", self.proposal())
        result = result_object(self.context, status="partial", detail="fixture",
                               proposals=["good.json", "missing.json"], turns_used=0,
                               runtime="unit-test", budget_exhausted=True, iteration_log="missing-log.json")
        atomic_json(self.context.result_path, result)
        output = inspect_output(self.context)
        self.assertTrue(output["structurally_readable"])
        self.assertFalse(output["framework_accepted"])
        self.assertTrue(output["proposals"][0]["readable"])
        self.assertFalse(output["proposals"][1]["readable"])
        self.assertTrue(any("non-blocking" in w for w in output["warnings"]))

    def test_undeclared_source_rejected(self):
        (self.context.workspace / "source/foreign.py").write_text("pass\n")
        with self.assertRaises(ContractError):
            self.context.plan(self.ref)

    def test_baseline_cannot_be_packaged(self):
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "baseline", summary="invalid")

    def test_template_output(self):
        self.measure_pair()
        proposal = self.proposal()
        content = (self.context.workspace / "source/kernel.py").read_bytes().decode("utf-8")
        proposal["change"]["files"] = [{"path": "kernel.py", "sha256": hashlib.sha256(content.encode()).hexdigest(), "content": content}]
        result = result_object(self.context, status="partial", detail="fixture template only",
                               proposals=["evidence/packages/candidate-001/proposal.json"],
                               turns_used=0, runtime="unit-test", budget_exhausted=True)
        atomic_json(self.context.workspace / "proposal-template.json", proposal)
        atomic_json(self.context.workspace / "result-template.json", result)
        report = pack(self.context, self.ref, "candidate-001", summary="fixture",
                      proposal_template="proposal-template.json", result_template="result-template.json")
        self.assertTrue(report["result_check"]["structurally_readable"])
        self.assertFalse(report["result_check"]["framework_accepted"])
        self.assertEqual(read_json(self.context.result_path), result)

    def deliver_pair(self):
        self.measure_pair()
        return deliver(self.context, self.ref, "candidate-001", summary="fixture change",
                       rationale="synthetic test only", expected_metric="kernel_avg_us",
                       expected_delta_pct=-50, conditions="synthetic", turns_used=0, runtime="unit-test")

    def test_claimed_latency_rides_along_when_the_agent_measured_it(self):
        """自跑过 E2E pair 的代理可用契约位交 TTFT/TPOT，不必自造顶层键。

        真机 115 的那轮就是自造了 `single_op_validation` 装这些数——表外键
        被验账器拒收，真测出来的延迟数字连带整卷一起被拒。
        """
        self.measure_pair()
        latency = {"ttft_ms": 101.3, "tpot_ms": 10.9,
                   "baseline_ttft_ms": 110.2, "baseline_tpot_ms": 10.65,
                   "ttft_reduction_pct": 8.1, "tpot_reduction_pct": -2.3,
                   "measured_vs": "same-window sequential pair"}
        result = deliver(self.context, self.ref, "candidate-001", summary="fixture change",
                         rationale="synthetic test only", expected_metric="kernel_avg_us",
                         expected_delta_pct=-50, conditions="synthetic",
                         turns_used=0, runtime="unit-test", claimed_latency=latency)
        self.assertEqual(result["claimed_summary"]["claimed_latency"], latency)
        # 走契约位就能过验账（自造键不能）
        self.assertTrue(inspect_output(self.context)["contract_validated"])

    def test_claimed_latency_absent_keeps_the_key_out(self):
        """没测延迟＝键不在场（不写 null 占位、不造空壳）。"""
        result = self.deliver_pair()
        self.assertNotIn("claimed_latency", result["claimed_summary"])
        self.assertTrue(inspect_output(self.context)["contract_validated"])

    def test_round_latency_rides_along_per_round(self):
        """轮级延迟进 iteration_log（用户裁 11-18）：两条注入路都通，降幅自动折算。

        支持库自己测不到 E2E 延迟（plan 五阶段里 perf 是算子级微秒），所以
        延迟由代理给：①写进本地账的轮条目 ②交卷时用 round_latency 注入。
        与 claimed_latency 的分工＝那个是最佳候选一个点、这个是逐轮过程。
        """
        self.measure_pair()
        result = deliver(
            self.context, self.ref, "candidate-001", summary="fixture change",
            rationale="synthetic test only", expected_metric="kernel_avg_us",
            expected_delta_pct=-50, conditions="synthetic",
            turns_used=0, runtime="unit-test",
            # 注入路：label → 两轴读数（基线 110.2ms → 候选 101.3ms＝降 8.076%）
            round_latency={"baseline": {"ttft_ms": 110.2, "tpot_ms": 10.65},
                           "candidate-001": {"ttft_ms": 101.3, "tpot_ms": 10.9}},
        )
        log = read_json(self.context.workspace / result["iteration_log"])
        row = log["rounds"][0]
        self.assertEqual(row["ttft_ms"], 101.3)
        self.assertEqual(row["tpot_ms"], 10.9)
        # 降幅＝正为变快（TTFT 降了、TPOT 升了故为负）
        self.assertAlmostEqual(row["ttft_reduction_pct"], 8.076, places=2)
        self.assertLess(row["tpot_reduction_pct"], 0)
        # 同行并存两个层级：算子级微秒与 E2E 毫秒
        self.assertIn("kernel_avg_us", row)
        self.assertTrue(inspect_output(self.context)["contract_validated"])

    def test_round_latency_absent_keeps_the_keys_out(self):
        """没交延迟＝键不在场（不写 null 占位、不造 0）。"""
        result = self.deliver_pair()
        row = read_json(self.context.workspace / result["iteration_log"])["rounds"][0]
        for key in ("ttft_ms", "tpot_ms", "ttft_reduction_pct", "tpot_reduction_pct"):
            self.assertNotIn(key, row)

    def test_full_domain_delivery(self):
        result = self.deliver_pair()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["identity_echo"]["framework_version"], "fixture")
        self.assertIsNone(result["claimed_summary"]["claimed_e2e_delta_pct"])
        self.assertIs(type(result["provenance"]["timing"]["wall_clock_s"]), int)
        check = inspect_output(self.context)
        self.assertTrue(check["contract_validated"], check)
        self.assertTrue(check["proposals"][0]["readable"])
        proposal = read_json(self.context.workspace / result["proposals"][0])
        self.assertEqual(proposal["kind"], "files")
        self.assertIn("content", proposal["change"]["files"][0])
        self.assertEqual(proposal["internal_validation"]["observed"]["latency_reduction_pct"], 50)
        log = read_json(self.context.workspace / result["iteration_log"])
        row = log["rounds"][0]
        # E2E 列留 null（口径不混：算子快 20% 不等于 E2E 快 20%）
        self.assertIsNone(row["claimed_e2e_delta_pct"])
        # 算子级字段（用户裁 11-17：要能看到算子改动后的性能与精度）。
        # 夹具的候选把 FACTOR 1→2，耗时减半＝算子级 +50%（降耗为正，与吞吐
        # 同向，读者不必再换算符号）；基线轮不进契约形但其读数用于折算。
        self.assertEqual(row["title"], "candidate-001")
        self.assertIsInstance(row["kernel_avg_us"], float)
        self.assertEqual(row["kernel_delta_pct"], 50.0)
        self.assertEqual(row["kernel_vs"], "baseline")
        self.assertTrue(row["precision_pass"])
        self.assertTrue(row["measured_ok"])
        self.assertTrue(row["kept_internally"])
        self.assertTrue((self.context.workspace / row["validation"]).is_file())
        # best_round 填真值（此前恒 None——「哪轮是最好的」读者无从得知）
        self.assertEqual(log["best_round"], 1)

    def test_negative_result(self):
        result = negative_result(self.context, status="needs_input", detail="missing true shapes",
                                 turns_used=0, runtime="unit-test")
        self.assertEqual(result["proposals"], [])
        self.assertTrue(inspect_output(self.context)["contract_validated"])
        # 没迭代过＝没有本地账＝iteration_log 照旧 null（不造空账）
        self.assertIsNone(result["iteration_log"])

    def test_negative_result_still_hands_over_the_operator_account(self):
        """负结果也交账：「我试了这些、都不行」正是 exhausted 最有价值的部分。

        此前这条路一个字都不交——迭代过、量过、精度判过，交卷时
        iteration_log 仍是 null，算子级证据只剩在 workspace 里等人去翻。
        """
        self.measure_pair()
        result = negative_result(self.context, status="exhausted",
                                 detail="scan space exhausted without stable gain",
                                 turns_used=3, runtime="unit-test")
        self.assertEqual(result["proposals"], [])
        self.assertIsNotNone(result["iteration_log"])
        log = read_json(self.context.workspace / result["iteration_log"])
        row = log["rounds"][0]
        self.assertEqual(row["title"], "candidate-001")
        self.assertEqual(row["kernel_delta_pct"], 50.0)
        self.assertTrue(row["precision_pass"])
        # 负结果没有被采纳的提案，故无 proposal_id、无内部保留标记
        self.assertIsNone(row["proposal_id"])
        self.assertFalse(row["kept_internally"])
        self.assertIsNone(log["best_round"])
        self.assertTrue(inspect_output(self.context)["contract_validated"])

    def test_optional_directories(self):
        brief = read_json(self.brief_path)
        brief["process"].pop("evidence_dir")
        brief["process"].pop("scratch_dir")
        atomic_json(self.brief_path, brief)
        context = KernelContext.load(self.brief_path, self.root)
        self.assertEqual(context.evidence, context.workspace / "evidence")

    def test_strict_input_error_is_stderr_and_no_result(self):
        brief = read_json(self.brief_path)
        brief["extra"] = True
        atomic_json(self.brief_path, brief)
        p = subprocess.run([sys.executable, "-m", "domain_agents.kernel", "--brief", str(self.brief_path),
                            "--run-root", str(self.root), "validate-input"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(p.stdout, "")
        self.assertIn("error", json.loads(p.stderr))
        self.assertFalse(self.context.result_path.exists())

    def test_env_reap_mark_flows_to_self_test_children(self):
        """③修（1119 联调实锤）：自测阶段的 REAP 标记必须传给子进程。

        此前这里断言相反方向（标记不进子进程）——那正是孤儿服务漏收的根因：
        自测经 serve 脚本拉起的服务进程 daemonize 脱管（父死归 PID 1），
        摘了标记＝collect 侧 reap_by_mark 扫不到＝49GB 级孤儿占卡堵下一域
        （serving 交接 spawn_busy_refused）。带标记＝死后由 collect 收割，
        这正是 spawn 打标的目的。双向对照：parent-only 值原样可见。"""
        plan = read_json(self.root / self.ref)
        plan["build"] = {"argv": [sys.executable, "-c",
                            "import os; assert os.environ['TUNER_DOMAIN_REAP_MARK'] == 'parent-only'"]}
        atomic_json(self.root / self.ref, plan)
        prepare(self.context, self.ref)
        with patch.dict(os.environ, {"TUNER_DOMAIN_REAP_MARK": "parent-only"}):
            self.assertTrue(self_test(self.context, self.ref, "baseline", allow_execution=True)["ok"])

    def test_bad_content_sha_refuses_proposal(self):
        self.deliver_pair()
        result = read_json(self.context.result_path)
        path = self.context.workspace / result["proposals"][0]
        proposal = read_json(path)
        proposal["change"]["files"][0]["content"] = "tampered"
        atomic_json(path, proposal)
        check = inspect_output(self.context)
        self.assertFalse(check["proposals"][0]["readable"])

    def test_leased_timeout_and_snapshot_discipline(self):
        brief = read_json(self.brief_path)
        brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [0]}],
                                   "service_ports": {"localhost": [8008]}, "lease_window_s": 60,
                                   "ownership": "fixture", "release_terms": "fixture", "self_test": "claim"}
        atomic_json(self.brief_path, brief)
        context = KernelContext.load(self.brief_path, self.root)
        with patch.dict(os.environ, {}, clear=True):
            # 不注入自停预算＝该项无上限（不是错误）：租约/墙钟仍在场，
            # remaining 只是不再被 env_timeout_s 收紧
            context.start()
            self.assertEqual(context.remaining(), float("inf"))
        with patch.dict(os.environ, {"TUNER_DOMAIN_E2E_TIMEOUT_S": "30"}):
            context.start(renew=True)
            self.assertEqual(context.remaining(), float("inf"))
        proposal = self.proposal()
        atomic_json(context.workspace / "proposal.json", proposal)
        result = result_object(context, status="completed", detail="fixture", proposals=["proposal.json"],
                               turns_used=0, runtime="unit-test", budget_exhausted=False)
        self.assertFalse(inspect_output(context, result)["contract_validated"])
        proposal["kind"] = "config_snapshot"
        atomic_json(context.workspace / "proposal.json", proposal)
        self.assertTrue(inspect_output(context, result)["contract_validated"])

    def test_grant_cannot_use_unlisted_cards(self):
        brief = read_json(self.brief_path)
        brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [1]}],
                                   "service_ports": {"localhost": [8008]}, "lease_window_s": 60,
                                   "ownership": "fixture", "release_terms": "fixture", "self_test": "claim"}
        atomic_json(self.brief_path, brief)
        with self.assertRaises(ContractError):
            KernelContext.load(self.brief_path, self.root)

    def test_missing_recipe_whitelist_rejected(self):
        brief = read_json(self.brief_path)
        brief["process"]["read_only_paths"] = []
        atomic_json(self.brief_path, brief)
        with self.assertRaises(ContractError):
            KernelContext.load(self.brief_path, self.root)

    def test_physical_card_maps_to_container_runtime_device(self):
        brief = read_json(self.brief_path)
        brief["identity"]["hardware"]["nodes"][0]["cards"] = [7]
        brief["resource_grant"] = {"nodes": [{"host": "localhost", "cards": [7]}],
                                   "service_ports": {"localhost": [8008]}, "lease_window_s": 60,
                                   "ownership": "fixture", "release_terms": "fixture", "self_test": "claim"}
        atomic_json(self.brief_path, brief)
        plan = read_json(self.root / self.ref)
        plan.update(execution_mode="single_node_npu", runtime_device_ids=[0])
        artifact = self.root / "inputs/profile.json"
        atomic_json(artifact, {"fixture": True})
        bound = self.root / "inputs/bound.json"
        atomic_json(bound, {"bound": "memory", "evidence": "fixture profiler", "counter_evidence": "fixture only",
                           "confidence": 0.5, "artifacts": [{"path": str(artifact), "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}]})
        brief["shared_evidence"]["prior_artifacts"].extend([str(artifact), str(bound)])
        atomic_json(self.brief_path, brief)
        plan["bound_evidence"] = str(bound)
        atomic_json(self.root / self.ref, plan)
        context = KernelContext.load(self.brief_path, self.root)
        with patch.dict(os.environ, {"TUNER_DOMAIN_E2E_TIMEOUT_S": "60"}):
            prepare(context, self.ref)
            with patch("domain_agents.kernel.testing.run_command", return_value={"ok": False}) as command:
                self_test(context, self.ref, "baseline", allow_execution=True, host="localhost")
        self.assertEqual(command.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0")
        self.assertEqual(command.call_args.kwargs["env"]["NPU_VISIBLE_DEVICES"], "7")

    def test_cli_and_no_orchestrator_import(self):
        code = ("import sys;from domain_agents.kernel.cli import main;"
                f"rc=main(['--brief',{str(self.brief_path)!r},'--run-root',{str(self.root)!r},'validate-input']);"
                "assert not any(n.startswith('tuner') for n in sys.modules);sys.exit(rc)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse(json.loads(completed.stdout)["framework_accepted"])


if __name__ == "__main__":
    unittest.main()
