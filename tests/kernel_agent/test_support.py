"""Standalone support tests; no SDK, NPU or orchestrator fixture required."""

import json
import os
from unittest.mock import patch
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from msagent.kernel_agent.artifacts import inspect_output, pack
from msagent.kernel_agent.context import KernelContext
from msagent.kernel_agent.contracts import ContractError, atomic_json, check_brief, read_json
from msagent.kernel_agent.testing import prepare, self_test
from msagent.kernel_agent.delivery import deliver, negative_result, result_object

def create_fixture(root: Path) -> tuple[Path, str]:
    workspace = root / "domains/kernel/c0-r1"
    source = workspace / "source"
    source.mkdir(parents=True)
    (source / "kernel.py").write_text("FACTOR = 1\n", encoding="utf-8")
    worker = source / "fixture_test.py"
    worker.write_text(
        "import argparse,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('result');a=p.parse_args()\n"
        "scope={};exec(Path('kernel.py').read_text(),scope)\n"
        "value={'precision':'pass'} if a.kind=='accuracy' else "
        "{'kernel_avg_us':100.0/scope['FACTOR'],'synthetic':True}\n"
        "Path(a.result).write_text(json.dumps(value))\n", encoding="utf-8")
    ref = "inputs/kernel_context.json"
    plan = {"local_profile": "kernel-local-v0.1", "execution_mode": "cpu_fixture",
            "source_dir": "source", "files": ["kernel.py", "fixture_test.py"],
            "command_timeout_sec": 5,
            "measurement_protocol": {"unit": "us", "metric": "kernel_avg_us", "synthetic": True,
                                     "shape": [4], "dtype": "fixture", "warmup": 0, "repeat": 1},
            "accuracy": {"argv": [sys.executable, "fixture_test.py", "accuracy", "{result_path}"]},
            "perf": {"argv": [sys.executable, "fixture_test.py", "perf", "{result_path}"],
                     "metric_field": "kernel_avg_us"}}
    atomic_json(root / ref, plan)
    prefix = "domains/kernel/c0-r1"
    resolved = root / "inputs/resolved.json"
    atomic_json(resolved, {"fixture": True})
    brief = {"schema_version": "1.2", "brief_id": "brief-KERNEL-c0-r1", "run_id": "kernel-cpu-demo",
             "domain": "kernel", "slot": "KERNEL", "cycle": {"macro_cycle": 0, "round": 1},
             "caller": "spine:tuner_orchestrator@cpu-fixture", "identity": {
                 "model": {"name": "cpu-fixture", "path": str(root / "model")},
                 "framework": {"name": "vllm-ascend", "versions": {
                     "vllm": "fixture", "vllm_ascend": "fixture", "torch_npu": "fixture", "cann": "fixture"}},
                 "hardware": {"topology": "single_node", "nodes": [
                     {"host": "localhost", "role": "head", "npu": "synthetic-not-present", "cards": [0]}]}},
             "objective": {"user_goal": {"declared": False}, "maximize": "throughput_qps",
                           "constraints": {"golden_pass_required": True,
                                           "no_regression_axes": [], "forbidden_changes": ["tp_degree"]}},
             "workload": {"isl": 1, "osl": 1, "conc": 1, "anchor_point": "localhost:cards-0"},
             "baseline_reference": {"effective_config": {"serving_flags": {}, "env": {},
                 "launch_recipe": str(resolved), "code_edits": []},
                 "launch": {"argv": ["fixture-only"], "env": {}, "recipe_ref": str(resolved), "multi_node": None},
                 "metrics": {"synthetic_fixture_axis": 1.0}, "noise_band_pct": 0, "artifacts_dir": str(root / "baseline")},
             "measurement_protocol": {"judge": {"metric": "throughput_qps", "op": ">=", "value": 0},
                 "scoring": "same-window same-machine pair, median of 3", "warmup_runs": 1,
                 "measure_runs": 3, "golden_check": True, "bench_protocol": {"tool": "synthetic-fixture"},
                 "note": "synthetic CPU fixture, not E2E/NPU"},
             "resource_grant": None, "shared_evidence": {"prior_artifacts": [str(root / ref)]},
             "process": {"workspace_dir": prefix, "result_path": f"{prefix}/result.json",
                         "scratch_dir": f"{prefix}/scratch", "evidence_dir": f"{prefix}/evidence",
                         "read_only_paths": [str(root / "inputs")], "deadline_wall_clock_s": 60,
                         "budget": {"max_turns": 10}, "prior_state": None}}
    path = root / "handoff_brief.json"
    atomic_json(path, brief)
    return path, ref


class KernelSupportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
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
        report = pack(self.context, self.ref, "candidate-001", summary="fixture change")
        self.assertEqual(report["internal_validation"]["latency_reduction_pct"], 50)
        self.assertEqual(report["internal_validation"]["latency_speedup_pct"], 100)
        self.assertFalse(report["internal_validation"]["e2e_measured"])
        self.assertEqual([f["path"] for f in report["files"]], ["kernel.py"])
        self.assertFalse(self.context.result_path.exists())
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "candidate-001", summary="duplicate")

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
        self.assertEqual([s["stage"] for s in result["steps"]], ["accuracy"])

    def test_timeout_failure(self):
        plan = read_json(self.root / self.ref)
        plan["command_timeout_sec"] = 0.15
        plan["accuracy"]["argv"] = [sys.executable, "-c", "import time;time.sleep(5)"]
        atomic_json(self.root / self.ref, plan)
        prepare(self.context, self.ref)
        result = self_test(self.context, self.ref, "baseline", allow_execution=True)
        self.assertFalse(result["ok"])
        self.assertTrue(result["steps"][0]["timed_out"])

    def test_expired_budget(self):
        state = self.context.start()
        state["started_epoch"] -= 1000
        atomic_json(self.context.workspace / ".kernel-local-session.json", state)
        with self.assertRaises(ContractError):
            self.context.remaining()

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
        self.assertIsNone(log["rounds"][0]["claimed_e2e_delta_pct"])

    def test_negative_result(self):
        result = negative_result(self.context, status="needs_input", detail="missing true shapes",
                                 turns_used=0, runtime="unit-test")
        self.assertEqual(result["proposals"], [])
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
        p = subprocess.run([sys.executable, "-m", "msagent.kernel_agent", "--brief", str(self.brief_path),
                            "--run-root", str(self.root), "validate-input"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(p.stdout, "")
        self.assertIn("error", json.loads(p.stderr))
        self.assertFalse(self.context.result_path.exists())

    def test_env_reap_mark_not_in_child(self):
        plan = read_json(self.root / self.ref)
        plan["build"] = {"argv": [sys.executable, "-c",
                            "import os; assert 'TUNER_DOMAIN_REAP_MARK' not in os.environ"]}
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
            with self.assertRaises(ContractError):
                context.start()
        with patch.dict(os.environ, {"TUNER_DOMAIN_E2E_TIMEOUT_S": "30"}):
            self.assertLessEqual(context.remaining(), 30)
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
        atomic_json(self.root / self.ref, plan)
        context = KernelContext.load(self.brief_path, self.root)
        with patch.dict(os.environ, {"TUNER_DOMAIN_E2E_TIMEOUT_S": "60"}):
            prepare(context, self.ref)
            with patch("msagent.kernel_agent.testing.run_command", return_value={"ok": False}) as command:
                self_test(context, self.ref, "baseline", allow_execution=True, host="localhost")
        self.assertEqual(command.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0")
        self.assertEqual(command.call_args.kwargs["env"]["NPU_VISIBLE_DEVICES"], "7")

    def test_cli_and_no_orchestrator_import(self):
        code = ("import sys;from msagent.kernel_agent.cli import main;"
                f"rc=main(['--brief',{str(self.brief_path)!r},'--run-root',{str(self.root)!r},'validate-input']);"
                "assert not any(n.startswith('msagent.tuner_orchestrator') for n in sys.modules);sys.exit(rc)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse(json.loads(completed.stdout)["framework_accepted"])


if __name__ == "__main__":
    unittest.main()
