"""Real CPU transport fixtures and grant/SSH boundary tests; no NPU claims."""

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_support import create_fixture

from domain_agents.kernel.artifacts import pack, verify_source_history
from domain_agents.kernel import checkpoints
from domain_agents.kernel.context import KernelContext
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from domain_agents.kernel.delivery import deliver
from domain_agents.kernel.iterations import restore
from domain_agents.kernel.source_git import BEST, PENDING, SourceGit, tag
from domain_agents.kernel.targets import fetch_source, inspect_targets, rpc, validate_targets
from domain_agents.kernel.testing import prepare, self_test


class DistributedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.brief_path, self.ref = create_fixture(self.root)
        self.context = KernelContext.load(self.brief_path, self.root)
        self.source = self.context.workspace / "source"
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text().replace("import argparse,hashlib,json", "import argparse,hashlib,json,os")
            .replace("base=Path('../evidence/tests/baseline/source.json')", "base=Path(os.environ['KERNEL_BASELINE_DIR'])/'source.json'"))
        self.plan = read_json(self.root / self.ref)
        self.plan.update(execution_mode="multi_node_cpu_fixture", test_scope="independent", targets=[
            {"id": f"node-{i}", "host": "localhost", "transport": "local", "python": sys.executable,
             "root": str(self.context.scratch / "targets" / f"node-{i}"),
             "cards": [], "runtime_device_ids": [], "rank": i, "runtime_files": ["source/kernel.py"],
             "discovery_modules": ["json"], "source_files": [str(self.source / "kernel.py")]}
            for i in range(2)])
        self.plan.pop("runtime_files")
        self.save()

    def save(self):
        atomic_json(self.root / self.ref, self.plan)

    def run_test(self, label):
        return self_test(self.context, self.ref, label, allow_execution=True)

    def baseline(self):
        prepare(self.context, self.ref)
        result = self.run_test("baseline")
        self.assertTrue(result["ok"], result)
        return result

    def test_discover_distribute_measure_pack_and_restore(self):
        discovery = inspect_targets(self.context, self.context.plan(self.ref))
        self.assertEqual(len(discovery["targets"]), 2)
        self.assertTrue(discovery["targets"]["node-0"]["modules"]["json"]["origin"])
        self.baseline()
        for target in self.plan["targets"]:
            self.assertEqual((Path(target["root"]) / "baseline/files/kernel.py").read_bytes(),
                             (self.source / "kernel.py").read_bytes())
            self.assertTrue((Path(target["root"]) / "baseline/frozen.json").is_file())
        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        candidate = self.run_test("candidate-001")
        self.assertTrue(candidate["ok"], candidate)
        self.assertTrue(candidate["selection"]["kept"])
        self.assertEqual(candidate["kernel_avg_us"], 50)
        (self.source / "kernel.py").write_text("FACTOR = 0.5\n")
        rejected = self.run_test("candidate-002")
        self.assertFalse(rejected["selection"]["kept"])
        self.assertFalse(rejected["restore"]["runtime_revalidation_required"], rejected)
        history = SourceGit.open(self.context)
        self.assertEqual(candidate["source_commit"], history.oid(BEST))
        self.assertEqual(rejected["source_commit"], history.oid("HEAD^"))
        self.assertEqual(rejected["restore"]["rollback_commit"], history.oid("HEAD"))
        self.assertFalse(history.oid(PENDING, optional=True))
        for target in self.plan["targets"]:
            self.assertEqual((Path(target["root"]) / "source/kernel.py").read_text(), "FACTOR = 2\n")
        report = pack(self.context, self.ref, "candidate-001", summary="CPU fixture")
        self.assertEqual(report["internal_validation"]["target_count"], 2)
        self.assertTrue(any(p.endswith("target_manifest.json") for p in report["evidence"]))

    def test_delivery_preserves_existing_contract_and_target_evidence(self):
        self.baseline()
        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        result = self.run_test("candidate-001")
        self.assertTrue(result["ok"], result)
        delivered = deliver(self.context, self.ref, "candidate-001", summary="synthetic fixture",
            rationale="CPU transport validation", expected_metric="kernel_avg_us", expected_delta_pct=50,
            conditions="synthetic only", turns_used=1, runtime="unit-test")
        proposal = read_json(self.context.workspace / delivered["proposals"][0])
        self.assertTrue(any(ref.endswith("target_manifest.json") for ref in proposal["evidence_refs"]))
        self.assertFalse(proposal["internal_validation"]["observed"]["e2e_measured"])
        verify_source_history(self.context, delivered, legacy=False)

    def test_checkpoint_resume_restores_every_target_before_continuing(self):
        self.baseline()
        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        self.assertTrue(self.run_test("candidate-001")["selection"]["kept"])
        self.assertEqual(checkpoints.last_completed_round(self.context), 1)
        history = SourceGit.open(self.context)
        incumbent = history.oid("HEAD")
        (self.source / "kernel.py").write_text("FACTOR = 9\n")
        history.attempt("candidate-002")
        for target in self.plan["targets"]:
            (Path(target["root"]) / "source/kernel.py").write_text("FACTOR = 9\n")
        local_restore = checkpoints._restore

        def restore_controller(context, state):
            local_restore(context, state)
            # Model remote files surviving controller-only restoration. The CPU
            # fixture otherwise lives under scratch and would restore implicitly.
            for target in self.plan["targets"]:
                (Path(target["root"]) / "source/kernel.py").write_text("FACTOR = 9\n")

        with patch.object(checkpoints, "_restore", side_effect=restore_controller):
            checkpoints.begin_attempt(self.context, resume=True)
        self.assertEqual(history.oid("HEAD"), incumbent)
        self.assertEqual(history.oid(BEST), incumbent)
        self.assertFalse(history.oid(PENDING, optional=True))
        self.assertFalse(history.oid(tag("candidate-002"), optional=True))
        self.assertEqual((self.source / "kernel.py").read_text(), "FACTOR = 2\n")
        for target in self.plan["targets"]:
            self.assertEqual((Path(target["root"]) / "source/kernel.py").read_text(), "FACTOR = 2\n")
        self.assertFalse(read_json(self.context.evidence / "restore.json")["runtime_revalidation_required"])

    def test_checkpoint_resume_refuses_unreachable_target(self):
        self.baseline()
        with patch("domain_agents.kernel.distributed.rpc", side_effect=ContractError("SSH unavailable")):
            with self.assertRaisesRegex(ContractError, "partial target restore"):
                checkpoints.begin_attempt(self.context, resume=True)
        self.assertTrue(read_json(self.context.evidence / "restore.json")["runtime_revalidation_required"])

    def test_export_original_target_source_preserves_candidate(self):
        original = self.root / "inputs/original.py"
        original.write_bytes(b"# original source\n")
        self.plan["targets"][0]["source_map"] = {"kernel.py": str(original)}
        self.save()
        report = fetch_source(self.context, self.context.plan(self.ref), "node-0")
        self.assertEqual((Path(report["directory"]) / "kernel.py").read_bytes(), original.read_bytes())
        self.assertIn("FACTOR", (self.source / "kernel.py").read_text())

    def test_compiled_build_binding_binary_snapshot_and_restore(self):
        self.plan["implementation_kind"] = "compiled"
        for target in self.plan["targets"]:
            target["runtime_files"] = ["runtime/lib.bin"]
        self.plan["files"].append("build_fixture.py")
        (self.source / "build_fixture.py").write_text(
            "import sys,json,hashlib\nfrom pathlib import Path\n"
            "runtime=Path(sys.argv[1])/'lib.bin'\n"
            "runtime.write_bytes(Path('kernel.py').read_bytes()+b'\\x00')\n"
            "h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()\n"
            "Path(sys.argv[2]).write_text(json.dumps({'source_files':{p.name:h(p) for p in Path('.').iterdir() if p.is_file()},'artifacts':{str(runtime):h(runtime)}}))\n")
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text().replace(
            "str(Path('kernel.py').resolve()):files['kernel.py']",
            "str(Path(os.environ['KERNEL_RUNTIME_DIR'])/'lib.bin'):hashlib.sha256((Path(os.environ['KERNEL_RUNTIME_DIR'])/'lib.bin').read_bytes()).hexdigest()")
            .replace("if a.kind=='accuracy':", "if a.kind in ('accuracy','align'):"))
        self.plan["build"] = {"argv": ["{python}", "build_fixture.py", "{runtime_dir}", "{result_path}"]}
        self.plan["align"] = {"argv": ["{python}", "fixture_test.py", "align", "{result_path}"]}
        self.save()
        self.baseline()
        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        result = self.run_test("candidate-001")
        self.assertTrue(result["ok"], result)
        (self.source / "kernel.py").write_text("FACTOR = 0.5\n")
        rejected = self.run_test("candidate-002")
        self.assertFalse(rejected["selection"]["kept"])
        self.assertFalse(rejected["restore"]["runtime_revalidation_required"], rejected)
        for target in self.plan["targets"]:
            self.assertEqual((Path(target["root"]) / "runtime/lib.bin").read_bytes(),
                             (self.source / "kernel.py").read_bytes() + b"\x00")

    def test_one_target_accuracy_failure_blocks_performance_and_restores_all(self):
        self.baseline()
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text() + "\nif a.kind=='accuracy' and os.environ['RANK']=='1':\n value['precision']='fail'\n Path(a.result).write_text(json.dumps(value))\n")
        failed = self.run_test("candidate-001")
        self.assertFalse(failed["ok"])
        self.assertNotIn("perf", [step["stage"] for step in failed["steps"]])
        self.assertFalse(failed["restore"]["runtime_revalidation_required"], failed)
        for target in self.plan["targets"]:
            self.assertNotIn("RANK", (Path(target["root"]) / "source/fixture_test.py").read_text())

    def test_stale_remote_runtime_blocks_pack(self):
        self.baseline()
        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        self.assertTrue(self.run_test("candidate-001")["ok"])
        (Path(self.plan["targets"][1]["root"]) / "source/kernel.py").write_text("FACTOR = 9\n")
        with self.assertRaises(ContractError):
            pack(self.context, self.ref, "candidate-001", summary="stale")

    def test_unknown_target_outcome_leaves_delivery_blocked_until_restore(self):
        self.baseline()
        from domain_agents.kernel.distributed import rpc as real_rpc

        def unavailable(context, plan, target, request, directory, **kwargs):
            if target["id"] == "node-1":
                raise ContractError("SSH unavailable")
            return real_rpc(context, plan, target, request, directory, **kwargs)

        (self.source / "kernel.py").write_text("FACTOR = 2\n")
        with patch("domain_agents.kernel.targets.rpc", side_effect=unavailable):
            failed = self.run_test("candidate-001")
        self.assertFalse(failed["ok"])
        self.assertEqual(checkpoints.last_completed_round(self.context), 0)
        self.assertTrue(read_json(self.context.evidence / "restore.json")["runtime_revalidation_required"])
        with self.assertRaises(ContractError):
            self.run_test("candidate-002")
        self.assertFalse(restore(self.context, self.ref)["runtime_revalidation_required"])

    def test_collective_requires_all_rank_synchronization_evidence(self):
        self.plan["test_scope"] = "collective"
        self.save()
        prepare(self.context, self.ref)
        result = self.run_test("baseline")
        self.assertFalse(result["ok"])
        self.assertIn("distributed", result["error"])

    def test_collective_rank_run_binding(self):
        self.plan["test_scope"] = "collective"
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text() + "\nif a.kind=='perf':\n value['distributed']={'rank':int(os.environ['RANK']), 'world_size':int(os.environ['WORLD_SIZE']), 'run_id':os.environ['KERNEL_RUN_ID'], 'synchronized':True}\n Path(a.result).write_text(json.dumps(value))\n")
        self.save()
        self.assertTrue(self.baseline()["ok"])

    def test_target_timeout_stops_measurement_and_allows_restore(self):
        self.plan["command_timeout_sec"] = 1
        self.save()
        self.baseline()
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text() + "\nif a.kind=='accuracy' and os.environ['RANK']=='1':\n import time\n time.sleep(20)\n")
        failed = self.run_test("candidate-001")
        self.assertFalse(failed["ok"])
        self.assertFalse(failed["restore"]["runtime_revalidation_required"], failed)

    def test_single_node_selection_and_restore_with_multi_node_grant(self):
        # Synthetic CPU harness under a mocked hardware identity: tests routing only.
        self.plan.pop("targets")
        self.plan.update(execution_mode="single_node_npu", execution_host="worker", runtime_device_ids=[0],
                         runtime_files=["source/kernel.py"])
        worker = self.source / "fixture_test.py"
        worker.write_text(worker.read_text().replace("Path(os.environ['KERNEL_BASELINE_DIR'])/'source.json'",
                                                    "Path('../evidence/tests/baseline/source.json')"))
        brief = read_json(self.brief_path)
        brief["identity"]["hardware"] = {"topology": "multi_node", "nodes": [
            {"host": "head", "role": "head", "npu": "fixture", "cards": [2]},
            {"host": "worker", "role": "worker", "npu": "fixture", "cards": [7]}]}
        brief["resource_grant"] = {"nodes": [{"host": "head", "cards": [2]}, {"host": "worker", "cards": [7]}],
            "service_ports": {"head": [8008]}, "lease_window_s": 60, "ownership": "fixture", "release_terms": "fixture", "self_test": "claim"}
        evidence = self.root / "inputs/profile.json"
        atomic_json(evidence, {"fixture": True})
        bound = self.root / "inputs/bound.json"
        atomic_json(bound, {"bound": "fixture", "evidence": "fixture", "counter_evidence": "fixture",
            "confidence": 0.5, "artifacts": [{"path": str(evidence), "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}]})
        self.plan["bound_evidence"] = str(bound)
        brief["shared_evidence"]["prior_artifacts"].extend([str(bound), str(evidence)])
        atomic_json(self.brief_path, brief)
        self.context = KernelContext.load(self.brief_path, self.root)
        self.save()
        from domain_agents.kernel.execution import run_command as real_run
        seen = []

        def checked_run(argv, **kwargs):
            seen.append(kwargs["env"]["NPU_VISIBLE_DEVICES"])
            return real_run(argv, **kwargs)

        with patch.dict(os.environ, {"TUNER_DOMAIN_E2E_TIMEOUT_S": "60"}):
            prepare(self.context, self.ref)
            self.assertTrue(self_test(self.context, self.ref, "baseline", allow_execution=True, host="worker")["ok"])
            (self.source / "kernel.py").write_text("FACTOR = 0.5\n")
            with patch("domain_agents.kernel.execution.run_command", side_effect=checked_run):
                rejected = self_test(self.context, self.ref, "candidate-001", allow_execution=True, host="worker")
            self.assertFalse(rejected["restore"]["runtime_revalidation_required"], rejected)
        self.assertTrue(seen)
        self.assertEqual(set(seen), {"7"})

    def test_foreign_target_directory_not_overwritten(self):
        target = self.plan["targets"][1]
        root = Path(target["root"])
        root.mkdir(parents=True)
        (root / "user.txt").write_text("preserve")
        prepare(self.context, self.ref)
        result = self.run_test("baseline")
        self.assertFalse(result["ok"])
        self.assertEqual((root / "user.txt").read_text(), "preserve")

    def test_grant_and_container_binding_validation(self):
        plan = copy.deepcopy(self.plan)
        plan["execution_mode"] = "multi_node_npu"
        for i, target in enumerate(plan["targets"]):
            target.update(host=f"host{i}", transport="ssh", ssh={"destination": f"user@host{i}"},
                          root=f"/tmp/kernel/run/node{i}", cards=[7], runtime_device_ids=[0], container_id="a" * 64,
                          expected_identity={"observed_hostname": f"container{i}", "python": "/usr/bin/python3"})
        self.context.brief["resource_grant"] = {"nodes": [{"host": f"host{i}", "cards": [7]} for i in range(2)]}
        validate_targets(self.context, plan)
        for mutate in (lambda p: p["targets"][0].update(cards=[8]),
                       lambda p: p["targets"][0].update(container_id="mutable-name"),
                       lambda p: p["targets"][0]["ssh"].update(destination="user@other"),
                       lambda p: p["targets"][0].update(runtime_files=["../outside"]),
                       lambda p: p["targets"].pop()):
            bad = copy.deepcopy(plan)
            mutate(bad)
            with self.assertRaises(ContractError):
                validate_targets(self.context, bad)

    def test_ssh_command_quotes_remote_interpreter_and_container(self):
        target = copy.deepcopy(self.plan["targets"][0])
        target.update(transport="ssh", host="host0", ssh={"destination": "user@host0", "port": 2222},
                      root="/tmp/kernel/run/node0", python="/opt/python with spaces/bin/python", container_id="a" * 64)

        def fake_command(argv, **kwargs):
            self.assertEqual(argv[:2], ["ssh", "-T"])
            self.assertIn("'" + target["python"] + "'", argv[-1])
            self.assertIn("docker exec -i " + "a" * 64, argv[-1])
            request = read_json(kwargs["stdin_path"])
            kwargs["log_path"].write_text("KERNEL_RPC " + json.dumps({"owner": request["owner"], "ok": True}))
            return {"ok": True}

        with patch("domain_agents.kernel.targets.run_command", side_effect=fake_command):
            rpc(self.context, self.context.plan(self.ref), target, {"action": "discover"}, self.context.evidence / "ssh-fixture")
