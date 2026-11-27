"""Optional host integration: original flow continues under KB failures."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from domain_agents.kernel.knowledge import (prepare_knowledge, search_knowledge, validate_knowledge, record_trial, policy)
from domain_agents.kernel.contracts import ContractError

PACKAGE=Path(__file__).resolve().parents[3]/"knowledge/operator_kb"
sys.path.insert(0,str(PACKAGE));sys.path.insert(0,str(PACKAGE/"tests"))
from test_operators import context as kb_context, REQUIREMENTS
from operators import OperatorKnowledge

class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);workspace=self.root/"workspace";workspace.mkdir()
        def writable(ref):
            path=Path(ref)
            if not path.is_absolute():path=workspace/path
            if not path.resolve().is_relative_to(workspace):raise ContractError("outside workspace")
            path.parent.mkdir(parents=True,exist_ok=True)
            return path
        self.context=SimpleNamespace(workspace=workspace,evidence=workspace/"evidence",read_only=[PACKAGE],writable=writable,
            brief={"run_id":"test-run","identity":{"framework":{"name":"vllm-ascend","versions":{"vllm_ascend":"0.23.0","cann":"9.1"}},
                 "hardware":{"nodes":[{"npu":"Ascend910B4"}]},"model":{"name":"test","parallelism":{"tp":2}}}})
        self.config={"options":{"knowledge":{"enabled":True,"root":str(self.root/"kb"),"selfcheck":str(PACKAGE/"selfcheck.py"),"audit":str(self.root/"adapter-audit/experience.jsonl")}}}
        self.mock=patch("domain_agents.kernel.knowledge.kernel_config.load_config",return_value=self.config)
        self.mock.start();self.addCleanup(self.mock.stop)

    def test_disabled_and_bad_config_never_block(self):
        self.config["options"]={}
        self.assertIsNone(prepare_knowledge(self.context))
        asyncio.run(validate_knowledge(self.context,{"status":"completed"}))
        self.config["options"]["knowledge"]={"broken":True}
        self.assertIsNone(policy(self.context))

    def test_actual_bootstrap_search_and_host_facts(self):
        self.assertEqual(prepare_knowledge(self.context)["result"]["methods"],[])
        request={"operator_id":"hotspot","context":kb_context()}
        request["context"]["identity"]["device"]="wrong"
        actual=search_knowledge(self.context,request)
        self.assertEqual(actual["context"]["identity"]["device"],"Ascend910B4")
        self.assertEqual(actual["context"]["case"]["parallelism"],{"tp":2})
        request["context"]["domain"]="serving"
        self.assertEqual(search_knowledge(self.context,request)["status"],"unavailable")

    def test_query_timeout_and_delivery_diagnostics_do_not_block(self):
        with patch("domain_agents.kernel.knowledge._run",side_effect=ContractError("timeout")):
            self.assertEqual(search_knowledge(self.context,{"operator_id":"a","context":kb_context()})["status"],"unavailable")
            self.assertEqual(prepare_knowledge(self.context)["status"],"unavailable")
        asyncio.run(validate_knowledge(self.context,{"status":"completed"}))
        receipt=json.loads((self.context.evidence/"knowledge-delivery-check.json").read_text())
        self.assertFalse(receipt["ok"]);self.assertTrue(receipt["non_blocking"])
        with patch("domain_agents.kernel.knowledge.asyncio.create_subprocess_exec",side_effect=OSError("unavailable")):
            asyncio.run(validate_knowledge(self.context,{"status":"completed"}))

    def test_report_projection_is_local_unverified_and_idempotent(self):
        request={"operator_id":"hotspot","context":kb_context()}
        receipt=search_knowledge(self.context,request)
        ctx=receipt["context"]
        kb=OperatorKnowledge(self.root/"kb")
        cid=kb.publish(ctx,{"patch":b"p"},requirements=REQUIREMENTS)["candidate_id"]
        for ref,label,us in [("baseline.json","baseline",10),("validation.json","candidate-1",5)]:
            self.context.writable(ref).write_text(json.dumps({"ok":True,"precision_pass":True,"boundary":"demo","label":label,"case_performance":{"case1":{"median_us":us}}}))
        trial={"candidate_id":"hotspot","knowledge":{"candidate_id":cid,"query_ref":receipt["request"],"baseline_ref":"baseline.json","validation_ref":"validation.json","case_id":"case1","measurement_id":"test-run/hotspot/attempt-1"}}
        kb.record(ctx,candidate_id=cid,measurement_id="test-run/hotspot/attempt-1",outcome="no_gain",model_verdict="operator_only",baseline_us=10,candidate_us=5,evidence={"original":"same reports"})
        result=record_trial(self.context,trial)
        self.assertEqual(result["status"],"unavailable")
        # Different report references are a conflict, never a duplicate experiment.
        trial["knowledge"]["measurement_id"]="test-run/hotspot/attempt-2"
        result=record_trial(self.context,trial)
        self.assertEqual(result["result"]["status"],"created")
        self.assertEqual(record_trial(self.context,trial)["result"]["status"],"unchanged")
        sample=kb.search(ctx)["candidates"][0]["measurements"][0]
        self.assertFalse(sample["verified"]);self.assertEqual(sample["candidate_us"],5)
        self.assertEqual(sample["model_verdict"],"operator_only")
        report=self.context.writable("validation.json")
        payload=json.loads(report.read_text());payload["boundary"]="different-region";report.write_text(json.dumps(payload))
        self.assertEqual(record_trial(self.context,trial)["status"],"unavailable")
        trial["knowledge"]["validation_ref"]="../outside"
        self.assertEqual(record_trial(self.context,trial)["status"],"unavailable")
    def test_observer_does_not_change_trial_on_writeback_failure(self):
        from domain_agents.kernel.knowledge import observe_trial
        trial = {"candidate_id": "hotspot"}
        with patch("domain_agents.kernel.knowledge.record_trial", return_value={"status": "unavailable"}):
            observe_trial(self.context, trial)
        self.assertEqual(trial, {"candidate_id": "hotspot"})
        self.assertEqual(len(list((self.context.evidence/"knowledge").glob("*-writeback.json"))), 1)
    def test_knowledge_defaults(self):
        from domain_agents.kernel.config import load_config
        self.context.brief.update(baseline_reference={"launch":{"recipe_ref":str(PACKAGE / "recipe.json")},"noise_band_pct":1}, process={}, measurement_protocol={"judge":{}})
        with patch("domain_agents.kernel.config.read_json", return_value={}):
            self.assertTrue(load_config(self.context)["options"]["knowledge"]["enabled"])
