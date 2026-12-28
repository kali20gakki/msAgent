"""Contract scenarios: retrieval, measurements and material boundaries."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from operators import Context, KnowledgeError, Limits, OperatorKnowledge
from operators.matching import compare, target_name


def context(shape=(8,16), **identity):
    return {"domain": "kernel", "identity": {"target_id": "DemoKernel", "framework": "vllm-ascend",
            "framework_version": "0.23.0", "backend": "ascend", "device": "Ascend910B4", **identity},
            "implementation": {"source_paths": ["ops/demo.py"], "implementation_symbols": ["demo_kernel"]},
            "case": {"inputs": [{"shape": list(shape), "dtype": "bf16", "stride": [shape[1],1]}],
                     "output": {"shape": [shape[0]], "dtype": "bf16"},
                     "precision": {"reference": "independent", "rtol": 0, "atol": 0},
                     "semantics": {"op": "sum"}, "compiler": "cann-9.1",
                     "runtime_versions": {"cann": "9.1"}, "parallelism": {"tp": 2}},
            "measurement": {"harness": "demo", "reference": "ref", "input_generator": "seed0",
                            "warmup": 2, "repeats": 10, "timing": "npu_event_us", "aggregation": "median", "boundary": "demo"}}

REQUIREMENTS = {"base_sha256": {"ops/demo.py": "0"*64}, "apply": "git apply --check", "validation": "independent suite"}


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.kb = OperatorKnowledge(self.root / "kb")

    def publish(self, ctx=None, raw=b"patch", **kwargs):
        return self.kb.publish(ctx or context(), {"solution.patch": raw}, requirements=REQUIREMENTS, **kwargs)["candidate_id"]

    def record(self, cid, ctx=None, mid="run/attempt1", **kwargs):
        return self.kb.record(ctx or context(), candidate_id=cid, measurement_id=mid, outcome="no_gain",
                              baseline_us=10, candidate_us=5, model_verdict="operator_only", evidence={"report": "test"}, **kwargs)

    def test_five_fields_and_partial_query(self):
        cid = self.publish()
        q = {"domain": "kernel", "identity": context()["identity"]}
        hit = self.kb.search(q)["candidates"][0]
        self.assertEqual(hit["candidate_id"], cid)
        self.assertEqual(hit["adaptation"]["implementation_match"], "unknown")
        for change in ({"framework": "sglang"}, {"target_id": "other"}, {"backend": "cuda"}):
            self.assertFalse(self.kb.search(context(**change))["candidates"])
            self.assertFalse(self.kb.search(context(**change))["analogous"])

    def test_case_changes_never_partition_identity(self):
        cid = self.publish()
        for key, value in [("precision", {"atol": 0.01}), ("parallelism", {"tp": 4}),
                           ("semantics", {"op": "different"}), ("compiler", "cann-10")]:
            ctx = context((32,16))
            ctx["case"][key] = value
            hit = self.kb.search(ctx)["candidates"][0]
            self.assertEqual(hit["candidate_id"], cid)
            self.assertTrue(hit["adaptation"]["case_differences"])
            self.assertIsNone(hit["median_us"])

    def test_identity_normalization_and_domain_validation(self):
        self.assertEqual(target_name("KdaPackedDecodeKernel"), "kda_packed_decode")
        self.assertEqual(target_name("GDNAttention.forward"), "gdn_attention.forward")
        a = Context.parse(context())
        b = Context.parse(context(target_id="demo_kernel", framework_version="v0.23.0", device="910b4"))
        self.assertEqual(a.identity, b.identity)
        for value in (None, "operator", "serving", ""):
            ctx = context();ctx["domain"] = value
            with self.assertRaises(KnowledgeError): Context.parse(ctx)
        with self.assertRaises(KnowledgeError): Context.parse(context(device="unknown"))

    def test_reference_order_and_explicit_expansion(self):
        exact = self.publish()
        near_a = self.publish(context(framework_version="0.23.0", device="910B3"))
        near_b = self.publish(context(framework_version="0.23.1"))
        near_c = self.publish(context(framework_version="1.0.0", device="910C"))
        self.assertFalse(self.kb.search(context())["analogous"])
        hits = self.kb.search(context(), expand_analogous=True)["analogous"]
        self.assertEqual([r["candidate_id"] for r in hits], [near_a, near_b, near_c])
        self.assertNotIn(exact, [r["candidate_id"] for r in hits])
        for i, cid in enumerate((near_a, near_b, near_c)):
            self.kb.materialize(context(), cid, self.root / f"reference{i}")

    def test_unknown_version_distance_not_guessed(self):
        self.publish(context(framework_version="custom-build"))
        self.assertFalse(self.kb.search(context())["analogous"])
        self.assertTrue(self.kb.search(context(framework_version="custom-build", device="910b3"))["analogous"])

    def test_pagination_and_stale_cursor(self):
        ids = sorted(self.publish(raw=str(i).encode()) for i in range(4))
        one = self.kb.search(context(), limit=2)
        two = self.kb.search(context(), limit=2, cursor=one["next_cursor"])
        self.assertEqual([r["candidate_id"] for r in one["candidates"]+two["candidates"]], ids)
        self.assertFalse(two["has_more"])
        self.publish(raw=b"another")
        with self.assertRaises(KnowledgeError): self.kb.search(context(), cursor=one["next_cursor"])

    def test_measurement_in_candidate_no_events_and_cross_case(self):
        cid = self.publish()
        self.record(cid)
        self.record(cid, context((16,16)), mid="other")
        path = self.kb.directory / "candidates" / cid / "measurements.json"
        self.assertEqual(len(json.loads(path.read_text())["records"]), 2)
        self.assertFalse((self.kb.root / "events").exists())
        self.assertFalse((self.kb.root / "groups").exists())
        self.assertIsNone(self.kb.search(context())["candidates"][0]["median_us"])

    def test_verified_upgrade_idempotency_and_fact_conflict(self):
        cid = self.publish()
        self.record(cid)
        self.assertEqual(self.record(cid)["status"], "unchanged")
        self.assertEqual(self.record(cid, verified=True, verification={"host": True})["status"], "updated")
        with self.assertRaises(KnowledgeError): self.record(cid)
        with self.assertRaises(KnowledgeError): self.record(cid, context((16,16)), verified=True, verification={"host": True})
        self.assertEqual(len(self.kb.search(context())["candidates"][0]["measurements"]), 1)

    def test_ranking_and_failure_scoped_to_actual_case(self):
        cid = self.publish()
        for ctx, mid in [(context(), "small"), (context((16,16)), "large")]:
            self.kb.record(ctx, candidate_id=cid, measurement_id=mid, outcome="passed", evidence={"report": "r"},
                           model_verdict="kept", baseline_us=10, candidate_us=5, verified=True, verification={"host": True})
        hit = self.kb.search(context())["candidates"][0]
        self.assertEqual(hit["verified_samples"], 1)
        self.assertEqual(hit["median_us"], 5)
        self.kb.record(context(), candidate_id=cid, measurement_id="bad", outcome="precision_failure", evidence={"report": "bad"}, verified=True, verification={"host": True})
        self.assertTrue(self.kb.search(context())["candidates"][0]["blocked_for_current_case"])
        self.assertFalse(self.kb.search(context((16,16)))["candidates"][0]["blocked_for_current_case"])
        self.kb.materialize(context(), cid, self.root / "read-failed-reference")
        other = context(); other["measurement"]["repeats"] = 20
        self.assertIsNone(self.kb.search(other)["candidates"][0]["median_us"])

    def test_candidate_definition_immutable_and_material_hash(self):
        cid = self.publish()
        self.assertEqual(cid, self.publish())
        self.assertNotEqual(cid, self.publish(summary="new explanation"))
        self.kb.materialize(context(), cid, self.root / "out")
        self.assertEqual((self.root / "out/solution.patch").read_bytes(), b"patch")
        with self.assertRaises(FileExistsError): self.kb.materialize(context(), cid, self.root / "out")
        (self.kb.directory / "candidates" / cid / "files/solution.patch").write_bytes(b"tampered")
        with self.assertRaises(KnowledgeError): self.kb.materialize(context(), cid, self.root / "tampered")

    def test_index_rebuild_and_implementation_signature(self):
        cid = self.publish()
        self.kb.search(context())
        (self.kb.directory / "index.json").write_text("bad")
        ctx = context();ctx["implementation"]["source_paths"] = ["moved/demo.py"]
        hit = self.kb.search(ctx)["candidates"][0]
        self.assertEqual(hit["candidate_id"], cid)
        self.assertEqual(hit["adaptation"]["implementation_match"], "changed")
        ctx["implementation"]["implementation_signature"] = "0"*64
        with self.assertRaises(KnowledgeError): Context.parse(ctx)

    def test_storage_limits_and_safe_paths(self):
        for name in ("../x", "/x", "a/../x", "a\\x", "C:/x"):
            with self.assertRaises(KnowledgeError): self.kb.publish(context(), {name:b"x"}, requirements=REQUIREMENTS)
        for limits in (Limits(max_artifact_bytes=1), Limits(max_bytes=1), Limits(max_metadata_bytes=1)):
            with self.assertRaises(KnowledgeError): OperatorKnowledge(self.root / "limited", limits).publish(context(), {"a":b"long"}, requirements=REQUIREMENTS)
        cid = self.publish()
        self.record(cid)
        with self.assertRaises(KnowledgeError): self.kb.prune([cid], dry_run=False)
        other = self.publish(raw=b"unmeasured")
        self.kb.prune([other]); self.assertTrue((self.kb.directory / "candidates" / other).exists())
        self.kb.prune([other], dry_run=False); self.assertFalse((self.kb.directory / "candidates" / other).exists())

    def test_measurement_limits_validation_and_unknown_comparability(self):
        cid=self.publish()
        self.record(cid)
        small=OperatorKnowledge(self.kb.root,Limits(max_measurements=1))
        with self.assertRaises(KnowledgeError):
            small.record(context(),candidate_id=cid,measurement_id="second",outcome="compile_failure",evidence={"r":"bad"})
        for field,value in [("candidate_us",float("nan")),("model_verdict","invalid")]:
            args={"candidate_id":cid,"measurement_id":"bad","outcome":"no_gain","baseline_us":10,"candidate_us":5,"evidence":{"r":True},field:value}
            with self.assertRaises(KnowledgeError):self.kb.record(context(),**args)
        ctx=context();ctx["case"]["runtime_versions"]={"cann":"unknown"}
        self.record(cid,ctx,mid="unknown",verified=True,verification={"host":True})
        self.assertEqual(self.kb.search(ctx)["candidates"][0]["verified_samples"],0)
        for field,value in [("domain","serving"),("case",{})]:
            bad=context();bad[field]=value
            with self.assertRaises(KnowledgeError):self.publish(bad)


if __name__ == "__main__": unittest.main()