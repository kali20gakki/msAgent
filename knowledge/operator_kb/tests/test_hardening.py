"""Method cache lifecycle and evidence linking without model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from operators import KnowledgeError, MethodCards, OperatorKnowledge
from test_operators import context, REQUIREMENTS

class MethodTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"kb";self.cards=MethodCards(self.root)
        self.path=self.root/"kernel/methods/m.md";self.path.parent.mkdir(parents=True)
        self.write()

    def write(self, revision=1, status="active", conditions='{"dtype":"bf16"}'):
        self.path.write_text(f'---\nid: layout\ndomain: kernel\ntitle: weight transpose cache\nrevision: {revision}\nstatus: {status}\nconditions: {conditions}\nkeywords: [transpose, cache]\nevidence_strength: hypothesis\n---\nPrecompute stable weight layout.\n',encoding="utf-8")

    def search(self, **kwargs):
        return self.cards.search("weight transpose", {"dtype":"bf16"}, domain="kernel", **kwargs)

    def test_reuse_rebuild_and_revision(self):
        self.assertEqual(self.search()[0]["id"],"layout")
        cache=self.root/"kernel/methods-index.json"
        self.assertTrue(cache.exists())
        with patch.object(MethodCards,"_read_cards",side_effect=AssertionError("must reuse cache")):
            self.assertTrue(MethodCards(self.root).search("transpose",{"dtype":"bf16"},domain="kernel"))
        self.write(revision=2)
        with self.assertRaises(KnowledgeError): self.cards.get("layout",domain="kernel",revision=1)
        self.assertEqual(int(self.cards.get("layout",domain="kernel",revision=2)["head"]["revision"]),2)
        self.write(status="archived");self.assertFalse(self.search())
        self.write();cache.write_text("broken");self.assertTrue(self.search())
        self.path.unlink();self.assertFalse(self.search())

    def test_conditions_unknown_domain_and_duplicate(self):
        self.write(conditions='{"dtype":"bf16","alignment":32}')
        self.assertFalse(self.search())
        self.assertEqual(self.search(include_unknown=True)[0]["match_status"],"unknown")
        self.assertFalse(self.cards.search("transpose",{"dtype":"fp32","alignment":32},domain="kernel",include_unknown=True))
        with self.assertRaises(KnowledgeError): self.cards.search("transpose",{},domain="serving")
        (self.path.parent/"duplicate.md").write_bytes(self.path.read_bytes())
        with self.assertRaises(KnowledgeError): self.search()

    def test_evidence_linked_by_revision_no_automatic_promotion(self):
        kb=OperatorKnowledge(self.root)
        cid=kb.publish(context(),{"patch":b"x"},requirements=REQUIREMENTS)["candidate_id"]
        kwargs=dict(candidate_id=cid,measurement_id="run/attempt",outcome="no_gain",baseline_us=10,candidate_us=5,
                    evidence={"report":"r"},methods=[{"id":"layout","revision":1}])
        kb.record(context(),**kwargs)
        kb.record(context(),**kwargs,verified=True,verification={"host":True})
        self.assertEqual(len(kb.method_evidence("kernel","layout",1)),1)
        self.assertFalse(kb.method_evidence("kernel","layout",2))
        self.assertEqual(self.cards.get("layout",domain="kernel")["head"]["evidence_strength"],"hypothesis")
        kwargs["methods"]=[{"id":"missing","revision":1}]
        with self.assertRaises(KnowledgeError): kb.record(context(),**kwargs)

    def test_domain_directory_isolation_and_misfiled_card(self):
        # Other namespaces are neither scanned nor modified, even if malformed.
        other=self.root/"serving";other.mkdir()
        (other/"methods").mkdir();(other/"methods/m.md").write_text("invalid")
        (self.root/"methods").mkdir();(self.root/"methods/legacy.md").write_text("invalid")
        self.assertTrue(self.search())
        kb=OperatorKnowledge(self.root)
        cid=kb.publish(context(),{"p":b"patch"},requirements=REQUIREMENTS)["candidate_id"]
        self.assertTrue((self.root/"kernel/candidates"/cid/"knowledge.json").exists())
        self.assertTrue((self.root/"kernel/.lock").exists())
        self.assertFalse((other/".lock").exists())
        self.assertFalse((self.root/"candidates").exists())
        with self.assertRaises(KnowledgeError):
            kb.materialize(context(),cid,other/"materialized")
        self.path.write_text(self.path.read_text().replace("domain: kernel","domain: serving"))
        with self.assertRaises(KnowledgeError):self.search()

    def test_symlink_rejected(self):
        outside=self.root.parent/"outside.md";outside.write_bytes(self.path.read_bytes());self.path.unlink()
        try:self.path.symlink_to(outside)
        except OSError:self.skipTest("symlink privilege unavailable")
        with self.assertRaises(KnowledgeError):self.search()