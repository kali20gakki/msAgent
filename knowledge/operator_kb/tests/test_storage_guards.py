"""CLI isolation, concurrent publications and host evidence checks."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from operators import KnowledgeError, OperatorKnowledge
from test_operators import context, REQUIREMENTS

PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from host_record import verify
from selfcheck import check

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.kb=OperatorKnowledge(self.root/"kb")
        self.counter=0

    def call(self, request, ok=True, script="adapter.py", flags=()):
        self.counter+=1
        req=self.root/f"request{self.counter}.json";out=self.root/f"response{self.counter}.json"
        req.write_text(json.dumps(request),encoding="utf-8")
        result=subprocess.run([sys.executable,str(PACKAGE/script),"--root",str(self.kb.root),"--request",str(req),"--output",str(out),*flags],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode==0,ok,result.stderr)
        return json.loads(out.read_text()) if ok else None

    def test_real_cli_roundtrip_and_diagnostics(self):
        material=self.root/"patch";material.write_bytes(b"candidate")
        ctx=context()
        self.call({"operation":"search","context":ctx})
        cid=self.call({"operation":"publish","context":ctx,"files":{"p":str(material)},"requirements":REQUIREMENTS})["candidate_id"]
        self.call({"operation":"record","context":ctx,"measurement":{"candidate_id":cid,"measurement_id":"r/a","outcome":"no_gain","model_verdict":"operator_only","baseline_us":10,"candidate_us":5,"evidence":{"r":"test"},"verified":True}})
        hit=self.call({"operation":"search","context":ctx})["candidates"][0]
        self.assertFalse(hit["measurements"][0]["verified"])
        self.call({"operation":"materialize","context":ctx,"candidate_id":cid,"destination":str(self.root/"out")})
        self.assertEqual((self.root/"out/p").read_bytes(),b"candidate")
        receipt=check(self.root,self.root/"adapter-audit/experience.jsonl")
        self.assertTrue(receipt["ok"],receipt)
        self.call({"operation":"search","domain":"serving","context":ctx},ok=False)

    def test_host_bound_reports_and_same_measurement_upgrade(self):
        cid=self.kb.publish(context(),{"p":b"candidate"},requirements=REQUIREMENTS)["candidate_id"]
        (self.root/"snapshot").write_bytes(b"candidate")
        timing=self.root/"timing.json";model=self.root/"model.json"
        timing.write_text(json.dumps({"baseline":10,"candidate":5,"precision":True,"boundary":"demo"}))
        model.write_text(json.dumps({"directive":"keep"}))
        request={"context":context(),"candidate_id":cid,"measurement_id":"host/a","verification":{"workspace":str(self.root),
                 "artifacts":{"p":"snapshot"},"timing":{"path":"timing.json","sha256":hashlib.sha256(timing.read_bytes()).hexdigest(),"baseline_field":"baseline","candidate_field":"candidate","precision_field":"precision"},
                 "model":{"path":"model.json","sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"directive_field":"directive"}}}
        self.call(request,ok=False,script="host_record.py")
        result=self.call(request,script="host_record.py",flags=("--trust-harness",))
        self.assertEqual(result["status"],"created")
        self.assertEqual(self.kb.search(context())["candidates"][0]["median_us"],5)
        self.call(request,script="host_record.py",flags=("--trust-harness",))
        self.assertEqual(len(self.kb.search(context())["candidates"][0]["measurements"]),1)
        (self.root/"snapshot").write_bytes(b"wrong")
        self.call(request,ok=False,script="host_record.py",flags=("--trust-harness",))

    def test_parallel_cli_publication(self):
        processes=[]
        for i in range(4):
            material=self.root/f"p{i}";material.write_bytes(str(i).encode())
            request=self.root/f"req{i}.json";request.write_text(json.dumps({"operation":"publish","context":context(),"files":{"p":str(material)},"requirements":REQUIREMENTS}))
            processes.append(subprocess.Popen([sys.executable,str(PACKAGE/"adapter.py"),"--root",str(self.kb.root),"--request",str(request),"--output",str(self.root/f"out{i}.json")],stdout=subprocess.PIPE,stderr=subprocess.PIPE))
        for process in processes:
            out,err=process.communicate(timeout=30);self.assertEqual(process.returncode,0,err)
        self.assertEqual(len(self.kb.search(context())["candidates"]),4)
    def test_parallel_measurement_updates_preserve_every_attempt(self):
        cid=self.kb.publish(context(),{"p":b"x"},requirements=REQUIREMENTS)["candidate_id"]
        processes=[]
        for i in range(4):
            request=self.root/f"record{i}.json"
            request.write_text(json.dumps({"operation":"record","context":context(),"measurement":{
                "candidate_id":cid,"measurement_id":f"attempt-{i}","outcome":"no_gain","baseline_us":10,
                "candidate_us":5,"model_verdict":"operator_only","evidence":{"report":str(i)}}}))
            processes.append(subprocess.Popen([sys.executable,str(PACKAGE/"adapter.py"),"--root",str(self.kb.root),"--request",str(request),"--output",str(self.root/f"record-out{i}.json")],stdout=subprocess.PIPE,stderr=subprocess.PIPE))
        for process in processes:
            _,err=process.communicate(timeout=30);self.assertEqual(process.returncode,0,err)
        self.assertEqual(len(self.kb.search(context())["candidates"][0]["measurements"]),4)
