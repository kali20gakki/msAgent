import json
import sqlite3
import struct
from pathlib import Path
import tempfile
import unittest
from deploy_eval_v2.native_results import validate_native_result
from deploy_eval_v2.performance_evidence import summarize
from deploy_eval_v2.protocol import ProtocolError


def npy(values):
    base="{'descr': '<f8', 'fortran_order': False, 'shape': (%d,), }"%len(values)
    header=base+' '*((-(10+len(base)+1))%64)+'\n'
    return (b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header.encode('latin1')+
            struct.pack('<%dd'%len(values),*values))


class PerformanceEvidenceTests(unittest.TestCase):
    def fixture(self,folder,steady=False,timing=True):
        root=Path(folder)
        (root/'execution.json').write_text('{"returncode":0}')
        (root/'native-expectations.json').write_text('[["service","dataset"]]')
        path=root/'outputs/run/performances/service/dataset_details.jsonl';path.parent.mkdir(parents=True)
        rows=[]
        for i in range(20):
            row=dict(id=i,success=True,input_tokens=10,output_tokens=5)
            if timing is True: row.update(start_time=i*.5,end_time=i*.5+.8)
            if timing=='db': row.update(db_name='store.db',time_points={'__db_ref__':i+1})
            rows.append(json.dumps(row))
        path.write_text('\n'.join(rows))
        if timing=='db':
            db=path.parent/'db_data/store.db';db.parent.mkdir()
            store=sqlite3.connect(db)
            try:
                store.execute('create table numpy_store (id integer primary key, arr_blob blob)')
                for i in range(20):
                    store.execute('insert into numpy_store values (?,?)',
                                  (i+1,npy([i*.5,i*.5+.1,i*.5+.8])))
                store.commit()
            finally:
                store.close()
        self.last_path=path
        log=root/'outputs/run/logs/worker.log';log.parent.mkdir(parents=True);log.write_text('evidence')
        stage='stable' if steady else 'total'
        data={key:{stage:value} for key,value in {'Benchmark Duration':'8500 ms' if steady else '10300 ms','Total Requests':18 if steady else 20,
              'Success Requests':18 if steady else 20,'Failed Requests':0,'Max Concurrency':2,
              'Request Throughput':'2.1176 req/s' if steady else '1.9417 req/s'}.items()}
        summary=path.with_name('dataset.json');summary.write_text(json.dumps(data))
        case=dict(formal_requests=20,concurrency=2,steady_state=steady,input_tokens=12)
        native=validate_native_result(root,case)
        return root,path,summary,data,case,native

    def test_native_summary_and_timing_evidence_can_be_verified(self):
        for steady in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                root,_,_,_,case,native=self.fixture(folder,steady)
                report=summarize(root,case,native)
                self.assertEqual(report['status'],'VERIFIED')
                self.assertEqual(native['request_groups'][0]['observed_tokens']['input_tokens']['total'],200)
                # The target never gates; the measured spread is reported beside it.
                self.assertEqual(report['groups'][0]['input_tokens'],
                                 dict(target=12,observed=dict(scope='formal_requests',count=20,
                                                              min=10,max=10,mean=10)))

    def test_db_time_points_restore_steady_window(self):
        with tempfile.TemporaryDirectory() as folder:
            root,_,_,_,case,native=self.fixture(folder,True,'db')
            self.assertEqual(native['request_groups'][0]['timing_count'],20)
            self.assertEqual(summarize(root,case,native)['status'],'VERIFIED')

    def test_unsafe_db_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fixture(folder,False,'db')
            path=self.last_path
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            rows[0]['db_name']='../store.db'
            path.write_text('\n'.join(json.dumps(row) for row in rows))
            with self.assertRaises(ProtocolError):
                validate_native_result(Path(folder),dict(formal_requests=20,concurrency=2,steady_state=False))

    def test_missing_timing_short_window_and_modified_details_are_unverified(self):
        with tempfile.TemporaryDirectory() as folder:
            root,path,summary,data,case,native=self.fixture(folder,True,False)
            self.assertEqual(summarize(root,case,native)['groups'][0]['reason'],'FULL_REQUEST_TIMING_UNAVAILABLE')
            path.write_text(path.read_text()+'\n')
            self.assertEqual(summarize(root,case,native)['groups'][0]['reason'],'DETAIL_EVIDENCE_CHANGED')
        with tempfile.TemporaryDirectory() as folder:
            root,_,summary,data,case,native=self.fixture(folder,True)
            data['Benchmark Duration']['stable']='1000 ms';data['Request Throughput']['stable']='18 req/s'
            summary.write_text(json.dumps(data))
            self.assertEqual(summarize(root,case,native)['groups'][0]['reason'],'SUMMARY_TIMING_MISMATCH')

    def test_real_short_stable_interval_is_a_limitation(self):
        with tempfile.TemporaryDirectory() as folder:
            root,path,summary,data,case,_=self.fixture(folder,True)
            path.write_text('\n'.join(path.read_text().splitlines()[:4]))
            case['formal_requests']=4
            native=validate_native_result(root,case)
            data['Benchmark Duration']['stable']='500 ms'
            data['Request Throughput']['stable']='4 req/s'
            data['Total Requests']['stable']=2;data['Success Requests']['stable']=2
            summary.write_text(json.dumps(data))
            report=summarize(root,case,native)
            # A short stable window is advisory: measured values stay valid.
            self.assertEqual(report['status'],'VERIFIED')
            self.assertEqual(report['limitations'],['STEADY_WINDOW_TOO_SHORT'])

    def test_summary_count_and_throughput_must_agree(self):
        for field,value in [('Total Requests',19),('Failed Requests',1),('Request Throughput','99 req/s'),
                            ('Benchmark Duration','nan ms'),('Max Concurrency',4)]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as folder:
                root,_,summary,data,case,native=self.fixture(folder)
                data[field]['total']=value;summary.write_text(json.dumps(data))
                self.assertEqual(summarize(root,case,native)['status'],'UNVERIFIED')
