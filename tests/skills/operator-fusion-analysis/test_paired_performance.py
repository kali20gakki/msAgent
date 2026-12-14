import copy
import runpy
from pathlib import Path

import pytest

CHECK = runpy.run_path(str(Path(__file__).parents[3] / 'src/domain_agents/common/skills/tuner/operator-fusion-analysis/scripts/check_paired_performance.py'))['check']


@pytest.fixture
def pair(tmp_path):
    (tmp_path / 'raw.json').write_text('{"measured": true}')
    side = {'implementation':'sha256:baseline', 'protocol':{
        'hardware':'910B4/device0', 'software':'CANN9.1/torch2.10',
        'shape':[8,5120], 'dtype':'bf16', 'stride':[8192,1],
        'graph_mode':'graph_replay', 'timing_method':'npu_event',
        'scope':'qkv pack and q/k norm, all output writes',
        'warmup':10, 'repeats':100, 'allocation':'preallocated outputs',
        'synchronization':'same stream, event around all replays'},
        'samples_us':[10,11,12], 'evidence_refs':['raw.json']}
    candidate = copy.deepcopy(side)
    candidate.update(implementation='sha256:candidate',samples_us=[6,7,8])
    return {'schema_version':1,'candidate_id':'qkv','baseline':side,'candidate':candidate},tmp_path


def test_paired_samples(pair):
    spec, root = pair
    result = CHECK(spec,root)
    assert (result['baseline_us'],result['candidate_us'],result['saving_us']) == (11,7,4)


@pytest.mark.parametrize('field,value',[('timing_method','msprof_op_task_duration'),('graph_mode','eager'),('stride',[5120,1]),('scope','pack only'),('software','other CANN')])
def test_cross_protocol_rejected(pair,field,value):
    spec,root=pair
    spec['candidate']['protocol'][field]=value
    with pytest.raises(ValueError,match='protocols differ'): CHECK(spec,root)


def test_missing_or_nonfinite_samples_rejected(pair):
    spec,root=pair
    spec['candidate']['samples_us']=[float('nan'),7,8]
    with pytest.raises(ValueError,match='samples_us'): CHECK(spec,root)


def test_evidence_must_exist(pair):
    spec,root=pair
    spec['candidate']['evidence_refs']=['missing.log']
    with pytest.raises(ValueError,match='missing or invalid'): CHECK(spec,root)
