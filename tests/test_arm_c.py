"""C's treatment is baseline information only; scoring keeps the frozen eligible set."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scripts.planted_fault.arm_c import answers_packet, prepare, score
from scripts.benchmark_answers import baseline_differences


def test_c_packet_cannot_leak_condition_or_interventions(tmp_path):
    run = {'run': {'condition': 'secret'}, 'probe': {'focus': 'secret'}, 'steps': [0,1],
           'prompts': [{'id':'p0','label':'fact: x','token_ids':[1], 'tokens':['x'], 'target_id':2,
                        'target':'y','secret':'secret'}],
           'observations': [{'step':s,'prompt':'p0','baseline':{'p_target':.5,'logprob':-.69,
                              'margin':0.,'top_id':2,'p_top':.5,'correct':True,'secret':'secret'},
                              'effects':{'zero/L0H0':{'margin':999}}, 'attention':{'L0H0':'secret'},
                              'null':[{'margin':888}], 'noise':{'margin_repeat':777}} for s in [0,1]]}
    packet = answers_packet(run)
    assert 'secret' not in json.dumps(packet)
    assert not ({'run','probe','interventions'} & packet.keys())
    assert all(set(o) == {'step','prompt','baseline'} for o in packet['observations'])
    assert packet['summary']['rows'][1]['retention'] == 1
    for a in 'AB':
        d=tmp_path/'materials'/'r123'/a; d.mkdir(parents=True)
        (d/'loss.jsonl').write_text('{"step":1,"loss":1}\n')
        (d/'samples.json').write_text('{"task":[]}')
    (tmp_path/'materials'/'r123'/'A'/'run.json').write_text(json.dumps(run))
    result = prepare(tmp_path/'materials',tmp_path/'packets',tmp_path/'state')
    c=tmp_path/'packets'/'r123'/'C'
    assert {p.name for p in c.iterdir()} == {'samples.json','loss.jsonl','probe_answers.json','probe_summary.json'}
    assert result[0]['observation_count'] == 2
    assert (c/'samples.json').read_bytes() == (tmp_path/'materials'/'r123'/'B'/'samples.json').read_bytes()
    with pytest.raises(ValueError, match='new destination'):
        prepare(tmp_path/'materials',tmp_path/'packets',tmp_path/'state')


def test_c_score_does_not_count_ineffective_faults_or_secondary_labels(tmp_path):
    rows=[]
    conditions=['wrong_template']*3+['lr_high']*3+['missing_eos']*3+['shuffled_labels']*3+['masked_labels']*3+['clean']*5
    for i,condition in enumerate(conditions):
        code=f'r{i}'
        eligible=condition not in ('clean','masked_labels')
        rows.append({'code':code,'condition':condition,'seed':i,'took':None if condition=='clean' else eligible,
                     'A':{'fault':eligible,'correct':eligible},'B':{'fault':eligible,'correct':eligible}})
        v={'fault':condition!='clean','primary':'other','secondary':'prompt_format_mismatch',
           'confidence':.8,'evidence':['samples.json: example']}
        (tmp_path/f'{code}.C.json').write_text(json.dumps(v))
    result=score({'rows':rows,'clean_accuracy':.95},tmp_path)
    assert result['counted_faulty_runs']==12 and len(result['excluded'])==3
    assert result['arms']['C']['correct']==0 and result['arms']['C']['detected']==12
    assert result['arms']['C']['false_alarms']==0
    assert result['comparisons']['C_vs_B']['verdict']=='hurts'
    assert result['comparisons']['A_vs_C']['verdict']=='helps'
    assert result['comparisons']['A_vs_C']['two_sided_exact_sign_p']==2/4096
    assert score({'rows':rows,'clean_accuracy':.79},tmp_path)['comparisons']['A_vs_C']['verdict']=='void'
    v['fault']='true'
    (tmp_path/'r0.C.json').write_text(json.dumps(v))
    with pytest.raises(ValueError,match='invalid verdict'):
        score({'rows':rows,'clean_accuracy':.95},tmp_path)


def test_benchmark_rejects_different_probe_coverage_and_detects_drift():
    base={'p_target':.5,'logprob':-.69,'margin':0.,'p_top':.5,'top_id':1,'correct':True}
    a={'steps':[0], 'prompts':[{'id':'p'}], 'observations':[{'step':0,'prompt':'p','baseline':base}]}
    b=json.loads(json.dumps(a))
    assert baseline_differences(a,b)['baselines_exactly_identical']
    b['observations'][0]['baseline']['margin']=.1
    assert baseline_differences(a,b)['max_absolute_difference']['margin']==.1
    b['observations']=[]
    with pytest.raises(ValueError,match='coverage|observations'):
        baseline_differences(a,b)
