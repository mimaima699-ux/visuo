import json

import pytest

from tactile_layout_check import analyze_positions
from test_tactile_local import inputs


def fixture(tmp_path, indices):
    candidate, _ = inputs(tmp_path)
    baseline = tmp_path/'baseline.json'
    baseline.write_text(json.dumps(dict(session_id='one', baseline={'13':dict(
        points=[[0, 0, 0]]*135, taxel_on_n=[.2]*135)})))
    marker = tmp_path/'marker.json'
    marker.write_text(json.dumps(dict(session_id='one',module_id=13,after_sequence=0,
                                    positions_in_order=['tip','wrist','right'])))
    samples=tmp_path/'samples.jsonl';rows=[]
    for press, index in enumerate(indices):
        for frame in range(3):
            points=[[0,0,0] for _ in range(135)];points[index]=[0,0,.5]
            rows.append(dict(type='sample',session_id='one',sequence=len(rows)+1,
                             sample_started_monotonic_s=press*6+frame*.24,
                             sample_finished_monotonic_s=press*6+frame*.24+.21,
                             modules={'13':{'distributed_force_n':points}},
                             detection={'17':{'signal_n':.1}}))
    samples.write_text('\n'.join(json.dumps(r) for r in rows)+'\n{"unfinished":')
    return samples,baseline,marker,candidate


def test_separated_regions_produce_relative_directions_without_calibration(tmp_path):
    args=fixture(tmp_path,[100,10,70]);r=analyze_positions(*args)
    assert r['status']=='relative_positions_need_review'
    assert [s['position_label_assumed_from_order'] for s in r['segments']]==['tip','wrist','right']
    assert r['relative_directions']['tip_minus_wrist_m_assumed'][0]==pytest.approx(.009)
    assert r['geometry_calibrated'] is r['mounting_verified'] is r['executable'] is False


def test_missing_press_never_assigns_three_labels(tmp_path):
    r=analyze_positions(*fixture(tmp_path,[100,10]))
    assert r['status']=='incomplete_or_unisolated_press_segments'
    assert r['relative_directions'] is None
    assert all('position_label_assumed_from_order' not in s for s in r['segments'])


def test_wrong_baseline_session_rejected(tmp_path):
    args=fixture(tmp_path,[100,10,70]);base=json.loads(args[1].read_text())
    base['session_id']='other';args[1].write_text(json.dumps(base))
    with pytest.raises(ValueError,match='会话'):analyze_positions(*args)


def diagnostic_fixture(tmp_path):
    args = fixture(tmp_path, [100,10,70])
    base = json.loads(args[1].read_text())
    base.update(schema='paxini-manual-diagnostic-v1', control_eligible=False)
    base['baseline'] = {k:dict(points=[[0.,0.,0.]]*135, taxel_on_n=[.3]*135) for k in ('5','9')}
    args[1].write_text(json.dumps(base))
    marker = json.loads(args[2].read_text())
    marker.update(module_id=9, other_module_id=5,
                  positions_in_order=['body','trapezoid','right_edge'])
    args[2].write_text(json.dumps(marker))
    rows=[]
    for line in args[0].read_text().splitlines()[:-1]:
        row=json.loads(line)
        row.update(type='diagnostic_sample',schema='paxini-manual-diagnostic-v1',
                   control_eligible=False,status='ready',module_ids=[5,9],module_errors={})
        row['modules']={'9':dict(row['modules']['13'],resultant_force_n=[0.,0.,0.]),
                        '5':dict(distributed_force_n=[[0.,0.,0.]]*135,resultant_force_n=[0.,0.,0.])}
        row['detection']={'5':dict(signal_n=.1)}
        rows.append(row)
    args[0].write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    return args,rows


def test_actual_5_9_diagnostic_regions_keep_physical_ids_and_do_not_approve_mount(tmp_path):
    args,_=diagnostic_fixture(tmp_path)
    result=analyze_positions(*args)
    assert result['status']=='relative_positions_need_review'
    assert result['module_id']==9 and result['other_module_id']==5
    assert result['relative_directions']['second_minus_first_m_assumed'][0]==pytest.approx(-.009)
    assert 'tip_minus_wrist_m_assumed' not in result['relative_directions']
    assert result['control_eligible'] is result['geometry_calibrated'] is result['executable'] is False


@pytest.mark.parametrize('fault',['invalid_other','saturation','wrong_counterpart','eligible_baseline'])
def test_diagnostic_faults_never_pass_as_complete_isolated_regions(tmp_path,fault):
    args,rows=diagnostic_fixture(tmp_path)
    if fault=='wrong_counterpart':
        marker=json.loads(args[2].read_text());marker['other_module_id']=17;args[2].write_text(json.dumps(marker))
    if fault=='eligible_baseline':
        base=json.loads(args[1].read_text());base['control_eligible']=True;args[1].write_text(json.dumps(base))
    if fault=='invalid_other':
        rows[1].update(status='error',module_errors={'5':'FF'},error='FF')
        del rows[1]['modules']['5']
    if fault=='saturation': rows[1]['modules']['9']['distributed_force_n'][0]=[0.,0.,25.5]
    args[0].write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    if fault in ('wrong_counterpart','eligible_baseline'):
        with pytest.raises(ValueError): analyze_positions(*args)
    else:
        result=analyze_positions(*args)
        assert result['status']=='incomplete_or_unisolated_press_segments'
        assert len(result['invalid_frames'])==1
