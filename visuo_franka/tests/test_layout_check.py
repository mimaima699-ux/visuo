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
