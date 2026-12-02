import json

import numpy as np
import pytest

from tactile_local import analyze_local, load_candidate
from tactile_registration import inspect_cloud


def inputs(tmp_path, indices=None):
    candidate = tmp_path / 'candidate.json'
    candidate.write_text(json.dumps(dict(
        schema='visuo-vendor-taxel-candidate-v1', model='test', sha256='vendor',
        source_taxel_ids=list(range(1, 136)), unit_scale_to_m_candidate=.001,
        taxel_positions_source_units=[[i * .1, 1, 2] for i in range(135)])))
    packet = dict(session_id='one', sequence=1, detection={
        key: dict(contact=True, active_taxel_indices=[58] if indices is None else indices,
                  positive_normal_delta_n=[.2] * 135) for key in ('13', '17')})
    event = tmp_path / 'events.jsonl'
    row = json.dumps(dict(type='stop', reason='contact_modules_13_17', tactile=packet))
    event.write_text(row + '\n' + row)
    return candidate, event


def test_vendor_identity_scale_dedup_and_separate_frames(tmp_path):
    candidate, event = inputs(tmp_path)
    result = analyze_local([event, event], candidate)
    assert result['contact_event_count'] == 1
    assert len(result['contact_records']) == 2
    first, second = result['contact_records']
    assert first['vendor_taxel_id'] == 59 and first['taxel_index'] == 58
    np.testing.assert_allclose(first['point_sensor_m_assumed'], [.0058, .001, .002])
    assert first['frame'] != second['frame']
    assert result['geometry_calibrated'] is result['executable'] is False
    _, problem = inspect_cloud(result)
    assert problem['status'] == 'needs_calibrated_contact_cloud'


@pytest.mark.parametrize('indices', [[135], [-1], [1.5], [True], [1, 1]])
def test_invalid_indices_rejected(tmp_path, indices):
    candidate, event = inputs(tmp_path, indices)
    with pytest.raises(ValueError):
        analyze_local([event], candidate)


@pytest.mark.parametrize('field,value', [
    ('source_taxel_ids', list(range(135))),
    ('unit_scale_to_m_candidate', float('nan')),
    ('taxel_positions_source_units', [[0, 0, 0]] * 135)])
def test_invalid_layout_rejected(tmp_path, field, value):
    candidate, _ = inputs(tmp_path)
    data = json.loads(candidate.read_text())
    data[field] = value
    candidate.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_candidate(candidate)
