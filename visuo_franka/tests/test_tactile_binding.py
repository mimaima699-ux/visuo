import json
from types import SimpleNamespace

import pytest

import tactile_capture
from tactile_binding import load_binding, logical_modules
from tactile_core import validate_packet
from tactile_dashboard import display_sample
from test_tactile import packet, raw_modules


def metadata():
    return dict(firmware='ADAPTER_FW02.32', module_indices=[5, 9], data_type=3,
                modules=[dict(index=i, point_count=135) for i in (5, 9)])


def wiring(tmp_path):
    path = tmp_path/'wiring.json'
    path.write_text(json.dumps(dict(schema='visuo-tactile-interface-map-v1',
        physical_identity_verified=True, firmware='ADAPTER_FW02.32',
        logical_to_physical={'13': 5, '17': 9})))
    return path


def test_changed_ports_require_explicit_verified_binding(tmp_path):
    with pytest.raises(ValueError, match='硬件与接口映射'):
        load_binding(None, metadata())
    path = wiring(tmp_path)
    assert load_binding(path, metadata()) == {'13': 5, '17': 9}
    doc = json.loads(path.read_text())
    doc['physical_identity_verified'] = False
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='独立按压'):
        load_binding(path, metadata())


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'firmware', 'ports', 'count'])
def test_binding_rejects_mismatched_hardware(tmp_path, change):
    path = wiring(tmp_path)
    doc = json.loads(path.read_text())
    meta = metadata()
    if change == 'duplicate': doc['logical_to_physical']['17'] = 5
    if change == 'missing': doc['logical_to_physical'].pop('17')
    if change == 'firmware': meta['firmware'] = 'different'
    if change == 'ports': meta['module_indices'] = [9, 13]
    if change == 'count': meta['modules'][0]['point_count'] = 134
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError): load_binding(path, meta)


def test_real_source_is_kept_and_displayed_without_changing_geometry_slots():
    binding = {'13': 5, '17': 9}
    physical = {'5': raw_modules()['13'], '9': raw_modules()['17']}
    mapped = logical_modules(physical, binding)
    assert mapped['13']['source_module_id'] == 5
    assert 'source_module_id' not in physical['5']
    p = packet()
    p.update(modules=mapped, module_binding=binding)
    validate_packet(p, now=p['sample_finished_monotonic_s'])
    displayed = display_sample(p)
    assert displayed['module_ids'] == [5, 9]
    assert set(displayed['modules']) == {'5', '9'}
    p['modules']['13']['source_module_id'] = 9
    with pytest.raises(RuntimeError, match='数据源接口'):
        validate_packet(p, now=p['sample_finished_monotonic_s'])


def test_formal_capture_keeps_binding_and_real_register_sources(tmp_path, monkeypatch):
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *args, **kwargs): pass
        def read_snapshot(self): return metadata()
    monkeypatch.setattr(driver, 'Gen3HighSpeedBoard', Board)
    calls = []
    def sample(board, counts):
        calls.append(counts)
        if len(calls) > 6: raise TimeoutError('end fixture')
        return 100., 100.1, {'5': raw_modules()['13'], '9': raw_modules()['17']}
    monkeypatch.setattr(tactile_capture, 'sample_board', sample)
    monkeypatch.setattr(tactile_capture.time, 'sleep', lambda _: None)
    args = SimpleNamespace(output=tmp_path/'capture', port='FAKE', baudrate=921600,
        baseline_frames=5, interval=0., contact_on_n=.3, robot_state=None, module_map=wiring(tmp_path))
    with pytest.raises(TimeoutError): tactile_capture.capture(args)
    base = json.loads((args.output/'baseline.json').read_text())
    assert base['module_binding'] == {'13': 5, '17': 9}
    rows = [json.loads(line) for line in (args.output/'samples.jsonl').read_text().splitlines()]
    assert rows[1]['modules']['13']['source_module_id'] == 5
    assert all(c == {5: 135, 9: 135} for c in calls)


def test_diagnostic_baseline_is_not_promoted_into_control(tmp_path, monkeypatch):
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *args, **kwargs): pass
        def read_snapshot(self): return metadata()
    monkeypatch.setattr(driver, 'Gen3HighSpeedBoard', Board)
    baseline = tmp_path/'diagnostic.json'
    baseline.write_text(json.dumps(dict(control_eligible=False)))
    args = SimpleNamespace(output=tmp_path/'capture', port='FAKE', baudrate=921600,
        module_map=wiring(tmp_path), baseline_from=baseline)
    with pytest.raises(ValueError, match='人工诊断参考禁止'):
        tactile_capture.capture(args)
    assert not (args.output/'baseline.json').exists()
