import json
from pathlib import Path

import numpy as np
import pytest

from tactile_core import ContactProcessor, atomic_json
from tactile_dashboard import Dashboard, display_sample
from sensor_access import sensor_lock
from test_tactile import Clock, packet, raw_modules, robot


def session(root, stamp=100., force=0.3):
    directory = root/'run'/'tactile'
    directory.mkdir(parents=True,exist_ok=True)
    value = packet(stamp=stamp,force=force)
    value['robot'] = robot(stamp)
    baseline = ContactProcessor([raw_modules()]*5).baseline
    atomic_json(directory/'baseline.json',dict(session_id='test',baseline=baseline))
    atomic_json(directory/'latest.json',value)
    return directory, value


def test_display_uses_real_indexed_axes_and_matching_baseline():
    value = packet(force=0.3)
    base = ContactProcessor([raw_modules()]*5).baseline
    result = display_sample(value, base)
    assert len(result['modules']['13']['raw_n']) == 135
    assert result['modules']['13']['delta_n'][7] == [0.,0.,0.3]
    assert result['modules']['13']['detection']['active_taxel_indices'] == [7]
    assert display_sample(value)['modules']['13']['delta_n'] is None


def test_shared_capture_never_opens_serial_and_deduplicates_history(tmp_path):
    directory, value = session(tmp_path)
    dashboard = Dashboard(tmp_path, port='/DO_NOT_OPEN', clock=Clock())
    dashboard.poll_once()
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] == 'live' and state['source'] == 'capture'
    assert state['sample']['width_mm'] == pytest.approx(60.)
    assert len(state['history']) == 1
    assert dashboard.board is None


def test_follow_only_stale_and_stopped_samples_are_never_live(tmp_path):
    directory, value = session(tmp_path)
    clock = Clock()
    dashboard = Dashboard(tmp_path, follow_only=True, clock=clock)
    dashboard.poll_once()
    clock.sleep(1.)
    assert dashboard.state()['status'] == 'stale'
    dashboard.poll_once()
    assert dashboard.state()['status'] != 'live'
    atomic_json(directory/'latest.json',dict(status='stopped'))
    dashboard.poll_once()
    assert dashboard.state()['status'] == 'stopped'


def test_baseline_session_mismatch_rejected(tmp_path):
    directory, value = session(tmp_path)
    base = json.loads((directory/'baseline.json').read_text())
    base['session_id'] = 'wrong'
    atomic_json(directory/'baseline.json',base)
    dashboard = Dashboard(tmp_path,follow_only=True,clock=Clock())
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] != 'live' and state['sample'] is None
    assert '同一会话' in state['message']


def test_new_session_resets_curve_without_old_baseline(tmp_path):
    directory, value = session(tmp_path)
    clock = Clock()
    dashboard = Dashboard(tmp_path,follow_only=True,clock=clock)
    dashboard.poll_once()
    clock.sleep(.1)
    value.update(session_id='new', sequence=2, sample_started_monotonic_s=clock(),sample_finished_monotonic_s=clock())
    base = json.loads((directory/'baseline.json').read_text())
    base['session_id'] = 'new'
    atomic_json(directory/'baseline.json',base)
    atomic_json(directory/'latest.json',value)
    dashboard.poll_once()
    assert len(dashboard.state()['history']) == 1
    assert dashboard.state()['session_id'] == 'new'


def test_serial_lock_prevents_competing_readers(tmp_path):
    port = str(tmp_path/'FAKE_PORT')
    with sensor_lock(port):
        with pytest.raises(RuntimeError,match='其他采集进程'):
            with sensor_lock(port):
                pytest.fail('two owners')
    with sensor_lock(port):
        pass


def test_independent_sensor_read_has_no_invented_baseline_or_contact(tmp_path,monkeypatch):
    import tactile_dashboard
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self,*a,**kw): pass
        def read_snapshot(self):
            return dict(module_indices=[13,17],modules=[dict(index=i,point_count=135) for i in (13,17)])
    monkeypatch.setattr(driver,'Gen3HighSpeedBoard',Board)
    monkeypatch.setattr(tactile_dashboard,'sample_board',lambda *a:(100.,100.21,raw_modules()))
    dashboard = Dashboard(tmp_path,port=str(tmp_path/'fake'),clock=lambda:100.21)
    dashboard.poll_once()
    state = dashboard.state()
    assert state['status'] == 'live' and state['source'] == 'sensor'
    assert state['sample']['modules']['13']['detection'] is None
    assert state['sample']['modules']['13']['delta_n'] is None


def test_dashboard_waits_while_capture_owns_sensor(tmp_path):
    dashboard = Dashboard(tmp_path,port=str(tmp_path/'fake'))
    with sensor_lock(dashboard.port):
        dashboard.poll_once()
    assert dashboard.state()['status'] == 'waiting'
    assert dashboard.board is None
