"""Actual file writes and stalled/failing writers, without robot commands."""
import json
import threading

import pytest

from control_recording import QueuedRecorder, RecordingError


def test_stalled_disk_does_not_block_control_and_all_observations_are_drained(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = QueuedRecorder._write_row
    def stalled(self, stream, row):
        entered.set()
        assert release.wait(2.)
        original(self, stream, row)
    monkeypatch.setattr(QueuedRecorder, '_write_row', stalled)
    path, state = tmp_path/'events.jsonl', tmp_path/'robot.json'
    with QueuedRecorder(path, state) as log:
        log('startup_state', robot=dict(sequence=1))
        assert entered.wait(1.)
        # These calls return while the disk writer is still blocked.
        log('contact_sample', robot=dict(sequence=2), tactile=dict(sequence=42))
        log('segment_result', result=dict(stop_confirmed=True))
        assert not release.is_set()
        release.set()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['type'] for r in rows] == ['startup_state', 'contact_sample', 'segment_result']
    assert rows[1]['tactile']['sequence'] == 42
    assert json.loads(state.read_text()) == dict(sequence=2)
    assert all(r['queued_monotonic_s'] <= r['write_started_monotonic_s'] for r in rows)
    assert not log.worker.is_alive()


def test_bounded_backlog_reports_failure_instead_of_dropping_contacts(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = QueuedRecorder._write_row
    def stalled(self, stream, row):
        entered.set()
        assert release.wait(2.)
        original(self, stream, row)
    monkeypatch.setattr(QueuedRecorder, '_write_row', stalled)
    path = tmp_path/'events.jsonl'
    with QueuedRecorder(path, max_pending=1) as log:
        log('first')
        assert entered.wait(1.)
        log('second')
        with pytest.raises(RecordingError, match='队列已满'):
            log('third')
        release.set()
    assert [json.loads(line)['type'] for line in path.read_text().splitlines()] == ['first', 'second']


def test_writer_failure_is_visible_to_control_and_drain(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError('disk full')
    monkeypatch.setattr(QueuedRecorder, '_write_row', fail)
    log = QueuedRecorder(tmp_path/'events.jsonl').__enter__()
    log('motion_sample')
    log.worker.join(timeout=1.)
    with pytest.raises(RecordingError, match='disk full'):
        log.check()
    with pytest.raises(RecordingError, match='disk full'):
        log.close()


def test_recording_failure_preserves_original_motion_fault_and_stop_proof(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError('disk full')
    monkeypatch.setattr(QueuedRecorder, '_write_row', fail)
    fault = RuntimeError('motion fault')
    fault.segment_result = dict(stop_confirmed=True)
    with pytest.raises(RuntimeError, match='motion fault') as caught:
        with QueuedRecorder(tmp_path/'events.jsonl') as log:
            log('motion_sample')
            log.worker.join(timeout=1.)
            raise fault
    assert caught.value is fault
    assert caught.value.segment_result['stop_confirmed']
    assert 'disk full' in caught.value.recording_error


def test_unwritable_record_path_fails_before_entering_control(tmp_path):
    with pytest.raises(RecordingError, match='写入失败'):
        with QueuedRecorder(tmp_path/'missing/events.jsonl'):
            pytest.fail('must not enter motion body')


def test_planning_handoff_sees_all_contacts_and_ignores_old_reply(tmp_path):
    from exploration_recording import ExplorationRecorder
    from tactile_core import atomic_json
    import time
    control = tmp_path/'control'
    control.mkdir()
    directory = tmp_path/'fixed_aperture'
    atomic_json(directory/'response.json',dict(request_id=0,decision={'action':'old'}))
    ticks = []
    def tick():
        ticks.append(time.monotonic())
        assert ticks[-1]-ticks[0] < 3
        if (directory/'request.json').exists():
            request = json.loads((directory/'request.json').read_text())
            assert request['request_id']==1 and request['continuous_controller']
            folder=control/'episodes/0'
            assert json.loads((folder/'summary.json').read_text())['unloaded']
            rows=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
            assert [r['sequence'] for r in rows if r['type']=='contact_sample']==list(range(8))
            atomic_json(directory/'response.json',dict(request_id=1,decision={'action':'stop'}))
    with ExplorationRecorder(control,None) as log:
        log('phase_start',index=0,mode='probe')
        for sequence in range(8):
            log('contact_sample',sequence=sequence)
        log('episode_result',index=0,result=dict(unloaded=True))
        assert log.plan(0,{}, {},tick)==dict(action='stop')
    assert len(ticks)>=2
