"""Contact-driven stop, independent protection and retained dynamic evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import close_until_patch as runner
from close_patch_policy import (PressureTargetLatch, checked_packet, checked_pressure_target,
                                pressure_stop_reason)
from test_close_patch import packet, setup
from test_bilateral_pressure import two_peaks


def test_unilateral_and_alternating_samples_do_not_count_as_bilateral():
    latch = PressureTargetLatch(contact=True)
    for seq in range(1, 12):
        value = latch.update(two_peaks(seq, 100.+seq*.01,
                                       (.8, 0.) if seq % 2 else (0., .9)))
        checked_pressure_target(value, contact=True)
        assert pressure_stop_reason(value, 1, contact=True) is None


def test_same_frame_contact_stops_immediately_and_three_frames_survive_release():
    latch = PressureTargetLatch(contact=True)
    for seq in range(1, 4):
        value = latch.update(two_peaks(seq, 100.+seq*.01, (.4, .3)))
        checked_pressure_target(value, contact=True)
        assert pressure_stop_reason(value, 1, contact=True) == 'bilateral_contact'
        assert len(value['pressure_target_event']['confirmation_samples']) == seq
    retained = latch.update(two_peaks(4, 100.04))
    checked_pressure_target(retained, contact=True)
    assert len(retained['pressure_target_event']['confirmation_samples']) == 3
    assert pressure_stop_reason(retained, 1, contact=True) == 'bilateral_contact'
    assert pressure_stop_reason(retained, 4, contact=True) is None
    # Old confirmation cannot leak into the next site's short response.
    again = latch.update(two_peaks(5, 100.05, (.3, .3)))
    assert again['pressure_target_event']['sequence'] == 5
    assert len(again['pressure_target_event']['confirmation_samples']) == 1


def test_duplicates_and_interrupted_response_do_not_confirm():
    latch = PressureTargetLatch(contact=True)
    first = two_peaks(1, 100., (.3, .3))
    for _ in range(5): value = latch.update(first)
    assert len(value['pressure_target_event']['confirmation_samples']) == 1
    value = latch.update(two_peaks(3, 100.03, (.3, .3)))
    assert value['pressure_target_event']['sequence'] == 3
    assert len(value['pressure_target_event']['confirmation_samples']) == 1
    latch.update(two_peaks(4, 100.04))
    value = latch.update(two_peaks(5, 100.05, (.3, .3)))
    assert len(value['pressure_target_event']['confirmation_samples']) == 1


@pytest.mark.parametrize('kind', ['mode', 'session', 'mapping', 'sequence', 'time', 'threshold', 'point', 'peak'])
def test_inconsistent_confirmation_is_rejected(kind):
    latch = PressureTargetLatch(contact=True)
    for seq in range(1, 4):
        value = latch.update(two_peaks(seq, 100.+seq*.01, (.4, .3)))
    value = copy.deepcopy(value)
    event = value['pressure_target_event']
    evidence = event['confirmation_samples']
    if kind == 'mode': value['pressure_target_config']['target_n'] = 1.1
    if kind == 'session': event['session_id'] = 'other'
    if kind == 'mapping': evidence[0]['sides']['13']['source_module_id'] = 5
    if kind == 'sequence': evidence[1]['sequence'] = 1
    if kind == 'time': evidence[1]['sample_finished_monotonic_s'] = 200.
    if kind == 'threshold': evidence[0]['sides']['13']['threshold_n'] = .1
    if kind == 'point': evidence[0]['sides']['17']['active_normal_n'] = {}
    if kind == 'peak': event['per_side_peak_n']['13'] = .6
    with pytest.raises(RuntimeError): checked_pressure_target(value, contact=True)


@pytest.mark.parametrize('kind', ['taxel', 'sum', 'resultant'])
def test_protection_precedes_bilateral_contact_and_retains_brief_limit(kind):
    latch = PressureTargetLatch(contact=True)
    value = two_peaks(1, 100., (.4, .3))
    if kind == 'taxel': value = two_peaks(1, 100., (1.2, .3))
    if kind == 'sum': value['detection']['13']['positive_normal_delta_n'] = [.4]*12+[0.]*123
    if kind == 'resultant': value['detection']['13']['resultant_delta_n'] = [2.4, 0., 0.]
    value = latch.update(value)
    checked_pressure_target(value, contact=True)
    assert pressure_stop_reason(value, 1, contact=True) == 'pressure_target_13'
    retained = latch.update(two_peaks(2, 100.01))
    assert pressure_stop_reason(retained, 1, contact=True) == 'pressure_target_13'
    assert pressure_stop_reason(retained, 2, contact=True) is None
    assert retained['pressure_limit_event']['diagnostic']['exceeded']


@pytest.mark.parametrize('outcome', ['confirmed', 'one_frame', 'unilateral', 'alternating',
                                     'soft', 'hard', 'stale', 'ff', 'no_progress'])
def test_real_closure_continues_unilateral_stops_on_contact_and_preserves_faults(
        tmp_path, monkeypatch, outcome):
    monitor, actions, clock = setup(tmp_path, monkeypatch,
                                     'no_progress' if outcome == 'no_progress' else 'none')
    latch = PressureTargetLatch(contact=True)
    stamp, seq, cached = [None], [0], [None]
    bilateral_frames = [0]

    def read(*args, **kwargs):
        if stamp[0] == clock(): return cached[0]
        stamp[0] = clock()
        seq[0] += 1
        peaks = (.6, 0.) if actions.goals else (0., 0.)
        if len(actions.goals) >= 3:
            if outcome in ('confirmed', 'one_frame'):
                if bilateral_frames[0] < (3 if outcome == 'confirmed' else 1):
                    peaks = (.4, .3)
                else: peaks = (0., 0.)
                bilateral_frames[0] += 1
            if outcome == 'alternating': peaks = (.4, 0.) if seq[0] % 2 else (0., .4)
            if outcome == 'soft': peaks = (1.2, 0.)
            if outcome == 'hard': peaks = (1.5, 0.)
            if outcome == 'stale': raise RuntimeError('stale tactile')
        value = two_peaks(seq[0], clock(), peaks)
        if outcome == 'ff' and len(actions.goals) >= 3:
            value['modules']['13']['distributed_force_n'][0][2] = 25.5
        cached[0] = latch.update(value)
        return cached[0]

    monkeypatch.setattr(runner, 'read_tactile', read)
    def run():
        return runner.run(monitor, actions, Path('fake'), tmp_path/'control', tmp_path/'robot.json',
                          clock=clock, pause=clock.sleep, continuous=True, bilateral_contact=True)
    if outcome in ('hard', 'stale', 'ff'):
        with pytest.raises((RuntimeError, ValueError)): run()
        result = json.loads((tmp_path/'control/summary.json').read_text())
        assert not result['completed'] and len(actions.goals) == 3
    else:
        result = run()
        assert result['completed'] is (outcome == 'confirmed')
        if outcome in ('confirmed', 'one_frame', 'soft'): assert len(actions.goals) == 3
        if outcome == 'confirmed':
            assert result['bilateral_contact_confirmed']
            assert result['reason'] == 'bilateral_contact_confirmed'
            # Contact completion is distinct from the old 12-frame/2.5s quota.
            assert not result['quality']['complete']
        if outcome == 'soft':
            assert result['pressure_limit_reached']
            assert result['reason'] == 'protective_stop_pressure_target_13'
        if outcome == 'no_progress': assert len(actions.goals) == 1
    assert result['stop_confirmed'] and actions.stops
    assert min(actions.goals) >= .020
    assert result['first_contact_width_m']-result['final_width_m'] <= .003+1e-8


def test_collector_retains_same_frame_evidence_before_latest_replaces_it(tmp_path, monkeypatch):
    import tactile_capture
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *a, **kw): pass
        def read_snapshot(self):
            return dict(module_indices=[13, 17], firmware='test',
                        modules=[dict(index=i, point_count=135) for i in (13, 17)])
    monkeypatch.setattr(driver, 'Gen3HighSpeedBoard', Board)
    count = [0]
    def sample(*_):
        count[0] += 1
        if count[0] > 10: raise KeyboardInterrupt()
        p = packet(count[0], 100.+count[0]*.25,
                   (1, 1) if 6 <= count[0] <= 8 else (0, 0), force=.3)
        return p['sample_started_monotonic_s'], p['sample_finished_monotonic_s'], p['modules']
    monkeypatch.setattr(tactile_capture, 'sample_board', sample)
    monkeypatch.setattr(tactile_capture.time, 'sleep', lambda _:None)
    args = SimpleNamespace(output=tmp_path/'capture', port='FAKE', baudrate=921600,
        baseline_frames=5, interval=0., contact_on_n=.3, robot_state=None, patch_safety=True,
        bilateral_contact=True)
    with pytest.raises(KeyboardInterrupt): tactile_capture.capture(args)
    rows = [json.loads(line) for line in (args.output/'samples.jsonl').read_text().splitlines()][1:]
    for row in rows: checked_pressure_target(row, contact=True)
    event = rows[-1]['pressure_target_event']
    assert len(event['confirmation_samples']) == 3
    assert pressure_stop_reason(rows[-1], 1, contact=True) == 'bilateral_contact'
    assert not any(d['contact'] for d in rows[-1]['detection'].values())
