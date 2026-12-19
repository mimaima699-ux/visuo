"""Release hysteresis fault injection; no sensor writes or robot actions."""
import copy

import numpy as np
import pytest

from relative_unload import RelativeUnload
from tactile_scan_policy import wait_unloaded
from test_close_patch import Clock, packet


def state(stamp, positions=(.0185, .0185)):
    return dict(finger_positions_m=list(positions), width_m=sum(positions),
                arm_received_monotonic_s=stamp, gripper_received_monotonic_s=stamp)


def loading(counts=(1, 1), force=.8):
    return [(packet(10+i, 90.+i*.1, counts, force), state(90.+i*.1, (.017, .017)))
            for i in range(5)]


def released(seq, stamp, normal=.1, resultant=-.4):
    p = packet(seq, stamp, (1, 1), force=normal)
    for k in ('13', '17'):
        p['modules'][k]['resultant_force_n'] = [0., 0., resultant]
        p['detection'][k].update(resultant_delta_n=[0., 0., resultant],
                                 signal_n=max(normal, abs(resultant)),
                                 contact=max(normal, abs(resultant)) >= .3)
    return p


def checker(history=None):
    return RelativeUnload(loading() if history is None else history, state(99., (.016, .016)), 'test')


def stable(check, normal=.1, resultant=-.4, positions=(.0185, .0185)):
    result = None
    for i in range(7):
        stamp = 100.+i*.1
        p = released(200+i, stamp, normal=normal, resultant=resultant)
        result = check.observe(p, state(stamp, positions), stamp)
    return result, p


def test_measured_retreat_and_relative_drop_accept_stable_small_offset_without_rezero():
    check = checker()
    p = released(200, 100.)
    original = copy.deepcopy(p)
    assert not check.observe(p, state(100.), 100.)['candidate']
    assert p == original
    result, p = stable(check)
    assert result['candidate']
    assert result['stable_span_s'] >= .5-1e-8 and result['stable_frames'] >= 5
    assert p['detection']['17']['contact']  # Original absolute detector unchanged.
    assert p['detection']['17']['resultant_delta_n'][2] == -.4
    check.require(p, p['sample_finished_monotonic_s'])


@pytest.mark.parametrize('problem', ['one_side', 'no_spatial', 'too_few', 'duplicates',
                                    'little_drop', 'spatial_residual', 'resultant_residual',
                                    'not_opened', 'one_finger_only', 'not_past_contact'])
def test_soft_pad_relaxation_alone_never_proves_release(problem):
    history = loading()
    positions, normal, resultant = (.0185, .0185), .1, -.4
    if problem == 'one_side': history = loading(counts=(1, 0))
    if problem == 'no_spatial': history = loading(counts=(0, 0))
    if problem == 'too_few': history = history[:2]
    if problem == 'duplicates': history = [history[0]]*10
    if problem == 'little_drop':
        history = loading(force=.3)
        normal = .2
    if problem == 'spatial_residual': normal = .3
    if problem == 'resultant_residual': resultant = -1.1
    if problem == 'not_opened': positions = (.016, .016)
    if problem == 'one_finger_only': positions = (.016, .021)
    if problem == 'not_past_contact':
        history = [(p, state(p['sample_finished_monotonic_s'], (.018, .018))) for p, _ in history]
    check = checker(history)
    result, _ = stable(check, normal, resultant, positions)
    assert not result['candidate'] and check.reference is None


def test_drop_uses_only_taxels_above_real_loading_noise_threshold():
    history = loading(force=.4)
    for p, _ in history:
        for d in p['detection'].values(): d['on_threshold_n'] = .5
    result, _ = stable(checker(history))
    assert not result['candidate']
    assert 'no_reliable_spatial_loading_on_both_sides' in result['reasons']


def test_unstable_force_duplicate_samples_and_skew_do_not_pass():
    check = checker()
    for i in range(15):
        p = released(200+i, 100.+i*.1, resultant=-.3 if i%2 else -.5)
        report = check.observe(p, state(100.+i*.1), 100.+i*.1)
        assert not report['candidate']
    check = checker()
    for _ in range(15):
        assert not check.observe(released(200, 100.), state(100.), 100.)['candidate']
    assert check.reference is None
    check = checker()
    for i in range(15):
        stamp = 100.+i*.1
        assert not check.observe(released(200+i, stamp), state(stamp-.2), stamp)['candidate']


@pytest.mark.parametrize('fault', ['new_taxel', 'resultant', 'overload', 'stale', 'session', 'saturation'])
def test_frozen_release_reference_stops_new_force_and_preserves_hard_faults(fault):
    check = checker()
    _, p = stable(check)
    reference = copy.deepcopy(check.reference)
    if fault == 'new_taxel':
        p['modules']['13']['distributed_force_n'][8][0] = .2
    if fault == 'resultant': p['modules']['17']['resultant_force_n'][1] = .3
    if fault == 'overload': p['patch_safety_event'] = dict(reason='patch_overload_17')
    if fault == 'stale': p['sample_finished_monotonic_s'] -= 1.
    if fault == 'session': p['session_id'] = 'different'
    if fault == 'saturation': p['modules']['13']['distributed_force_n'][0][2] = 25.5
    with pytest.raises((RuntimeError, ValueError)):
        check.require(p, 100.6)
    for k in reference:
        for actual, frozen in zip(check.reference[k], reference[k]):
            np.testing.assert_array_equal(actual, frozen)


def test_relative_mode_integrates_wait_but_absolute_mode_still_rejects_same_residual():
    def run(relative):
        clock = Clock()
        rows = []
        def read():
            elapsed = clock()-100.
            seq = 200+int((elapsed+1e-8)/.1)
            stamp = 100.+(seq-200)*.1
            return released(seq, stamp)
        result = wait_unloaded(read, lambda:state(clock()), 'test',
                               lambda **r:rows.append(r), after=99.9,
                               clock=clock, pause=clock.sleep, relative=relative)
        return result, rows
    with pytest.raises(RuntimeError, match='卸载未确认'): run(None)
    check = checker()
    result, rows = run(check)
    assert result['unloaded'] and result['mode'] == 'relative'
    assert rows[-1]['diagnostic']['relative_unload']['candidate']
    assert rows[-1]['packet']['detection']['17']['contact']


def test_relative_wait_never_masks_latched_overload():
    clock = Clock()
    p = released(200, 100.)
    p['patch_safety_event'] = dict(reason='patch_overload_13')
    with pytest.raises(RuntimeError, match='过载'):
        wait_unloaded(lambda:p, lambda:state(clock()), 'test', lambda **r:None,
                      after=99.9, clock=clock, pause=clock.sleep, relative=checker())


def test_wait_clears_before_transfer_and_frozen_guard_allows_next_site():
    from tactile_scan_policy import execute_sites, scan_plan
    from test_tactile import robot
    check = checker()
    clock = Clock()
    order = []
    def capture(site):
        order.append(('capture', site['index']))
        return dict(stop_confirmed=True, completed=True)
    def unload(site):
        order.append(('unload', site['index']))
        if site['index'] != 0:
            return
        def read():
            seq = 200+int((clock()-100.+1e-8)/.1)
            return released(seq, 100.+(seq-200)*.1)
        result = wait_unloaded(read, lambda:state(clock()), 'test', lambda **r:None,
                               after=99.9, clock=clock, pause=clock.sleep, relative=check)
        assert result['mode'] == 'relative'
    def move(site):
        check.require(released(250, clock()), clock())
        order.append(('move', site['index']))
    result = execute_sites(scan_plan(robot()), capture, unload, move, lambda *a,**kw:None)
    assert result['completed']
    assert order[:4] == [('capture', 0), ('unload', 0), ('move', 1), ('capture', 1)]


def test_offline_replay_records_unverified_loading_without_making_it_clear(tmp_path):
    import json
    from relative_unload import review_session
    control = tmp_path/'control'
    folder = control/'sites'/'00'
    folder.mkdir(parents=True)
    history = loading(counts=(0, 0))
    (folder/'events.jsonl').write_text(''.join(json.dumps(dict(
        type='contact_sample', tactile=p, robot=s))+'\n' for p, s in history))
    rows = [dict(type='release', site=dict(index=0),
                 detail=dict(type='release_start', robot=state(99., (.016, .016))))]
    rows += [dict(type='unload_check', site=dict(index=0),
                  tactile=released(200+i, 100.+i*.1), robot=state(100.+i*.1)) for i in range(7)]
    (control/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result = review_session(tmp_path)
    assert result['executable'] is result['hardware_accessed'] is False
    assert result['sites']['0']['relative_candidate_frames'] == 0
    assert 'no_reliable_spatial_loading_on_both_sides' in result['sites']['0']['last_assessment']['reasons']
