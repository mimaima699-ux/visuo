import copy

import numpy as np
import pytest

from translation_qualification import checked_hold_proof, qualification


def report():
    # Synthetic hold for fault injection; no archived controller state required.
    from test_tactile import robot
    state = robot()
    c = float(np.sqrt(.5))
    state.update(arm_id='panda_2', hold_state=dict(m_ee_kg=.6, m_load_kg=0.,
                 m_total_kg=.6, F_x_Ctotal_m=[0., 0., .02]))
    state['F_T_EE'] = [[c,c,0.,0.], [-c,c,0.,0.], [0.,0.,1.,.1], [0.,0.,0.,1.]]
    diagnostic = dict(schema='tactile-rt-trip-v3', speed_guard_mode='windowed_hold_check',
                      trip_code=0, window_ready=True, tcp_speed_limit_m_s=.01,
                      window_tcp_limit_m_s=.005, elapsed_s=3.1,
                      peak_raw_tcp_speed_m_s=.006, peak_window_tcp_speed_m_s=.002)
    hold = dict(stop_confirmed=True, controller_trip_code=0, completed=True, contact=False,
                hold_duration_s=3.1, trip_diagnostic=diagnostic, stopped_robot=state)
    return dict(hold_check_passed=True, completed=True, arm_stop_confirmed=True, hold=hold)


@pytest.mark.parametrize('fault', ['moved', 'failed_hold', 'other_arm', 'payload', 'tool', 'margin', 'margin_segment'])
def test_reject_mismatched_hold(fault):
    previous = report()
    current = copy.deepcopy(checked_hold_proof(previous))
    checked_hold_proof(previous, current)
    if fault == 'moved': current['O_T_EE'][1][3] += .001
    if fault == 'other_arm': current['arm_id'] = 'panda_1'
    if fault == 'failed_hold': previous['hold_check_passed'] = False
    if fault == 'payload': current['hold_state']['m_total_kg'] += .1
    if fault == 'tool': current['F_T_EE'][2][3] += .02
    if fault == 'margin': previous['stationary_margin'] = True
    if fault == 'margin_segment': previous['hold']['stationary_margin'] = True
    with pytest.raises(RuntimeError):
        checked_hold_proof(previous, current)


@pytest.mark.parametrize('fault', [None, 'no_travel', 'contact', 'stop', 'trip', 'return_error','after_stop','missing'])
def test_single_activation_validates_both_endpoints_and_post_stop(fault):
    origin = checked_hold_proof(report())
    start = np.array(origin['O_T_EE'])[:3, 3]
    calls = []
    def move(target, name):
        calls.append(name)
        actual = copy.deepcopy(origin)
        if fault != 'no_travel':
            for row, value in zip(actual['O_T_EE'], target):
                row[3] = float(value)
        returned, stopped = copy.deepcopy(origin), copy.deepcopy(origin)
        if fault == 'return_error': returned['O_T_EE'][0][3] += .0002
        if fault == 'after_stop': stopped['O_T_EE'][0][3] += .0002
        return dict(completed=True, stop_confirmed=fault != 'stop', contact=fault=='contact',
                    controller_trip_code=4 if fault=='trip' else 0,
                    speed_guard_mode='instantaneous', settled_robot=stopped,
                    outward_robot=None if fault=='missing' else actual, final_robot=returned)
    if fault:
        with pytest.raises(RuntimeError) as caught:
            qualification(origin, move, lambda *a, **kw: None)
        assert not caught.value.translation_check_summary['completed']
        assert calls == ['round_trip']
    else:
        result = qualification(origin, move, lambda *a, **kw: None)
        assert calls == ['round_trip']
        assert result['translation_check_passed'] and not result['exploration_started']
        assert result['measured_outward_m'] == pytest.approx(.0005)
        np.testing.assert_allclose(result['plan']['start_base_m'], start)
        assert result['measured_return_error_m'] == 0


def simulated_round_trip():
    from translation_qualification import translation_plan
    origin = checked_hold_proof(report())
    plan = translation_plan(origin)
    out = copy.deepcopy(origin)
    for row, value in zip(out['O_T_EE'], plan['outward_base_m']):
        row[3] = value
    trial = dict(completed=True, stop_confirmed=True, contact=False, controller_trip_code=0,
                 speed_guard_mode='instantaneous', stationary_margin=False,
                 outward_robot=out, final_robot=origin, settled_robot=copy.deepcopy(origin))
    record = dict(mode='unloaded-translation-qualification', completed=True,
                  translation_check_passed=True, arm_stop_confirmed=True, plan=plan,
                  gripper_commanded=False, exploration_started=False,
                  idle_after=dict(max_position_drift_m=.0001, source_span_s=1.98, unique_robot_frames=64),
                  segments=[dict(name='round_trip',result=trial)])
    return origin, record


@pytest.mark.parametrize('fault', [None,'trip','short','drift','tool','moved','rejected'])
def test_before_contact_rechecks_actual_round_trip_including_post_stop(fault):
    from translation_qualification import checked_translation_proof
    origin, record = simulated_round_trip()
    current = copy.deepcopy(origin)
    trial = record['segments'][0]['result']
    if fault=='trip': trial['controller_trip_code']=4
    if fault=='short': trial['outward_robot']=origin
    if fault=='drift': trial['settled_robot']['O_T_EE'][2][3]+=.00033
    if fault=='tool': current['hold_state']['m_load_kg']+=.15
    if fault=='moved': current['O_T_EE'][0][3]+=.0004
    if fault=='rejected': record['translation_check_passed']=False
    if fault:
        with pytest.raises(RuntimeError):
            checked_translation_proof(record,origin,current)
    else:
        checked_translation_proof(record,origin,current)
