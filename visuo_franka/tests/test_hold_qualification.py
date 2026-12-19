"""Isolate holding; no qualification result may trigger a planner or retry."""
import copy

import pytest

from hold_qualification import check_stop_trace, observe_idle, qualification
from test_close_patch import Clock, packet
from test_fixed_aperture import state


@pytest.mark.parametrize('fault', ['offset', 'accurate', 'drifting', 'large', 'gap', 'mode', 'touch'])
def test_separate_stop_shift_from_settled_drift_without_permitting_translation(fault):
    clock, events = Clock(), []
    x = .00004 if fault == 'accurate' else .00044
    def read():
        shift = .00051 if fault=='large' else x
        walk = (clock()-100.)*(.00004 if fault=='drifting' else .000004)
        return dict(state(clock(), (shift+walk,0.,0.)), robot_mode=2 if fault=='mode' else 1)
    def after():
        def tactile():
            return packet(int(clock()*1000), clock(), (1,0) if fault=='touch' else (0,0), .4)
        return observe_idle(state(), read, tactile, lambda:None, lambda kind,**kw:events.append(kw),
                            lambda:False, clock, clock.sleep,
                            post_stop=dict(last_stamp_s=99.7 if fault=='gap' else 99.99, max_offset_m=x))
    def hold():
        return dict(completed=True, stop_confirmed=True, stationary_margin=True,
                    controller_trip_code=0, hold_duration_s=3.01)
    if fault in ('offset','accurate'):
        summary = qualification(hold, after)
        assert summary['active_hold_passed'] and summary['post_stop_stable']
        assert summary['hold_check_passed'] == (fault=='accurate')
        assert summary['within_origin_tolerance'] == (fault=='accurate')
        assert not summary['translation_eligible']
        assert summary['idle_after']['max_settled_drift_m'] < .00001
    else:
        with pytest.raises(RuntimeError) as err:
            qualification(hold, after)
        assert not err.value.hold_check_summary['hold_check_passed']
        if fault=='large': assert events[0]['offset_from_origin_m'] > .0005


@pytest.mark.parametrize('bad', ['gap','transient','collision','moving','empty',None])
def test_stop_trace_does_not_hide_an_excursion_before_stable_samples(bad):
    def frame(t, x):
        return dict(received=t, O_T_EE=state(t,(x,0.,0.))['O_T_EE'], robot_mode=1,
                    current_errors=[], joint_collision=[0]*7,cartesian_collision=[0]*6)
    frames=[frame(100.02,.00004),frame(100.06,.00045),frame(100.09,.00044)]
    if bad=='gap': frames[-1]['received']=100.3
    if bad=='transient': frames[1]=frame(100.06,.00051)
    if bad=='collision': frames[1]['joint_collision'][4]=1
    if bad=='moving': frames[-1]['robot_mode']=2
    if bad=='empty': frames=[]
    if bad:
        with pytest.raises(RuntimeError): check_stop_trace(state(),100.,frames)
    else:
        assert check_stop_trace(state(),100.,frames)['max_offset_m']==pytest.approx(.00045)


@pytest.mark.parametrize('fault', [None, 'stop', 'trip', 'short', 'after', 'exception'])
def test_qualification_never_retries_hold_or_treats_fault_as_pass(fault):
    calls = []
    result = dict(completed=True, stop_confirmed=fault != 'stop',
                  controller_trip_code=4 if fault == 'trip' else 0,
                  hold_duration_s=.3 if fault == 'short' else 3.02)
    def hold():
        calls.append('hold')
        if fault == 'exception':
            exc = RuntimeError('raw speed trip')
            exc.segment_result = dict(completed=False, stop_confirmed=True, controller_trip_code=4)
            raise exc
        return copy.deepcopy(result)
    def after():
        calls.append('after')
        if fault == 'after': raise RuntimeError('stale passive feedback')
        return dict(unique_robot_frames=80)
    if fault:
        with pytest.raises(RuntimeError) as caught:
            qualification(hold, after)
        summary = caught.value.hold_check_summary
        assert not summary['completed'] and not summary['hold_check_passed']
        assert summary['arm_stop_confirmed'] == (fault != 'stop')
    else:
        summary = qualification(hold, after)
        assert summary['completed'] and summary['hold_check_passed']
    assert calls == (['hold'] if fault == 'stop' else ['hold', 'after'])
    assert not summary['exploration_started'] and not summary['full_object_pose_available']
    assert not summary['passive_and_rt_sampling_equal']


@pytest.mark.parametrize('fault', [None, 'duplicate', 'backward', 'contact', 'drift', 'shutdown'])
def test_idle_records_unique_source_frames_and_refuses_bad_evidence(fault):
    clock, events, idle_checks = Clock(), [], []
    origin = state()
    def read():
        stamp = 100. if fault == 'duplicate' else clock()
        if fault == 'backward' and clock() > 100.5: stamp -= .1
        return state(stamp, (.0002 if fault == 'drift' else 0., 0., 0.))
    def tactile():
        return packet(int(clock()*1000), clock(), (1,0) if fault == 'contact' else (0,0), .4)
    def idle(): idle_checks.append(clock())
    def record(kind, **extra): events.append((kind, extra))
    args = (origin, read, tactile, idle, record, lambda:fault == 'shutdown')
    if fault:
        with pytest.raises(RuntimeError): observe_idle(*args, clock=clock, pause=clock.sleep)
    else:
        summary = observe_idle(*args, clock=clock, pause=clock.sleep)
        assert len(events) == summary['unique_robot_frames'] >= 90
        assert 45 < summary['observed_rate_hz'] < 55
        assert 'not 1kHz' in summary['sampling']
        assert len(idle_checks) == 2


def test_hold_mode_rejects_translation_before_any_ros_side_effect(monkeypatch):
    # Import-only ROS stubs are enough: bad hold inputs must be rejected before
    # obtaining state, creating publishers or loading a controller.
    import sys
    from types import SimpleNamespace
    import numpy as np
    from fixed_aperture_arm import segment
    for name, obj in {
        'controller_manager_msgs.srv':SimpleNamespace(ListControllers=object, LoadController=object,
            UnloadController=object, SwitchController=object),
        'geometry_msgs.msg':SimpleNamespace(PoseStamped=object),
        'std_msgs.msg':SimpleNamespace(Int32=object, Float64MultiArray=object),
        'tf.transformations':SimpleNamespace(quaternion_from_matrix=lambda _:np.ones(4))}.items():
        monkeypatch.setitem(sys.modules, name, obj)
    with pytest.raises(ValueError, match='不接受移动目标'):
        segment(None, None, [0., .001, 0.], {}, None, None, 'hold')
