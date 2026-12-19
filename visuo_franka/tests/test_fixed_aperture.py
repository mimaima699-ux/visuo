"""Fixed-opening arm feedback, measured release and fault sequencing, offline."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from adaptive_small_step_worker import MountedPadProbe
from adaptive_touch import CADSurface, PoseBelief, ExplorerConfig
from arm_unload import ArmUnloadProof
from fixed_aperture_planner import FixedApertureProbe, FixedApertureExplorer
from fixed_aperture_policy import checked_action, require_fixed_hand
from fixed_aperture_run import exploration_loop
from test_close_patch import Clock, packet
from test_tactile import robot, calibrated_geometry


def state(stamp=100., xyz=(0., 0., 0.)):
    r = robot(stamp)
    r['O_T_EE'] = np.eye(4).tolist()
    for i in range(3): r['O_T_EE'][i][3] = float(xyz[i])
    return r


def mounted():
    grid = np.array([[x, 0., z] for x in np.linspace(-.007, .007, 15)
                     for z in np.linspace(-.004, .004, 9)])
    origins = np.vstack((grid+[0., .03, 0.], grid+[0., -.03, 0.]))
    directions = np.repeat([[0., -1., 0.], [0., 1., 0.]], 135, axis=0)
    return MountedPadProbe(origins, directions, .002)


@pytest.mark.parametrize('sign,side', [(-1, 13), (1, 17)])
def test_whole_arm_rays_hit_only_approaching_pad_without_closing(sign, side):
    probe = FixedApertureProbe(mounted())
    surface = CADSurface(trimesh.creation.box(extents=[.03, .057, .02]))
    short = probe.predict(surface, np.eye(4), np.eye(4), [0, sign, 0], .001)
    full = probe.predict(surface, np.eye(4), np.eye(4), [0, sign, 0], .002)
    assert not short['contact'] and full['contact']
    assert len(full['points']) == 135
    assert np.allclose(full['points'][:, 1], -sign*.0285)
    expected = np.r_[np.ones(135), np.zeros(135)] if side == 13 else np.r_[np.zeros(135), np.ones(135)]
    np.testing.assert_array_equal(full['signature'][2:], expected)
    np.testing.assert_allclose(probe.origins, mounted().origins)


def test_first_touch_prediction_does_not_assume_uncommanded_extra_indentation():
    rays = mounted()
    # Half the approaching taxels are recessed by 0.2mm. They do not touch
    # when the foremost taxels cause the arm to stop.
    rays.origins[70:135, 1] += .0002
    probe = FixedApertureProbe(rays)
    surface = CADSurface(trimesh.creation.box(extents=[.03,.057,.02]))
    prediction = probe.predict(surface,np.eye(4),np.eye(4),[0.,-1.,0.],.002)
    assert len(prediction['points']) == 70


def geometry(tmp_path):
    g, kin = calibrated_geometry(tmp_path)
    for k, normal in [('13', -1), ('17', 1)]:
        g['modules'][k].update(taxel_order_verified=True, inward_normal_sensor=[0., normal, 0.])
    return g, kin


@pytest.mark.parametrize('fault', ['width', 'finger', 'orientation', 'tool'])
def test_fixed_hand_rejects_drift_including_same_total_width(fault):
    origin, changed = state(), state()
    if fault == 'width': changed['width_m'] += .001
    if fault == 'finger': changed['finger_positions_m'] = [.031, .029]
    if fault == 'orientation':
        from scipy.spatial.transform import Rotation
        r = np.eye(4); r[:3, :3] = Rotation.from_rotvec([0, 0, .02]).as_matrix()
        changed['O_T_EE'] = r.tolist()
    if fault == 'tool': changed['F_T_EE'][0][3] = .001
    with pytest.raises(RuntimeError): require_fixed_hand(changed, origin)


def test_fixed_planner_does_not_depend_on_available_jaw_closure(tmp_path):
    g, kin = geometry(tmp_path)
    r = robot(width=.02)
    planner = FixedApertureExplorer(CADSurface(trimesh.creation.box(extents=[.02]*3)),
                                    g, kin, r, lambda *_: True)
    decision = planner.propose(r)
    assert decision['action'] == 'translate_probe_retract'
    assert decision['fixed_width_m'] == .02
    assert decision['decision_basis']['mode'] == 'tactile_bootstrap'
    assert planner.belief is None


@pytest.mark.parametrize('angle', [1.4037227013278818e-5, .009])
def test_planner_keeps_original_target_rotation_after_measured_orientation_change(tmp_path, angle):
    from scipy.spatial.transform import Rotation
    from trajectory import rotation_distance
    g, kin = geometry(tmp_path)
    origin = state()
    origin['O_T_EE'] = np.eye(4).tolist()
    anchor = np.eye(4)
    anchor[:3, :3] = Rotation.from_rotvec([.2, -.3, .4]).as_matrix()
    origin['O_T_EE'] = anchor.tolist()
    current = copy.deepcopy(origin)
    measured = anchor.copy()
    measured[:3, :3] = anchor[:3, :3] @ Rotation.from_rotvec([angle, 0., 0.]).as_matrix()
    measured[:3, 3] = [3e-7, 5e-6, 5e-6]
    current['O_T_EE'] = measured.tolist()
    checked_transfers = []
    planner = FixedApertureExplorer(CADSurface(trimesh.creation.box(extents=[.02]*3)),
        g, kin, origin, lambda a, b: checked_transfers.append((a.copy(), b.copy())) or True)
    # Several decisions cover the original-position and lateral candidates;
    # later requests must keep the run's original orientation too.
    for _ in range(3):
        decision = planner.propose(current)
        assert decision['action'] == 'translate_probe_retract'
        for candidate in [decision]+decision['ranked_alternatives']:
            waypoint, _, _ = checked_action(candidate, origin, current)
            np.testing.assert_array_equal(waypoint[:3, :3], anchor[:3, :3])
        assert rotation_distance(anchor, measured) > 1e-6
    np.testing.assert_array_equal(checked_transfers[0][0], measured)
    np.testing.assert_array_equal(current['O_T_EE'], measured)
    np.testing.assert_array_equal(origin['O_T_EE'], anchor)
    changed = copy.deepcopy(current)
    measured[:3, :3] = anchor[:3, :3] @ Rotation.from_rotvec([.011, 0., 0.]).as_matrix()
    changed['O_T_EE'] = measured.tolist()
    with pytest.raises(RuntimeError, match='朝向'):
        planner.propose(changed)


def test_executor_rejects_small_commanded_rotation_even_when_feedback_is_allowed():
    from scipy.spatial.transform import Rotation
    current = state()
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec([1.4e-5, 0., 0.]).as_matrix()
    current['O_T_EE'] = pose.tolist()
    require_fixed_hand(current, state())
    decision = dict(action='translate_probe_retract', waypoint_hand_pose_base=pose.tolist(),
                    probe_direction_base=[0., 1., 0.], max_probe_travel_m=.002, fixed_width_m=.06)
    with pytest.raises(ValueError, match='规划器目标朝向改变'):
        checked_action(decision, state(), current)


def test_repeated_planar_points_do_not_become_full_pose_or_new_coverage():
    surface = CADSurface(trimesh.creation.box(extents=[.03, .057, .02]))
    belief = PoseBelief(surface, [np.eye(4)], ExplorerConfig.small_translation(max_empty_sites=3))
    points = [[x, .0285, z] for x in [-.005, 0., .005] for z in [-.004, 0., .004]]
    obs = dict(points_base_m=points, hand_pose_base=np.eye(4).tolist(),
               geometry_verified=True, fixed_object=True, synchronized=True)
    for _ in range(4): result = belief.observe(obs)
    assert len(belief.points) == 9 and result['local_constraint_rank'] == 3
    assert not result['complete'] and result['reason'] == 'contact_coverage_stalled'


def test_measured_touch_changes_lateral_lane_and_predictions_never_enter_cloud(tmp_path):
    from fixed_aperture_sim import synthetic_setup
    g, kin, r = synthetic_setup(.06)
    surface = CADSurface(trimesh.creation.box(extents=[.03, .057, .02]))
    planner = FixedApertureExplorer(surface, g, kin, r, lambda *_:True)
    first = planner.propose(r)
    assert planner.belief is None
    lane = planner.pending_lane
    # One measured patch; the known pose below is a unit-test prior, not a
    # claimed solution from the real first touch.
    planner.belief = PoseBelief(surface, [np.eye(4)], planner.config)
    points = [[x, .0285, z] for x in [-.005, 0., .005] for z in [-.004, 0., .004]]
    planner.observe(dict(points_base_m=points, hand_pose_base=np.eye(4).tolist(),
                         geometry_verified=True, fixed_object=True, synchronized=True))
    before = np.array(planner.belief.points).copy()
    second = planner.propose(r)
    assert second['action'] == 'translate_probe_retract'
    assert planner.pending_lane != lane and lane in planner.contact_lanes
    assert second['decision_basis']['mode'] == 'CAD_pose_and_measured_contact_feedback'
    np.testing.assert_array_equal(before, planner.belief.points)


def test_longer_lane_requires_observation_and_passes_executor_checks():
    from fixed_aperture_sim import synthetic_setup
    g, kin, r = synthetic_setup(.06)
    surface = CADSurface(trimesh.creation.box(extents=[.03, .057, .02]))
    # Simulate all closer lanes being unavailable.
    planner = FixedApertureExplorer(surface, g, kin, r,
        lambda a, b: np.linalg.norm(b[:3, 3]-a[:3, 3]) > .0019)
    assert planner.propose(r)['action'] == 'stop'
    planner.belief = PoseBelief(surface, [np.eye(4)], planner.config)
    planner.observe(dict(points_base_m=[[0., .0285, 0.]], hand_pose_base=np.eye(4).tolist(),
                         geometry_verified=True, fixed_object=True, synchronized=True))
    chosen = planner.propose(r)
    waypoint, _, endpoint = checked_action(chosen, r, r)
    assert chosen['lateral_transfer_m'] == pytest.approx(.002)
    assert np.linalg.norm(waypoint[:3, 3]) == pytest.approx(.002)
    assert np.linalg.norm(endpoint) <= .003


def test_cad_pad_transfer_rejects_path_through_known_surface(tmp_path):
    from fixed_aperture_sim import synthetic_setup
    g, kin, r = synthetic_setup(.06)
    surface = CADSurface(trimesh.creation.box(extents=[.03, .057, .02]))
    planner = FixedApertureExplorer(surface, g, kin, r, lambda *_:True)
    planner.belief = PoseBelief(surface, [np.eye(4)], planner.config)
    planner.belief.points = [np.array([0., .0285, 0.])]
    target = np.eye(4); target[1, 3] = -.002
    assert not planner.transfer_clear(np.eye(4), target)
    target = np.eye(4); target[0, 3] = .001
    assert planner.transfer_clear(np.eye(4), target)


def loading():
    return [(packet(i+1, 99.+i*.05, (1, 0), .8), state(99.+i*.05)) for i in range(5)]


@pytest.mark.parametrize('retreat,skew,success', [(0., 0., False), (.0007, .3, False), (.0007, 0., True)])
def test_force_decay_requires_actual_synchronized_arm_retreat(retreat, skew, success):
    proof = ArmUnloadProof(loading(), state(), [0, -1, 0])
    for i in range(8):
        now = 100.+i*.1
        p = packet(10+i, now, (1, 0), .1)
        # Stable negative shear residual may remain; original baseline is intact.
        p['modules']['13']['distributed_force_n'][0][0] = -.4
        r = state(now-skew, (0, -retreat, 0))
        result = proof.observe(p, r, now)
    assert result == success and (proof.reference is not None) == success
    if success:
        original = copy.deepcopy(proof.reference)
        proof.require(p, now)
        p['modules']['17']['distributed_force_n'][8][0] = .3
        with pytest.raises(RuntimeError, match='新增受力'): proof.require(p, now)
        for key in original:
            np.testing.assert_array_equal(proof.reference[key][0], original[key][0])


def test_retreat_stops_for_new_opposite_contact_and_backwards_sequence():
    proof = ArmUnloadProof(loading(), state(), [0, -1, 0])
    with pytest.raises(RuntimeError, match='新的空间接触'):
        proof.observe(packet(10, 100., (0, 1), .4), state(100., (0, -.0004, 0)), 100.)
    with pytest.raises(RuntimeError, match='序号倒退'):
        proof.observe(packet(9, 100.), state(), 100.)


@pytest.mark.parametrize('fault', ['rotation', 'width', 'workspace', 'distance', 'nan'])
def test_executor_independently_rejects_bad_planner_actions(fault):
    decision = dict(action='translate_probe_retract', waypoint_hand_pose_base=np.eye(4).tolist(),
                    probe_direction_base=[0., 1., 0.], max_probe_travel_m=.002, fixed_width_m=.06)
    if fault == 'rotation': decision['waypoint_hand_pose_base'][0][0] = -1.
    if fault == 'width': decision['fixed_width_m'] = .05
    if fault == 'workspace': decision['waypoint_hand_pose_base'][1][3] = .002
    if fault == 'distance': decision['max_probe_travel_m'] = .01
    if fault == 'nan': decision['probe_direction_base'][0] = float('nan')
    with pytest.raises((ValueError, RuntimeError)): checked_action(decision, state(), state())


@pytest.mark.parametrize('rounds', [2, 5])
@pytest.mark.parametrize('fault', [None, 'stop', 'release'])
def test_loop_redecides_after_measured_release_without_preset_count(rounds, fault):
    clock, r, calls, events = Clock(), state(), [], []
    origin = copy.deepcopy(r)
    def read_state():
        r.update(arm_received_monotonic_s=clock(), gripper_received_monotonic_s=clock())
        return copy.deepcopy(r)
    def read_packet(): return packet(int(clock()*1000), clock())
    def decide(previous, current, guard):
        index = 0 if previous is None else previous+1
        calls.append(('decide', index))
        if index == rounds:
            return dict(action='stop', complete=False, full_object_pose_available=False,
                        reason='no_reachable_informative_fixed_aperture_probe')
        waypoint = np.eye(4); waypoint[0, 3] = index*.0004
        return dict(action='translate_probe_retract', fixed_width_m=.06,
                    waypoint_hand_pose_base=waypoint.tolist(), probe_direction_base=[0., 1., 0.],
                    max_probe_travel_m=.001)
    def move(destination, index, mode, guard, proof):
        calls.append((mode, index)); clock.sleep(.05)
        r['O_T_EE'] = np.eye(4).tolist()
        for i in range(3): r['O_T_EE'][i][3] = float(destination[i])
        samples = []
        if mode == 'probe':
            for j in range(5):
                clock.sleep(.05)
                samples.append((packet(int(clock()*1000), clock(), (1, 0), .8), read_state()))
        if mode == 'retreat':
            if fault == 'release': return dict(stop_confirmed=True, unloaded=False)
            for j in range(8):
                clock.sleep(.1)
                clear = proof.observe(packet(int(clock()*1000), clock(), (1, 0), .1), read_state(), clock())
            assert clear
        return dict(completed=True, stop_confirmed=False, phase_settled=not (fault=='stop' and mode=='probe'),
                    contact=mode=='probe', final_robot=read_state(), samples=samples, unloaded=mode=='retreat')
    if fault:
        with pytest.raises(RuntimeError):
            exploration_loop(origin, read_state, read_packet, decide, move,
                             lambda *a,**k:events.append(k), clock)
        assert calls.count(('decide', 0)) == 1 and ('decide', 1) not in calls
        assert events[-1]['result']['completed'] is False
    else:
        result = exploration_loop(origin, read_state, read_packet, decide, move,
                                  lambda *a,**k:events.append(k), clock)
        assert not result['completed'] and result['episodes'] == rounds
        assert result['gripper_commanded'] is False
        assert calls[:5] == [('decide', 0), ('transfer', 0), ('probe', 0), ('retreat', 0), ('decide', 1)]


@pytest.mark.parametrize('fault', [None, 'feedback', 'trip', 'numeric', 'speed',
                                   'speed_trace_mismatch', 'stale', 'stop', 'publish', 'payload',
                                   'loop_pause', 'guard_delay', 'record_delay', 'duration', 'final_record',
                                   'hold', 'hold_trip', 'hold_drift', 'hold_contact', 'hold_stop',
                                   'hold_windowed', 'hold_windowed_drift', 'hold_windowed_trip',
                                   'hold_windowed_margin', 'hold_windowed_margin_contact',
                                   'hold_windowed_margin_handoff', 'hold_windowed_margin_handoff_timeout',
                                   'hold_windowed_margin_handoff_contact', 'hold_windowed_margin_handoff_trip',
                                   'hold_windowed_margin_missing', 'hold_windowed_margin_over',
                                   'continuous', 'continuous_stall', 'continuous_trip',
                                   'continuous_recontact', 'continuous_drift', 'continuous_release',
                                   'continuous_budget', 'continuous_planner_error', 'continuous_bilateral', 'continuous_post_stop',
                                   'translate', 'translate_contact', 'translate_drift', 'translate_stale',
                                   'translate_return_contact','translate_stuck','translate_frozen_endpoint'])
@pytest.mark.parametrize('reuse', [False, True])
def test_actual_impedance_segment_interrupts_at_touch_and_always_stops(monkeypatch, fault, reuse):
    from fixed_aperture_arm import segment
    windowed = fault is not None and fault.startswith('hold_windowed')
    margin = windowed and 'margin' in fault
    missing, over = fault == 'hold_windowed_margin_missing', fault == 'hold_windowed_margin_over'
    handoff = margin and '_handoff' in fault
    if handoff: fault = fault.replace('_handoff', '')
    if margin: fault = fault.replace('_margin', '').replace('_missing', '').replace('_over', '')
    if windowed: fault = fault.replace('hold_windowed', 'hold')
    clock, origin, position = Clock(), state(), np.zeros(3)
    from test_static_hold import hold_reference, hold_state
    origin['hold_reference'] = hold_reference()
    enabled, callback, commands, switches, logs = [False], [None], [], [], []
    hold_mode = fault is not None and fault.startswith('hold')
    translate = fault is not None and fault.startswith('translate')
    diagnostic_callback = [None]
    trace_callback = [None]
    settings, lifetime = [], []
    def snapshot(*a, **kw):
        if enabled[0] and fault == 'feedback': raise RuntimeError('lost feedback')
        if enabled[0] and fault == 'guard_delay' and len(commands) >= 2:
            clock.sleep(.12)
        if enabled[0] and fault == 'hold_drift' and len(commands) >= 3:
            position[0] = .0002
        if enabled[0] and fault == 'translate_drift' and len(commands) >= 3:
            position[2] = .0002
        r = state(clock(), position); r['hold_state'] = hold_state()
        if enabled[0] and fault == 'payload': r['hold_state']['m_total_kg'] += .01
        return r
    def switch(**kwargs):
        switches.append(kwargs); enabled[0] = bool(kwargs['start_controllers'])
        if handoff and enabled[0]:
            from test_hold_handoff import normal_trace
            empty = normal_trace()
            empty[2] = 0
            trace_callback[0](SimpleNamespace(data=empty))
        if handoff and not enabled[0] and fault in ('hold','hold_timeout'):
            from test_hold_handoff import diagnostic, normal_trace
            clock.sleep(.006)
            # The real stop service returns after the 1kHz control loop has ended.
            end = clock()-100.
            clock.sleep(.205)
            trace_callback[0](SimpleNamespace(data=normal_trace(end)))
            diagnostic_callback[0](SimpleNamespace(data=diagnostic(end, fault=='hold')))
        return SimpleNamespace(ok=not (kwargs['stop_controllers'] and fault in ('stop', 'hold_stop')))
    class Publisher:
        def __init__(self, *a, **kw): pass
        def get_num_connections(self): return 1
        def unregister(self): pass
        def publish(self, msg):
            if enabled[0] and fault == 'publish': raise RuntimeError('transport failed')
            target = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
            commands.append(target)
            if fault not in ('duration','translate_stuck'):
                position[:] = target
            trip = 2 if fault=='trip' else (6 if fault=='numeric' and position[1] >= .0001 else 0)
            if fault in ('speed', 'speed_trace_mismatch', 'hold_trip'):
                from test_active_touch_startup import trace_values
                if position[1] >= .0001 or (fault == 'hold_trip' and len(commands) >= 3):
                    trip = 4
                    values = trace_values()
                    if fault == 'speed_trace_mismatch': values[4] += 1
                    trace_callback[0](SimpleNamespace(data=values))
                data=[3 if windowed else 2,trip,0,.001,22,.021,0,255,2,
                    .03,(.0102 if windowed else .0052) if trip else 0.,6,2 if trip else 0,100.]
                if windowed: data += [.01,.001,.01,.005,.0102 if trip else .006,.001,10,1]
                diagnostic_callback[0](SimpleNamespace(data=data))
            else:
                if handoff:
                    from test_hold_handoff import diagnostic
                    quiet = clock() >= 103.12 and fault != 'hold_timeout'
                    diagnostic_callback[0](SimpleNamespace(data=diagnostic(clock()-100.,quiet)))
                elif windowed:
                    diagnostic_callback[0](SimpleNamespace(data=[3,0,0,.001,3000,clock()-100.,0,255,2,
                        .003,.001,3,0,100.,.01,.001,.01,.005,.006,.001,12,1]))
                else:
                    diagnostic_callback[0](SimpleNamespace(data=[1,trip,1 if trip==6 else 0,
                        .012 if trip==6 else .001,25,.025,0,255,2]))
            callback[0](SimpleNamespace(data=trip))
    class Subscriber:
        def __init__(self, topic, kind, cb, **kw):
            (trace_callback if topic.endswith('/trip_trace') else
             diagnostic_callback if topic.endswith('/trip_diagnostic') else callback)[0] = cb
        def get_num_connections(self): return 1
        def unregister(self): pass
    class Pose:
        def __init__(self):
            self.header = SimpleNamespace()
            self.pose = SimpleNamespace(position=SimpleNamespace(), orientation=SimpleNamespace())
    def lifetime_call(name):
        lifetime.append(name)
        return SimpleNamespace(ok=True)
    ros = SimpleNamespace(ServiceProxy=lambda name, typ:(switch if name.endswith('switch_controller') else
        (lambda _:lifetime_call(name)) if name.endswith(('load_controller','unload_controller')) else
        lambda:SimpleNamespace(controller=[SimpleNamespace(name='tactile_press_controller', state='stopped')])),
        get_param=lambda name: (('windowed_hold_check' if windowed else 'instantaneous') if name.endswith('accepted_speed_guard_mode') else
            handoff if name.endswith('accepted_handoff_check') else
            not missing if name.endswith('accepted_stationary_margin') else
            [2.31 if over else 2.15 if margin else 0.]+[0.]*5 if name.endswith('accepted_hold_wrench_base') else [0.]*7),
        set_param=lambda *a:settings.append(a), Publisher=Publisher, Subscriber=Subscriber,
        Time=SimpleNamespace(now=clock), is_shutdown=lambda:False)
    for mod, value in {
        'controller_manager_msgs.srv':SimpleNamespace(ListControllers=object, LoadController=object,
                                                      UnloadController=object, SwitchController=object),
        'geometry_msgs.msg':SimpleNamespace(PoseStamped=Pose),
        'std_msgs.msg':SimpleNamespace(Int32=object, Float64MultiArray=object),
        'tf.transformations':SimpleNamespace(quaternion_from_matrix=lambda _:np.array([0.,0.,0.,1.]))}.items():
        monkeypatch.setitem(sys.modules, mod, value)
    monitor = SimpleNamespace(wait=snapshot, snapshot=snapshot, arm=SimpleNamespace(snapshot=lambda:dict(robot_mode=1)))
    if (translate and fault != 'translate_stale') or (fault and fault.startswith('continuous')):
        def wait_fresh(**kw):
            clock.sleep(.18)
            if switches and fault == 'continuous_post_stop':
                position[2] += .00033
            return snapshot()
        monitor.wait = wait_fresh
    if reuse: monitor.fixed_hold_reference_id = origin['hold_reference']['reference_id']
    if reuse and windowed: monitor.fixed_speed_guard_mode = 'windowed_hold_check'
    waiting = [False]
    def read():
        stamp = clock()-1. if enabled[0] and fault=='stale' else clock()
        contact = position[1] >= .0005 or (fault == 'hold_contact' and len(commands) >= 3)
        if fault == 'continuous_release' and any(p[1] >= .0005 for p in commands):
            contact = True
        if fault == 'continuous_recontact' and waiting[0]:
            contact = True
        if fault == 'continuous_bilateral' and contact:
            return packet(int(clock()*1000), stamp, (1,1), .4)
        if fault == 'translate_contact' and position[0] >= .0002: contact = True
        if fault == 'translate_return_contact' and .0002 < position[0] < .0004 and any(p[0]>=.0005 for p in commands):
            contact = True
        if fault == 'translate_frozen_endpoint' and position[0] >= .0005:
            return packet(1000000, stamp, (0,0), .4)
        return packet(int(clock()*1000), stamp, (1,0) if contact else (0,0), .4)
    def log(kind, **extra):
        logs.append((kind, extra))
        if fault == 'record_delay' and kind == 'motion_sample':
            clock.sleep(.12)
        if fault == 'final_record' and kind == 'segment_result':
            raise RuntimeError('disk fault after stop')
    def pause(seconds):
        clock.sleep(.12 if fault == 'loop_pause' and len(commands) >= 3 else seconds)
    def run():
        if translate:
            return segment(ros, monitor, [.0005, 0., 0.], origin, read, log,
                           'transfer', clock=clock, pause=pause, translation_check=True)
        return segment(ros, monitor, None if hold_mode else [0., .002, 0.], origin, read,
                       log, 'hold' if hold_mode else 'probe', clock=clock, pause=pause,
                       windowed_speed_guard=windowed, stationary_margin=margin, handoff_check=handoff)
    if fault and fault.startswith('continuous'):
        plans = []
        def program(drive, tick):
            def decide(previous, current, released):
                assert enabled[0]
                plans.append(previous)
                if previous is not None:
                    waiting[0] = True
                    held = position.copy()
                    if fault == 'continuous_stall': clock.sleep(.11)
                    if fault == 'continuous_budget': clock.sleep(55.)
                    if fault == 'continuous_trip': callback[0](SimpleNamespace(data=4))
                    if fault == 'continuous_drift': position[2] += .0002
                    if fault == 'continuous_planner_error': raise RuntimeError('CAD failure')
                    for _ in range(20):
                        clock.sleep(.02)
                        tick(released)
                        np.testing.assert_array_equal(position, held)
                    waiting[0] = False
                if previous == 1:
                    return dict(action='stop', complete=True, full_object_pose_available=True,
                                reason='pose_precision_reached')
                waypoint = np.eye(4)
                if previous == 0:
                    waypoint[0,3] = .0004
                return dict(action='translate_probe_retract', fixed_width_m=.06,
                            waypoint_hand_pose_base=waypoint.tolist(), probe_direction_base=[0.,1.,0.],
                            max_probe_travel_m=.001)
            return exploration_loop(origin, snapshot, read, decide, drive, log, clock)
        def explore():
            return segment(ros, monitor, [0., 0., 0.], origin, read, log, 'transfer',
                           clock=clock, pause=pause, continuous_program=program)
        if fault == 'continuous_post_stop':
            with pytest.raises(RuntimeError, match='停止后偏移') as caught:
                explore()
            assert caught.value.segment_result['stop_confirmed']
            assert caught.value.segment_result['post_stop_shift_m'] == pytest.approx(.00033)
            assert not caught.value.segment_result['completed']
        elif fault == 'continuous':
            result = explore()
            assert result['stop_confirmed'] and result['exploration']['completed']
            assert plans == [None,0,1]
            assert [v['mode'] for k,v in logs if k=='phase_end'] == ['transfer','probe','retreat']*2
            assert len([k for k,v in logs if k=='planning_hold']) == 40
            assert max(np.linalg.norm(b-a) for a,b in zip(commands,commands[1:])) < .0000101
            reports = [v['result'] for k,v in logs if k=='episode_result']
            assert len(reports)==2 and all(v['phase_settled'] and v['unloaded']
                                          and not v['stop_confirmed'] for v in reports)
        else:
            match = dict(continuous_stall='100ms', continuous_budget='55秒', continuous_trip='实时保护',
                         continuous_drift='偏离', continuous_planner_error='CAD failure',
                         continuous_recontact='新增受力', continuous_release='15秒', continuous_bilateral='双侧')
            with pytest.raises(RuntimeError, match=match[fault]) as caught:
                explore()
            assert caught.value.segment_result['stop_confirmed']
            assert not caught.value.segment_result['completed']
            assert [v['index'] for k,v in logs if k=='phase_start' and v['mode']=='transfer']==[0]
        assert not enabled[0] and len(switches)==2
        assert switches[0]['start_controllers'] == switches[1]['stop_controllers'] == ['tactile_press_controller']
        return
    if margin and (reuse or missing or over):
        with pytest.raises(RuntimeError): run()
        assert not switches and not commands
        return
    if fault == 'translate':
        result = run()
        assert result['completed'] and result['stop_confirmed']
        assert result['settled_robot']['arm_received_monotonic_s'] > result['stop_checked_monotonic_s']
        np.testing.assert_allclose(position, [0., 0., 0.])
        assert len(switches)==2 and len([l for l in logs if l[0]=='active_endpoint'])==2
        assert result['outward_robot']['O_T_EE'][0][3] == pytest.approx(.0005)
        assert max(np.linalg.norm(b-a) for a,b in zip(commands,commands[1:])) <= .00001001
    elif fault and fault != 'hold':
        with pytest.raises(RuntimeError) as captured: run()
        if translate:
            assert captured.value.segment_result['stop_confirmed']
            assert not captured.value.segment_result['completed']
            if fault=='translate_frozen_endpoint':
                assert '三帧' in str(captured.value) and position[0]==pytest.approx(.0005)
            else:
                assert fault == 'translate_stale' or position[0] < .0005
            if fault=='translate_return_contact':
                assert .0002 < position[0] < .0004
            if fault=='translate_stuck':
                assert not any(l[0]=='active_endpoint' for l in logs)
        if fault == 'final_record':
            assert captured.value.segment_result['stop_confirmed']
            assert not captured.value.segment_result['completed']
        if fault in ('loop_pause', 'guard_delay', 'record_delay', 'duration'):
            result = captured.value.segment_result
            assert result['stop_confirmed']
            diagnostic = result['loop_diagnostic']
            expected_phase = dict(loop_pause='loop_start', guard_delay='after_guard',
                                  record_delay='before_publish', duration='loop_start')[fault]
            assert diagnostic['phase'] == expected_phase
            assert diagnostic['max_loop_period_s'] == .1
            assert diagnostic['max_segment_duration_s'] == 15.
            assert diagnostic['reason'] == ('segment_duration' if fault == 'duration' else 'loop_period')
            if fault in ('guard_delay', 'record_delay'):
                assert max(np.linalg.norm(c) for c in commands) == 0.
            assert 'stopped_robot' in result
        if fault == 'numeric':
            assert captured.value.segment_result['stop_confirmed'] is True
            assert captured.value.segment_result['trip_diagnostic']['period_s'] == .012
            assert '0.012' in str(captured.value)
        if fault in ('speed', 'speed_trace_mismatch', 'hold_trip'):
            assert captured.value.segment_result['stop_confirmed'] is True
            assert ('0.0102' if windowed else '0.0052') in str(captured.value)
            traces = [v for k,v in logs if k == 'controller_trip_trace']
            if fault in ('speed', 'hold_trip'):
                assert captured.value.segment_result['rt_trace_received'] is True
                assert traces[0]['trace']['samples'][-1][0] == 22
            else:
                assert '不匹配' in captured.value.segment_result['rt_trace_error']
                assert traces == []
        if handoff:
            assert len(switches)==2 and captured.value.segment_result['stop_confirmed']
            if fault == 'hold_timeout':
                assert '未连续稳定' in str(captured.value) and 103.5 <= clock() < 103.8
                report = captured.value.segment_result
                assert report['rt_trace_received'] and not report.get('handoff')
                assert report['handoff_timeout']['diagnostic']['handoff_ready'] is False
            else:
                assert clock() < 101.
        if fault in ('hold_drift', 'hold_contact'):
            assert captured.value.segment_result['stop_confirmed'] is True
        if fault == 'hold_stop':
            assert captured.value.segment_result['stop_confirmed'] is False
    elif fault == 'hold':
        result = run()
        if handoff:
            assert result['handoff']['verified'] and result['handoff']['updates_after_observation']==6
            assert 3.08 < result['hold_duration_s'] < 3.5
            assert len([k for k,v in logs if k=='controller_handoff_trace'])==1
        if margin: assert result['stationary_margin'] and settings[0][1]['stationary_margin']
        assert result['completed'] and result['stop_confirmed'] and not result['contact']
        assert result['hold_duration_s'] >= 3.
        assert result['controller_trip_code'] == 0
        np.testing.assert_array_equal(result['fixed_target_base_m'], [0., 0., 0.])
        np.testing.assert_array_equal(commands, np.zeros((len(commands), 3)))
        assert len(commands) >= 150
    else:
        result = run()
        assert result['contact'] and result['stop_confirmed'] and len(result['samples']) > 3
        assert .0005 <= position[1] < .00052
        assert max(np.linalg.norm(b-a) for a,b in zip(commands,commands[1:])) <= .00001001
    assert switches[-1]['stop_controllers'] == ['tactile_press_controller']
    assert logs[-1][0] == 'segment_result'
    assert len(settings) == (0 if reuse else 1)
    assert len(lifetime) == (0 if reuse else 2)
    if hold_mode:
        np.testing.assert_array_equal(commands, np.zeros((len(commands), 3)))


def probe_inputs(tmp_path):
    g, _ = geometry(tmp_path)
    path = tmp_path/'geometry.json'
    path.write_text(json.dumps(g))
    mesh = tmp_path/'box.obj'
    trimesh.creation.box(extents=[30., 57., 20.]).export(mesh)
    return dict(VISUO_TACTILE_GEOMETRY=str(path), VISUO_TACTILE_CAD=str(mesh))


def test_explicit_draft_blocks_before_hardware_or_output_creation(tmp_path):
    from tactile_pose import geometry_template
    root = Path(__file__).resolve().parents[2]
    script = root/'visuo_franka/fixed_aperture.sh'
    env = dict(os.environ, **probe_inputs(tmp_path))
    Path(env['VISUO_TACTILE_GEOMETRY']).write_text(json.dumps(geometry_template()))
    result = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 4 and '安装变换' in result.stderr
    assert '未启动串口、ROS或运动' in result.stderr
    assert not (root/'calibration_handoff_20261017/results/not_created').exists()


def test_default_only_checks_configuration_without_hardware(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root/'visuo_franka/fixed_aperture.sh'
    env = dict(os.environ, **probe_inputs(tmp_path))
    result = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert '未连接硬件' in result.stdout
    assert not (root/'calibration_handoff_20261017/results/not_created').exists()


def test_host_worker_uses_synchronized_measured_coordinates_and_refuses_unconfirmed_release(tmp_path):
    from fixed_aperture_worker import FixedApertureWorker
    from test_tactile import packet as raw_packet
    from close_patch_policy import safety_config
    g, _ = geometry(tmp_path)
    geometry_path = tmp_path/'geometry.json'; geometry_path.write_text(json.dumps(g))
    mesh = tmp_path/'box.obj'; trimesh.creation.box(extents=[30., 57., 20.]).export(mesh)
    control = tmp_path/'control'; folder = control/'episodes/0'; folder.mkdir(parents=True)
    worker = FixedApertureWorker(control, geometry_path, mesh)
    r = robot(); request = dict(origin_robot=r, robot=r, previous_episode=None)
    worker.decide(request)
    assert worker.explorer.belief is None and not (control/'measured_contacts.ply').exists()
    p = raw_packet(force=.4)
    p.update(patch_safety_enabled=True, patch_safety_limits=safety_config(), patch_safety_event=None)
    row = dict(type='contact_sample', tactile=p, robot=r)
    (folder/'events.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
    summary = dict(stop_confirmed=True, unloaded=False, contact_pose_base=r['O_T_EE'])
    (folder/'summary.json').write_text(json.dumps(summary))
    request['previous_episode'] = 0
    with pytest.raises(RuntimeError, match='退离未确认'): worker.decide(request)
    summary['unloaded'] = True; (folder/'summary.json').write_text(json.dumps(summary))
    worker.decide(request)
    np.testing.assert_allclose(worker.explorer.belief.points, [[.011, .032, .103]])
    assert 'element vertex 1' in (control/'measured_contacts.ply').read_text()
    assert len(worker.processed) == 1
    # A running controller is not a confirmed stop. It needs independent
    # evidence of an unloaded, settled boundary before the CAD worker can advance.
    worker = FixedApertureWorker(control, geometry_path, mesh)
    request['continuous_controller'] = True
    summary.update(continuous_controller=True, stop_confirmed=False, completed=True, phase_settled=False)
    (folder/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match='退离未确认'):
        worker.decide(request)
    summary['phase_settled'] = True
    (folder/'summary.json').write_text(json.dumps(summary))
    worker.decide(request)
    assert worker.explorer.records[0]['stop_confirmed'] is False
    np.testing.assert_allclose(worker.explorer.belief.points, [[.011, .032, .103]])
