"""Offline scan sequencing, motion-envelope and feedback fault injection."""
import copy
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from gripper_probe import RobotMonitor, GripperFeedbackError
from tactile_scan_policy import scan_plan, execute_sites, require_unloaded, wait_unloaded
from test_close_patch import packet
from test_tactile import robot


def test_sites_stay_in_pad_plane_and_existing_controller_envelope():
    r = robot()
    angle = .7
    r['O_T_EE'] = [[np.cos(angle),-np.sin(angle),0,.5],
                   [np.sin(angle),np.cos(angle),0,.1],[0,0,1,.3],[0,0,0,1]]
    p = scan_plan(r)
    origin = np.asarray(r['O_T_EE'])[:3,3]
    axis = np.asarray(p['closing_axis_base'])
    xyz = np.asarray([s['position_base_m'] for s in p['sites']])
    assert abs(np.dot(p['tangent_base'],axis)) < 1e-10
    assert np.max(np.linalg.norm(xyz-origin,axis=1)) == pytest.approx(.001)
    assert np.max(np.linalg.norm(np.diff(xyz,axis=0),axis=1)) == pytest.approx(.002)
    assert not p['geometry_calibrated'] and not p['full_object_pose_available']


@pytest.mark.parametrize('unload_succeeds', [True, False])
def test_single_site_diagnostic_releases_without_any_arm_transfer(unload_succeeds):
    p = scan_plan(robot(), single_site=True)
    assert len(p['sites']) == 1 and p['sites'][0]['offset_m'] == 0.
    assert not p['arm_reposition_planned']
    assert p['max_site_offset_m'] == p['max_transfer_m'] == 0.
    calls = []
    def capture(site):
        calls.append('capture')
        return dict(stop_confirmed=True, completed=False, reason='partial_patch_closure_bound')
    def unload(site):
        calls.append('unload')
        if not unload_succeeds:
            raise RuntimeError('unload failed')
    def move(site):
        pytest.fail('single-site diagnostic must never invoke the arm adapter')
    if unload_succeeds:
        result = execute_sites(p, capture, unload, move, lambda *a,**kw:None)
        assert result['final_gripper_released'] and not result['full_object_pose_available']
        assert result['sequence_completed'] and not result['completed']
        assert result['reason'] == 'capture_targets_not_reached'
    else:
        with pytest.raises(RuntimeError, match='unload failed'):
            execute_sites(p, capture, unload, move, lambda *a,**kw:None)
    assert calls == ['capture', 'unload']


@pytest.mark.parametrize('residual', ['negative_resultant', 'spatial_taxels'])
def test_real_scan_entry_rejects_residual_contact_before_creating_action_clients(tmp_path, monkeypatch, residual):
    import sys
    import tactile_scan as runner
    p = packet(stamp=100., counts=(1,0) if residual=='spatial_taxels' else (0,0))
    if residual == 'negative_resultant':
        p['detection']['17'].update(contact=True, signal_n=.4, resultant_delta_n=[0.,0.,-.4])
    state = robot(100.)
    monkeypatch.setattr(runner.time, 'monotonic', lambda:100.)
    monkeypatch.setattr(runner.signal, 'signal', lambda *a:None)
    monkeypatch.setattr(runner, 'read_tactile', lambda *a,**kw:p)
    monkeypatch.setattr(runner, 'assert_runtime', lambda *a:None)
    monkeypatch.setattr(runner, 'check_realtime_config', lambda *a:None)
    monkeypatch.setattr(runner, 'RobotMonitor', lambda *a:SimpleNamespace(wait=lambda:state))
    monkeypatch.setattr(runner, 'GripperActions', lambda *a:pytest.fail('residual contact must block all action clients'))
    listing = lambda:SimpleNamespace(controller=[SimpleNamespace(state='running', name='franka_state_controller')])
    params = {'/panda_2/franka_control/robot_ip':'172.16.0.3',
              '/panda_2/franka_control/realtime_config':'enforce'}
    monkeypatch.setitem(sys.modules, 'rospy', SimpleNamespace(init_node=lambda *a,**kw:None,
        get_param=lambda name,default=None:params.get(name,default), wait_for_service=lambda *a,**kw:None,
        ServiceProxy=lambda *a:listing, is_shutdown=lambda:False))
    monkeypatch.setitem(sys.modules, 'controller_manager_msgs.srv', SimpleNamespace(ListControllers=object))
    monkeypatch.setattr(sys, 'argv', ['tactile_scan.py', '--tactile', str(tmp_path/'tactile.json'),
        '--robot-state', str(tmp_path/'robot.json'), '--output', str(tmp_path/'out'),
        '--single-site', '--execute'])
    with pytest.raises(RuntimeError, match='卸载'):
        runner.main()


def test_sequence_releases_and_verifies_before_every_arm_move():
    p = scan_plan(robot())
    order = []
    def capture(site):
        order.append(('capture',site['index']))
        return dict(stop_confirmed=True,completed=True,reason='patch_target_reached')
    result = execute_sites(p,capture,lambda s:order.append(('unload',s['index'])),
                           lambda s:order.append(('move',s['index'])),lambda *a,**kw:None)
    assert order == [('capture',0),('unload',0),('move',1),('capture',1),
                     ('unload',1),('move',2),('capture',2),('unload',2)]
    assert result['completed'] and not result['full_object_pose_available']


def test_single_sided_pressure_limit_does_not_report_successful_capture():
    plan = scan_plan(robot(), single_site=True)
    partial = dict(stop_confirmed=True, completed=False, pressure_target_reached=True,
                   reason='partial_patch_taxel_force_target_17',
                   quality=dict(both_sides_responded=False, side_contact_frames={'13': 0, '17': 138}))
    result = execute_sites(plan, lambda _:partial, lambda _:None,
                           lambda _:pytest.fail('single site must not move'), lambda *a,**kw:None)
    assert result['sequence_completed'] and result['final_gripper_released']
    assert not result['completed'] and not result['full_object_pose_available']


@pytest.mark.parametrize('failure',['capture','stop','unload','transfer','stall'])
def test_fault_never_starts_next_contact_or_attempts_automatic_return(failure):
    order = []
    def capture(site):
        order.append('capture')
        if failure == 'capture': raise GripperFeedbackError(None,100.)
        return dict(stop_confirmed=failure!='stop',reason='partial_no_progress' if failure=='stall' else 'ok')
    def unload(site):
        order.append('unload')
        if failure == 'unload': raise RuntimeError('still loaded')
    def move(site):
        order.append('move')
        raise RuntimeError('controller trip')
    with pytest.raises(RuntimeError):execute_sites(scan_plan(robot()),capture,unload,move,lambda *a,**k:None)
    assert order.count('capture') == 1
    assert ('move' in order) == (failure=='transfer')


@pytest.mark.parametrize('kind',['contact','overload','stale','session'])
def test_transfer_requires_current_unloaded_safe_packet(kind):
    p = packet(stamp=100.)
    if kind=='contact':p['detection']['13']['contact']=True
    if kind=='overload':p['patch_safety_event']=dict(reason='patch_overload_13')
    if kind=='stale':p['sample_finished_monotonic_s']=99.
    if kind=='session':p['session_id']='changed'
    with pytest.raises(RuntimeError):require_unloaded(p,100.,'test')
    require_unloaded(packet(),100.,'test')


def unload_fixture(loaded_until=0., fault=None):
    from test_close_patch import Clock
    clock = Clock()
    rows = []
    def read():
        elapsed = clock()-100.
        seq = int((elapsed+1e-8)/.1)+1
        stamp = 100.+(seq-1)*.1
        p = packet(seq, stamp)
        if elapsed < loaded_until:
            # Match the recorded release residual: no spatial points, but a
            # negative resultant offset still blocks tangential arm motion.
            d = p['detection']['17']
            d.update(contact=True, signal_n=.4, resultant_delta_n=[0.,0.,-.4])
        if fault == 'overload':
            p['patch_safety_event'] = dict(reason='patch_overload_17')
        elif fault == 'session':
            p['session_id'] = 'changed'
        elif fault == 'duplicate':
            p['sequence'] = 1
        elif fault == 'stale':
            p['sample_started_monotonic_s'] -= 1.
            p['sample_finished_monotonic_s'] -= 1.
        elif fault == 'backward' and elapsed > .15:
            p['sequence'] = 1
        return p
    def run():
        return wait_unloaded(read, lambda:dict(static=True), 'test',
            lambda **row:rows.append(row), after=100., clock=clock, pause=clock.sleep)
    return run, rows, clock


def test_unload_waits_for_actual_recovery_then_three_fresh_frames():
    run, rows, clock = unload_fixture(loaded_until=4.5)
    result = run()
    assert clock() > 104.5 and result['unloaded']
    good = rows[-3:]
    assert [r['consecutive'] for r in good] == [1,2,3]
    assert len({r['packet']['sequence'] for r in good}) == 3
    assert all(r['packet']['sample_started_monotonic_s'] >= 100. for r in rows)
    assert all(r['diagnostic'] is None for r in good)
    assert rows[0]['diagnostic']['modules']['17']['resultant_delta_n'] == [0.,0.,-.4]


def test_persistent_negative_resultant_never_passes_unload_or_rezeros():
    run, rows, clock = unload_fixture(loaded_until=20.)
    with pytest.raises(RuntimeError, match='卸载未确认') as exc:
        run()
    assert clock() == pytest.approx(112., abs=.03)
    assert all(r['consecutive'] == 0 for r in rows)
    diagnostic = exc.value.diagnostic
    assert diagnostic['timeout_s'] == 12.
    assert diagnostic['last_unload']['modules']['17']['signal_n'] == .4


@pytest.mark.parametrize('fault, message', [
    ('overload','过载'), ('session','会话改变'), ('stale','数据年龄超限'),
    ('duplicate','停止更新'), ('backward','序号倒退')])
def test_unload_wait_does_not_swallow_safety_or_feedback_errors(fault, message):
    run, rows, clock = unload_fixture(loaded_until=20., fault=fault)
    with pytest.raises(RuntimeError, match=message):
        run()
    assert clock() < 101.


def test_unload_wait_resets_consecutive_clear_frames_on_new_contact():
    from test_close_patch import Clock
    clock = Clock()
    rows = []
    def read():
        p = packet(int(round((clock()-100.)/.02))+1, clock())
        # Ignore the pre-release frame, see two clear frames, then a contact,
        # which requires a new sequence of three clear frames.
        if p['sequence'] == 4:
            p['detection']['13'].update(contact=True, signal_n=.3)
        return p
    wait_unloaded(read, lambda:None, 'test', lambda **r:rows.append(r),
        after=100., clock=clock, pause=clock.sleep)
    assert [r['consecutive'] for r in rows] == [1,2,0,1,2,3]


def test_repeated_and_delayed_gripper_source_stamps_cannot_refresh_feedback(monkeypatch):
    monitor = RobotMonitor.__new__(RobotMonitor)
    monitor.arm_id='panda_2'
    monitor.fingers=None
    monitor.lock=threading.Lock()
    monitor.rospy=SimpleNamespace(Time=SimpleNamespace(now=lambda:SimpleNamespace(to_sec=lambda:100.)))
    import gripper_probe
    now=[500.]
    monkeypatch.setattr(gripper_probe.time,'monotonic',lambda:now[0])
    msg = SimpleNamespace(name=['panda_2_finger_joint1','panda_2_finger_joint2'],position=[.02,.02],
                          header=SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda:99.95)))
    monitor.callback(msg)
    first=copy.deepcopy(monitor.fingers)
    now[0]=500.2
    monitor.callback(msg)
    assert monitor.fingers==first
    msg.header.stamp.to_sec=lambda:99.
    monitor.callback(msg)
    assert monitor.fingers==first
    msg.header.stamp.to_sec=lambda:99.99
    monitor.callback(msg)
    assert monitor.fingers['received']==500.2


def test_feedback_error_keeps_measured_age():
    error=GripperFeedbackError(dict(received=100.),100.3)
    assert error.diagnostic['gripper_age_s']==pytest.approx(.3)
    assert error.diagnostic['max_age_s']==.25


@pytest.mark.parametrize('fault',['none','loaded','lost_state','trip','stop_failed'])
@pytest.mark.parametrize('adaptive', [False, True])
@pytest.mark.parametrize('rounded_feedback', [False, True])
def test_real_arm_adapter_stops_on_every_failure_without_changing_gripper(tmp_path,monkeypatch,fault,adaptive,rounded_feedback):
    """Run the actual ROS adapter with a simulated clock and transport."""
    import sys
    from tactile_scan_arm import transfer
    from test_close_patch import Clock
    import tactile_scan_arm as arm
    clock=Clock()
    monkeypatch.setattr(arm.time,'monotonic',clock)
    monkeypatch.setattr(arm.time,'sleep',clock.sleep)
    origin=robot(clock())
    if rounded_feedback:
        from test_rotation_guard import recorded_pose
        origin['O_T_EE'] = recorded_pose().tolist()
    position=np.array([.0018,0.,0.]) if adaptive else np.array([0.,0.,0.])
    planned=(dict(position_base_m=[.0023,0.,0.]) if adaptive else scan_plan(origin)['sites'][1])
    enabled=[False]
    commanded=[]
    changes=[]
    status_callback=[None]
    def snap(*a,**kw):
        if enabled[0] and fault=='lost_state':raise GripperFeedbackError(None,clock())
        state=copy.deepcopy(origin)
        state['O_T_EE'][0][3],state['O_T_EE'][1][3],state['O_T_EE'][2][3]=position.tolist()
        state.update(arm_received_monotonic_s=clock(),gripper_received_monotonic_s=clock())
        return state
    monitor=SimpleNamespace(snapshot=snap,wait=snap,arm=SimpleNamespace(snapshot=lambda:dict(robot_mode=1)))
    def switch(**kwargs):
        changes.append(kwargs)
        enabled[0]=bool(kwargs['start_controllers'])
        return SimpleNamespace(ok=not (kwargs['stop_controllers'] and fault=='stop_failed'))
    class Publisher:
        def __init__(self,*a,**kw):pass
        def get_num_connections(self):return 1
        def unregister(self):pass
        def publish(self,msg):
            target=np.array([msg.pose.position.x,msg.pose.position.y,msg.pose.position.z])
            commanded.append(target)
            position[:]=target
            status_callback[0](SimpleNamespace(data=2 if fault=='trip' else 0))
    class Subscriber:
        def __init__(self,topic,typ,callback,**kw):status_callback[0]=callback
        def get_num_connections(self):return 1
        def unregister(self):pass
    class Pose:
        def __init__(self):
            self.header=SimpleNamespace()
            self.pose=SimpleNamespace(position=SimpleNamespace(),orientation=SimpleNamespace())
    fake_rospy=SimpleNamespace(ServiceProxy=lambda name,typ:(switch if name.endswith('switch_controller') else
        lambda:SimpleNamespace(controller=[SimpleNamespace(name='tactile_press_controller',state='stopped')])),
        set_param=lambda *a:None,Subscriber=Subscriber,Publisher=Publisher,
        Time=SimpleNamespace(now=clock),is_shutdown=lambda:False)
    monkeypatch.setitem(sys.modules,'controller_manager_msgs.srv',SimpleNamespace(ListControllers=object,
        LoadController=object,SwitchController=object))
    monkeypatch.setitem(sys.modules,'geometry_msgs.msg',SimpleNamespace(PoseStamped=Pose))
    monkeypatch.setitem(sys.modules,'std_msgs.msg',SimpleNamespace(Int32=object))
    monkeypatch.setitem(sys.modules,'tf.transformations',SimpleNamespace(quaternion_from_matrix=lambda _:np.array([0.,0.,0.,1.])))
    logs=[]
    def unload(p):
        if enabled[0] and fault=='loaded':raise RuntimeError('still loaded')
    from tactile_small_step import SmallStepBounds
    def run():return transfer(fake_rospy,monitor,planned,origin,tmp_path/'robot.json',
        lambda:packet(int(clock()*1000),clock()),unload,lambda *a,**kw:logs.append((a,kw)),
        small_step_bounds=SmallStepBounds() if adaptive else None)
    if fault=='none':
        result=run()
        assert result['completed'] and result['controller_stop_confirmed']
        np.testing.assert_allclose(position,planned['position_base_m'],atol=.00015)
        # Every change in setpoint obeys the 0.5mm/s rate.
        assert max(np.linalg.norm(b-a) for a,b in zip(commanded,commanded[1:])) <= .0005*.020001
    else:
        with pytest.raises(RuntimeError):run()
    assert changes[-1]['stop_controllers']==['tactile_press_controller']
    assert len([x for x in changes if x['start_controllers']])==1
    assert max((np.linalg.norm(x) for x in commanded),default=0) <= (.003001 if adaptive else .001001)
