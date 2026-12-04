"""Fault injection for automatic gripper closure; no ROS or hardware used."""
import copy
from pathlib import Path

import numpy as np
import pytest

import close_until_patch as runner
from close_patch_policy import PatchQuality, checked_packet, metrics, safety_config, MAX_AFTER_CONTACT_M
from tactile_core import ContactProcessor, ContactLatch


def packet(seq=1, stamp=100., counts=(0,0), force=.3):
    raw = {k: dict(resultant_force_n=[0.,0.,0.],
                  distributed_force_n=[[0.,0.,0.] for _ in range(135)]) for k in ('13','17')}
    processor = ContactProcessor([copy.deepcopy(raw)]*5, minimum_on_n=.3)
    for k,n in zip(('13','17'),counts):
        for i in range(n):
            raw[k]['distributed_force_n'][i][2]=force
    return dict(schema='visuo-gen3-live-v1',status='ready',session_id='test',sequence=seq,
        module_ids=[13,17],sample_started_monotonic_s=stamp-.01,
        sample_finished_monotonic_s=stamp,modules=raw,detection=processor.process(raw),
        stop_event=None,patch_safety_enabled=True,patch_safety_event=None,patch_safety_limits=safety_config())


def test_bilateral_quality_requires_fresh_frames_and_time():
    q=PatchQuality()
    for _ in range(30): q.update(packet(counts=(5,5)),collecting=True)
    assert q.accepted==1 and not q.confirmed and not q.complete
    for seq in range(2,13):q.update(packet(seq,100.+seq*.23,(5,5)),collecting=True)
    assert q.complete and q.report()['distinct_taxels']=={'13':5,'17':5}


def test_one_sided_contact_never_meets_target():
    q=PatchQuality()
    for seq in range(20):q.update(packet(seq,100.+seq*.23,(7,0)),collecting=True)
    assert not q.complete and q.side_frames['17']==0


def test_small_object_dynamic_pulses_survive_zero_force_after_stopping():
    q=PatchQuality()
    # Only one taxel per side; alternating press responses, never five points
    # simultaneously and never bilateral contact in one frame.
    for seq in range(1,13):
        q.update(packet(seq,100.+seq*.25,(1,0) if seq%2 else (0,1)), collecting=True)
    assert q.complete and q.side_frames=={'13':6,'17':6}
    for seq in range(13,25):q.update(packet(seq,100.+seq*.25),collecting=True)
    assert q.complete and q.accepted==12
    assert q.report()['sufficient_for_pose'] is False


def test_old_latched_contact_not_counted_as_new_spatial_points():
    q=PatchQuality()
    old=packet(counts=(1,1))
    for seq in range(1,20):
        p=packet(seq,100.+seq*.25)
        p['stop_event']=dict(reason='contact_modules_13_17',tactile=old)
        q.update(p,collecting=True)
    assert not q.complete and q.accepted==0


def test_safety_configuration_must_match_between_capture_and_executor():
    p=packet();p['patch_safety_limits']['resultant_n']=2.
    with pytest.raises(RuntimeError,match='版本不一致'):checked_packet(p,100.,'test')


def test_low_force_taxels_do_not_count_because_resultant_triggers_contact():
    p=packet(counts=(5,5),force=.2)
    for d in p['detection'].values():d.update(contact=True,resultant_delta_n=[0.,0.,.4])
    assert all(v['count']==0 for v in metrics(p).values())


@pytest.mark.parametrize('kind',['resultant','taxel','sum','latched','missing','stale'])
def test_faults_prevent_closing(kind):
    p=packet()
    if kind=='resultant':p['detection']['13']['resultant_delta_n']=[2.2,2.2,0.]
    if kind=='taxel':p['detection']['13']['positive_normal_delta_n'][0]=1.5
    if kind=='sum':p['detection']['13']['positive_normal_delta_n']=[.05]*135
    if kind=='latched':p['patch_safety_event']=dict(reason='patch_overload_13')
    if kind=='missing':p.pop('patch_safety_enabled')
    if kind=='stale':p['sample_finished_monotonic_s']=99.
    with pytest.raises(RuntimeError):checked_packet(p,100.,'test')


class Clock:
    def __init__(self):self.now=100.
    def __call__(self):return self.now
    def sleep(self,dt):self.now+=dt


def setup(tmp_path, monkeypatch, mode):
    clock=Clock()
    class Monitor:
        width=.039
        def snapshot(self,reference=None):
            return dict(schema='visuo-tactile-robot-v1',width_m=self.width,
                q_rad=[0.]*7,dq_rad_s=[0.]*7,finger_positions_m=[self.width/2]*2,
                arm_received_monotonic_s=clock(),gripper_received_monotonic_s=clock(),
                O_T_EE=np.eye(4).tolist(),F_T_EE=np.eye(4).tolist())
    monitor=Monitor()
    class Actions:
        speed=.0005
        def __init__(self):self.goals=[];self.stops=0
        def close_to(self,w):
            self.goals.append(w)
            if mode=='send_error':raise RuntimeError('send failed')
            if mode!='no_progress':monitor.width=w
        def stop(self):self.stops+=1
        def done(self):return True
        def report(self):return dict(result_received=True,state=3,success=mode!='action_error')
        def succeeded(self):return mode!='action_error'
    actions=Actions(); latch=ContactLatch()
    def read(*args,**kw):
        seq=int(round((clock()-100)*100))+1
        counts=(5,5) if actions.goals and mode=='bilateral' else ((5,0) if actions.goals and mode=='unilateral' else (0,0))
        p=packet(seq,clock(),counts)
        if actions.goals and mode=='stale':raise RuntimeError('stale tactile')
        if actions.goals and mode=='overload':p['patch_safety_event']=dict(reason='patch_overload_13')
        return latch.update(p)
    monkeypatch.setattr(runner,'read_tactile',read)
    return monitor,actions,clock


def test_full_automatic_close_and_bilateral_capture(tmp_path,monkeypatch):
    monitor,actions,c=setup(tmp_path,monkeypatch,'bilateral')
    result=runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert result['completed'] and result['stop_confirmed']
    assert result['quality']['accepted_contact_frames']>=12
    assert len(actions.goals)>=1 and actions.stops>=2


def test_confirmed_both_sides_hold_width_instead_of_closing_to_fill_duration(tmp_path,monkeypatch):
    monitor,actions,c=setup(tmp_path,monkeypatch,'bilateral')
    goals_when_confirmed=[]
    original=runner.PatchQuality
    class TrackedQuality(original):
        def update(self,*a,**kw):
            result=super().update(*a,**kw)
            if self.confirmed and not goals_when_confirmed:
                goals_when_confirmed.append(len(actions.goals))
            return result
    monkeypatch.setattr(runner,'PatchQuality',TrackedQuality)
    result=runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert result['completed']
    assert len(actions.goals)==goals_when_confirmed[0]


def test_no_contact_never_passes_absolute_lower_width(tmp_path,monkeypatch):
    monitor,actions,c=setup(tmp_path,monkeypatch,'none')
    result=runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert not result['completed'] and result['stop_confirmed']
    assert min(actions.goals)>=.020 and result['actual_closure_m']<=.020


def test_single_side_extra_compression_is_bounded(tmp_path,monkeypatch):
    monitor,actions,c=setup(tmp_path,monkeypatch,'unilateral')
    result=runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert not result['completed'] and result['stop_confirmed']
    assert result['first_contact_width_m']-result['final_width_m']<=MAX_AFTER_CONTACT_M+1e-8


@pytest.mark.parametrize('mode',['stale','overload','send_error','action_error'])
def test_motion_fault_always_requests_independent_stop(tmp_path,monkeypatch,mode):
    monitor,actions,c=setup(tmp_path,monkeypatch,mode)
    with pytest.raises(RuntimeError):
        runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert actions.stops>=1 and len(actions.goals)==1


def test_stall_does_not_trigger_deeper_force_compensation(tmp_path,monkeypatch):
    monitor,actions,c=setup(tmp_path,monkeypatch,'no_progress')
    result=runner.run(monitor,actions,Path('fake'),tmp_path/'control',tmp_path/'robot.json',clock=c,pause=c.sleep)
    assert len(actions.goals)==1 and 'no_progress' in result['reason'] and result['stop_confirmed']


def test_capture_latches_brief_overload_after_ordinary_contact(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    import tactile_capture
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self,*a,**kw):pass
        def read_snapshot(self):
            return dict(module_indices=[13,17],firmware='test',modules=[dict(index=i,point_count=135) for i in (13,17)])
    monkeypatch.setattr(driver,'Gen3HighSpeedBoard',Board)
    n=[0]
    def sample(*_):
        n[0]+=1
        if n[0]>8:raise KeyboardInterrupt()
        p=packet(n[0],100.+n[0]*.25)
        if n[0] in (6,7):p['modules']['13']['distributed_force_n'][0][2]=.3 if n[0]==6 else 1.5
        return 100.+n[0]*.25-.01,100.+n[0]*.25,p['modules']
    monkeypatch.setattr(tactile_capture,'sample_board',sample)
    monkeypatch.setattr(tactile_capture.time,'sleep',lambda _:None)
    args=SimpleNamespace(output=tmp_path/'capture',port='FAKE',baudrate=921600,
        baseline_frames=5,interval=0.,contact_on_n=.3,robot_state=None,patch_safety=True)
    with pytest.raises(KeyboardInterrupt):tactile_capture.capture(args)
    rows=[json.loads(l) for l in (args.output/'samples.jsonl').read_text().splitlines()][1:]
    assert rows[0]['patch_safety_event'] is None
    assert rows[1]['patch_safety_event']['reason']=='patch_overload_13'
    assert rows[2]['patch_safety_event']['sequence']==rows[1]['sequence']
    assert rows[2]['stop_event']['reason']=='contact_modules_13'
