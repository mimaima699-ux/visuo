"""Only the state publisher may be reloaded; restores its original rate."""
from types import SimpleNamespace

import numpy as np
import pytest

from passive_speed import STATE_CONTROLLER, STATE_TYPE, check_state_only, timing_report, with_high_rate
from passive_speed_review import review


@pytest.mark.parametrize('fault', [None, 'stop', 'unload', 'load', 'start', 'capture', 'external',
                                   'restore_load', 'list_before', 'type', 'not_running'])
def test_state_only_collection_restores_publisher_without_actuating(fault):
    calls, rate = [], [40.]
    state = [SimpleNamespace(name=STATE_CONTROLLER, state='stopped' if fault=='not_running' else 'running',
                             type='other' if fault=='type' else STATE_TYPE)]
    captured = [False]
    failed_once = []
    def listing():
        if fault == 'list_before' and not calls: raise RuntimeError('list failed')
        if fault == 'external' and captured[0]:
            return state+[SimpleNamespace(name='another_motion_controller',state='running')]
        return state
    def service(name):
        calls.append(name)
        if fault == name and not failed_once:
            failed_once.append(name)
            return False
        if name=='load' and fault=='restore_load' and captured[0]: return False
        if name=='stop': state[0].state='stopped'
        if name=='unload': state.clear()
        if name=='load': state.append(SimpleNamespace(name=STATE_CONTROLLER,state='stopped',type=STATE_TYPE))
        if name=='start': state[0].state='running'
        return True
    def set_rate(value):
        rate[0]=value
        calls.append(('rate',value))
    def capture():
        calls.append('capture'); captured[0]=True
        assert rate[0]==1000. and state[0].state=='running'
        if fault=='capture': raise RuntimeError('reader failed')
        return {'frames':5000}
    args=(listing, lambda:service('stop'), lambda:service('unload'),lambda:service('load'),
          lambda:service('start'),lambda:rate[0],set_rate,capture)
    if fault:
        with pytest.raises(RuntimeError) as caught: with_high_rate(*args)
        if fault in ('list_before','type','not_running'):
            assert calls==[]
            return
        result=caught.value.passive_summary
        assert not result['completed']
        assert result['state_publisher_restored']==(fault not in ('external','restore_load'))
        if fault=='external':
            assert calls[-1]==('rate',40.)  # Never stops the newly active controller.
    else:
        result=with_high_rate(*args)
        assert result['completed'] and result['state_publisher_restored']
    assert not result['motion_controller_started'] and not result['gripper_commanded']
    assert rate[0]==40.
    assert calls.count('capture') <= 1
    assert all(c in ('stop','unload','load','start','capture',('rate',40.),('rate',1000.)) for c in calls)


def test_refuses_other_running_controller_without_service_changes():
    with pytest.raises(RuntimeError,match='其他运行控制器'):
        check_state_only([SimpleNamespace(name='cartesian_motion',state='running')])


@pytest.mark.parametrize('steps', [[.001]*4999,[.001,.002,.001,.004],[.025]*199])
def test_reports_source_gaps_instead_of_assuming_requested_1khz(steps):
    stamps=np.r_[10.,10.+np.cumsum(steps)]
    report=timing_report([dict(robot_time_s=float(t)) for t in stamps])
    assert report['all_source_intervals_1ms']==all(s==.001 for s in steps)
    assert report['missing_1ms_frames']==round(sum(steps)/.001)+1-len(stamps)
    assert report['intervals_above_1_5ms']==sum(s>.0015 for s in steps)


def test_nonmonotonic_source_time_is_rejected():
    with pytest.raises(RuntimeError): timing_report([dict(robot_time_s=t) for t in [1.,1.001,1.]])


@pytest.mark.parametrize('bad_fk',[False,True])
def test_offline_review_preserves_raw_peak_and_checks_fk(bad_fk):
    class Kinematics:
        def _fk_jacobian(self,q):
            pose=np.eye(4);pose[0,3]=.001 if bad_fk else 0.
            return pose,np.eye(6,7)
    rows=[dict(robot_time_s=10.+i*.001,q_rad=[0.]*7,
               dq_rad_s=[.0052 if i==2 else .0005]+[0.]*6,
               O_T_EE=np.eye(4).flatten(order='F').tolist()) for i in range(5)]
    if bad_fk:
        with pytest.raises(RuntimeError,match='运动学不匹配'): review(rows,Kinematics())
    else:
        result=review(rows,Kinematics())
        assert result['raw_samples_above_5mm_s']==1
        assert result['max_raw_tcp_speed_m_s']==.0052
        assert result['max_source_position_difference_speed_m_s']==0.
        assert not result['sensor_noise_only_proven'] and not result['protection_thresholds_changed']


@pytest.mark.parametrize('exit_code',[0,17])
def test_shell_runs_only_state_capture_and_preserves_failure(tmp_path,exit_code):
    import json
    import os
    from pathlib import Path
    import subprocess
    from test_control_scripts import shell_workspace
    root,env=shell_workspace(tmp_path,'passive_speed.sh')
    binary=Path(env['PATH'].split(os.pathsep)[0])
    (binary/'docker').write_text('''#!/usr/bin/env python3
import json,os,sys
args=sys.argv[1:]
with open(os.environ['DOCKER_CALLS'],'a') as stream: stream.write(json.dumps(args)+'\\n')
if args[0]=='info': sys.exit(0)
if args[0]=='inspect': print('tactile-state-only');sys.exit(0)
assert args[0]=='exec' and '/workspace/visuo_franka/passive_speed.py' in args
assert args[args.index('--user')+1]==str(os.getuid())+':'+str(os.getgid())
sys.exit(int(os.environ['LEAF_EXIT']))
''')
    (root/'visuo_franka/python.sh').write_text('''#!/usr/bin/env bash
[[ "$1" == */passive_speed_review.py ]] || exit 19
touch "$REVIEW_CALLED"
''')
    env.update(LEAF_EXIT=str(exit_code),REVIEW_CALLED=str(root/'review_called'))
    run=subprocess.run(['bash',str(root/'visuo_franka/passive_speed.sh')],env=env,
                       text=True,capture_output=True,timeout=10)
    assert run.returncode==exit_code,run.stderr
    assert (root/'review_called').exists()==(exit_code==0)
    calls=[json.loads(line) for line in Path(env['DOCKER_CALLS']).read_text().splitlines()]
    assert [c[0] for c in calls]==['info','inspect','exec']
    assert len(list((root/'calibration_handoff_20261017/results').glob('passive_speed_*')))==1
