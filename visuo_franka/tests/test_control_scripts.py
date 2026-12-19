"""Exercise shell entry points with a fake Docker daemon, never robot hardware."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def shell_workspace(tmp_path, script):
    root = tmp_path / 'project with spaces'
    (root / 'visuo_franka').mkdir(parents=True)
    (root / 'calibration_handoff_20261017/results').mkdir(parents=True)
    shutil.copy(ROOT / 'visuo_franka' / script, root / 'visuo_franka' / script)
    binary = tmp_path / 'bin'
    binary.mkdir()
    docker = binary / 'docker'
    docker.write_text('''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ['DOCKER_CALLS'], 'a') as f:
    f.write(json.dumps(args) + '\\n')
if args[0] == 'inspect':
    if '{{.State.Running}}' in args: print('true')
    else: print('{"Status":"exited","ExitCode":1}')
elif args[:2] == ['image', 'inspect'] and args[2] == 'calibration-handoff:active-touch':
    sys.exit(0 if os.environ.get('FAKE_ACTIVE_IMAGE', '1') == '1' else 1)
elif args[0] == 'container':
    sys.exit(1)
elif args[0] == 'logs':
    print('Franka control infrastructure failed: realtime scheduling unavailable')
elif args[0] == 'exec' and 'return_home.py' in ' '.join(args):
    sys.exit(int(os.environ['FAKE_EXEC_CODE']))
elif args[0] == 'exec':
    sys.exit(int(os.environ.get('FAKE_READY_CODE', '0')))
''')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'],
               DOCKER_CALLS=str(tmp_path / 'calls.jsonl'), FAKE_EXEC_CODE='0')
    return root, env


@pytest.mark.parametrize('exit_code', [0, 7])
def test_return_home_preserves_exit_code_and_captures_crash_logs(tmp_path, exit_code):
    root, env = shell_workspace(tmp_path, 'return_home.sh')
    env['FAKE_EXEC_CODE'] = str(exit_code)
    run = subprocess.run(['bash', str(root / 'visuo_franka/return_home.sh'), '--execute'],
                         env=env, text=True, capture_output=True)
    assert run.returncode == exit_code
    logs = list((root / 'calibration_handoff_20261017/results').glob('*_container.log'))
    assert len(logs) == (1 if exit_code else 0)
    if exit_code:
        assert 'realtime scheduling unavailable' in logs[0].read_text()
        states = list(logs[0].parent.glob('*_container_state.json'))
        assert json.loads(states[0].read_text())['ExitCode'] == 1


@pytest.mark.parametrize('active_image', [True, False])
@pytest.mark.parametrize('ready_code', [0, 1])
def test_connection_wait_failure_is_reported_without_motion(tmp_path, ready_code, active_image):
    root, env = shell_workspace(tmp_path, 'connect_robot.sh')
    env['FAKE_READY_CODE'] = str(ready_code)
    env['FAKE_ACTIVE_IMAGE'] = '1' if active_image else '0'
    run = subprocess.run(['bash', str(root / 'visuo_franka/connect_robot.sh')],
                         env=env, text=True, capture_output=True)
    assert run.returncode == (5 if ready_code else 0)
    calls = [json.loads(line) for line in Path(env['DOCKER_CALLS']).read_text().splitlines()]
    launch = next(c for c in calls if c[0] == 'run')
    assert '--rm' not in launch
    expected_image = 'calibration-handoff:active-touch' if active_image else 'calibration-handoff:control-fix'
    assert expected_image in launch
    assert launch[-3].endswith('tactile_probe.launch')
    assert not any('return_home.py' in ' '.join(c) for c in calls)
    if ready_code:
        assert any(c[0] == 'logs' for c in calls)


@pytest.mark.parametrize('option,leaf', [('--scan-preflight','tactile_scan.sh'),
                                       ('--hold-margin-preflight','fixed_aperture.sh'),
                                       ('--fixed-aperture-preflight','fixed_aperture.sh')])
def test_scan_preparation_calls_scan_preflight_without_active_press(tmp_path, option, leaf):
    root,env=shell_workspace(tmp_path,'prepare_active_touch.sh')
    # Mock only kernel selection and leaf scripts, with the real preparation
    # entry point choosing between them. No Docker daemon or hardware used.
    binary=Path(env['PATH'].split(os.pathsep)[0])
    (binary/'cat').write_text('#!/usr/bin/env bash\necho 1\n')
    (binary/'cat').chmod(0o755)
    output=tmp_path/'selected'
    for name in ('connect_robot.sh','active_touch.sh','tactile_scan.sh','fixed_aperture.sh'):
        (root/'visuo_franka'/name).write_text(
            '#!/usr/bin/env bash\necho '+name+' >> "$SELECTED_PREFLIGHT"\necho "$*" >> "$SELECTED_PREFLIGHT.args"\n')
    env['SELECTED_PREFLIGHT']=str(output)
    run=subprocess.run(['bash',str(root/'visuo_franka/prepare_active_touch.sh'),option],
                       env=env,text=True,capture_output=True)
    assert run.returncode==0,run.stderr
    assert output.read_text().splitlines()==['connect_robot.sh',leaf]
    if option=='--hold-margin-preflight':
        assert output.with_suffix('.args').read_text().splitlines()[-1].split()==[
            '--preflight','--hold-check','--windowed-speed-guard','--hold-margin']


@pytest.mark.parametrize('extra', [[], ['--hold-check'], ['--windowed-speed-guard'],
                                    ['--hold-check','--windowed-speed-guard','--translation-check']])
def test_margin_outside_isolated_hold_rejected_before_docker(tmp_path, extra):
    root,env=shell_workspace(tmp_path,'fixed_aperture.sh')
    run=subprocess.run(['bash',str(root/'visuo_franka/fixed_aperture.sh'),'--hold-margin',
                        '--execute','--path-clear',*extra],env=env,text=True,capture_output=True)
    assert run.returncode==4 and '独立补偿限值' in run.stderr
    assert not Path(env['DOCKER_CALLS']).exists()


@pytest.mark.parametrize('single_site', [True, False])
@pytest.mark.parametrize('continuous', [True, False])
def test_only_single_site_execution_can_omit_arm_path_confirmation(tmp_path, single_site, continuous):
    root, env = shell_workspace(tmp_path, 'tactile_scan.sh')
    binary = Path(env['PATH'].split(os.pathsep)[0])
    (binary/'cat').write_text('#!/usr/bin/env bash\necho 1\n')
    (binary/'cat').chmod(0o755)
    # Keep a fake capture alive until cleanup; readiness is mocked separately.
    # No actual serial, ROS, Docker daemon or robot commands are possible.
    (root/'visuo_franka/python.sh').write_text('''#!/usr/bin/env bash
if [[ "$1" == */tactile_capture.py ]]; then
  exec sleep 10
fi
exit 0
''')
    baseline = root/'baseline.json'
    baseline.write_text('{}')
    env['VISUO_TACTILE_BASELINE'] = str(baseline)
    args = ['bash', str(root/'visuo_franka/tactile_scan.sh'), '--execute']
    if single_site:
        args.append('--single-site')
    if continuous:
        args.append('--continuous-close')
    result = subprocess.run(args, env=env, text=True, capture_output=True, timeout=8)
    if single_site:
        assert result.returncode == 0, result.stderr
        calls = [json.loads(line) for line in Path(env['DOCKER_CALLS']).read_text().splitlines()]
        command = next(c for c in calls if '/workspace/visuo_franka/tactile_scan.py' in c)
        assert '--single-site' in command and '--execute' in command
        assert ('--continuous-close' in command) == continuous
        assert '--path-clear' not in command
    else:
        assert result.returncode == 4
        assert not Path(env['DOCKER_CALLS']).exists()


def test_adaptive_shell_requires_geometry_before_docker_or_capture(tmp_path):
    root, env = shell_workspace(tmp_path, 'tactile_scan.sh')
    baseline = root/'baseline.json'
    baseline.write_text('{}')
    env['VISUO_TACTILE_BASELINE'] = str(baseline)
    env.pop('VISUO_TACTILE_GEOMETRY', None)
    run = subprocess.run(['bash', str(root/'visuo_franka/tactile_scan.sh'),
        '--adaptive-small-steps'], env=env, text=True, capture_output=True)
    assert run.returncode == 4 and 'VISUO_TACTILE_GEOMETRY' in run.stderr
    assert not Path(env['DOCKER_CALLS']).exists()


@pytest.mark.parametrize('failed_guard', [0, 1, 2])
@pytest.mark.parametrize('execute', [False, True])
def test_rt_repair_checks_idle_before_and_after_build_then_only_preflights(tmp_path, failed_guard, execute):
    root,env=shell_workspace(tmp_path,'repair_fixed_aperture_rt.sh')
    binary=Path(env['PATH'].split(os.pathsep)[0])
    (binary/'docker').write_text('''#!/usr/bin/env python3
import json,os,sys
from pathlib import Path
a=sys.argv[1:]
with open(os.environ['DOCKER_CALLS'],'a') as f: f.write(json.dumps(a)+'\\n')
if a[0]=='inspect':
 print('true' if '{{.State.Running}}' in a else 'tactile-state-only')
if a[0]=='exec':
 count=Path(os.environ['IDLE_COUNT'])
 n=int(count.read_text())+1 if count.exists() else 1
 count.write_text(str(n))
 sys.exit(1 if n==int(os.environ['FAILED_GUARD']) else 0)
''')
    (root/'visuo_franka/build_active_touch.sh').write_text(
        '#!/usr/bin/env bash\necho build >> "$STAGES"\n')
    (root/'visuo_franka/prepare_active_touch.sh').write_text(
        '#!/usr/bin/env bash\necho "preflight $*" >> "$STAGES"\n')
    session=root/'calibration_handoff_20261017/results/tactile_reconnect_20261215_140923'
    session.mkdir()
    (session/'run_fixed_aperture.sh').write_text(
        '#!/usr/bin/env bash\necho "execute $*" >> "$STAGES"\n')
    env.update(IDLE_COUNT=str(tmp_path/'idle_count'),FAILED_GUARD=str(failed_guard),STAGES=str(tmp_path/'stages'))
    command=['bash',str(root/'visuo_franka/repair_fixed_aperture_rt.sh')]
    if execute: command+=['--execute','--path-clear']
    run=subprocess.run(command,
                       env=env,capture_output=True,text=True,timeout=5)
    assert run.returncode==(1 if failed_guard else 0),run.stdout+run.stderr
    calls=[json.loads(s) for s in Path(env['DOCKER_CALLS']).read_text().splitlines()]
    assert sum(c[0]=='stop' for c in calls)==(0 if failed_guard else 1)
    stages=Path(env['STAGES']).read_text().splitlines() if Path(env['STAGES']).exists() else []
    expected=[] if failed_guard==1 else ['build'] if failed_guard==2 else ['build','preflight --fixed-aperture-preflight']
    if execute and not failed_guard: expected+=['execute --execute --path-clear']
    assert stages==expected
    assert not any('--execute' in c for c in calls)
    if failed_guard!=1:
        verification=next(c for c in calls if c[0]=='run')
        assert verification[verification.index('--network')+1]=='none'


def test_rt_repair_execution_requires_path_clear_before_docker(tmp_path):
    root,env=shell_workspace(tmp_path,'repair_fixed_aperture_rt.sh')
    run=subprocess.run(['bash',str(root/'visuo_franka/repair_fixed_aperture_rt.sh'),'--execute'],
                       env=env,capture_output=True,text=True,timeout=5)
    assert run.returncode==4
    assert not Path(env['DOCKER_CALLS']).exists()


@pytest.mark.parametrize('case', ['normal', 'blocked', 'busy', 'reconnect', 'stale', 'unrelated'])
def test_state_interface_reconnect_only_on_explicit_idle_latched_failure(tmp_path,case):
    root,env=shell_workspace(tmp_path,'prepare_active_touch.sh')
    binary=Path(env['PATH'].split(os.pathsep)[0])
    (binary/'cat').write_text('#!/usr/bin/env bash\necho 1\n')
    (binary/'cat').chmod(0o755)
    (binary/'docker').write_text('''#!/usr/bin/env python3
import os,sys,json
from pathlib import Path
a=sys.argv[1:]
with open(os.environ['DOCKER_CALLS'],'a') as f: f.write(json.dumps(a)+'\\n')
case=os.environ['CASE']
retired=Path(os.environ['RETIRED'])
if a[0]=='image': print('image')
if a[0]=='container' and retired.exists():sys.exit(1)
if a[0]=='inspect':
 print({'{{.State.Running}}':'true','{{.Image}}':'image','{{.Id}}':'old-id',
        '{{.State.StartedAt}}':'2026-12-17T11:51:56Z'}.get(a[-1],
         'unknown' if case=='unrelated' else 'tactile-state-only'))
if a[0]=='logs' and case!='normal':
 print('Franka state read failed; control blocked: libfranka: UDP receive: Timeout',file=sys.stderr)
if a[0]=='exec':
 if '--before-reconnect' in a and case=='busy':sys.exit(7)
 if a[-1].endswith('check_state_interface.py') and case=='stale':sys.exit(8)
if a[0]=='rename':retired.touch()
''')
    for script in ['connect_robot.sh','fixed_aperture.sh']:
        (root/'visuo_franka'/script).write_text('#!/usr/bin/env bash\necho '+script+' "$@" >> "$STAGES"\n')
    env.update(CASE=case,RETIRED=str(tmp_path/'retired'),STAGES=str(tmp_path/'stages'))
    option='--fixed-aperture-preflight' if case=='blocked' else '--reconnect-fixed-aperture-preflight'
    result=subprocess.run(['bash',str(root/'visuo_franka/prepare_active_touch.sh'),option],
                          capture_output=True,env=env,text=True,timeout=10)
    calls=[json.loads(line) for line in Path(env['DOCKER_CALLS']).read_text().splitlines()]
    stops=[a for a in calls if a[0]=='stop']
    assert stops==([['stop','old-id']] if case in ('reconnect','stale') else [])
    assert (result.returncode==0)==(case in ('reconnect','normal')),result.stderr
    stages=Path(env['STAGES']).read_text().splitlines() if Path(env['STAGES']).exists() else []
    assert ('fixed_aperture.sh --preflight' in stages)==(result.returncode==0)
    assert ('connect_robot.sh' in stages)==bool(stops)
    assert not any('--execute' in a for a in calls)


def test_retire_checks_refuse_unknown_state_and_gripper_work():
    from types import SimpleNamespace as NS
    from check_state_interface import check_actions, check_controllers
    controllers=[NS(name='franka_state_controller',state='running')]
    check_controllers(controllers)
    for extra in ([], controllers+[NS(name='impedance',state='running')]):
        with pytest.raises(RuntimeError):check_controllers(extra)
    msg=NS(header=NS(stamp=NS(to_sec=lambda:1.)),status_list=[])
    check_actions(msg,1.1,'move')
    with pytest.raises(RuntimeError):check_actions(msg,3.,'move')
    for status in (0,1,6,7,9):
        msg.status_list=[NS(status=status)]
        with pytest.raises(RuntimeError):check_actions(msg,1.1,'move')
