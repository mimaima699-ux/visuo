"""Exercise the same shared-directory operation used by the host planner."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from fixed_aperture_storage import container_probe, host_check


def run_directory(tmp_path):
    directory = tmp_path/'run'
    directory.mkdir()
    (directory/'ros_home').mkdir()
    return directory


def test_container_file_is_atomically_replaced_by_host_before_any_run_output(tmp_path):
    directory = run_directory(tmp_path)
    container_probe(directory, os.getuid(), os.getgid())
    result = host_check(directory)
    assert result['shared_output_verified']
    assert result['host_atomic_replace_verified']
    assert not result['hardware_commanded']
    assert json.loads((directory/'shared_output_check.json').read_text()) == result
    assert not (directory/'.shared_output_probe').exists()
    # The ROS runner retains exclusive creation of the actual output folder.
    assert not (directory/'control').exists()


@pytest.mark.parametrize('wrong', ['uid', 'gid'])
def test_root_or_other_identity_is_refused_before_writing(tmp_path, wrong):
    directory = run_directory(tmp_path)
    uid, gid = os.getuid(), os.getgid()
    with pytest.raises(RuntimeError, match='相同UID/GID'):
        container_probe(directory, uid+(wrong=='uid'), gid+(wrong=='gid'))
    assert not (directory/'.shared_output_probe').exists()


def test_host_write_denial_is_reported_in_permission_check(tmp_path):
    if os.getuid() == 0:
        pytest.skip('permission denial requires an unprivileged host writer')
    directory = run_directory(tmp_path)
    container_probe(directory, os.getuid(), os.getgid())
    probe = directory/'.shared_output_probe'
    probe.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            host_check(directory)
    finally:
        probe.chmod(0o755)
    assert not (directory/'shared_output_check.json').exists()
    assert not (directory/'control').exists()


def test_missing_or_mismatched_container_proof_does_not_pass(tmp_path):
    directory = run_directory(tmp_path)
    with pytest.raises(FileNotFoundError):
        host_check(directory)
    container_probe(directory, os.getuid(), os.getgid())
    (directory/'.shared_output_probe/writer.json').write_text('{"uid": -1, "gid": -1}')
    with pytest.raises(RuntimeError, match='属主不一致'):
        host_check(directory)
    assert not (directory/'shared_output_check.json').exists()


def test_ros_log_directory_write_is_checked_before_startup(tmp_path):
    directory = run_directory(tmp_path)
    (directory/'ros_home').rmdir()
    with pytest.raises(FileNotFoundError):
        container_probe(directory, os.getuid(), os.getgid())
    assert not (directory/'shared_output_check.json').exists()


@pytest.mark.parametrize('deny_storage', [False, True])
@pytest.mark.parametrize('hold_check', [False, True, 'windowed'])
def test_real_shell_checks_shared_uid_before_collectors_and_ros_executor(tmp_path, deny_storage, hold_check):
    from test_control_scripts import shell_workspace, ROOT
    from test_fixed_aperture import probe_inputs
    root, env = shell_workspace(tmp_path, 'fixed_aperture.sh')
    if not hold_check:
        from test_translation_qualification import simulated_round_trip
        origin, record = simulated_round_trip()
        proof = root/'calibration_handoff_20261017/results/translation_check_0_mock/control'
        proof.mkdir(parents=True)
        (proof/'plan.json').write_text(json.dumps(dict(origin_robot=origin)))
        (proof/'summary.json').write_text(json.dumps(record))
    for name in ('fixed_aperture_worker.py', 'fixed_aperture_storage.py', 'translation_qualification.py'):
        shutil.copy(ROOT/'visuo_franka'/name, root/'visuo_franka'/name)
    binary = Path(env['PATH'].split(os.pathsep)[0])
    (binary/'cat').write_text('#!/usr/bin/env bash\necho 1\n')
    (binary/'cat').chmod(0o755)
    # Only tactile acquisition/readiness and the ROS leaf are mocked. The real
    # host planner and permission probe execute against a temporary bind map.
    (root/'visuo_franka/python.sh').write_text('''#!/usr/bin/env bash
if [[ "$1" == */tactile_capture.py ]]; then
  touch "$CAPTURE_STARTED"
  exec sleep 10
fi
if [[ "$1" == - ]]; then exit 0; fi
exec "$TASK_PYTHON" "$@"
''')
    (binary/'docker').write_text('''#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path
args=sys.argv[1:]
with open(os.environ['DOCKER_CALLS'],'a') as f: f.write(json.dumps(args)+'\\n')
if args[0]=='info': sys.exit(0)
if args[0]!='exec': sys.exit(0)
if 'test' in args: sys.exit(0)
assert args[args.index('--user')+1]==str(os.getuid())+':'+str(os.getgid())
assert args[args.index('--env')+1].startswith('ROS_HOME=/workspace/calibration_handoff/results/')
command=args[args.index('calibration-tactile-panda_2')+1:]
project=Path(os.environ['TEST_PROJECT'])
def host_path(value):
 return value.replace('/workspace/calibration_handoff',str(project/'calibration_handoff_20261017')).replace('/workspace/visuo_franka',str(project/'visuo_franka'))
if 'fixed_aperture_storage.py' in ' '.join(command):
 if os.environ['DENY_STORAGE']=='1': sys.exit(17)
 sys.exit(subprocess.call([sys.executable]+[host_path(s) for s in command[1:]]))
assert '/workspace/visuo_franka/fixed_aperture_run.py' in command
output=Path(host_path(command[command.index('--output')+1]))
output.mkdir()
if '--hold-check' in command:
 assert not (output.parent/'planner.log').exists()
 assert not (output.parent/'fixed_aperture').exists()
 (output/'mock_ros_result.json').write_text(json.dumps(dict(hold_check=True)))
 sys.exit(0)
robot=json.loads(Path(os.environ['ROBOT_FIXTURE']).read_text())
channel=output.parent/'fixed_aperture'
(channel/'request.json').write_text(json.dumps(dict(request_id=0,previous_episode=None,origin_robot=robot,robot=robot)))
deadline=time.monotonic()+5
while not (channel/'response.json').exists() and time.monotonic()<deadline: time.sleep(.01)
response=json.loads((channel/'response.json').read_text())
assert not response.get('error'),response
assert (output/'adaptive_state.json').exists()
(output/'mock_ros_result.json').write_text(json.dumps(dict(shared_uid=os.getuid(),decision=response['decision']['action'])))
''')
    baseline = root/'baseline.json'; baseline.write_text('{}')
    from test_tactile import robot
    fixture = root/'robot.json'; fixture.write_text(json.dumps(robot()))
    env.update(TASK_PYTHON=sys.executable, TEST_PROJECT=str(root),
        PYTHONPATH=str(ROOT/'visuo_franka')+os.pathsep+os.environ.get('PYTHONPATH',''),
        ROBOT_FIXTURE=str(fixture), DENY_STORAGE=str(int(deny_storage)),
        CAPTURE_STARTED=str(root/'capture_started'),
        VISUO_TACTILE_BASELINE=str(baseline),
        **probe_inputs(tmp_path))
    run = subprocess.run(['bash',str(root/'visuo_franka/fixed_aperture.sh'),'--execute','--path-clear']+
                         (['--hold-check'] if hold_check else [])+
                         (['--windowed-speed-guard'] if hold_check=='windowed' else []),
                         env=env,text=True,capture_output=True,timeout=15)
    assert run.returncode == (17 if deny_storage else 0), run.stdout+run.stderr
    calls=[json.loads(line) for line in Path(env['DOCKER_CALLS']).read_text().splitlines()]
    runtime_calls=[c for c in calls if '/workspace/visuo_franka/fixed_aperture_run.py' in c]
    assert len(runtime_calls)==(0 if deny_storage else 1)
    assert (root/'capture_started').exists() != deny_storage
    runs=list((root/'calibration_handoff_20261017/results').glob('hold_check_*' if hold_check else 'fixed_aperture_*'))
    assert len(runs)==1
    if not deny_storage:
        assert json.loads((runs[0]/'shared_output_check.json').read_text())['shared_output_verified']
        mock_result=json.loads((runs[0]/'control/mock_ros_result.json').read_text())
        if hold_check:
            assert mock_result['hold_check'] is True
            assert '--hold-check' in runtime_calls[0]
            if hold_check=='windowed':
                assert '--windowed-speed-guard' in runtime_calls[0]
                assert any('.tactile_press_windowed_hold_v6' in ' '.join(call) for call in calls)
        else:
            assert mock_result['decision']=='translate_probe_retract'
        assert '--execute' in runtime_calls[0] and '--path-clear' in runtime_calls[0]
