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
