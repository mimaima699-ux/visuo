import json
from pathlib import Path
import sys
import struct
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import return_home
import ros_bridge
from trajectory import sample, validate_plan


def test_realtime_enforcement_blocks_before_controller_start(tmp_path):
    realtime = tmp_path / 'realtime'
    with pytest.raises(RuntimeError, match='实时内核'):
        return_home.check_realtime_config('enforce', realtime)
    realtime.write_text('0\n')
    with pytest.raises(RuntimeError, match='实时内核'):
        return_home.check_realtime_config('enforce', realtime)
    realtime.write_text('1\n')
    return_home.check_realtime_config('enforce', realtime)


def test_home_plan_respects_slow_speed_and_exact_goal():
    state = dict(q_rad=[-0.52, -0.11, 0.62, -2.22, 0.22, 2.22, -0.72],
                 F_T_EE=np.eye(4).tolist(), timestamp_s=123)
    plan = return_home.make_plan(state)
    times, positions = validate_plan(plan)
    assert np.max(1.875 * np.abs(np.diff(positions, axis=0)) / np.diff(times)[:, None]) <= 0.06
    np.testing.assert_array_equal(sample(times, positions, times[-1])[0], return_home.TARGET)
    assert plan['metadata']['source']['target'] == 'real'


@pytest.mark.parametrize('scenario', ['dry_run', 'start_failure', 'play_failure', 'conflict'])
def test_controller_cleanup_and_no_automatic_retry(tmp_path, monkeypatch, scenario):
    events = []
    clock = iter(np.arange(0, 100, 0.1))
    monkeypatch.setattr(return_home.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(return_home.time, 'sleep', lambda _: None)
    monkeypatch.setattr(return_home, 'check_realtime_config', lambda _: None)
    state = dict(q_rad=return_home.TARGET, dq_rad_s=[0]*7,
                 F_T_EE=np.eye(4).tolist(), timestamp_s=123)
    reader = SimpleNamespace(wait=lambda _: state, snapshot=lambda: state)
    monkeypatch.setattr(ros_bridge, 'StateCache', lambda *_: reader)
    monkeypatch.setattr(ros_bridge, 'assert_runtime', lambda *_: None)
    monkeypatch.setattr(ros_bridge, 'check_feedback', lambda s: np.array(s['q_rad']))

    def playback(*_):
        events.append('play')
        raise RuntimeError('play interrupted')

    monkeypatch.setattr(ros_bridge, 'play', playback)
    controller = SimpleNamespace(name=ros_bridge.CONTROLLER, state='stopped')
    controllers = [controller]
    if scenario == 'conflict':
        controllers.append(SimpleNamespace(name='other_controller', state='running'))

    def service(name, _):
        if name.endswith('list_controllers'):
            return lambda: SimpleNamespace(controller=controllers)

        def switch(**kwargs):
            # Noetic SwitchController declares timeout as float64, not duration.
            assert isinstance(kwargs['timeout'], float)
            struct.pack('<iBd', kwargs['strictness'], kwargs['start_asap'], kwargs['timeout'])
            if kwargs['start_controllers']:
                events.append('start')
                return SimpleNamespace(ok=scenario != 'start_failure')
            events.append('stop')
            assert kwargs['stop_controllers'] == [ros_bridge.CONTROLLER]
            return SimpleNamespace(ok=True)
        return switch

    rospy = SimpleNamespace(init_node=lambda *a, **k: None,
                            get_param=lambda name, *args: 'enforce' if name.endswith('realtime_config') else '172.16.0.3',
                            wait_for_service=lambda *a, **k: None,
                            ServiceProxy=service, Duration=lambda t: SimpleNamespace(secs=t, nsecs=0))
    monkeypatch.setitem(sys.modules, 'rospy', rospy)
    monkeypatch.setitem(sys.modules, 'rospkg', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'controller_manager_msgs', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'controller_manager_msgs.srv', SimpleNamespace(
        ListControllers=object, LoadController=object, SwitchController=object))
    output = tmp_path / 'run'
    argv = ['return_home.py', '--output', str(output)]
    if scenario != 'dry_run':
        argv.append('--execute')
    monkeypatch.setattr(sys, 'argv', argv)
    if scenario == 'dry_run':
        return_home.main()
        assert events == []
    else:
        with pytest.raises(RuntimeError):
            return_home.main()
        expected = {'start_failure': ['start', 'stop'],
                    'play_failure': ['start', 'play', 'stop'], 'conflict': []}
        assert events == expected[scenario]
    if scenario in ('start_failure', 'play_failure'):
        summary = json.loads((output / 'summary.json').read_text())
        assert summary['controller_stopped'] is True
        assert summary['completed'] is False


def test_bridge_emergency_stop_uses_serializable_float_timeout(monkeypatch):
    calls = []

    def stop(**kwargs):
        assert isinstance(kwargs['timeout'], float)
        struct.pack('<iBd', kwargs['strictness'], kwargs['start_asap'], kwargs['timeout'])
        calls.append(kwargs)
        return SimpleNamespace(ok=True)

    monkeypatch.setitem(sys.modules, 'controller_manager_msgs', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'controller_manager_msgs.srv', SimpleNamespace(SwitchController=object))
    rospy = SimpleNamespace(wait_for_service=lambda *a, **k: None,
                            ServiceProxy=lambda *a: stop)
    # Stale state must still trigger a controller stop without publishing a goal.
    reader = SimpleNamespace(snapshot=lambda: None)
    publisher = SimpleNamespace(get_num_connections=lambda: 0)
    ros_bridge.stop_after_failure(rospy, SimpleNamespace(arm_id='panda_2'), reader, publisher)
    assert len(calls) == 1
    assert calls[0]['start_controllers'] == []
    assert calls[0]['stop_controllers'] == [ros_bridge.CONTROLLER]
