import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "visuo_franka"))

from plan import create_plan, load_kinematics, model_tool_transform, pose_distance
from ros_bridge import StateCache, check_feedback, play, verify_context
from trajectory import MAX_ACCELERATION, MAX_VELOCITY, build_plan, sample, validate_plan

Q0 = np.array([0, -0.55, 0, -2.1, 0, 1.55, 0.785])


def arguments(**kwargs):
    values = dict(repo=ROOT, state=None, q0=Q0, arm_id="panda_1",
                  joint_path=None, tcp_offset_m=[0.005, 0, 0], fusion_result=None,
                  object_to_tcp=None, segment_seconds=1)
    values.update(kwargs)
    return SimpleNamespace(**values)


def state(received=0.0):
    return dict(received=received, timestamp_s=0, ros_stamp_s=0, q_rad=Q0.tolist(),
                dq_rad_s=[0]*7, robot_mode=2, current_errors=[], joint_collision=[0]*7,
                cartesian_collision=[0]*6, O_T_EE=np.eye(4).tolist(),
                F_T_EE=model_tool_transform().tolist())


def test_trajectory_peak_limits_and_rest_at_knots():
    target = Q0.copy()
    target[0] = 1.0
    plan = build_plan([Q0, target], segment_seconds=0.001)
    times, positions = validate_plan(plan)
    ts = np.linspace(0, times[-1], 10001)
    velocities = np.array([sample(times, positions, t)[1] for t in ts])
    assert np.max(np.abs(velocities)) <= MAX_VELOCITY
    assert np.max(np.abs(np.diff(velocities, axis=0) / np.diff(ts)[:, None])) <= MAX_ACCELERATION
    for t, q in zip(times, positions):
        point, speed = sample(times, positions, t)
        np.testing.assert_allclose(point, q)
        np.testing.assert_allclose(speed, 0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10.0])
def test_nonfinite_or_outside_limits_rejected(bad):
    q = Q0.copy()
    q[0] = bad
    with pytest.raises(ValueError):
        build_plan([Q0, q])


def test_tampered_fast_plan_rejected():
    plan = build_plan([Q0, Q0 + 0.01])
    plan["waypoints"][1]["time_s"] = 0.001
    with pytest.raises(ValueError, match="速度"):
        validate_plan(plan)


def test_joint_order_is_enforced():
    plan = build_plan([Q0, Q0])
    plan["joint_names"].reverse()
    with pytest.raises(ValueError, match="关节顺序"):
        validate_plan(plan)


def test_ik_uses_downloaded_code_for_5mm_motion():
    plan = create_plan(arguments())
    kin = load_kinematics(ROOT)
    q = np.asarray(plan["waypoints"][-1]["positions_rad"])
    target = kin.fk_tcp(Q0)
    target[0, 3] += 0.005
    position_error, angle_error = pose_distance(kin.fk_tcp(q), target)
    assert position_error < 1e-4
    assert angle_error < 1e-4
    validate_plan(plan)


def test_measured_tool_transform_is_preserved(tmp_path):
    kin = load_kinematics(ROOT)
    tool = model_tool_transform()
    tool[:3, 3] += [0.002, -0.001, 0.02]
    initial = kin.fk_tcp(Q0) @ np.linalg.inv(model_tool_transform()) @ tool
    snapshot = dict(schema="visuo-franka-state-v1", arm_id="panda_1", target="sim",
                    timestamp_s=0, q_rad=Q0.tolist(), F_T_EE=tool.tolist(), O_T_EE=initial.tolist())
    filename = tmp_path / "state.json"
    filename.write_text(json.dumps(snapshot))
    plan = create_plan(arguments(state=str(filename), q0=None))
    final_q = plan["waypoints"][-1]["positions_rad"]
    actual = kin.fk_tcp(final_q) @ np.linalg.inv(model_tool_transform()) @ tool
    initial[0, 3] += 0.005
    assert pose_distance(actual, initial)[0] < 1e-4


def test_visuo_fusion_requires_explicit_grasp_and_convergence(tmp_path):
    kin = load_kinematics(ROOT)
    target = kin.fk_tcp(Q0)
    target[0, 3] += 0.004
    fusion = tmp_path / "fusion.json"
    fusion.write_text(json.dumps(dict(pose_base_object=target.tolist(), converged=True)))
    args = arguments(tcp_offset_m=None, fusion_result=str(fusion))
    with pytest.raises(ValueError, match="物体位姿不是 TCP"):
        create_plan(args)
    grasp = tmp_path / "grasp.json"
    grasp.write_text(json.dumps(np.eye(4).tolist()))
    args.object_to_tcp = str(grasp)
    plan = create_plan(args)
    np.testing.assert_allclose(plan["metadata"]["target_O_T_EE"], target)
    fusion.write_text(json.dumps(dict(pose_base_object=target.tolist(), converged=False)))
    with pytest.raises(ValueError, match="未收敛"):
        create_plan(args)


@pytest.mark.parametrize("update,reference", [
    ({"received": -1}, None),
    ({"current_errors": ["joint_reflex"]}, None),
    ({"robot_mode": 5}, None),
    ({"joint_collision": [1]*7}, None),
    ({"dq_rad_s": [float("nan")]*7}, None),
    ({}, Q0 + 0.2),
])
def test_feedback_failures_abort(update, reference):
    snapshot = state()
    snapshot.update(update)
    with pytest.raises((ValueError, RuntimeError)):
        check_feedback(snapshot, reference, now=0)


def test_manual_plan_cannot_be_played_on_real_robot():
    plan = create_plan(arguments())
    with pytest.raises(ValueError, match="实机只能"):
        verify_context(plan, "real", model_tool_transform())
    with pytest.raises(ValueError, match="F_T_EE"):
        verify_context(plan, "sim", np.eye(4))


def test_feedback_timestamp_must_advance():
    cache = StateCache.__new__(StateCache)
    import threading
    cache.lock, cache.latest, cache.last_stamp = threading.Lock(), None, None
    cache.enable_stop_trace()
    class Errors:
        __slots__ = ()
    msg = SimpleNamespace(current_errors=Errors(), header=SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda: 1)),
                          q=Q0, dq=[0]*7, robot_mode=2, joint_collision=[0]*7, cartesian_collision=[0]*6,
                          O_T_EE=np.eye(4).ravel(), F_T_EE=np.eye(4).ravel())
    cache.callback(msg)
    first = cache.snapshot()
    cache.callback(msg)
    assert cache.snapshot() is first
    assert cache.stop_trace(first['received']) == [first]
    assert not cache.stop_trace(first['received'] + .001)


def test_ros_play_wire_format_and_stale_stop(tmp_path, monkeypatch):
    """Drive the actual executor through a controller-shaped fake ROS transport."""
    import ros_bridge
    from types import ModuleType
    trajectory_module, message_module = ModuleType("trajectory_msgs"), ModuleType("trajectory_msgs.msg")
    class Point:
        pass
    message_module.JointTrajectoryPoint = Point
    monkeypatch.setitem(sys.modules, "trajectory_msgs", trajectory_module)
    monkeypatch.setitem(sys.modules, "trajectory_msgs.msg", message_module)
    clock = [0.0]
    latest = state()
    sent = []
    stopped = []
    stale = [False]

    class Reader:
        def snapshot(self):
            if not stale[0]:
                latest["received"] = clock[0]
            return dict(latest)

    class Publisher:
        def get_num_connections(self):
            return 1
        def publish(self, point):
            assert len(point.positions) == len(point.velocities) == 7
            sent.append(point)
            latest["q_rad"] = point.positions

    class FakeRos:
        def is_shutdown(self):
            return False
        def Publisher(self, topic, message_type, **kwargs):
            assert topic == "/panda_1/joint_impedance_tracking_controller_velocity/equilibrium_config"
            assert message_type is Point
            return Publisher()

    plan = build_plan([Q0, Q0 + 0.005], segment_seconds=0.5,
                      metadata=dict(F_T_EE=model_tool_transform().tolist()))
    filename = tmp_path / "plan.json"
    filename.write_text(json.dumps(plan))
    args = SimpleNamespace(trajectory=filename, arm_id="panda_1", target="sim", execute=True,
                           output=tmp_path / "normal", rate=50)
    monkeypatch.setattr(ros_bridge.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ros_bridge.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(ros_bridge, "assert_controller", lambda *args: None)
    monkeypatch.setattr(ros_bridge, "stop_after_failure", lambda *args: stopped.append(True))
    play(args, FakeRos(), Reader(), state())
    assert len(sent) > 20
    np.testing.assert_allclose(sent[-1].velocities, 0)
    assert not stopped
    clock[0] = 0
    latest.update(state())
    args.output = tmp_path / "stale"
    def advance(seconds):
        clock[0] += seconds
        if clock[0] > 0.1:
            stale[0] = True
    monkeypatch.setattr(ros_bridge.time, "sleep", advance)
    with pytest.raises(RuntimeError, match="超时"):
        play(args, FakeRos(), Reader(), state())
    assert stopped == [True]
