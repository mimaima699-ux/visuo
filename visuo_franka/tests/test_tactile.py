"""Offline fault injection only; these tests never load ROS or open hardware."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "visuo_franka"))

import gripper_probe
import tactile_capture
from tactile_core import ContactLatch, ContactProcessor, atomic_json, contact_reason, force_arrays, read_tactile
from tactile_pose import analyze, contact_points, geometry_template, load_geometry, summarize


def raw_modules():
    return {str(i): dict(resultant_force_n=[0., 0., 0.], distributed_force_n=np.zeros((135, 3)).tolist())
            for i in (13, 17)}


def packet(sequence=1, stamp=100., force=0.):
    baseline = raw_modules()
    modules = raw_modules()
    modules["13"]["distributed_force_n"][7][2] = force
    processor = ContactProcessor([baseline] * 5)
    return dict(schema="visuo-gen3-live-v1", status="ready", session_id="test", sequence=sequence,
                module_ids=[13, 17], sample_started_monotonic_s=stamp,
                sample_finished_monotonic_s=stamp, modules=modules,
                detection=processor.process(modules), stop_event=None, robot=None)


def robot(stamp=100., width=0.06):
    return dict(schema="visuo-tactile-robot-v1", arm_id="panda_1", timestamp_s=0.,
                arm_received_monotonic_s=stamp, gripper_received_monotonic_s=stamp,
                q_rad=[0, -0.55, 0, -2.1, 0, 1.55, 0.785], dq_rad_s=[0.] * 7,
                finger_positions_m=[width / 2] * 2, width_m=width,
                O_T_EE=np.eye(4).tolist(), F_T_EE=np.eye(4).tolist())


def test_real_taxel_count_saturation_and_baseline_noise():
    frame = raw_modules()
    frame["13"]["distributed_force_n"][8][2] = 0.3
    frames = [copy.deepcopy(frame) for _ in range(5)]
    frames[0]["13"]["distributed_force_n"][8][2] = 0.4
    detector = ContactProcessor(frames)
    assert not detector.process(frame)["13"]["contact"]
    frame["13"]["distributed_force_n"][8][2] = 0.5
    result = detector.process(frame)["13"]
    assert result["contact"] and result["active_taxel_indices"] == [8]
    np.testing.assert_allclose(result["positive_normal_sum_n"], 0.2)
    bad = raw_modules()["13"]
    bad["distributed_force_n"] = [[0, 0, 0]] * 400
    with pytest.raises(ValueError, match="维度"):
        force_arrays(bad)
    for field in ("distributed_force_n", "resultant_force_n"):
        bad = raw_modules()["13"]
        if field == "distributed_force_n":
            bad[field][0][2] = 25.5
        else:
            bad[field][2] = 25.5
        with pytest.raises(ValueError, match="饱和"):
            force_arrays(bad)


def test_shear_or_resultant_stops_even_without_normal_taxels():
    frame = raw_modules()
    processor = ContactProcessor([frame] * 5)
    frame["17"]["resultant_force_n"][0] = -0.2
    detection = processor.process(frame)
    assert detection["17"]["contact"]
    assert detection["17"]["active_taxel_indices"] == []
    assert contact_reason(dict(detection=detection)) == "contact_modules_17"


@pytest.mark.parametrize("change", [
    {"status": "error"}, {"sequence": 0}, {"session_id": "other"}, {"module_ids": [17, 13]},
    {"sample_started_monotonic_s": 99.4}, {"sample_finished_monotonic_s": 101.},
    {"sample_finished_monotonic_s": 99.9},
])
def test_packet_transport_refuses_invalid_data(tmp_path, change):
    path = tmp_path / "latest.json"
    value = packet()
    atomic_json(path, value)
    assert read_tactile(path, now=100., expected_session="test")["sequence"] == 1
    value.update(change)
    atomic_json(path, value)
    with pytest.raises(RuntimeError):
        read_tactile(path, now=100., expected_session="test")


def test_tactile_frame_accepts_measured_capture_and_update_gap(tmp_path):
    value = packet(stamp=100.)
    value["sample_finished_monotonic_s"] = 100.214
    atomic_json(tmp_path / "latest.json", value)
    # A 0.287 s update interval plus 0.02 s scheduling delay.
    assert read_tactile(tmp_path / "latest.json", now=100.521)["sequence"] == 1


@pytest.mark.parametrize("started,finished,now", [
    (100.,100.214,100.565),  # completed frame is stale
    (100.,100.301,100.302),  # slow acquisition cannot be made fresh by completion
    (100.,100.214,100.1),    # future completion / wrong clock
])
def test_tactile_timing_limits_preserve_evidence(tmp_path, started, finished, now):
    value = packet(stamp=started)
    value["sample_finished_monotonic_s"] = finished
    atomic_json(tmp_path / "latest.json", value)
    with pytest.raises(RuntimeError) as exc:
        read_tactile(tmp_path / "latest.json", now=now)
    assert exc.value.diagnostic["sequence"] == 1
    assert exc.value.diagnostic["sample_duration_s"] == pytest.approx(finished-started)


def test_latch_preserves_transient_contact_and_exact_robot_snapshot(tmp_path):
    latch = ContactLatch()
    latch.update(packet())
    pulse = packet(2, 100.1, force=0.3)
    pulse["robot"] = robot(100.1)
    latch.update(pulse)
    latest = latch.update(packet(3, 100.2))
    atomic_json(tmp_path / "latest.json", latest)
    got = read_tactile(tmp_path / "latest.json", now=100.2)
    assert contact_reason(got) is None
    assert got["stop_event"]["tactile"]["sequence"] == 2
    assert got["stop_event"]["tactile"]["robot"] == pulse["robot"]


@pytest.mark.parametrize('module_ids', [(13, 17), (5, 9)])
def test_capture_reads_real_protocol_and_all_135_taxels(module_ids):
    from visuo.paxini_gen3_high_speed import REG_RESULTANT_FORCE_BASE, RESULTANT_FORCE_BYTES
    class Board:
        def __init__(self):
            self.calls = []
        def read_register(self, register, length):
            self.calls.append((register, length))
            return bytes([255, 255, 2, 0, 3, 0]) if length == 6 else bytes(length)
    board = Board()
    a, b = module_ids
    started, finished, modules = tactile_capture.sample_board(board, {i: 135 for i in module_ids})
    assert finished >= started
    assert board.calls == [(REG_RESULTANT_FORCE_BASE + a * RESULTANT_FORCE_BYTES, 6), (0x1000+a*512, 405),
                           (REG_RESULTANT_FORCE_BASE + b * RESULTANT_FORCE_BYTES, 6), (0x1000+b*512, 405)]
    np.testing.assert_allclose(modules[str(a)]["resultant_force_n"], [-0.1, 0.2, 0.3])
    assert len(modules[str(b)]["distributed_force_n"]) == 135
    raw = modules[str(a)]['raw_registers']
    assert raw['resultant_payload_hex'] == 'ffff02000300'
    assert bytes.fromhex(raw['distributed_payload_hex']) == bytes(405)
    assert started <= raw['resultant_started_monotonic_s'] <= raw['resultant_finished_monotonic_s']
    assert raw['resultant_finished_monotonic_s'] <= raw['distributed_finished_monotonic_s'] <= finished


def test_capture_logs_real_samples_and_marks_disconnect(tmp_path, monkeypatch):
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *args, **kwargs):
            pass
        def read_snapshot(self):
            return dict(module_indices=[13, 17], firmware="test board", modules=[
                dict(index=i, point_count=135) for i in (13, 17)])
    monkeypatch.setattr(driver, "Gen3HighSpeedBoard", Board)
    calls = [0]
    def sample(*args):
        calls[0] += 1
        if calls[0] > 6:
            raise TimeoutError("serial disconnected")
        return 100., 100.1, raw_modules()
    monkeypatch.setattr(tactile_capture, "sample_board", sample)
    monkeypatch.setattr(tactile_capture.time, "sleep", lambda _: None)
    directory = tmp_path / "run"
    args = SimpleNamespace(output=directory, port="FAKE", baudrate=921600, baseline_frames=5,
                           interval=0., contact_on_n=0.2, robot_state=None)
    with pytest.raises(TimeoutError):
        tactile_capture.capture(args)
    assert json.loads((directory / "latest.json").read_text())["status"] == "error"
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    assert rows[1]["sequence"] == 1 and rows[1]["stop_event"] is None
    assert len(rows[1]["modules"]["13"]["distributed_force_n"]) == 135
    assert (directory / "baseline.json").exists()


def test_saturated_capture_preserves_module_and_raw_failed_sample(tmp_path, monkeypatch):
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *a, **kw):
            pass
        def read_snapshot(self):
            return dict(module_indices=[13, 17], firmware="test", modules=[
                dict(index=i, point_count=135) for i in (13, 17)])
        def read_register(self, register, length):
            return bytes([0, 0, 0, 0, 255, 0]) if length == 6 else bytes(length)
    monkeypatch.setattr(driver, "Gen3HighSpeedBoard", Board)
    directory = tmp_path / "saturated"
    args = SimpleNamespace(output=directory, port="FAKE", baudrate=921600, baseline_frames=5,
                           interval=0., contact_on_n=0.2, robot_state=None)
    with pytest.raises(tactile_capture.InvalidForceSample, match="模块 13"):
        tactile_capture.capture(args)
    failed = json.loads((directory / "invalid_sample.json").read_text())
    assert failed["module_id"] == 13
    assert failed["module"]["resultant_force_n"][2] == 25.5
    assert failed['module']['raw_registers']['resultant_payload_hex'] == '00000000ff00'
    assert json.loads((directory / "latest.json").read_text())["status"] == "error"


def test_control_publication_precedes_slow_history_write_and_preserves_sample_age(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(tactile_capture.time, 'monotonic', clock)
    value = packet(stamp=clock())
    path = tmp_path/'latest.json'
    class SlowHistory:
        def write(self, text):
            current = read_tactile(path, now=clock())
            assert current['sequence'] == value['sequence']
            assert current['sample_finished_monotonic_s'] == value['sample_finished_monotonic_s']
            clock.sleep(.4)
        def flush(self):pass
    diagnostic = tactile_capture.publish_sample(path, SlowHistory(), value)
    assert diagnostic['history_finished_monotonic_s']-diagnostic['publish_finished_monotonic_s'] == pytest.approx(.4)
    with pytest.raises(RuntimeError, match='数据年龄超限'):
        read_tactile(path, now=clock())


class Clock:
    def __init__(self):
        self.now = 100.
    def __call__(self):
        return self.now
    def sleep(self, duration):
        self.now += duration


def setup_probe(tmp_path, monkeypatch, mode="contact"):
    clock, latch, logs = Clock(), ContactLatch(), []
    args = SimpleNamespace(tactile=tmp_path / "latest.json", min_width_m=0.0588,
                           max_closure_m=0.01, step_m=0.0005, max_resultant_n=3.,
                           max_normal_sum_n=6., step_timeout_s=3., duration_s=60.)
    class Monitor:
        width = 0.06
        def snapshot(self, reference=None):
            return robot(clock(), self.width)
    monitor = Monitor()
    class Actions:
        def __init__(self):
            self.goals, self.stops = [], 0
        def close_to(self, width):
            self.goals.append(width)
            monitor.width = width
            if mode == "send_failure":
                raise RuntimeError("send failed after reaching action server")
        def done(self):
            return mode != "frozen"
        def succeeded(self):
            return mode != "action_failure"
        def report(self):
            return dict(state=3 if self.done() else 1, result_received=self.done(),
                        success=self.succeeded() if self.done() else None, error="")
        def stop(self):
            self.stops += 1
    actions = Actions()
    counter = [0]
    def read(*a, **kw):
        counter[0] += 1
        if actions.goals and mode == "stale":
            raise RuntimeError("stale tactile")
        if actions.goals and mode == "sequence_backwards":
            return packet(1, clock())
        seq = 1 if mode == "frozen" else counter[0]
        force = 0.3 if actions.goals and mode in ("contact", "pulse") else 0.
        value = latch.update(packet(seq, clock(), force=force))
        if mode == "pulse" and force:
            value = latch.update(packet(seq + 1, clock()))
            counter[0] += 1
        return value
    monkeypatch.setattr(gripper_probe, "read_tactile", read)
    return args, monitor, actions, logs, clock


@pytest.mark.parametrize("mode", ["contact", "pulse"])
def test_probe_contact_stops_once_and_never_closes_again(tmp_path, monkeypatch, mode):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, mode)
    reason = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert reason == "contact_modules_13"
    assert len(actions.goals) == actions.stops == 1
    assert logs[-1]["tactile"]["detection"]["13"]["contact"]


@pytest.mark.parametrize("mode", ["stale", "frozen", "action_failure", "send_failure", "sequence_backwards"])
def test_probe_stops_after_fault_even_if_send_failed(tmp_path, monkeypatch, mode):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, mode)
    with pytest.raises(RuntimeError):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == actions.stops == 1


def test_probe_bounded_total_closure_without_contact(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    reason = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert reason == "closure_limit_without_contact"
    assert len(actions.goals) == 3 and actions.stops == 1
    assert min(actions.goals) >= args.min_width_m
    np.testing.assert_allclose(actions.goals, [0.0595, 0.0590, 0.0588])


@pytest.mark.parametrize("mode", ["none", "contact", "pulse"])
def test_single_step_unknown_object_width_stops_after_one_goal(tmp_path, monkeypatch, mode):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, mode)
    args.single_step, args.min_width_m = True, None
    result = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == actions.stops == 1
    np.testing.assert_allclose(actions.goals, [0.0595])
    assert result == ("single_step_without_contact" if mode == "none" else "contact_modules_13")


def test_single_step_cannot_grow_to_multiple_steps_from_feedback_tolerance(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.single_step, args.min_width_m = True, None
    close = actions.close_to
    def slightly_short(width):
        close(width)
        monitor.width = width + 0.0001
    actions.close_to = slightly_short
    result = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == 1
    assert result == "single_step_without_contact"


def test_multistep_still_requires_width_limit_and_single_step_is_bounded():
    args = SimpleNamespace(single_step=False, min_width_m=None, step_m=0.0005, max_closure_m=0.01)
    with pytest.raises(ValueError, match="多步"):
        gripper_probe.probe_limits(args, 0.06)
    args.single_step = True
    np.testing.assert_allclose(gripper_probe.probe_limits(args, 0.06), 0.0595)
    args.step_m = 0.001
    with pytest.raises(ValueError, match="0.5mm"):
        gripper_probe.probe_limits(args, 0.06)


def test_state_writer_fault_aborts_motion(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    def health():
        if actions.goals:
            raise RuntimeError("state writer failed")
    with pytest.raises(RuntimeError, match="writer failed"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep, health)
    assert actions.stops == 1


def test_next_step_waits_for_new_sample_after_measured_completion(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    prior_reader = gripper_probe.read_tactile
    def delayed_sample(*a, **kw):
        value = prior_reader(*a, **kw)
        value["sample_started_monotonic_s"] = clock() - 0.1
        return value
    monkeypatch.setattr(gripper_probe, "read_tactile", delayed_sample)
    times, close = [], actions.close_to
    def timed_close(width):
        times.append(clock())
        close(width)
    actions.close_to = timed_close
    gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(times) == 3
    assert min(np.diff(times)) >= 0.1 - 1e-8


def test_initial_contact_refuses_to_issue_move(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    monkeypatch.setattr(gripper_probe, "read_tactile", lambda *a, **kw: packet(force=0.3))
    with pytest.raises(RuntimeError, match="起始时已有"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert actions.goals == []


def test_monitor_rejects_arm_motion_before_closing():
    arm = dict(received=gripper_probe.time.monotonic(), q_rad=robot()["q_rad"], dq_rad_s=[0.06] * 7,
               robot_mode=1, current_errors=[], joint_collision=[0]*7, cartesian_collision=[0]*6)
    monitor = gripper_probe.RobotMonitor.__new__(gripper_probe.RobotMonitor)
    monitor.arm = SimpleNamespace(snapshot=lambda: arm)
    monitor.motion_guard = gripper_probe.ArmMotionGuard()
    with pytest.raises(gripper_probe.ArmMotionError, match="超限"):
        monitor.snapshot()


def motion_sample(stamp, velocity=0., offset=0.):
    return dict(received=stamp, q_rad=[offset] + [0.] * 6, dq_rad_s=[velocity] + [0.] * 6)


def test_motion_guard_accepts_isolated_velocity_spike_only_when_position_stays_still():
    guard = gripper_probe.ArmMotionGuard()
    for i in range(12):
        speed = 0.02 if i == 8 else 0.001
        result = guard.check(motion_sample(100. + i * 0.025, speed, (-1)**i * 0.00001))
    assert result["stationary_window_ready"]
    assert result["window_q_range_rad"] == pytest.approx(0.00002)


def test_motion_guard_rejects_sustained_velocity_and_keeps_failed_sample():
    guard = gripper_probe.ArmMotionGuard()
    with pytest.raises(gripper_probe.ArmMotionError, match="持续运动") as exc:
        for i in range(12):
            guard.check(motion_sample(100. + i * 0.025, 0.02))
    assert exc.value.diagnostic["arm"]["dq_rad_s"][0] == 0.02
    assert exc.value.diagnostic["motion"]["window_span_s"] >= 0.15


def test_motion_guard_rejects_measured_position_change_even_with_zero_speed():
    guard = gripper_probe.ArmMotionGuard()
    guard.check(motion_sample(100.))
    with pytest.raises(gripper_probe.ArmMotionError, match="位移"):
        guard.check(motion_sample(100.025, offset=0.0003))


def test_motion_guard_rejects_accumulated_displacement_from_probe_start():
    guard = gripper_probe.ArmMotionGuard()
    with pytest.raises(gripper_probe.ArmMotionError, match="位移"):
        guard.check(motion_sample(100., offset=0.0011), reference=np.zeros(7))


def test_motion_guard_repeated_old_sample_never_qualifies_as_stationary():
    guard = gripper_probe.ArmMotionGuard()
    for _ in range(20):
        result = guard.check(motion_sample(100.))
        assert not result["stationary_window_ready"]


def test_abort_stop_acknowledgment_is_logged_on_motion_fault(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    def health():
        if actions.goals:
            arm = motion_sample(clock(), 0.06)
            raise gripper_probe.ArmMotionError("motion fault", arm, {"raw_max_abs_dq_rad_s": 0.06})
    with pytest.raises(gripper_probe.ArmMotionError):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep, health)
    event = logs[-1]
    assert event["type"] == "abort_stop" and event["success"] is True
    assert event["diagnostic"]["motion"]["raw_max_abs_dq_rad_s"] == 0.06
    assert actions.stops == 1


def test_stop_action_directly_stops_without_cancelling_move(monkeypatch):
    import types
    fake = types.ModuleType("franka_gripper.msg")
    fake.StopGoal = lambda: "stop_goal"
    monkeypatch.setitem(sys.modules, "franka_gripper.msg", fake)
    actions = gripper_probe.GripperActions.__new__(gripper_probe.GripperActions)
    calls = []
    def cancel():
        pytest.fail("cancel must not be used as hardware stop")
    actions.move = SimpleNamespace(cancel_goal=cancel)
    actions.rospy = SimpleNamespace(Duration=lambda n: n, logwarn=lambda *args: None)
    actions.stop_client = SimpleNamespace(send_goal=calls.append, wait_for_result=lambda _: True,
                                         get_result=lambda: SimpleNamespace(success=True), get_state=lambda: 3)
    actions.stop()
    assert calls == ["stop_goal"]


def test_until_contact_unknown_width_has_twenty_mm_total_budget():
    args = SimpleNamespace(single_step=False, until_contact=True, min_width_m=None,
                           step_m=0.001, max_closure_m=0.02)
    assert gripper_probe.probe_limits(args, 0.067) == pytest.approx(0.047)
    assert gripper_probe.probe_limits(args, 0.015) == 0.


def test_short_successful_steps_continue_until_contact(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.until_contact, args.min_width_m, args.max_closure_m = True, None, 0.02
    close = actions.close_to
    def short_close(width):
        close(width)
        monitor.width = width + 0.00031
    actions.close_to = short_close
    reader = gripper_probe.read_tactile
    def contact_later(*a, **kw):
        value = reader(*a, **kw)
        if len(actions.goals) >= 4:
            return packet(value["sequence"], clock(), force=0.3)
        return value
    monkeypatch.setattr(gripper_probe, "read_tactile", contact_later)
    reason = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert reason == "contact_modules_13"
    assert len(actions.goals) == 4 and actions.stops == 1
    step_logs = [v for v in logs if v["type"] == "step_result"]
    assert len(step_logs) == 3
    assert all(not v["goal_reached"] for v in step_logs)
    assert all(v["actual_step_closure_m"] == pytest.approx(0.00019) for v in step_logs)
    assert logs[-1]["evidence"]["classification"] == "unilateral_contact"
    assert logs[-1]["evidence"]["secured_grasp_verified"] is False


def test_single_short_success_reports_actual_width_without_timeout(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.single_step, args.min_width_m = True, None
    actions.close_to = lambda width: (actions.goals.append(width), setattr(monitor, "width", width+0.00031))
    reason = gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert reason == "single_step_without_contact"
    assert logs[-1]["actual_closure_m"] == pytest.approx(0.00019)
    assert clock() < 101.


def test_success_without_measured_progress_stops_without_retry(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    actions.close_to = actions.goals.append
    with pytest.raises(gripper_probe.ProbeError, match="无有效闭合进展"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == actions.stops == 1
    assert logs[-1]["diagnostic"]["actual_step_closure_m"] == 0.


def test_terminal_success_status_with_false_result_is_failure(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "action_failure")
    with pytest.raises(gripper_probe.ProbeError, match="action 失败"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert logs[-1]["diagnostic"]["action"]["state"] == 3
    assert logs[-1]["diagnostic"]["action"]["success"] is False
    assert len(actions.goals) == actions.stops == 1


@pytest.mark.parametrize("delay, expected_failure", [(0.1, False), (1., True)])
def test_terminal_status_waits_briefly_for_result(tmp_path, monkeypatch, delay, expected_failure):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.single_step, args.min_width_m = True, None
    actions.report = lambda: dict(state=3, result_received=clock() >= 100.+delay,
                                  success=True if clock() >= 100.+delay else None, error="")
    if expected_failure:
        with pytest.raises(gripper_probe.ProbeError, match="未收到动作结果"):
            gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    else:
        assert gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep) == "single_step_without_contact"
    assert len(actions.goals) == actions.stops == 1


def test_20mm_until_contact_budget_stops_even_without_signal(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.until_contact, args.min_width_m = True, None
    args.max_closure_m, args.step_m = 0.02, 0.001
    assert gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep) == "closure_limit_without_contact"
    assert len(actions.goals) == 20
    assert min(actions.goals) >= 0.04-1e-10
    assert logs[-1]["actual_closure_m"] == pytest.approx(0.02)
    assert actions.stops == 1


def test_contact_evidence_distinguishes_both_pads_from_overload():
    value = packet(force=0.3)
    value["detection"]["17"]["contact"] = True
    assert gripper_probe.contact_evidence(value, "contact_modules_13_17")["classification"] == "bilateral_contact"
    assert gripper_probe.contact_evidence(value, "force_limit_module_13")["classification"] == "overload"


def test_active_action_timeout_keeps_action_and_goal_diagnostic(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    actions.done = lambda: False
    with pytest.raises(gripper_probe.ProbeError, match="超时"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert logs[-1]["diagnostic"]["action"]["state"] == 1
    assert logs[-1]["diagnostic"]["width_goal_m"] == pytest.approx(0.0595)
    assert len(actions.goals) == actions.stops == 1


def test_short_success_cannot_produce_unlimited_actions(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    args.until_contact, args.min_width_m, args.max_closure_m = True, None, 0.02
    def tiny_progress(width):
        actions.goals.append(width)
        monitor.width -= 0.00006
    actions.close_to = tiny_progress
    with pytest.raises(gripper_probe.ProbeError, match="80 次"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == 80 and actions.stops == 1


def test_width_limit_is_checked_during_active_move(tmp_path, monkeypatch):
    args, monitor, actions, logs, clock = setup_probe(tmp_path, monkeypatch, "none")
    def overshoot(width):
        actions.goals.append(width)
        monitor.width = 0.05
    actions.close_to = overshoot
    with pytest.raises(gripper_probe.ProbeError, match="超出本轮范围"):
        gripper_probe.run_probe(args, monitor, actions, logs.append, clock, clock.sleep)
    assert len(actions.goals) == actions.stops == 1


def calibrated_geometry(tmp_path):
    urdf = tmp_path / "fingers.urdf"
    urdf.write_text('''<robot name="test">
      <link name="flange"/><link name="left"/><link name="right"/>
      <joint name="left_q" type="prismatic"><parent link="flange"/><child link="left"/>
      <origin xyz="0 0 0.1"/><axis xyz="0 1 0"/></joint>
      <joint name="right_q" type="prismatic"><parent link="flange"/><child link="right"/>
      <origin xyz="0 0 0.1"/><axis xyz="0 -1 0"/></joint></robot>''')
    config = dict(schema="visuo-gen3-geometry-v1", calibrated=True, urdf=urdf.name,
                  flange_link="flange", finger_joint_names=["left_q", "right_q"], modules={})
    for module, link in (("13", "left"), ("17", "right")):
        points = np.zeros((135, 3))
        points[7] = [0.001, 0.002, 0.003]
        sensor = np.eye(4)
        sensor[0, 3] = 0.01
        config["modules"][module] = dict(link=link, link_from_sensor=sensor.tolist(), taxel_positions_m=points.tolist())
    path = tmp_path / "calibrated.json"
    path.write_text(json.dumps(config))
    return load_geometry(path)


def test_taxel_transform_uses_flange_tool_and_measured_finger_width(tmp_path):
    geometry, kin = calibrated_geometry(tmp_path)
    value, state = packet(force=0.3), robot()
    state["O_T_EE"][0][3] = 1.
    state["F_T_EE"][2][3] = 0.02
    points = contact_points(value, state, geometry, kin)
    np.testing.assert_allclose(points, [[1.011, 0.032, 0.083]], atol=1e-12)
    state["gripper_received_monotonic_s"] = 99.
    with pytest.raises(ValueError, match="不同步"):
        contact_points(value, state, geometry, kin)


def test_unknown_geometry_never_reports_object_pose(tmp_path):
    path = tmp_path / "template.json"
    path.write_text(json.dumps(geometry_template()))
    assert Path(geometry_template()["urdf"]).is_file()
    with pytest.raises(ValueError, match="标定"):
        load_geometry(path)
    value = packet(force=0.3)
    event = dict(type="stop", reason="contact_modules_13", timestamp_s=0., tactile=value, robot=robot())
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(event) + "\n" + json.dumps(event) + "\n")
    result = analyze([events])
    assert result["status"] == "contact_detection_only"
    assert result["contact_event_count"] == 1
    assert result["visual_used"] is result["full_object_pose_available"] is False
    summary = summarize([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert "contacts_nearly_collinear" in summary["ambiguities"]
    assert summary["full_object_pose_available"] is False
