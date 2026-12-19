#!/usr/bin/env python3
"""Noetic gripper-only probe: bounded closing steps, stop on either tactile pad."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

from ros_bridge import StateCache, assert_runtime, check_feedback
from tactile_core import atomic_json, contact_reason, read_tactile


class ArmMotionError(RuntimeError):
    def __init__(self, message, arm, metrics):
        super().__init__(message)
        self.diagnostic = dict(arm=arm, motion=metrics)


class GripperFeedbackError(RuntimeError):
    def __init__(self, fingers, now):
        self.diagnostic = dict(gripper_received_monotonic_s=None if fingers is None else fingers['received'],
                               checked_monotonic_s=now,
                               gripper_age_s=None if fingers is None else now-fingers['received'],
                               max_age_s=.25)
        super().__init__('夹爪开口反馈过期: '+json.dumps(self.diagnostic))


class ArmMotionGuard:
    """Combine measured displacement and sustained velocity; retain a hard speed stop."""
    WINDOW_S = 0.2
    MIN_SPAN_S = 0.15
    MAX_WINDOW_DISPLACEMENT_RAD = 0.0002
    MAX_REFERENCE_DISPLACEMENT_RAD = 0.001
    SUSTAINED_SPEED_RAD_S = 0.01
    HARD_SPEED_RAD_S = 0.05

    def __init__(self):
        self.lock = threading.Lock()
        self.history = deque()

    def check(self, arm, reference=None):
        stamp = arm["received"]
        q, dq = np.asarray(arm["q_rad"], dtype=float), np.asarray(arm["dq_rad_s"], dtype=float)
        with self.lock:
            if not self.history or stamp > self.history[-1][0]:
                self.history.append((stamp, q.copy(), dq.copy()))
            while len(self.history) > 1 and self.history[1][0] <= stamp - self.WINDOW_S:
                self.history.popleft()
            span = self.history[-1][0] - self.history[0][0]
            spread = float(np.ptp(np.stack([r[1] for r in self.history]), axis=0).max())
            median_speed = float(np.abs(np.median(np.stack([r[2] for r in self.history]), axis=0)).max())
        peak = float(np.abs(dq).max())
        reference_error = 0. if reference is None else float(np.abs(q - reference).max())
        metrics = dict(raw_max_abs_dq_rad_s=peak, window_median_max_abs_dq_rad_s=median_speed,
                       window_span_s=span, window_q_range_rad=spread,
                       reference_error_rad=reference_error)
        if peak > self.HARD_SPEED_RAD_S or spread > self.MAX_WINDOW_DISPLACEMENT_RAD or reference_error > self.MAX_REFERENCE_DISPLACEMENT_RAD:
            raise ArmMotionError("机械臂位移或速度超限，停止夹爪探测: " + json.dumps(metrics), arm, metrics)
        if span >= self.MIN_SPAN_S and median_speed > self.SUSTAINED_SPEED_RAD_S:
            raise ArmMotionError("机械臂持续运动，停止夹爪探测: " + json.dumps(metrics), arm, metrics)
        metrics["stationary_window_ready"] = span >= self.MIN_SPAN_S
        return metrics


class RobotMonitor:
    def __init__(self, rospy, arm_id):
        from sensor_msgs.msg import JointState

        self.rospy, self.arm_id = rospy, arm_id
        self.arm = StateCache(rospy, arm_id)
        self.motion_guard = ArmMotionGuard()
        self.lock, self.fingers = threading.Lock(), None
        self.sub = rospy.Subscriber("/{}/franka_gripper/joint_states".format(arm_id), JointState,
                                    self.callback, queue_size=1, tcp_nodelay=True)

    def callback(self, msg):
        names = ["{}_finger_joint{}".format(self.arm_id, i) for i in (1, 2)]
        if len(msg.position) != len(msg.name) or any(n not in msg.name for n in names):
            return
        position = [float(msg.position[msg.name.index(n)]) for n in names]
        if not np.isfinite(position).all() or any(p < 0 or p > 0.041 for p in position):
            return
        stamp = msg.header.stamp.to_sec()
        # A repeated or delayed source sample must not refresh the safety clock.
        if not math.isfinite(stamp) or stamp <= 0 or not -.05 <= self.rospy.Time.now().to_sec()-stamp <= .25:
            return
        with self.lock:
            if self.fingers is not None and stamp <= self.fingers.get('source_stamp_s', -1.):
                return
            self.fingers = dict(received=time.monotonic(), positions=position, source_stamp_s=stamp)

    def snapshot(self, reference=None, allow_guiding=False):
        arm = self.arm.snapshot()
        checked = arm
        if allow_guiding and arm is not None and arm["robot_mode"] == 3:
            checked = dict(arm, robot_mode=1)
        check_feedback(checked, reference, max_error=0.02)
        motion = None if allow_guiding else self.motion_guard.check(arm, reference)
        if motion is not None and not motion["stationary_window_ready"]:
            raise RuntimeError("正在等待至少 0.15 秒连续静止状态")
        with self.lock:
            fingers = self.fingers
        now = time.monotonic()
        if fingers is None or not 0 <= now-fingers["received"] <= .25:
            raise GripperFeedbackError(fingers, now)
        result = dict(schema="visuo-tactile-robot-v1", arm_id=self.arm_id, timestamp_s=time.time(),
                    arm_received_monotonic_s=arm["received"], gripper_received_monotonic_s=fingers["received"],
                    q_rad=arm["q_rad"], dq_rad_s=arm["dq_rad_s"],
                    motion_check=motion, robot_mode=arm['robot_mode'],
                    finger_positions_m=fingers["positions"], width_m=sum(fingers["positions"]),
                    O_T_EE=arm["O_T_EE"], F_T_EE=arm["F_T_EE"])
        if 'hold_state' in arm:
            result['hold_state'] = arm['hold_state']
        return result

    def wait(self, allow_guiding=False):
        end = time.monotonic() + 15
        last_error = None
        while not self.rospy.is_shutdown() and time.monotonic() < end:
            try:
                return self.snapshot(allow_guiding=allow_guiding)
            except RuntimeError as exc:
                last_error = exc
                time.sleep(0.02)
        with self.lock:
            fingers = self.fingers
        arm = self.arm.snapshot()
        now = time.monotonic()
        def age(value):
            return '未收到' if value is None else '距今{:.3f}秒'.format(now-value['received'])
        raise RuntimeError('未取得有效机器人状态：机械臂{}，夹爪{}；最后原因：{}'.format(
            age(arm), age(fingers), last_error or 'ROS已关闭')) from last_error


class GripperActions:
    def __init__(self, rospy, arm_id, speed):
        import actionlib
        from franka_gripper.msg import MoveAction, StopAction

        self.rospy, self.speed = rospy, speed
        prefix = "/{}/franka_gripper".format(arm_id)
        self.move = actionlib.SimpleActionClient(prefix + "/move", MoveAction)
        self.stop_client = actionlib.SimpleActionClient(prefix + "/stop", StopAction)
        if not self.move.wait_for_server(rospy.Duration(5)) or not self.stop_client.wait_for_server(rospy.Duration(5)):
            raise RuntimeError("夹爪 move/stop action 不可用")

    def close_to(self, width):
        from franka_gripper.msg import MoveGoal

        goal = MoveGoal()
        goal.width, goal.speed = width, self.speed
        self.move.send_goal(goal)

    def done(self):
        # actionlib terminal states; get_result may arrive after status changes.
        return self.move.get_state() in (2, 3, 4, 5, 8, 9)

    def succeeded(self):
        result = self.move.get_result()
        return self.move.get_state() == 3 and result is not None and bool(result.success)

    def report(self):
        result = self.move.get_result()
        return dict(state=int(self.move.get_state()), result_received=result is not None,
                    success=None if result is None else bool(result.success),
                    error=None if result is None else str(getattr(result, "error", "")))

    def stop(self):
        from franka_gripper.msg import StopGoal

        # This server has no move preempt callback. Stop hardware directly; cancelling
        # an already completed move can also cause DONE -> PREEMPTING client errors.
        self.stop_client.send_goal(StopGoal())
        if not self.stop_client.wait_for_result(self.rospy.Duration(2)):
            raise RuntimeError("夹爪 stop action 超时，请使用现场停止装置")
        result = self.stop_client.get_result()
        if self.stop_client.get_state() != 3 or result is None or not result.success:
            raise RuntimeError("夹爪 stop action 未确认成功，请使用现场停止装置")


def probe_limits(args, initial_width):
    if not math.isfinite(initial_width) or not 0 <= initial_width <= 0.082:
        raise ValueError("夹爪初始开口无效")
    single = bool(getattr(args, "single_step", False))
    until_contact = bool(getattr(args, "until_contact", False))
    if single and until_contact:
        raise ValueError("单步与连续接触探测不能同时使用")
    if single and args.step_m > 0.0005:
        raise ValueError("单步试探总开口最多减小 0.5mm")
    minimum = args.min_width_m
    if minimum is None:
        if not single and not until_contact:
            raise ValueError("多步探测需最小总开口或 --until-contact 累计行程边界")
        minimum = 0.
    if not math.isfinite(minimum) or not 0 <= minimum < 0.08:
        raise ValueError("最小总开口范围 [0,0.08)m")
    closure = min(args.max_closure_m, args.step_m) if single else args.max_closure_m
    lower = max(minimum, initial_width - closure)
    if lower >= initial_width - 1e-5:
        raise ValueError("夹爪已达到本次允许的最小开口")
    return lower


class ProbeError(RuntimeError):
    def __init__(self, message, **diagnostic):
        super().__init__(message)
        self.diagnostic = diagnostic


def contact_evidence(packet, reason):
    modules = [key for key, item in packet["detection"].items() if item["contact"]]
    kind = ("overload" if not reason.startswith("contact_modules_") else
            "bilateral_contact" if len(modules) == 2 else "unilateral_contact")
    return dict(classification=kind, contact_modules=modules, secured_grasp_verified=False)


def run_probe(args, monitor, actions, log_fn, clock=time.monotonic, sleep=time.sleep, health=None):
    initial = monitor.snapshot()
    reference = np.asarray(initial["q_rad"])
    first = read_tactile(args.tactile, now=clock())
    session = first["session_id"]
    last_sequence, advanced_at = first["sequence"], clock()
    initial_width = initial["width_m"]
    lower = probe_limits(args, initial_width)
    single = bool(getattr(args, "single_step", False))
    if contact_reason(first, args.max_resultant_n, args.max_normal_sum_n):
        raise RuntimeError("起始时已有触觉接触或过载；请松开并检查空载零点")
    start = clock()
    moved = False
    normal_stop = False
    last_width = initial_width
    state, packet = initial, first

    def observe():
        nonlocal last_sequence, advanced_at
        if health is not None:
            health()
        state = monitor.snapshot(reference)
        packet = read_tactile(args.tactile, now=clock(), expected_session=session)
        if packet["sequence"] < last_sequence:
            raise RuntimeError("触觉采样序号倒退")
        if packet["sequence"] > last_sequence:
            last_sequence, advanced_at = packet["sequence"], clock()
        if clock() - advanced_at > 0.5:
            raise RuntimeError("触觉采样序号停止更新")
        if clock() - start > args.duration_s:
            raise RuntimeError("本次探测超时")
        if state["width_m"] < lower - 0.00015 or state["width_m"] > initial_width + 0.00015:
            raise ProbeError("夹爪开口超出本轮范围，可能有其他控制程序干预", robot=state)
        event = packet["stop_event"]
        if event is not None and event["tactile"]["sequence"] > first["sequence"]:
            return state, event["tactile"], event["reason"]
        return state, packet, contact_reason(packet, args.max_resultant_n, args.max_normal_sum_n)

    def stop_contact(state, packet, reason):
        nonlocal normal_stop
        actions.stop()
        normal_stop = True
        log_fn(dict(type="stop", reason=reason, timestamp_s=time.time(), robot=state, tactile=packet,
                    stop_confirmed=True, evidence=contact_evidence(packet, reason),
                    action=actions.report(), actual_closure_m=initial_width-state["width_m"]))
        return reason

    try:
        steps = 0
        while last_width > lower + 0.00015:
            state, packet, reason = observe()
            if reason:
                return stop_contact(state, packet, reason)
            if steps >= 80:
                raise ProbeError("已达到本轮最多 80 次动作，不继续闭合", action=actions.report())
            target = max(lower, state["width_m"] - args.step_m)
            if target >= last_width - 1e-5:
                raise RuntimeError("夹爪未产生预期闭合，停止继续下发")
            log_fn(dict(type="close_step", timestamp_s=time.time(), width_goal_m=target,
                        robot=state, tactile=packet))
            moved = True
            steps += 1
            before_width = state["width_m"]
            actions.close_to(target)
            step_start = clock()
            settled_at = None
            terminal_at = None
            settled_width = None
            while True:
                state, packet, reason = observe()
                if reason:
                    return stop_contact(state, packet, reason)
                if clock() - step_start > args.step_timeout_s or clock() - start > args.duration_s:
                    raise ProbeError("夹爪动作或本次探测超时", action=actions.report(),
                                     robot=state, width_goal_m=target)
                if actions.done():
                    if terminal_at is None:
                        terminal_at = clock()
                    report = actions.report()
                    if not report["result_received"]:
                        if clock() - terminal_at > 0.5:
                            raise ProbeError("夹爪终态未收到动作结果", action=report, robot=state)
                    elif not actions.succeeded():
                        raise ProbeError("夹爪 action 失败；即使没有触觉也不继续闭合",
                                         action=report, robot=state, width_goal_m=target)
                    else:
                        # A successful action may stop short. Measure actual progress
                        # instead of waiting indefinitely for the requested width.
                        if settled_width is None or abs(state["width_m"]-settled_width) > 0.00002:
                            settled_width, settled_at = state["width_m"], clock()
                        if (clock() - settled_at >= 0.15 and
                                packet["sample_started_monotonic_s"] >= settled_at + 0.15):
                            progress = before_width-state["width_m"]
                            log_fn(dict(type="step_result", timestamp_s=time.time(), action=report,
                                        width_goal_m=target, width_actual_m=state["width_m"],
                                        actual_step_closure_m=progress,
                                        goal_reached=abs(state["width_m"]-target) <= 0.00015,
                                        robot=state, tactile=packet))
                            if progress < 0.00005:
                                raise ProbeError("夹爪无有效闭合进展（小于 0.05mm），停止继续下发",
                                                 action=report, robot=state, actual_step_closure_m=progress)
                            break
                sleep(0.01)
            last_width = state["width_m"]
            if single:
                break
        actions.stop()
        normal_stop = True
        reason = "single_step_without_contact" if single else "closure_limit_without_contact"
        log_fn(dict(type="stop", reason=reason, timestamp_s=time.time(),
                    robot=state, tactile=packet, stop_confirmed=True,
                    action=actions.report(), actual_closure_m=initial_width-state["width_m"],
                    closure_limit_m=initial_width-lower, remaining_to_limit_m=state["width_m"]-lower))
        return reason
    finally:
        if moved and not normal_stop:
            failure = sys.exc_info()[1]
            try:
                actions.stop()
            except BaseException as stop_error:
                log_fn(dict(type="abort_stop", success=False, timestamp_s=time.time(),
                            error=str(stop_error), original_error=str(failure),
                            diagnostic=getattr(failure, "diagnostic", None)))
                raise
            log_fn(dict(type="abort_stop", success=True, timestamp_s=time.time(),
                        original_error=str(failure), diagnostic=getattr(failure, "diagnostic", None)))


def main():
    parser = argparse.ArgumentParser(description="手动定位后，真实触觉引导夹爪小步闭合；不发送机械臂关节命令")
    parser.add_argument("--arm-id", default="panda_1")
    parser.add_argument("--target", choices=["real", "sim"], required=True)
    parser.add_argument("--tactile", type=Path, required=True)
    parser.add_argument("--robot-state", type=Path, required=True, help="输出给宿主机采集器的 robot_latest.json")
    parser.add_argument("--output", type=Path, required=True, help="本次探测事件 JSONL；拒绝覆盖")
    parser.add_argument("--observe", action="store_true", help="只导出机械臂和夹爪状态，持续等待手动定位")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--single-step", action="store_true", help="未知物体宽度时只试探一步，最多闭合 0.5mm，不自动重复")
    parser.add_argument("--until-contact", action="store_true", help="连续小步直到接触；累计行程由 --max-closure-m 限制")
    parser.add_argument("--min-width-m", type=float, help="可选最小总开口；--until-contact 可按实测起点和累计行程限制")
    parser.add_argument("--step-m", type=float, default=0.0005)
    parser.add_argument("--speed-m-s", type=float, default=0.001)
    parser.add_argument("--max-closure-m", type=float, default=0.01)
    # Keep the stop policy identical to the capture-side pulse latch.
    parser.set_defaults(max_resultant_n=3., max_normal_sum_n=6.)
    parser.add_argument("--step-timeout-s", type=float, default=3)
    parser.add_argument("--duration-s", type=float, default=60)
    args = parser.parse_args()
    values = (args.step_m, args.speed_m_s, args.max_closure_m, args.max_resultant_n,
              args.max_normal_sum_n, args.step_timeout_s, args.duration_s)
    if any(not math.isfinite(v) or v <= 0 for v in values):
        parser.error("运动和阈值参数必须为正有限数")
    if args.step_m > 0.001 or args.speed_m_s > 0.002 or args.max_closure_m > 0.02:
        parser.error("首轮联调限制：每步≤1mm、速度≤2mm/s、总闭合≤20mm")
    if not args.observe:
        if args.single_step and args.until_contact:
            parser.error("--single-step 与 --until-contact 不能同时使用")
        if args.min_width_m is None and not args.single_step and not args.until_contact:
            parser.error("指定 --until-contact、--min-width-m 或 --single-step")
        if args.min_width_m is not None and (not math.isfinite(args.min_width_m) or not 0 <= args.min_width_m < 0.08):
            parser.error("--min-width-m 范围 [0,0.08)m")
        if args.single_step and args.step_m > 0.0005:
            parser.error("单步试探 --step-m 不得超过 0.0005m")
    if args.observe and args.execute:
        parser.error("--observe 和 --execute 不能同时使用")
    try:
        import rospy
    except ImportError:
        parser.exit(2, "请在 ROS Noetic 容器中 source 环境后运行。\n")
    stop_thread, thread = threading.Event(), None
    writer_failure = []
    try:
        rospy.init_node("visuo_tactile_gripper_probe", anonymous=True, disable_signals=True)
        def terminate(signum, frame):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, terminate)
        assert_runtime(rospy, args.target)
        monitor = RobotMonitor(rospy, args.arm_id)
        monitor.wait(allow_guiding=args.observe)
        def export_state():
            while not stop_thread.is_set() and not rospy.is_shutdown():
                try:
                    atomic_json(args.robot_state, monitor.snapshot(allow_guiding=args.observe))
                except Exception as exc:
                    writer_failure.append(exc)
                    return
                stop_thread.wait(0.02)
        thread = threading.Thread(target=export_state, daemon=True)
        thread.start()
        def health():
            if rospy.is_shutdown():
                raise RuntimeError("ROS 已关闭")
            if writer_failure:
                raise writer_failure[-1]
        if args.observe:
            print("只读状态导出中，可手动定位机械臂；开始夹紧前需停止此观察进程。", flush=True)
            while not rospy.is_shutdown():
                health()
                time.sleep(0.1)
            return
        packet = read_tactile(args.tactile)
        health()
        preflight = monitor.snapshot()
        lower = probe_limits(args, preflight["width_m"])
        print("预检：开口 {:.2f}mm，本轮最低 {:.2f}mm，触觉序号 {}。".format(
            preflight["width_m"] * 1000, lower * 1000, packet["sequence"]), flush=True)
        if contact_reason(packet, args.max_resultant_n, args.max_normal_sum_n):
            raise RuntimeError("当前已有接触或超限，请先松开并核对零点")
        if not args.execute:
            print("预检结束；--execute 才发送夹爪命令。机械臂不会自动移动。")
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            def log(value):
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if value["type"] == "close_step":
                    print("闭合指令：{:.3f} → {:.3f} mm；监测触觉中。".format(
                        value["robot"]["width_m"]*1000, value["width_goal_m"]*1000), flush=True)
                elif value["type"] == "step_result":
                    print("动作结果：success={}，实测 {:.3f} mm，本步实际闭合 {:.3f} mm。".format(
                        value["action"]["success"], value["width_actual_m"]*1000,
                        value["actual_step_closure_m"]*1000), flush=True)
                elif value["type"] == "abort_stop":
                    print("异常中止：{}；独立停止确认={}。".format(
                        value["original_error"], value["success"]), flush=True)
            log(dict(type="metadata", arm_id=args.arm_id, target=args.target, tactile_session=packet["session_id"],
                     min_width_m=args.min_width_m, single_step=args.single_step, until_contact=args.until_contact,
                     max_closure_m=args.max_closure_m, duration_s=args.duration_s,
                     preflight_min_width_m=lower, step_m=args.step_m, speed_m_s=args.speed_m_s))
            actions = GripperActions(rospy, args.arm_id, args.speed_m_s)
            try:
                result = run_probe(args, monitor, actions, log, health=health)
                print("本次探测停止: {}。数据: {}".format(result, args.output))
            except BaseException as exc:
                log(dict(type="error", timestamp_s=time.time(), error=str(exc),
                         diagnostic=getattr(exc, "diagnostic", None)))
                raise
    except KeyboardInterrupt:
        print("操作已中断。")
    except Exception as exc:
        parser.exit(2, "夹爪探测失败: {}\n".format(exc))
    finally:
        stop_thread.set()
        if thread is not None:
            thread.join(timeout=1)
        rospy.signal_shutdown("tactile probe finished")


if __name__ == "__main__":
    main()
