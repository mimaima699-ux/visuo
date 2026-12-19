#!/usr/bin/env python3
"""Python 3.8/ROS Noetic side of the Visuo integration."""
import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from trajectory import joints, sample, transform, validate_plan

CONTROLLER = "joint_impedance_tracking_controller_velocity"


def check_feedback(snapshot, reference=None, now=None, timeout=0.25, max_error=0.12):
    now = time.monotonic() if now is None else now
    if snapshot is None or now - snapshot["received"] > timeout:
        raise RuntimeError("机器人状态已超时，拒绝继续发布轨迹")
    q = joints(snapshot["q_rad"])
    dq = np.asarray(snapshot["dq_rad_s"], dtype=float)
    if dq.shape != (7,) or not np.isfinite(dq).all():
        raise RuntimeError("机器人速度反馈无效")
    if snapshot["robot_mode"] not in (1, 2):
        raise RuntimeError("机器人模式不允许执行: {}".format(snapshot["robot_mode"]))
    if snapshot["current_errors"]:
        raise RuntimeError("机器人报告错误: {}".format(snapshot["current_errors"]))
    if any(snapshot["joint_collision"]) or any(snapshot["cartesian_collision"]):
        raise RuntimeError("机器人报告碰撞，停止本次轨迹")
    if reference is not None and np.max(np.abs(q - reference)) > max_error:
        raise RuntimeError("关节跟踪误差超过 {:.3f} rad".format(max_error))
    return q


def verify_context(plan, target, tool):
    metadata = plan.get("metadata", {})
    if "F_T_EE" in metadata and not np.allclose(transform(metadata["F_T_EE"]), tool, atol=1e-5):
        raise ValueError("当前 F_T_EE 与规划时不同，请重新导出状态并规划")
    if target == "real":
        source = metadata.get("source", {})
        if source.get("type") != "robot_snapshot" or source.get("target") != "real":
            raise ValueError("实机只能执行基于 --target real 状态快照生成的轨迹")


class StateCache:
    def __init__(self, rospy, arm_id):
        from franka_msgs.msg import FrankaState

        self.lock = threading.Lock()
        self.latest = None
        self.last_stamp = None
        self._recent = None
        self.subscriber = rospy.Subscriber(
            "/{}/franka_state_controller/franka_states".format(arm_id),
            FrankaState, self.callback, queue_size=1, tcp_nodelay=True)

    def callback(self, msg):
        errors = [field for field in msg.current_errors.__slots__ if getattr(msg.current_errors, field)]
        stamp = msg.header.stamp.to_sec()
        data = {"received": time.monotonic(), "timestamp_s": time.time(),
                "ros_stamp_s": stamp, "q_rad": list(msg.q), "dq_rad_s": list(msg.dq),
                "robot_mode": int(msg.robot_mode), "current_errors": errors,
                "joint_collision": list(msg.joint_collision),
                "cartesian_collision": list(msg.cartesian_collision),
                "O_T_EE": np.asarray(msg.O_T_EE).reshape(4, 4).T.tolist(),
                "F_T_EE": np.asarray(msg.F_T_EE).reshape(4, 4).T.tolist()}
        if hasattr(msg, 'tau_J'):
            data['hold_state'] = dict(measured_torque_nm=list(msg.tau_J),
                m_ee_kg=float(msg.m_ee), m_load_kg=float(msg.m_load), m_total_kg=float(msg.m_total),
                F_x_Ctotal_m=list(msg.F_x_Ctotal))
        with self.lock:
            # Repeated timestamps must not keep an old state alive indefinitely.
            if self.last_stamp is not None and stamp <= self.last_stamp:
                return
            self.last_stamp = stamp
            self.latest = data
            if self._recent is not None:
                self._recent.append(data)

    def enable_stop_trace(self):
        """Retain only a bounded ROS history for the standalone hold diagnostic."""
        with self.lock:
            self._recent = deque(maxlen=256)

    def stop_trace(self, since):
        with self.lock:
            return [s for s in self._recent if s['received'] >= since]

    def snapshot(self):
        with self.lock:
            return self.latest

    def wait(self, rospy, timeout=15):
        deadline = time.monotonic() + timeout
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            state = self.snapshot()
            if state is not None:
                check_feedback(state)
                return state
            time.sleep(0.02)
        raise RuntimeError("15 秒内未收到有效 FrankaState")


def assert_runtime(rospy, target):
    simulated_clock = bool(rospy.get_param("/use_sim_time", False))
    if simulated_clock != (target == "sim"):
        raise RuntimeError("--target 与 /use_sim_time 不符，请检查是否连接到正确 ROS master")


def assert_controller(rospy, arm_id):
    from controller_manager_msgs.srv import ListControllers

    service = "/{}/controller_manager/list_controllers".format(arm_id)
    rospy.wait_for_service(service, timeout=10)
    response = rospy.ServiceProxy(service, ListControllers)()
    active = [c for c in response.controller if c.name == CONTROLLER and c.state == "running"]
    if not active:
        raise RuntimeError("{} 未运行".format(CONTROLLER))


def write_snapshot(args, state):
    output = dict(state)
    output.pop("received")
    output.update(schema="visuo-franka-state-v1", arm_id=args.arm_id, target=args.target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("机器人状态已写入 {}".format(args.output))


def publish_point(publisher, q, dq):
    from trajectory_msgs.msg import JointTrajectoryPoint

    message = JointTrajectoryPoint()
    message.positions = np.asarray(q, dtype=float).tolist()
    message.velocities = np.asarray(dq, dtype=float).tolist()
    publisher.publish(message)


def stop_after_failure(rospy, args, reader, publisher):
    from controller_manager_msgs.srv import SwitchController

    # A fresh, valid measured position can replace the old nonzero velocity target.
    state = reader.snapshot()
    try:
        q = check_feedback(state)
        if publisher.get_num_connections():
            publish_point(publisher, q, np.zeros(7))
    except (ValueError, RuntimeError):
        pass
    service = "/{}/controller_manager/switch_controller".format(args.arm_id)
    try:
        rospy.wait_for_service(service, timeout=2)
        result = rospy.ServiceProxy(service, SwitchController)(
            start_controllers=[], stop_controllers=[CONTROLLER], strictness=2,
            start_asap=True, timeout=2.0)
        if not result.ok:
            raise RuntimeError("controller_manager 拒绝停止控制器")
        print("已停止跟踪控制器；再次运行前需人工检查并重新启动控制器")
    except Exception as exc:
        print("无法通过 ROS 停止控制器: {}；请使用现场停止装置".format(exc))


def play(args, rospy, reader, initial):
    from trajectory_msgs.msg import JointTrajectoryPoint

    plan = json.loads(args.trajectory.read_text(encoding="utf-8"))
    times, positions = validate_plan(plan)
    if plan["arm_id"] != args.arm_id:
        raise ValueError("轨迹 arm_id 与执行目标不一致")
    verify_context(plan, args.target, transform(initial["F_T_EE"]))
    if np.max(np.abs(joints(initial["q_rad"]) - positions[0])) > 0.02:
        raise ValueError("当前关节角与规划起点相差超过 0.02 rad，请重新规划")
    if np.max(np.abs(initial["dq_rad_s"])) > 0.02:
        raise ValueError("机器人尚未静止，请停止后重试")
    assert_controller(rospy, args.arm_id)
    print("轨迹预检通过: {} 段，{:.2f} 秒，目标 {} / {}".format(
        len(times) - 1, times[-1], args.target, args.arm_id))
    if not args.execute:
        print("预检结束；--execute 才发布运动命令")
        return
    if args.output.exists():
        raise ValueError("日志目录已存在，请使用新的 --output")
    args.output.mkdir(parents=True)
    publisher = rospy.Publisher(
        "/{}/{}/equilibrium_config".format(args.arm_id, CONTROLLER),
        JointTrajectoryPoint, queue_size=1, tcp_nodelay=True)
    deadline = time.monotonic() + 10
    while not rospy.is_shutdown() and publisher.get_num_connections() == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    if publisher.get_num_connections() == 0:
        raise RuntimeError("控制命令话题没有订阅者")
    q = check_feedback(reader.snapshot(), positions[0], max_error=0.02)
    period = 1.0 / args.rate
    reference = q
    previous = time.monotonic()
    start = previous
    completed = False
    try:
        with (args.output / "command_joints.csv").open("x", newline="") as commands, \
                (args.output / "robot_state.csv").open("x", newline="") as states:
            command_writer, state_writer = csv.writer(commands), csv.writer(states)
            command_writer.writerow(["timestamp_s", "elapsed_s"] + ["q{}_rad".format(i) for i in range(1, 8)] + ["dq{}_rad_s".format(i) for i in range(1, 8)])
            state_writer.writerow(["timestamp_s", "ros_stamp_s"] + ["q{}_rad".format(i) for i in range(1, 8)] + ["O_T_EE_{}".format(i) for i in range(16)])
            while not rospy.is_shutdown():
                now = time.monotonic()
                if now - previous > 0.15:
                    raise RuntimeError("控制发布周期中断超过 150 ms")
                state = reader.snapshot()
                measured = check_feedback(state, reference)
                if publisher.get_num_connections() == 0:
                    raise RuntimeError("控制器命令连接断开")
                elapsed = now - start
                q, dq = sample(times, positions, elapsed)
                publish_point(publisher, q, dq)
                reference, previous = q, now
                command_writer.writerow([time.time(), elapsed, *q, *dq])
                state_writer.writerow([state["timestamp_s"], state["ros_stamp_s"], *measured, *np.asarray(state["O_T_EE"]).ravel()])
                if elapsed >= times[-1] + 1 and np.max(np.abs(measured - positions[-1])) <= 0.02:
                    completed = True
                    break
                if elapsed > times[-1] + 5:
                    raise RuntimeError("运动结束 5 秒后仍未收敛到目标")
                time.sleep(max(0, period - (time.monotonic() - now)))
        if not completed:
            raise RuntimeError("ROS 已关闭，本次轨迹被中断")
        publish_point(publisher, positions[-1], np.zeros(7))
        print("轨迹完成，日志: {}".format(args.output))
    finally:
        if not completed:
            stop_after_failure(rospy, args, reader, publisher)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Noetic 节点：导出状态/检查并执行 Visuo 关节轨迹")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "play"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--arm-id", default="panda_1")
        cmd.add_argument("--target", choices=["sim", "real"], required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "play":
            cmd.add_argument("--trajectory", type=Path, required=True)
            cmd.add_argument("--execute", action="store_true")
            cmd.add_argument("--rate", type=float, default=50)
    args = parser.parse_args(argv)
    if args.command == "play" and (not math.isfinite(args.rate) or not 10 <= args.rate <= 100):
        parser.error("--rate 必须在 10 到 100 Hz")
    try:
        import rospy
    except ImportError:
        parser.exit(2, "缺少 rospy；请在已 source 的 ROS Noetic 容器中运行此脚本。\n")
    try:
        rospy.init_node("visuo_franka_{}".format(args.command), anonymous=True, disable_signals=True)
        assert_runtime(rospy, args.target)
        reader = StateCache(rospy, args.arm_id)
        initial = reader.wait(rospy)
        if args.command == "snapshot":
            write_snapshot(args, initial)
        else:
            play(args, rospy, reader, initial)
    except KeyboardInterrupt:
        parser.exit(130, "运行已中断。\n")
    except Exception as exc:
        parser.exit(2, "接入失败: {}\n".format(exc))
    finally:
        rospy.signal_shutdown("visuo_franka finished")


if __name__ == "__main__":
    main()
