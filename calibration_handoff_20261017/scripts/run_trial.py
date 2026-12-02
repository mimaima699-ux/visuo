#!/usr/bin/env python3
"""Interpolate a relative joint path and command the project's tracking controller."""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import rospy
from nav_msgs.msg import Path
from trajectory_msgs.msg import JointTrajectoryPoint

from robot_state import HEADER, StateReader, state_row


# Conservative software bounds inside the Panda URDF joint limits (radians).
LOW = np.array([-2.85, -1.65, -2.85, -3.00, -2.85, -0.01, -2.85])
HIGH = np.array([2.85, 1.65, 2.85, -0.15, 2.85, 3.65, 2.85])


def load_waypoints(filename):
    with open(filename, encoding="utf-8") as stream:
        entries = json.load(stream)["waypoints"]
    times = np.asarray([entry["time_s"] for entry in entries], dtype=float)
    offsets = np.asarray([entry["offsets_rad"] for entry in entries], dtype=float)
    if len(times) < 2 or offsets.shape != (len(times), 7):
        raise ValueError("轨迹至少需要两个点，且每点有 7 个 offsets_rad")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(offsets)):
        raise ValueError("轨迹包含非有限数值")
    if times[0] != 0 or np.any(np.diff(times) <= 0) or np.any(offsets[0] != 0):
        raise ValueError("时间须从 0 严格递增；第一个 offsets_rad 须为全零")
    return times, offsets


def sample(times, offsets, t):
    if t >= times[-1]:
        return offsets[-1], np.zeros(7)
    i = max(0, min(np.searchsorted(times, t, side="right") - 1, len(times) - 2))
    duration = times[i + 1] - times[i]
    u = np.clip((t - times[i]) / duration, 0, 1)
    blend = 10*u**3 - 15*u**4 + 6*u**5
    blend_dot = (30*u**2 - 60*u**3 + 30*u**4) / duration
    delta = offsets[i + 1] - offsets[i]
    return offsets[i] + blend * delta, blend_dot * delta


def validate(times, offsets, q0, rate):
    dt = 1.0 / rate
    previous_velocity = None
    for t in np.arange(0, times[-1] + dt / 2, dt):
        offset, velocity = sample(times, offsets, t)
        q = q0 + offset
        if np.any(q < LOW) or np.any(q > HIGH):
            raise ValueError(f"t={t:.3f}s 超出关节软件边界: {q}")
        if np.any(np.abs(velocity) > 0.12):
            raise ValueError(f"t={t:.3f}s 超出例程速度上限 0.12 rad/s")
        if previous_velocity is not None and np.any(np.abs((velocity - previous_velocity) / dt) > 0.3):
            raise ValueError(f"t={t:.3f}s 超出例程加速度上限 0.3 rad/s²")
        previous_velocity = velocity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-id", default="panda_1")
    parser.add_argument("--trajectory", default="/workspace/calibration_handoff/config/sample_trajectory.json")
    parser.add_argument("--output", default="/workspace/calibration_handoff/results/trial")
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--execute", action="store_true", help="实际向控制器发布命令；请先在仿真中检查")
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate < 10 or args.rate > 100:
        parser.error("--rate 须在 10 到 100 Hz")
    times, offsets = load_waypoints(args.trajectory)
    rospy.init_node("calibration_trajectory_trial", anonymous=True)
    reader = StateReader(args.arm_id)
    _, initial = reader.wait()
    q0 = np.asarray(initial.q, dtype=float)
    validate(times, offsets, q0, args.rate)
    print(f"起点 q={q0.tolist()}，时长 {times[-1]}s，轨迹预检查通过")
    if not args.execute:
        print("预检查结束。需要运动时增加 --execute。")
        return
    publisher = rospy.Publisher(
        f"/{args.arm_id}/joint_impedance_tracking_controller_velocity/equilibrium_config",
        JointTrajectoryPoint, queue_size=10)
    path_publisher = rospy.Publisher(f"/{args.arm_id}/actual_ee_path", Path, queue_size=1, latch=True)
    deadline = time.monotonic() + 10
    while publisher.get_num_connections() == 0 and time.monotonic() < deadline and not rospy.is_shutdown():
        time.sleep(0.05)
    if publisher.get_num_connections() == 0:
        raise RuntimeError("控制器命令话题没有订阅者")
    os.makedirs(args.output, exist_ok=True)
    actual_path = os.path.join(args.output, "robot_ee.csv")
    command_path = os.path.join(args.output, "command_joints.csv")
    path = Path()
    path.header.frame_id = f"{args.arm_id}_link0"
    last_wall = None
    start = time.monotonic()
    start_wall = time.time()
    command_header = ["timestamp_s", "elapsed_s"] + [f"q{i}_rad" for i in range(1, 8)] + [f"dq{i}_rad_s" for i in range(1, 8)]
    try:
        with open(actual_path, "w", newline="") as actual_file, open(command_path, "w", newline="") as command_file:
            actual_writer = csv.writer(actual_file)
            command_writer = csv.writer(command_file)
            actual_writer.writerow(HEADER)
            command_writer.writerow(command_header)
            while not rospy.is_shutdown():
                elapsed = time.monotonic() - start
                if elapsed > times[-1] + 2.0:
                    break
                offset, velocity = sample(times, offsets, elapsed)
                if elapsed > times[-1]:
                    velocity = np.zeros(7)
                point = JointTrajectoryPoint()
                point.positions = (q0 + offset).tolist()
                point.velocities = velocity.tolist()
                publisher.publish(point)
                command_writer.writerow([time.time(), elapsed, *point.positions, *point.velocities])
                snapshot = reader.snapshot()
                if snapshot is not None and snapshot[0] != last_wall:
                    row, pose = state_row(snapshot, start_wall)
                    actual_writer.writerow(row)
                    pose.header.frame_id = path.header.frame_id
                    path.poses.append(pose)
                    path.header.stamp = rospy.Time.now()
                    path_publisher.publish(path)
                    last_wall = snapshot[0]
                time.sleep(1.0 / args.rate)
    finally:
        snapshot = reader.snapshot()
        if snapshot is not None:
            hold = JointTrajectoryPoint()
            hold.positions = list(snapshot[1].q)
            hold.velocities = [0.0] * 7
            publisher.publish(hold)
    print(f"完成，实际末端轨迹: {actual_path}；关节命令: {command_path}")


if __name__ == "__main__":
    main()
