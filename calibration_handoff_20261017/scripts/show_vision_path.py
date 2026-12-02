#!/usr/bin/env python3
"""Overlay a calibrated visual position track in RViz."""
import argparse
import csv
import json

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision", required=True)
    parser.add_argument("--calibration", required=True, help="compare_tracks.py 生成的 JSON")
    parser.add_argument("--arm-id", default="panda_1")
    args = parser.parse_args()
    with open(args.calibration, encoding="utf-8") as stream:
        result = json.load(stream)
    r = np.asarray(result["R_cam_to_base"], dtype=float)
    t = np.asarray(result["t_cam_to_base_m"], dtype=float)
    if r.shape != (3, 3) or t.shape != (3,):
        raise ValueError("标定结果维度错误")
    rospy.init_node("calibration_vision_path", anonymous=True)
    publisher = rospy.Publisher(f"/{args.arm_id}/vision_ee_path", Path, queue_size=1, latch=True)
    path = Path()
    path.header.frame_id = f"{args.arm_id}_link0"
    path.header.stamp = rospy.Time.now()
    with open(args.vision, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            camera = np.asarray([float(row[k]) for k in ("x_m", "y_m", "z_m")])
            base = r @ camera + t
            pose = PoseStamped()
            pose.header.frame_id = path.header.frame_id
            pose.header.stamp = path.header.stamp
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = base
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
    if not path.poses:
        raise ValueError("视觉轨迹为空")
    while not rospy.is_shutdown():
        publisher.publish(path)
        rospy.sleep(1.0)


if __name__ == "__main__":
    main()
