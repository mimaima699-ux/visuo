#!/usr/bin/env python3
"""Continuously record Franka O_T_EE and joint positions for vision alignment."""
import argparse
import csv
import os
import time

import rospy

from robot_state import HEADER, StateReader, state_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-id", default="panda_1")
    parser.add_argument("--output", default="/workspace/calibration_handoff/results/robot_ee.csv")
    parser.add_argument("--rate", type=float, default=30.0)
    args = parser.parse_args()
    if args.rate <= 0 or args.rate > 200:
        parser.error("--rate 须在 0 到 200 Hz")
    rospy.init_node("calibration_pose_recorder", anonymous=True)
    reader = StateReader(args.arm_id)
    reader.wait()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    start = time.time()
    last_wall = None
    with open(args.output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        try:
            while not rospy.is_shutdown():
                snapshot = reader.snapshot()
                if snapshot is not None and snapshot[0] != last_wall:
                    row, _ = state_row(snapshot, start)
                    writer.writerow(row)
                    stream.flush()
                    last_wall = snapshot[0]
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            pass
    print(args.output)


if __name__ == "__main__":
    main()
