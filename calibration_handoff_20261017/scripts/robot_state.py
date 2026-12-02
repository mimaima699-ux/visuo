#!/usr/bin/env python3
"""Shared Franka state conversion and CSV layout."""
import threading
import time

import numpy as np
import rospy
from franka_msgs.msg import FrankaState
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_matrix


HEADER = ["timestamp_s", "ros_stamp_s", "elapsed_s", "x_m", "y_m", "z_m",
          "qx", "qy", "qz", "qw"] + [f"q{i}_rad" for i in range(1, 8)]


class StateReader:
    def __init__(self, arm_id):
        self.arm_id = arm_id
        self.lock = threading.Lock()
        self.latest = None
        self.sub = rospy.Subscriber(
            f"/{arm_id}/franka_state_controller/franka_states",
            FrankaState, self._callback, queue_size=1)

    def _callback(self, msg):
        with self.lock:
            self.latest = (time.time(), msg)

    def snapshot(self):
        with self.lock:
            return self.latest

    def wait(self, timeout=15.0):
        end = time.monotonic() + timeout
        while not rospy.is_shutdown() and time.monotonic() < end:
            result = self.snapshot()
            if result is not None:
                return result
            time.sleep(0.02)
        raise RuntimeError(f"未收到 /{self.arm_id}/franka_state_controller/franka_states")


def state_row(snapshot, start_wall):
    wall, msg = snapshot
    matrix = np.asarray(msg.O_T_EE, dtype=float).reshape(4, 4).T
    quat = quaternion_from_matrix(matrix)
    stamp = msg.header.stamp.to_sec() if msg.header.stamp else rospy.get_time()
    row = [wall, stamp, wall - start_wall, *matrix[:3, 3].tolist(),
           *quat.tolist(), *list(msg.q)]
    pose = PoseStamped()
    pose.header.frame_id = ""
    pose.header.stamp = rospy.Time.now()
    pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = matrix[:3, 3]
    pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = quat
    return row, pose
