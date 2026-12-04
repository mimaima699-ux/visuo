#!/usr/bin/env python3
"""Read-only ROS subscriber; JSON lines on stdout for the host camera process."""
import argparse
import json
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm-id', default='panda_2')
    parser.add_argument('--topic')
    args = parser.parse_args()
    import rospy
    from franka_msgs.msg import FrankaState
    rospy.init_node('vision_calibration_state_reader', anonymous=True, disable_signals=True)
    if rospy.get_param('/use_sim_time', False):
        raise RuntimeError('实机标定不接受 /use_sim_time=true')

    def callback(msg):
        try:
            data = dict(ros_stamp_ns=msg.header.stamp.to_nsec(),
                        source_receive_unix_ns=time.time_ns(),
                        O_T_EE=list(msg.O_T_EE), F_T_EE=list(msg.F_T_EE),
                        q_rad=list(msg.q), dq_rad_s=list(msg.dq),
                        robot_mode=int(msg.robot_mode), frame_id=msg.header.frame_id,
                        current_errors=[k for k in msg.current_errors.__slots__
                                        if getattr(msg.current_errors, k)])
            print(json.dumps(data, allow_nan=False), flush=True)
        except BrokenPipeError:
            rospy.signal_shutdown('camera process closed state pipe')
        except ValueError as exc:
            print(str(exc), file=sys.stderr)

    topic = args.topic or '/{}/franka_state_controller/franka_states'.format(args.arm_id)
    subscriber = rospy.Subscriber(topic, FrankaState, callback, queue_size=100, tcp_nodelay=True)
    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    finally:
        subscriber.unregister()


if __name__ == '__main__':
    main()
