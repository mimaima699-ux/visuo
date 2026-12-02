#!/usr/bin/env python3
"""Record user-guided translations. Subscriptions only: no robot command clients."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from gripper_probe import RobotMonitor
from ros_bridge import assert_runtime
from trajectory import transform


def rotation_angle(a, b):
    relative = a[:3, :3].T @ b[:3, :3]
    return math.acos(float(np.clip((np.trace(relative)-1)/2, -1, 1)))


def stable_snapshot(monitor, clock=time.monotonic, sleep=time.sleep):
    samples = []
    deadline = clock()+10
    last_stamp = None
    while clock() < deadline:
        state = monitor.snapshot(allow_guiding=True)
        stamp = state["arm_received_monotonic_s"]
        if last_stamp is None or stamp > last_stamp:
            last_stamp = stamp
            samples.append(state)
        while len(samples) > 1 and stamp-samples[0]["arm_received_monotonic_s"] > 0.6:
            samples.pop(0)
        if len(samples) >= 10 and stamp-samples[0]["arm_received_monotonic_s"] >= 0.45:
            poses = [transform(s["O_T_EE"]) for s in samples]
            spread = np.max(np.linalg.norm(np.array([t[:3, 3] for t in poses])-poses[0][:3, 3], axis=1))
            turn = max(rotation_angle(poses[0], t) for t in poses)
            if spread <= 0.0003 and turn <= math.radians(0.5):
                return samples[-1]
        sleep(0.02)
    raise RuntimeError("未取得连续静止的端点；请停止手动移动后重录")


def axis_candidate(states):
    if len(states) != 3:
        raise ValueError("需要起点及两次同方向平移的终点")
    if len({s["arm_id"] for s in states}) != 1:
        raise ValueError("机器人编号改变")
    poses = [transform(s["O_T_EE"]) for s in states]
    tools = [transform(s["F_T_EE"]) for s in states]
    if any(not np.allclose(tools[0], t, atol=1e-5) for t in tools):
        raise ValueError("记录期间工具变换改变")
    if any(rotation_angle(poses[0], t) > math.radians(2) for t in poses[1:]):
        raise ValueError("旋转超过 2 度；请只平移、保持夹爪朝向")
    if np.ptp([s["width_m"] for s in states]) > 0.0003:
        raise ValueError("记录期间夹爪开口改变，拒绝使用")
    directions, distances = [], []
    for a, b in zip(poses, poses[1:]):
        delta = b[:3, 3]-a[:3, 3]
        distance = float(np.linalg.norm(delta))
        if not 0.003 <= distance <= 0.015:
            raise ValueError("每次手动平移应为 3–15mm，建议约 5mm")
        distances.append(distance)
        directions.append(delta/distance)
    angle = math.acos(float(np.clip(np.dot(*directions), -1, 1)))
    if angle > math.radians(10):
        raise ValueError("两次方向相差超过 10 度；请沿相同闭合轴朝模块13平移")
    axis = directions[0]+directions[1]
    axis /= np.linalg.norm(axis)
    return dict(schema="visuo-centering-axis-v1", verified=False, arm_id=states[0]["arm_id"],
                toward_module_13_base=axis.tolist(), closing_axis_base=axis.tolist(),
                toward_module_13_ee=(poses[-1][:3,:3].T @ axis).tolist(),
                reference_O_T_EE=poses[-1].tolist(), reference_F_T_EE=tools[-1].tolist(),
                source="two_user_guided_translations_toward_module_13",
                distances_m=distances, repeat_direction_angle_deg=math.degrees(angle),
                robot_endpoints=states, executable=False,
                description="人工沿闭合轴朝模块13两次平移得到的方向候选；只读记录，未验证真实闭合轴/传感器对应，不能直接控制机器人。")


def main():
    parser = argparse.ArgumentParser(description="只读记录手动引导方向，不发布机械臂/夹爪命令")
    parser.add_argument("--target", choices=["real", "sim"], required=True)
    parser.add_argument("--arm-id", default="panda_2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import rospy
    rospy.init_node("visuo_record_centering_axis", anonymous=True)
    try:
        if args.output.exists():
            raise ValueError("输出已存在，拒绝覆盖")
        assert_runtime(rospy, args.target)
        monitor = RobotMonitor(rospy, args.arm_id)
        monitor.wait(allow_guiding=True)
        print("本程序只读取位置。先张开脱离物体，再到空旷处；不要带着接触压力移动。", flush=True)
        input("夹爪已空载、周围有余量并静止后，按 Enter 记录起点：")
        states = [stable_snapshot(monitor)]
        for i in (1, 2):
            input("第{}次：沿两侧传感器连线朝模块13方向手动平移约5mm，保持朝向、停止后按 Enter：".format(i))
            states.append(stable_snapshot(monitor))
            print("端点 {} 已记录。".format(i), flush=True)
        result = axis_candidate(states)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        print("方向候选已保存；verified=false，尚不执行对中。", flush=True)
        print("基座下朝模块13：{}；两次方向差 {:.2f} 度。".format(
            result["toward_module_13_base"], result["repeat_direction_angle_deg"]), flush=True)
    except (EOFError, KeyboardInterrupt):
        parser.exit(130, "记录中断，未启用任何控制。\n")
    except Exception as exc:
        parser.exit(2, "方向记录失败: {}\n".format(exc))
    finally:
        rospy.signal_shutdown("axis recording finished")


if __name__ == "__main__":
    main()
