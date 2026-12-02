#!/usr/bin/env python3
"""Bounded opening only; never calibrates tactile zero while a pad is loaded."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from gripper_probe import GripperActions, ProbeError, RobotMonitor
from ros_bridge import assert_runtime


def release(monitor, actions, log, clock=time.monotonic, sleep=time.sleep):
    initial = monitor.snapshot()
    reference = np.asarray(initial["q_rad"])
    start_width = initial["width_m"]
    target = min(0.08, start_width + 0.005)
    if target-start_width < 0.0005:
        raise RuntimeError("已接近最大开口，本入口不继续动作")
    log(dict(type="release_start", robot=initial, width_goal_m=target))
    started = clock()
    try:
        actions.close_to(target)  # MoveAction supports opening and closing.
        terminal_at, stable_at, stable_width = None, None, None
        while True:
            state = monitor.snapshot(reference)
            width = state["width_m"]
            if width < start_width-0.00015 or width > target+0.00015:
                raise ProbeError("张开实测开口超出范围", robot=state, width_goal_m=target)
            if clock()-started > 10:
                raise ProbeError("张开动作超时", robot=state, action=actions.report())
            if actions.done():
                if terminal_at is None:
                    terminal_at = clock()
                report = actions.report()
                if not report["result_received"]:
                    if clock()-terminal_at > 0.5:
                        raise ProbeError("张开终态未收到动作结果", action=report)
                elif not actions.succeeded():
                    raise ProbeError("张开 action 失败", action=report, robot=state)
                else:
                    if stable_width is None or abs(width-stable_width) > 0.00002:
                        stable_width, stable_at = width, clock()
                    if clock()-stable_at >= 0.2:
                        if width-start_width < 0.00005:
                            raise ProbeError("张开无有效进展", action=report, robot=state)
                        result = dict(type="release_result", robot=state, action=report,
                                      width_goal_m=target, actual_opening_m=width-start_width,
                                      contact_release_verified=False)
                        log(result)
                        return result
            sleep(0.01)
    finally:
        # Stop even if goal transmission failed after reaching the server.
        try:
            actions.stop()
        except BaseException as exc:
            log(dict(type="release_stop", success=False, error=str(exc)))
            raise
        log(dict(type="release_stop", success=True))


def main():
    parser = argparse.ArgumentParser(description="仅将总开口张开最多 5mm；不移动机械臂、不归零")
    parser.add_argument("--arm-id", default="panda_2")
    parser.add_argument("--target", choices=["real", "sim"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    import rospy
    rospy.init_node("visuo_release_gripper", anonymous=True, disable_signals=True)
    def terminate(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        assert_runtime(rospy, args.target)
        monitor = RobotMonitor(rospy, args.arm_id)
        state = monitor.wait()
        print("张开预检：当前 {:.3f} mm，目标 {:.3f} mm。".format(
            state["width_m"]*1000, min(0.08, state["width_m"]+0.005)*1000), flush=True)
        if not args.execute:
            print("只读预检完成；--execute 才张开。", flush=True)
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            def log(value):
                value["timestamp_s"] = time.time()
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n")
                stream.flush()
            actions = GripperActions(rospy, args.arm_id, 0.001)
            try:
                result = release(monitor, actions, log)
                print("张开结束：实际增加 {:.3f} mm；请核对两侧已脱离物体。".format(
                    result["actual_opening_m"]*1000), flush=True)
            except BaseException as exc:
                log(dict(type="error", error=str(exc), diagnostic=getattr(exc, "diagnostic", None)))
                raise
    except KeyboardInterrupt:
        parser.exit(130, "张开已中断。\n")
    except Exception as exc:
        parser.exit(2, "张开失败: {}\n".format(exc))
    finally:
        rospy.signal_shutdown("release finished")


if __name__ == "__main__":
    main()
