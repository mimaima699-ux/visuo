#!/usr/bin/env python3
"""Offline proposals for paired-finger centering, with no ROS command publisher."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from tactile_core import contact_reason, validate_packet
from trajectory import transform


def axis_template():
    return dict(schema="visuo-centering-axis-v1", verified=False, arm_id="panda_2",
                toward_module_13_base=None, closing_axis_base=None, reference_O_T_EE=None,
                description="单位向量均在机器人基座系；现场核对闭合轴及朝模块13方向。reference_O_T_EE 保存核对时姿态。照片前侧不是坐标系方向。")


def validate_axis(config, robot):
    if config.get("schema") != "visuo-centering-axis-v1" or config.get("verified") is not True:
        raise ValueError("缺少已验证闭合轴和模块 13 方向")
    if config.get("arm_id") != robot["arm_id"]:
        raise ValueError("方向标定与机器人编号不一致")
    axes = [np.asarray(config.get(k), dtype=float) for k in ("toward_module_13_base", "closing_axis_base")]
    for axis in axes:
        if axis.shape != (3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1.) > 0.001:
            raise ValueError("方向须为已标定的三维单位向量")
    toward, closing = axes
    if abs(np.dot(toward, closing)) < 0.999:
        raise ValueError("朝模块13方向必须与夹爪闭合轴平行")
    reference = transform(config["reference_O_T_EE"])
    current = transform(robot["O_T_EE"])
    if not np.allclose(reference[:3,:3], current[:3,:3], atol=0.001):
        raise ValueError("机械臂姿态已改变，须重新转换基座下的闭合轴")
    return toward


def propose(packet, robot, config=None, closure_m=0.0005):
    """One candidate only: never claim asynchronous arm/gripper goals are coordinated."""
    if not math.isfinite(closure_m) or not 0 < closure_m <= 0.0005:
        raise ValueError("对中单步总开口最多减小 0.5mm")
    validate_packet(packet, max_age=None)  # historical sample; offline only
    result = dict(schema="visuo-centering-proposal-v1", executable=False, visual_used=False,
                  tactile_session=packet["session_id"], tactile_sequence=packet["sequence"],
                  secured_grasp_verified=False, full_object_pose_available=False)
    reason = contact_reason(packet)
    active = [k for k,v in packet["detection"].items() if v["contact"]]
    if reason and not reason.startswith("contact_modules_"):
        return dict(result, status="stop_overload", reason=reason)
    if len(active) == 2:
        return dict(result, status="stop_bilateral_contact", contact_modules=active)
    if not active:
        return dict(result, status="stop_contact_lost")
    if config is None:
        return dict(result, status="needs_verified_closing_axis", contact_modules=active,
                    explanation="单侧接触后需协同平移整个夹爪与闭合，不能单独驱动另一根手指。")
    toward = validate_axis(config, robot)
    if active == ["17"]:
        toward = -toward
    width = float(robot["width_m"])
    if not math.isfinite(width) or not closure_m < width <= 0.082:
        raise ValueError("开口无效或不足以生成此步对中方案")
    goal = transform(robot["O_T_EE"]).copy()
    translation = toward * closure_m/2
    goal[:3,3] += translation
    return dict(result, status="offline_coordinated_step", contact_modules=active,
                closure_m=closure_m, width_goal_m=width-closure_m,
                translation_base_m=translation.tolist(), O_T_EE_goal=goal.tolist(),
                collision_checked=False,
                execution_requirements=["实时触觉与压力中止", "经过核对的扫掠路径及控制器",
                                        "手臂与夹爪协同执行及双侧接触后停止"],
                explanation="理想对称手指运动下，向已接触侧平移闭合量的一半，保持该侧触面位置；本文件仅是离线单步方案。")


def main():
    parser = argparse.ArgumentParser(description="双侧对中离线方案；不连接或移动机器人")
    sub = parser.add_subparsers(dest="command", required=True)
    template = sub.add_parser("template")
    template.add_argument("--output", type=Path, required=True)
    preview = sub.add_parser("preview")
    preview.add_argument("--events", type=Path, required=True)
    preview.add_argument("--axis-config", type=Path)
    preview.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "template":
            result = axis_template()
        else:
            rows = [json.loads(s) for s in args.events.read_text().splitlines()]
            stops = [v for v in rows if v.get("type") == "stop" and v.get("reason", "").startswith("contact_modules_")]
            if not stops:
                raise ValueError("没有有效接触停止记录")
            event = stops[-1]
            config = None if args.axis_config is None else json.loads(args.axis_config.read_text())
            result = propose(event["tactile"], event["robot"], config)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        print("已保存 {}；{}".format(args.output, result.get("status", "方向标定模板")))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(2, "对中方案失败: {}\n".format(exc))


if __name__ == "__main__":
    main()
