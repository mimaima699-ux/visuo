#!/usr/bin/env python3
"""Use the downloaded Panda FK/IK to turn Visuo output into joint commands."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

from trajectory import build_plan, joints, transform

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT


def load_kinematics(repo):
    path = Path(repo) / "visuo_tactile_panda/env/franka_kin.py"
    spec = importlib.util.spec_from_file_location("visuo_panda_kinematics", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_transform(path, key=None):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = load_json(path)
        if key is not None:
            data = data[key]
    else:
        data = np.loadtxt(path)
    return transform(data)


def model_tool_transform():
    c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0.1034], [0, 0, 0, 1]])


def pose_distance(a, b):
    position = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    angle = float(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
    return position, angle


def cartesian_path(kin, q0, tool, target, max_joint_step=0.08):
    """Incremental full-pose IK; preserve the measured flange-to-tool transform."""
    from scipy.spatial.transform import Rotation, Slerp

    model_tool = model_tool_transform()
    start = kin.fk_tcp(q0) @ np.linalg.inv(model_tool) @ tool
    distance, angle = pose_distance(start, target)
    count = max(1, int(np.ceil(distance / 0.005)), int(np.ceil(angle / np.deg2rad(5))))
    if count > 500:
        raise ValueError("目标跨度过大，请用有环境避障的规划器生成关节路径")
    rotation = Slerp([0, 1], Rotation.from_matrix(np.stack([start[:3, :3], target[:3, :3]])))
    path = [joints(q0)]
    for u in np.linspace(0, 1, count + 1)[1:]:
        pose = np.eye(4)
        pose[:3, :3] = rotation(u).as_matrix()
        pose[:3, 3] = (1 - u) * start[:3, 3] + u * target[:3, 3]
        model_target = pose @ np.linalg.inv(tool) @ model_tool
        solution = kin.ik_tcp(model_target, path[-1], iters=400, tol=1e-6)
        if solution is None:
            raise ValueError("仓库 IK 在路径 {:.1%} 处无解".format(u))
        q = joints(solution)
        if np.max(np.abs(q - path[-1])) > max_joint_step:
            raise ValueError("IK 关节解跳变超过 0.08 rad，请重新规划")
        actual = kin.fk_tcp(q) @ np.linalg.inv(model_tool) @ tool
        position_error, angle_error = pose_distance(actual, pose)
        if position_error > 0.001 or angle_error > 0.01:
            raise ValueError("IK 位姿残差超限")
        path.append(q)
    return path, start


def create_plan(args):
    kin = load_kinematics(args.repo)
    if args.state:
        state = load_json(args.state)
        if state.get("schema") != "visuo-franka-state-v1":
            raise ValueError("请先用 ros_bridge.py snapshot 导出机器人状态")
        if state["arm_id"] != args.arm_id:
            raise ValueError("状态 arm_id 与命令不一致")
        q0 = joints(state["q_rad"])
        tool = transform(state["F_T_EE"])
        source = {"type": "robot_snapshot", "target": state["target"],
                  "timestamp_s": state["timestamp_s"]}
    else:
        q0 = joints(args.q0)
        tool = model_tool_transform()
        state = None
        source = {"type": "manual", "target": "sim"}

    metadata = {"created_at_s": time.time(), "source": source,
                "kinematics": "visuo_tactile_panda/env/franka_kin.py",
                "F_T_EE": tool.tolist(), "collision_checked": False}
    if args.joint_path:
        data = load_json(args.joint_path)
        targets = data["positions_rad"] if isinstance(data, dict) else data
        if not targets:
            raise ValueError("关节路径不能为空")
        path = [q0] + [joints(q) for q in targets]
        metadata["command"] = "joint_path"
    else:
        start = kin.fk_tcp(q0) @ np.linalg.inv(model_tool_transform()) @ tool
        if state is not None:
            position_error, angle_error = pose_distance(start, transform(state["O_T_EE"]))
            if position_error > 0.002 or angle_error > 0.02:
                raise ValueError("实测 O_T_EE 与仓库运动学不符，请核对机器人型号、关节顺序和工具坐标")
        if args.tcp_offset_m is not None:
            offset = np.asarray(args.tcp_offset_m, dtype=float)
            if not np.isfinite(offset).all() or np.linalg.norm(offset) > 0.05:
                raise ValueError("小幅 TCP 平移模式只接受 50 mm 内的有限偏移")
            target = start.copy()
            target[:3, 3] += offset
            metadata["command"] = "tcp_offset_base_m"
        else:
            fused = load_json(args.fusion_result)
            if not isinstance(fused, dict) or "pose_base_object" not in fused:
                raise ValueError("需要 Visuo fuse 输出的 pose_base_object JSON")
            if not args.object_to_tcp:
                raise ValueError("物体位姿不是 TCP 目标；必须显式给出 --object-to-tcp 的抓取变换")
            if fused.get("converged") is not True:
                raise ValueError("Visuo 融合结果未收敛，拒绝生成运动目标")
            base_object = transform(fused["pose_base_object"])
            target = base_object @ load_transform(args.object_to_tcp)
            metadata.update(command="visuo_pose_base_object", fusion_result=str(Path(args.fusion_result).resolve()))
        path, _ = cartesian_path(kin, q0, tool, target)
        metadata["target_O_T_EE"] = target.tolist()
    return build_plan(path, arm_id=args.arm_id, segment_seconds=args.segment_seconds, metadata=metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visuo → Franka 关节轨迹（只规划，不连接机器人）")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--arm-id", default="panda_1")
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--state", help="Noetic ros_bridge.py snapshot 导出的 JSON")
    start.add_argument("--q0", nargs=7, type=float, help="仅用于离线/仿真的 7 个起始角 rad")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--tcp-offset-m", nargs=3, type=float, help="基座系下小幅 TCP 平移 [m]")
    command.add_argument("--fusion-result", help="Visuo fuse 的 result.json（物体在机器人基座下）")
    command.add_argument("--joint-path", help="规划器输出的 positions_rad: [[q1..q7], ...] JSON")
    parser.add_argument("--object-to-tcp", help="物体到目标工具的 4×4 抓取变换 JSON 数组或 TXT")
    parser.add_argument("--segment-seconds", type=float, default=3.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = create_plan(args)
        if args.output.exists():
            raise ValueError("输出已存在，请选择新文件名: {}".format(args.output))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, "规划失败: {}\n".format(exc))
    print("已生成 {}，{} 段，{:.2f} 秒；未做环境碰撞检查".format(
        args.output, len(plan["waypoints"]) - 1, plan["waypoints"][-1]["time_s"]))


if __name__ == "__main__":
    main()
