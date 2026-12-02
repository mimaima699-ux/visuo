#!/usr/bin/env python3
"""Offline contact geometry from calibrated real taxels; no visual measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from trajectory import transform


def geometry_template():
    return dict(
        schema="visuo-gen3-geometry-v1", calibrated=False,
        description="必须替换真实测点坐标、安装变换和模块左右对应关系，完成核对后才设置 calibrated=true",
        urdf=str(Path(__file__).resolve().parents[1] / "visuo_tactile_panda/assets/franka_panda/generated/fer_franka_hand_with_paxini.urdf"),
        flange_link="fer_link8", finger_joint_names=["fer_finger_joint1", "fer_finger_joint2"],
        modules={str(i): dict(link=None, link_from_sensor=None, taxel_positions_m=None,
                              description="135×3 数组，顺序必须与串口原始测点顺序一致；禁止用热图行列代替")
                 for i in (13, 17)})


def load_geometry(path):
    from visuo.kinematics import URDFKinematics

    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "visuo-gen3-geometry-v1" or config.get("calibrated") is not True:
        raise ValueError("缺少已验证的 GEN3 测点坐标和安装标定，暂不能计算空间接触位置")
    if set(config["modules"]) != {"13", "17"}:
        raise ValueError("几何配置必须包含模块 13 和 17")
    urdf = Path(config["urdf"])
    if not urdf.is_absolute():
        urdf = path.parent / urdf
    kinematics = URDFKinematics(urdf, config["flange_link"])
    names = config["finger_joint_names"]
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("需给出两个真实手指关节名")
    reachable = kinematics.forward(dict(zip(names, (0.02, 0.02))))
    joint_names = {j.name for joints in kinematics.children.values() for j in joints if j.kind != "fixed"}
    if not set(names).issubset(joint_names):
        raise ValueError("手指关节名不在 URDF 中")
    for module in config["modules"].values():
        if module["link"] not in reachable:
            raise ValueError("传感器所属 link 无法从法兰通过手指关节到达")
        transform(module["link_from_sensor"])
        points = np.asarray(module["taxel_positions_m"], dtype=float)
        if points.shape != (135, 3) or not np.isfinite(points).all():
            raise ValueError("每块 GEN3 需要按真实编号排列的 135×3 米制坐标")
        if np.max(np.linalg.norm(points, axis=1)) > 0.15:
            raise ValueError("传感器局部点坐标超过 150mm，请检查是否误用毫米单位")
    return config, kinematics


def contact_points(packet, robot, geometry, kinematics, max_skew_s=0.15, include_metadata=False):
    if robot is None:
        raise ValueError("接触记录没有同步机器人状态")
    started, finished = packet["sample_started_monotonic_s"], packet["sample_finished_monotonic_s"]
    middle = 0.5 * (started + finished)
    if not np.isfinite([started, finished]).all() or finished < started or finished - started > 0.3:
        raise ValueError("单帧触觉采样跨度过大，不能用于空间重建")
    stamps = [robot["arm_received_monotonic_s"], robot["gripper_received_monotonic_s"]]
    if not np.isfinite(stamps).all() or any(abs(t - middle) > max_skew_s for t in stamps):
        raise ValueError("触觉与机器人/夹爪状态不同步")
    dq = np.asarray(robot["dq_rad_s"], dtype=float)
    if dq.shape != (7,) or not np.isfinite(dq).all() or np.max(np.abs(dq)) > 0.01:
        raise ValueError("机械臂在接触采样时运动过快，拒绝静态物体建图")
    fingers = np.asarray(robot["finger_positions_m"], dtype=float)
    if fingers.shape != (2,) or not np.isfinite(fingers).all() or np.any(fingers < 0) or np.any(fingers > 0.041):
        raise ValueError("手指位置无效")
    flange = transform(robot["O_T_EE"]) @ np.linalg.inv(transform(robot["F_T_EE"]))
    links = kinematics.forward(dict(zip(geometry["finger_joint_names"], fingers)))
    output = []
    for key, info in geometry["modules"].items():
        detection = packet["detection"][key]
        indices = np.asarray(detection["active_taxel_indices"], dtype=int)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= 135):
            raise ValueError("激活测点编号超出 0..134")
        if not detection["contact"] or not len(indices):
            continue
        base_sensor = flange @ links[info["link"]] @ transform(info["link_from_sensor"])
        local = np.asarray(info["taxel_positions_m"], dtype=float)[indices]
        points = local @ base_sensor[:3, :3].T + base_sensor[:3, 3]
        if include_metadata:
            for index, point in zip(indices, points):
                output.append(dict(point_base_m=point.tolist(), module_id=int(key), taxel_index=int(index),
                                   session_id=packet['session_id'], sequence=packet['sequence'],
                                   positive_normal_delta_n=detection['positive_normal_delta_n'][int(index)]))
        else:
            output.extend(points.tolist())
    if include_metadata:
        return output
    return np.asarray(output, dtype=float).reshape(-1, 3)


def summarize(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if not len(points):
        return dict(status="no_spatial_contacts", point_count=0, full_object_pose_available=False)
    centroid = points.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh((points - centroid).T @ (points - centroid) / max(len(points), 1))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, axes = eigenvalues[order], eigenvectors[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    scale = max(float(eigenvalues[0]), 1e-16)
    degeneracy = ["principal_axis_signs_ambiguous", "contact_centroid_is_not_object_origin"]
    if eigenvalues[1] < scale * 0.01:
        degeneracy.append("contacts_nearly_collinear")
    if eigenvalues[2] < scale * 0.01:
        degeneracy.append("contacts_nearly_planar")
    if min(abs(eigenvalues[0] - eigenvalues[1]), abs(eigenvalues[1] - eigenvalues[2])) < scale * 0.1:
        degeneracy.append("some_principal_axes_unstable")
    return dict(status="local_contact_geometry", point_count=len(points),
                contact_centroid_base_m=centroid.tolist(), principal_axes_base=axes.tolist(),
                covariance_eigenvalues_m2=eigenvalues.tolist(), ambiguities=degeneracy,
                full_object_pose_available=False,
                explanation="固定物体已接触区域的中心和主方向；没有物体模型/物体坐标定义，无法确定唯一完整物体位姿")


def analyze(events, geometry_path=None, fixed_object_confirmed=False):
    geometry, kinematics = load_geometry(geometry_path) if geometry_path else (None, None)
    contacts, clouds, skipped, identifiers, records = [], [], [], set(), []
    for filename in events:
        for line in Path(filename).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("type") != "stop" or not row.get("reason", "").startswith("contact_modules_"):
                continue
            packet = row["tactile"]
            identifier = (packet["session_id"], packet["sequence"])
            if identifier in identifiers:
                continue
            identifiers.add(identifier)
            contacts.append(dict(timestamp_s=row["timestamp_s"], reason=row["reason"],
                                 session_id=packet['session_id'], sequence=packet['sequence'],
                                 modules={k: dict(signal_n=v["signal_n"], active_taxels=len(v["active_taxel_indices"]),
                                                 active_taxel_indices=v['active_taxel_indices'])
                                          for k, v in packet["detection"].items()}))
            if geometry is not None:
                try:
                    # Prefer the pose recorded by the tactile sampler near sample completion.
                    robot = packet.get("robot") or row.get("robot")
                    samples = contact_points(packet, robot, geometry, kinematics, include_metadata=True)
                    records.extend(samples)
                    clouds.extend(v['point_base_m'] for v in samples)
                except (ValueError, KeyError, TypeError) as exc:
                    skipped.append(str(exc))
    result = dict(schema="visuo-tactile-geometry-result-v1", visual_used=False,
                  contact_event_count=len(contacts), contact_events=contacts,
                  skipped_spatial_frames=skipped, full_object_pose_available=False)
    result['fixed_object_confirmed'] = bool(fixed_object_confirmed)
    if geometry is None:
        result.update(status="contact_detection_only",
                      explanation="尚无真实测点坐标和安装标定；可验证接触与激活点，不能计算空间位置或物体位姿")
        return result
    if len(contacts) > 1 and not fixed_object_confirmed:
        result.update(status='needs_fixed_object_confirmation',
                      explanation='多轮合并必须确认所有记录来自同一物体，且测量期间物体未移动；请只选择同一固定实验的记录。')
        return result
    if clouds:
        points = np.asarray(clouds)
        _, unique = np.unique(np.round(points / 0.001).astype(int), axis=0, return_index=True)
        points = points[np.sort(unique)]
    else:
        points = np.empty((0, 3))
    result.update(summarize(points), contact_points_base_m=points.tolist(), contact_records=records,
                  unique_contact_pose_count=len({(v['session_id'],v['sequence']) for v in records}),
                  geometry_calibrated=True,
                  point_cloud_kind='estimated_contact_surface_only',
                  explanation='激活触元中心在基座下的估计位置，仅覆盖碰到的区域；不是完整物体表面。')
    return result


def main():
    parser = argparse.ArgumentParser(description="只用真实触觉的离线接触分析/局部几何；不使用视觉")
    sub = parser.add_subparsers(dest="command", required=True)
    template = sub.add_parser("template")
    template.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("analyze")
    run.add_argument("--events", type=Path, nargs="+", required=True)
    run.add_argument("--geometry", type=Path)
    run.add_argument("--fixed-object", action='store_true', help='确认所选多轮属于同一固定物体，期间物体未移动')
    run.add_argument("--ply", type=Path, help='可选导出已标定接触点云；未知几何拒绝导出')
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        value = geometry_template() if args.command == "template" else analyze(args.events, args.geometry, args.fixed_object)
        if args.command == 'analyze' and args.ply is not None:
            if not value.get('contact_points_base_m'):
                raise ValueError('没有可导出的已标定空间接触点；请先检查几何标定和同步记录')
            if args.output.exists() or args.ply.exists():
                raise ValueError('输出已存在，拒绝覆盖')
            from tactile_registration import write_ply
            write_ply(args.ply, value['contact_points_base_m'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("已保存 {}；{}".format(args.output, value.get("status", "几何配置模板尚未标定")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, "分析失败: {}\n".format(exc))


if __name__ == "__main__":
    main()
