"""Franka kinematic tactile mapping with Vitac's existing GEN3 detector."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from assets.objects.ycb.catalog import OBJECTS
from env.franka_kin import Q_LOWER, Q_UPPER, fk_tcp, ik_tcp
from env.tactile_sensor import PaxiniReading, build_dual_paxini_sensors, stack_readings
from estimator.contact_geometry import extract_active_contacts
from sensors.rigid_contact import primitive_sdf, rigid_contact_activation

_ROOT = Path(__file__).resolve().parents[1]
_SIDES = ("left", "right")
_SIM_CONTACT_FORCE_N = 1.2
_PAD_FACE_OFFSET_M = 0.002  # Half the pad thickness in the official URDF.


def _pad_surfaces(kinematics, arm_joints, finger_position):
    joints = {f"fer_joint{i}": float(q) for i, q in enumerate(arm_joints, 1)}
    joints.update(fer_finger_joint1=finger_position, fer_finger_joint2=finger_position)
    links = kinematics.forward(joints)
    poses = {side: links[f"paxini_{side}_pad"].copy() for side in _SIDES}
    for pose in poses.values():
        pose[:3, 3] -= _PAD_FACE_OFFSET_M * pose[:3, 1]
    # The official right finger is rotated 180 degrees about z. Express its
    # surface using the mapper's right-pad convention (+y faces inward).
    poses["right"][:3, :3] = poses["right"][:3, :3] @ np.diag([-1.0, -1.0, 1.0])
    return poses


def _simulate_readings(poses, sensors, primitive, object_from_base, touch_tol, band):
    readings = []
    minimum_distances = []
    for side in _SIDES:
        points = sensors[side].taxel_points_world(poses[side])
        local_points = points @ object_from_base[:3, :3].T + object_from_base[:3, 3]
        distance = primitive_sdf(local_points, primitive)
        mask, minimum = rigid_contact_activation(distance, touch_tol=touch_tol, band=band)
        force_per_taxel = _SIM_CONTACT_FORCE_N / max(int(mask.sum()), 1)
        readings.append(PaxiniReading(mask.astype(float), mask * force_per_taxel, points, mask, side))
        minimum_distances.append(minimum)
    return readings, minimum_distances


def run_vitac_mapping(args, cfg, mapper, panel=None):
    """Simulate contacts on a primitive and gate mapping with the GEN3 detector."""
    # The two packages may run in different environments. Prefer the sibling
    # source checkout when it is present, and otherwise use an installed Visuo.
    visuo_source = _ROOT.parent / "Visuo"
    if (visuo_source / "visuo" / "__init__.py").is_file() and str(visuo_source) not in sys.path:
        sys.path.insert(0, str(visuo_source))
    try:
        from visuo.kinematics import URDFKinematics
        from visuo.paxini_gen3_contacts import DEFAULT_MODULE_INDICES, Gen3ContactDetector
    except ModuleNotFoundError as exc:
        if exc.name != "visuo":
            raise
        raise SystemExit("需要同级 Visuo 源码或已安装的 Visuo 包。") from exc

    entry = OBJECTS.get(args.object)
    if entry is None or entry["primitive"]["type"] == "scene":
        raise SystemExit("运动学模式支持 YCB 基元物体。铁路吊弦场景请用 --backend isaac。")
    if args.approaches < 1 or args.samples_per_grasp < 0:
        raise SystemExit("--approaches 必须大于 0，--samples-per-grasp 必须非负。")
    if not all(math.isfinite(value) and value >= 0 for value in
               (args.touch_tol, args.contact_band, args.yaw_span_deg)):
        raise SystemExit("--touch-tol、--contact-band 和 --yaw-span-deg 必须是非负有限数字。")
    if not all(math.isfinite(value) for value in (*args.object_pos, args.object_yaw_deg, args.slide_deg)):
        raise SystemExit("物体位置、物体朝向和滑移角必须是有限数字。")

    detector = Gen3ContactDetector(DEFAULT_MODULE_INDICES)
    module_label = "/".join(map(str, detector.module_indices))
    primitive = entry["primitive"]
    kinematics = URDFKinematics(_ROOT / cfg["robot"]["urdf"], "fer_link0")
    tactile = cfg["tactile"]
    sensors = build_dual_paxini_sensors(
        pad_size=tactile["pad_size"],
        thickness=tactile["pad_thickness"],
        taxel_spacing=tactile["taxel_spacing"],
    )
    home = np.array([0.0, -0.55, 0.0, -2.1, 0.0, 1.55, 0.785])
    target = fk_tcp(home)
    target[:3, 3] = args.object_pos
    object_yaw = math.radians(args.object_yaw_deg)
    object_from_base = np.eye(4)
    object_from_base[:2, :2] = [
        [math.cos(object_yaw), math.sin(object_yaw)],
        [-math.sin(object_yaw), math.cos(object_yaw)],
    ]
    object_from_base[:3, 3] = -object_from_base[:3, :3] @ target[:3, 3]
    centered_joints = ik_tcp(target, home)
    if centered_joints is None:
        raise SystemExit("目标位置超出当前姿态下的运动学求解范围，请调整 --object-pos。")

    frames = []
    shape = sensors["left"].grid_shape

    def read(q, width):
        poses = _pad_surfaces(kinematics, q, width)
        readings, distances = _simulate_readings(
            poses, sensors, primitive, object_from_base, args.touch_tol, args.contact_band
        )
        return poses, readings, distances

    def sense(q, width, phase, label):
        poses, readings, _ = read(q, width)
        forces = [float(reading.forces.sum()) for reading in readings]
        states = detector.update(forces)
        stacked = stack_readings(readings)
        mask = np.concatenate([reading.contact_mask & bool(state) for reading, state in zip(readings, states)])
        points, normals = extract_active_contacts(stacked["points_world"], mask, poses, stacked["pad_names"])
        mapper.integrate(points, normals, frame_id=len(frames))
        frames.append({
            "phase": phase, "taxel_normal_sum_n": forces, "contacts": states,
            "mapped_taxels": len(points), "arm_joints_rad": q.tolist(),
            "finger_joint_position_m": width,
        })
        if panel is not None:
            panel.update(mapper, label=f"{label} | GEN3 {module_label} {states}", tactile={
                reading.pad_name: reading.contact_mask.reshape(shape) for reading in readings
            })
        return states

    span = math.radians(args.yaw_span_deg)
    yaws = np.linspace(-span / 2, span / 2, args.approaches) if args.approaches > 1 else [0.0]
    print(f"[Vitac] 仿真暂用左={DEFAULT_MODULE_INDICES[0]}、右={DEFAULT_MODULE_INDICES[1]}。")
    print(f"[Vitac] 合成接触力 {_SIM_CONTACT_FORCE_N:g} N/垫，GEN3 开启/释放 {detector.on_frames}/{detector.off_frames} 帧确认。")
    for index, yaw in enumerate(yaws, 1):
        label = f"方位 {index}/{len(yaws)}"
        q = centered_joints.copy()
        q[6] += yaw
        if not Q_LOWER[6] <= q[6] <= Q_UPPER[6]:
            print(f"  {label} 超出腕关节范围")
            continue
        open_pos = 0.04
        if min(read(q, open_pos)[2]) <= args.touch_tol or max(read(q, 0.0)[2]) > args.touch_tol:
            print(f"  {label} 夹爪开合范围内无法从双侧离开表面过渡到双侧接触")
            continue
        low, high = 0.0, open_pos
        for _ in range(16):
            mid = (low + high) / 2
            if max(read(q, mid)[2]) <= args.touch_tol:
                low = mid
            else:
                high = mid
        sense(q, open_pos, "open", f"{label} 打开")
        for _ in range(detector.on_frames):
            states = sense(q, low, "contact", f"{label} 接触")
        print(f"  {label} 接触={states}，累计点={mapper.num_points}")
        for step in range(args.samples_per_grasp):
            q[6] = np.clip(q[6] + math.radians(args.slide_deg), Q_LOWER[6], Q_UPPER[6])
            sense(q, low, "sweep", f"{label} 滑移 {step + 1}")
        for _ in range(detector.off_frames):
            sense(q, open_pos, "release", f"{label} 释放")

    if not mapper.num_points:
        raise SystemExit("未获得有效接触点，未保存点云。")
    return {
        "module_indices": list(detector.module_indices),
        "pad_order": list(_SIDES),
        "source": "simulated",
        "simulated_contact_force_n": _SIM_CONTACT_FORCE_N,
        "on_threshold_n": detector.on_threshold_n,
        "off_threshold_n": detector.off_threshold_n,
        "on_frames": detector.on_frames,
        "off_frames": detector.off_frames,
        "frames": frames,
    }
