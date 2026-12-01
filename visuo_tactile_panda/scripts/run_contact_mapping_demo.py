"""
多方位抓取 → 二值点阵 + FK → 基座系局部几何建图 + 实时位姿推理可视化。

设定：
  - 指垫厚度 0，20×20 触元，间距 1mm，输出 0/1
  - 物体刚体、位姿固定
  - 建图不依赖物体 CAD；仿真仅用几何产生接触信号

用法（在 visuo_tactile_panda 目录）:
  # Isaac Sim（推荐）
  powershell -File scripts\\run_contact_mapping_isaac.ps1
  E:\\envs\\env_isaacsim\\python.exe -m scripts.run_contact_mapping_demo --backend isaac --gui

  # PyBullet 回退
  python -m scripts.run_contact_mapping_demo --backend pybullet --gui

  # Vitac GEN3 触觉判定 + CPU 运动学
  python -X utf8 -m scripts.run_contact_mapping_demo --backend kinematic
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from configs.defaults import load_config
from env import create_panda_env
from estimator.contact_geometry import ContactGeometryMap, extract_active_contacts
from viz.local_geometry_panel import LocalGeometryPanel


def _yaw_quat_xyzw(yaw: float) -> List[float]:
    cz, sz = math.cos(yaw), math.sin(yaw)
    z_axis = np.array([-cz, -sz, 0.0], dtype=np.float64)
    y_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    y_axis /= np.linalg.norm(y_axis) + 1e-12
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    R = np.column_stack([x_axis, y_axis, z_axis])
    return _rot_to_quat_xyzw(R)


def _rot_to_quat_xyzw(R: np.ndarray) -> List[float]:
    m = R.astype(np.float64)
    t = np.trace(m)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    else:
        if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
    return [float(x), float(y), float(z), float(w)]


def _approach_plan(
    object_pos: np.ndarray,
    approach_dist: float,
    yaw: float,
) -> Tuple[np.ndarray, List[float], np.ndarray, List[float]]:
    cz, sz = math.cos(yaw), math.sin(yaw)
    pre = object_pos + np.array(
        [approach_dist * cz, approach_dist * sz, 0.0], dtype=np.float64
    )
    grasp = object_pos.copy()
    orn = _yaw_quat_xyzw(yaw)
    return pre, orn, grasp, orn


def _apply_tactile_config(cfg: dict, backend: str, gui: bool) -> None:
    cfg["tactile"]["pad_size"] = [0.020, 0.020]
    cfg["tactile"]["pad_thickness"] = 0.0
    cfg["tactile"]["taxel_spacing"] = 0.001
    cfg["tactile"]["contact_force_threshold"] = 0.5
    cfg["simulation"]["backend"] = backend
    cfg["simulation"]["gui"] = gui
    # Isaac：官方 FER 在 home 附近指垫约在 z≈0.5，物体放在该工作区（仍相对基座固定）
    if backend == "isaac":
        cfg["simulation"]["static_object"] = True
        cfg["robot"]["grasp_object_position"] = [0.38, 0.0, 0.52]
        cfg["robot"]["home_joints"] = [0.0, -0.55, 0.0, -2.1, 0.0, 1.55, 0.785]


def _draw_pybullet(mapper, frame_ids_store, point_ids_store, n_yaw: int):
    import pybullet as p

    def _clear(ids):
        for i in ids:
            try:
                p.removeUserDebugItem(i)
            except Exception:
                pass

    _clear(point_ids_store)
    _clear(frame_ids_store)
    point_ids_store.clear()
    frame_ids_store.clear()
    if mapper.num_points == 0:
        return
    n_frames = max(int(mapper.frame_ids.max()) + 1, 1)
    for fid in np.unique(mapper.frame_ids):
        sel = mapper.points[mapper.frame_ids == fid]
        t = float(fid) / max(n_frames - 1, 1)
        color = [0.15 + 0.75 * t, 0.95 - 0.55 * t, 0.35 + 0.4 * (1 - t)]
        batch = 200
        for i in range(0, len(sel), batch):
            chunk = sel[i : i + batch]
            point_ids_store.append(
                p.addUserDebugPoints(
                    chunk.tolist(),
                    [color] * len(chunk),
                    pointSize=7.0,
                    lifeTime=0.0,
                )
            )
    if mapper._initialized:
        T = mapper.pose
        o = T[:3, 3]
        for axis, col in (
            (T[:3, 0], [1, 0.2, 0.2]),
            (T[:3, 1], [0.2, 1, 0.2]),
            (T[:3, 2], [0.2, 0.4, 1]),
        ):
            frame_ids_store.append(
                p.addUserDebugLine(
                    o.tolist(),
                    (o + 0.09 * axis).tolist(),
                    lineColorRGB=col,
                    lineWidth=4.0,
                    lifeTime=0.0,
                )
            )


def _draw_isaac(env, mapper) -> None:
    """仿真视口内的累计点云 + 局部坐标轴（小点，不遮挡近景接触）。"""
    env.draw_debug_points(np.zeros((0, 3)), clear=True)
    if mapper.num_points == 0:
        return
    n_frames = max(int(mapper.frame_ids.max()) + 1, 1)
    for fid in np.unique(mapper.frame_ids):
        sel = mapper.points[mapper.frame_ids == fid]
        t = float(fid) / max(n_frames - 1, 1)
        env.draw_debug_points(sel, color=(0.12 + 0.78 * t, 0.85 - 0.45 * t, 0.95 - 0.6 * t), size=4.0, clear=False)
    if mapper._initialized:
        env.draw_debug_frame(mapper.pose, length=0.06, clear_lines=True)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="多方位接触建图可视化 Demo")
    parser.add_argument("--object",
                        help="物体名；默认吊弦线夹场景 wire_clamp_1mm（线夹为目标，其余零件为障碍物）")
    parser.add_argument("--backend", default="isaac", choices=["isaac", "pybullet", "kinematic"])
    parser.add_argument("--approaches", type=int, default=8,
                        help="抓取次数（场景物体：规划器挑选的抓取数；基元物体：腕部转角数）")
    parser.add_argument("--object-pos", type=float, nargs=3, default=[0.50, 0.0, 0.35],
                        help="场景物体（线夹质心）在基座系的位置 [m]")
    parser.add_argument("--object-yaw-deg", type=float, default=0.0,
                        help="场景物体绕竖直轴的转角；0 时接触线沿基座 X、夹持轴沿 Y")
    parser.add_argument("--yaw-span-deg", type=float, default=150.0)
    parser.add_argument("--samples-per-grasp", type=int, default=3, help="每次抓取后保持接触的滑移采样数")
    parser.add_argument("--slide-deg", type=float, default=4.0, help="每次滑移的腕部转角")
    parser.add_argument("--lift", type=float, default=0.10, help="预抓取位高于抓取位 [m]")
    parser.add_argument("--grasp-offset", type=float, default=0.02,
                        help="物体中心相对指垫中点沿接近方向的偏移，避免掌心穿模 [m]")
    parser.add_argument("--touch-tol", type=float, default=2e-4, help="判定接触的垫-面距离 [m]")
    parser.add_argument("--contact-band", type=float, default=1e-4,
                        help="刚性接触带：距最深点 band 以内的触元激活 [m]")
    parser.add_argument("--gui", action="store_true", default=None)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--no-live-panel", action="store_true", help="不弹实时几何窗口（视频里仍有）")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video", default="outputs/contact_mapping.mp4")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--record-every", type=int, default=2, help="每 N 个仿真步录一帧")
    parser.add_argument("--hold", type=float, default=2.5, help="结束后保持的秒数")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--save")
    args = parser.parse_args(argv)
    if args.object is None:
        args.object = "005_tomato_soup_can" if args.backend == "kinematic" else "wire_clamp_1mm"
    if args.save is None:
        args.save = (
            "outputs/vitac_gen3_contact_map.npy" if args.backend == "kinematic"
            else "outputs/contact_map_cloud.npy"
        )
    return args


def _save_cloud(args, mapper, backend, **metadata) -> None:
    T_local = mapper.pose
    print("\n" + "=" * 60)
    print(f"建图完成: {mapper.num_points} 个基座系接触点")
    print(f"几何中心 (基座系): {np.round(T_local[:3, 3], 4)}")
    print("局部几何相对基座位姿 T(base←local):")
    print(np.array2string(T_local, precision=4, suppress_small=True))
    print("=" * 60)
    save_path = _PKG_ROOT / args.save
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        save_path,
        {
            "points": mapper.points,
            "normals": mapper.normals,
            "frame_ids": mapper.frame_ids,
            "pose": T_local,
            "object": args.object,
            "backend": backend,
            **metadata,
        },
    )
    print(f"点云已保存: {save_path}")


def _scene_object_pose(args) -> np.ndarray:
    yaw = math.radians(args.object_yaw_deg)
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:3, 3] = np.asarray(args.object_pos, dtype=np.float64)
    return T


def _check_tcp_matches_pads(env, q: np.ndarray) -> None:
    """规划器假设 pad 中心 = FK 的 TCP、左垫在 TCP +y 侧；与 Isaac 实际 pad 位姿核对。"""
    from env.franka_kin import fk_tcp

    T = fk_tcp(q)
    pads = env.get_pad_poses()
    mid = 0.5 * (pads["left"][:3, 3] + pads["right"][:3, 3])
    sep = pads["left"][:3, 3] - pads["right"][:3, 3]
    err = float(np.linalg.norm(mid - T[:3, 3]))
    along_y = float(sep @ T[:3, 1]) / (np.linalg.norm(sep) + 1e-12)
    msg = f"[校核] pad 中点与 FK TCP 偏差 {err * 1e3:.2f}mm，左垫方向·TCP y = {along_y:+.3f}"
    if err > 2e-3 or along_y < 0.99:
        msg += "  <-- 与规划器假设不符，抓取接触可能偏移"
    print(msg)


def _scene_grasp_loop(env, args, T_obj, home, sense, status) -> None:
    """场景物体：规划无干涉抓取 → 避障转移 → 直线接近 → 闭合至接触 → 采样 → 直线退出。"""
    from env.grasp_planner import SceneGraspPlanner

    t0 = time.time()
    planner = SceneGraspPlanner(env._scene_asset, band=args.contact_band)
    plans = planner.plan(args.approaches, T_obj, home)
    print(f"[规划] 用时 {time.time() - t0:.1f}s，共 {len(plans)} 个抓取")
    if not plans:
        print("[规划] 没有可行抓取：尝试调整 --object-pos / --object-yaw-deg")
        return
    T_ow = np.linalg.inv(T_obj)

    # 最近邻排序，减少转移距离
    order, rest, cur = [], list(plans), home
    while rest:
        j = int(np.argmin([np.linalg.norm(p.q_far - cur) for p in rest]))
        order.append(rest.pop(j))
        cur = order[-1].q_far

    q_cur = env._q_arm_cmd.copy()
    n = len(order)
    for k, p in enumerate(order):
        tag = f"抓取 {k + 1}/{n} (接近角 {math.degrees(p.cand.theta):.0f}°)"
        print(f"\n--- {tag} ---")
        path = planner.plan_transit(q_cur, p.q_far, T_ow, seed=k)
        if path is None:
            print("  [跳过] 无避障转移路径")
            continue
        status(f"{tag}：避障转移到接近起点")
        for q in path[1:]:
            steps = int(np.clip(np.max(np.abs(q - env._q_arm_cmd)) / 0.02, 20, 90))
            env.move_arm_smooth(q, steps=steps, width=0.08)
        status(f"{tag}：沿接近方向直线进给")
        env.follow_joint_path(p.approach_q[1:], steps_per_seg=8, width=0.08)
        env.move_gripper_smooth(2.0 * (p.cand.q_close + 0.0015), steps=12)
        pads = env.get_pad_poses()
        mid = 0.5 * (pads["left"][:3, 3] + pads["right"][:3, 3])
        q_err = float(np.max(np.abs(env.get_joint_positions()[:7] - p.q_grasp)))
        print(f"  [位姿] pad 中点相对规划 TCP 偏差 {np.linalg.norm(mid - p.T_world_tcp[:3, 3]) * 1e3:.2f}mm，"
              f"关节跟踪误差 {q_err:.4f} rad")
        status(f"{tag}：闭合至接触")
        env.squeeze_to_contact(touch_tol=args.touch_tol)
        env.step(6)
        sense(tag)
        status(f"{tag}：松开并沿原路退出")
        env.move_gripper_smooth(0.08, steps=15)
        env.follow_joint_path(p.approach_q[::-1][1:], steps_per_seg=6, width=0.08)
        q_cur = p.q_far


def _run_isaac(args, cfg, gui: bool) -> None:
    from env.franka_kin import offset_tcp

    record = not args.no_video
    # 面板须在 Isaac 启动前创建，否则 matplotlib 后端会被锁死
    panel = LocalGeometryPanel(
        title="Local Geometry Map",
        size_px=(720, 720),
        interactive=gui and not args.no_live_panel,
    )
    mapper = ContactGeometryMap(voxel_size=0.0008)

    with create_panda_env(backend="isaac", config=cfg, gui=gui) as env:
        env.render_offscreen = record
        shape = env.sensors["left"].grid_shape
        print(f"[触觉] 单垫触元 {env.sensors['left'].num_taxels} 网格 {shape}")
        home = np.asarray(cfg["robot"]["home_joints"], dtype=np.float64)
        is_scene = env._catalog[args.object]["primitive"]["type"] == "scene"

        if is_scene:
            T_obj = _scene_object_pose(args)
            env.reset(object_name=args.object, object_pose=T_obj)
            env._set_arm_joints(home)
            env._set_gripper(0.08)
            env.step(20)
            _check_tcp_matches_pads(env, home)
            obj = T_obj[:3, 3].copy()
            print(f"[物体] {args.object} 线夹质心 (基座系) = {np.round(obj, 4)}  绕 Z {args.object_yaw_deg:+.0f}°")
        else:
            env.reset(object_name=args.object)
            env._set_arm_joints(home)
            env._set_gripper(0.08)
            env.step(20)
            pads = env.get_pad_poses()
            mid = 0.5 * (pads["left"][:3, 3] + pads["right"][:3, 3])
            approach = 0.5 * (pads["left"][:3, 2] + pads["right"][:3, 2])
            approach /= np.linalg.norm(approach) + 1e-12
            env.set_object_pose(mid + args.grasp_offset * approach, [1.0, 0.0, 0.0, 0.0])
            obj = env.get_object_pose()[:3, 3].copy()
            print(f"[物体] {args.object} 中心 (基座系) = {np.round(obj, 4)}")
            q_start = offset_tcp(home, [0.0, 0.0, args.lift])
            env._set_arm_joints(q_start if q_start is not None else home)
            env.step(5)

        rig = rec = None
        if record:
            from viz.isaac_capture import IsaacCameraRig
            from viz.video import SideBySideRecorder

            rig = IsaacCameraRig(
                main_eye=obj + np.array([0.80, 0.70, 0.32]),
                main_target=obj + np.array([-0.14, 0.0, -0.12]),
            )
            rec = SideBySideRecorder(_PKG_ROOT / args.video, fps=args.fps)
            tick = {"n": 0}

            def _on_step() -> None:
                tick["n"] += 1
                if tick["n"] % max(args.record_every, 1):
                    return
                p = env.get_pad_poses()
                rig.follow_pads(p["left"][:3, 3], p["right"][:3, 3])
                rig.request()
                main, close = rig.grab()
                if main is not None:
                    rec.write(rec.compose(main, close, panel.render_array()))

            env.add_step_hook(_on_step)
            for _ in range(10):
                env.step(1)

        def status(text: str) -> None:
            print(f"  · {text}", flush=True)
            if rec is not None:
                rec.status = text

        frame = {"id": 0}

        def sense(label: str) -> None:
            geo = env.read_tactile_geometric(contact_threshold=args.touch_tol, band=args.contact_band)
            st = geo["tactile_stacked"]
            pad_poses = {"left": geo["T_pad_left"], "right": geo["T_pad_right"]}
            active, normals = extract_active_contacts(st["points_world"], st["mask"], pad_poses, st["pad_names"])
            mapper.integrate(active, normals, frame_id=frame["id"])
            frame["id"] += 1
            ml = geo["tactile"]["left"].contact_mask.reshape(shape)
            mr = geo["tactile"]["right"].contact_mask.reshape(shape)
            d = geo["d_min"]
            panel.update(mapper, label=label, tactile={"left": ml, "right": mr})
            if gui:
                _draw_isaac(env, mapper)
            status(
                f"{label} | 激活 L={int(ml.sum())} R={int(mr.sum())} /400 | "
                f"垫-面最小距 L={d['left']*1e3:+.2f} R={d['right']*1e3:+.2f} mm | 累计点 {mapper.num_points}"
            )

        span = math.radians(args.yaw_span_deg)
        yaws = [0.0] if args.approaches <= 1 else np.linspace(-0.5 * span, 0.5 * span, args.approaches)
        if is_scene:
            _scene_grasp_loop(env, args, T_obj, home, sense, status)
            yaws = []
        n = len(yaws)
        for k, yaw in enumerate(yaws):
            tag = f"方位 {k + 1}/{n} (腕角 {math.degrees(yaw):+.0f}°)"
            print(f"\n--- {tag} ---")
            q_grasp = home.copy()
            q_grasp[6] = home[6] + float(yaw)
            q_pre = offset_tcp(q_grasp, [0.0, 0.0, args.lift])
            if q_pre is None:
                print("  [跳过] 预抓取位 IK 无解")
                continue
            status(f"{tag}：移动到预抓取位")
            env.move_arm_smooth(q_pre, steps=60, width=0.08)
            status(f"{tag}：竖直下降")
            env.move_arm_smooth(q_grasp, steps=70, width=0.08)
            env.center_tcp_on_object(steps=12)
            status(f"{tag}：闭合至接触")
            env.squeeze_to_contact(touch_tol=args.touch_tol)
            env.step(8)
            sense(f"{tag} 抓取")
            for s in range(args.samples_per_grasp):
                q = env._q_arm_cmd.copy()
                q[6] += math.radians(args.slide_deg)
                env.move_arm_smooth(q, steps=18)
                sense(f"{tag} 滑移 {s + 1}")
            status(f"{tag}：松开并抬起")
            env.move_gripper_smooth(0.08, steps=20)
            q_up = offset_tcp(env._q_arm_cmd, [0.0, 0.0, args.lift])
            if q_up is not None:
                env.move_arm_smooth(q_up, steps=55, width=0.08)

        _save_cloud(args, mapper, "isaac")
        panel.update(mapper, label="建图完成")
        status(f"建图完成：{mapper.num_points} 点 | 几何中心 {np.round(mapper.pose[:3, 3], 4).tolist()}")
        hold_steps = int(args.hold * args.fps * max(args.record_every, 1))
        for _ in range(hold_steps):
            env.step(1)

        if rec is not None:
            rec.close()
            print(f"视频已保存: {rec.path}  ({rec.frames} 帧, {rec.frames / args.fps:.1f}s, codec={getattr(rec, 'codec', '?')})")
        if rig is not None:
            rig.close()
    panel.close()


def _run_pybullet(args, cfg, gui: bool) -> None:
    mapper = ContactGeometryMap(voxel_size=0.0008)
    pb_point_ids: List[int] = []
    pb_frame_ids: List[int] = []
    from benchmarks.runner import _load_catalog

    if _load_catalog()[args.object]["primitive"]["type"] == "scene":
        raise SystemExit(f"{args.object} 是多零件场景物体，仅支持 --backend isaac")
    with create_panda_env(backend="pybullet", config=cfg, gui=gui) as env:
        env.reset(object_name=args.object)
        env.fix_object()
        obj_pos = env.get_object_pose()[:3, 3].copy()
        if gui:
            import pybullet as p

            p.resetDebugVisualizerCamera(
                cameraDistance=0.75, cameraYaw=50, cameraPitch=-35,
                cameraTargetPosition=[0.45, 0.0, 0.12],
            )
        span = math.radians(min(args.yaw_span_deg, 60.0))
        yaws = [0.0] if args.approaches <= 1 else np.linspace(-0.5 * span, 0.5 * span, args.approaches)
        radius = float(env._catalog.get(args.object, {}).get("primitive", {}).get("radius", 0.033))
        close_width = 2.0 * radius - 0.004
        home = list(cfg["robot"]["home_joints"])

        def sense(fid: int, label: str) -> int:
            geo = env.read_tactile_geometric(contact_threshold=0.002, band=args.contact_band)
            st = geo["tactile_stacked"]
            pad_poses = {"left": geo["T_pad_left"], "right": geo["T_pad_right"]}
            active, normals = extract_active_contacts(st["points_world"], st["mask"], pad_poses, st["pad_names"])
            mapper.integrate(active, normals, frame_id=fid)
            n_act = int(st["mask"].sum())
            print(f"  {label}: 激活={n_act:3d} 总点={mapper.num_points:4d}", flush=True)
            if gui and mapper.num_points > 0:
                _draw_pybullet(mapper, pb_frame_ids, pb_point_ids, len(yaws))
            return n_act

        for k, yaw in enumerate(yaws):
            print(f"\n--- 方位 {k+1}/{len(yaws)}  yaw={math.degrees(yaw):.1f}° ---")
            env.open_gripper(0.08)
            env._set_arm_joints(home)
            env.step(20)
            pre, orn, grasp, orn_g = _approach_plan(obj_pos, 0.16, yaw)
            env.move_ee_pose(pre, orn, steps=60, teleport=False)
            env.move_ee_pose(grasp, orn_g, steps=50, teleport=True)
            env.close_gripper(close_width, steps=80)
            if sense(k, "抓取贴合") < 5:
                env.open_gripper(0.08, steps=30)
                continue
            for s in range(args.samples_per_grasp):
                q = env.get_joint_positions()[:7].copy()
                q[6] += 0.04
                env.set_arm_position_control(q)
                env.set_gripper_control(close_width)
                env.step(20)
                sense(k, f"扫掠 {s:02d}")
            env.open_gripper(0.08, steps=40)
            env.move_ee_pose(pre, orn, steps=40, teleport=True)
        _save_cloud(args, mapper, "pybullet")
        if gui and args.hold > 0:
            t0 = time.time()
            while time.time() - t0 < args.hold:
                env.step(1)
                time.sleep(0.02)


def main(argv=None) -> int:
    args = _parse_args(argv)
    gui = (args.gui if args.gui is not None else args.backend != "kinematic") and not args.no_gui
    cfg = load_config()
    _apply_tactile_config(cfg, backend=args.backend, gui=gui)

    print("=" * 60)
    print("多方位二值触觉建图 Demo")
    print(f"  后端: {args.backend}")
    print("  触元: 20×20, 间距 1mm, 厚度 0, 输出 0/1（刚性接触模型）")
    print("  物体: 刚体 + 位姿固定 | 建图不使用 CAD")
    print("=" * 60)

    if args.backend == "kinematic":
        from scripts.run_vitac_kinematic import run_vitac_mapping

        mapper = ContactGeometryMap(voxel_size=0.0008)
        panel = LocalGeometryPanel(interactive=True) if gui and not args.no_live_panel else None
        try:
            gen3 = run_vitac_mapping(args, cfg, mapper, panel)
            _save_cloud(args, mapper, args.backend, gen3=gen3)
            if panel is not None and panel.interactive:
                panel.update(mapper, label="建图完成")
                import matplotlib.pyplot as plt

                plt.show(block=True)
        finally:
            if panel is not None:
                panel.close()
    elif args.backend == "isaac":
        _run_isaac(args, cfg, gui)
    else:
        _run_pybullet(args, cfg, gui)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
