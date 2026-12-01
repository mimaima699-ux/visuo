"""
手内视触觉跟踪可视化 Demo。

用法:
  python -m scripts.run_demo --gui
  python -m scripts.run_demo --object 005_tomato_soup_can --steps 80
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from configs.defaults import load_config
from env import create_panda_env
from estimator.graph_solver import SolverConfig, VisuoTactilePoseEstimator
from estimator.sdf_utils import load_or_create_sdf
from sensors.vision_sim import VisionPoseSimulator
from benchmarks.metrics import compute_pose_error_metrics, sample_model_points
from benchmarks.runner import _load_catalog


def _draw_frame(T: np.ndarray, length: float = 0.06, width: float = 3.0, life: float = 0.2):
    """在 PyBullet 中画 SE(3) 坐标轴：X 红 / Y 绿 / Z 蓝。"""
    import pybullet as p

    o = T[:3, 3]
    axes = [
        (T[:3, 0], [1, 0, 0]),
        (T[:3, 1], [0, 1, 0]),
        (T[:3, 2], [0, 0, 1]),
    ]
    ids = []
    for axis, color in axes:
        ids.append(
            p.addUserDebugLine(
                o.tolist(), (o + length * axis).tolist(),
                lineColorRGB=color, lineWidth=width, lifeTime=life,
            )
        )
    return ids


def _setup_camera() -> None:
    """对准夹爪工作区。"""
    import pybullet as p

    p.resetDebugVisualizerCamera(
        cameraDistance=0.55,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.40, 0.0, 0.20],
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="视触觉手内位姿跟踪 Demo")
    parser.add_argument("--object", default="005_tomato_soup_can")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument(
        "--backend", default=None, choices=["isaac", "pybullet"],
        help="仿真后端；默认读 configs/default.yaml（推荐 isaac）",
    )
    parser.add_argument("--mode", default="vis_tac_pen",
                        choices=["vis", "vis_pen", "vis_tac_pen"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--delay", type=float, default=0.05,
                        help="GUI 每帧延时 (秒)，便于观察")
    parser.add_argument("--hold", type=float, default=3.0,
                        help="结束后保持窗口秒数")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.backend:
        cfg["simulation"]["backend"] = args.backend
    # Isaac 未安装时自动回退 PyBullet（仍用官方 URDF）
    backend = cfg["simulation"].get("backend", "isaac")
    if backend in ("isaac", "isaac_sim", "isaacsim"):
        from env.isaac_bootstrap import isaacsim_available
        if not isaacsim_available():
            print(
                "[提示] 当前解释器无 isaacsim，回退 pybullet。\n"
                "      正式请用: conda activate E:\\envs\\env_isaacsim\n"
                "      或: powershell -File scripts\\run_isaac_demo.ps1"
            )
            cfg["simulation"]["backend"] = "pybullet"
            backend = "pybullet"
    catalog = _load_catalog()

    entry = catalog[args.object]
    sdf = load_or_create_sdf(
        object_name=args.object,
        catalog_entry=entry,
        sdf_dir=_PKG_ROOT / "assets" / "objects" / "sdf",
        mesh_dir=_PKG_ROOT / "assets" / "objects" / "ycb" / "meshes",
        resolution=int(cfg["sdf"]["resolution"]),
        padding=float(cfg["sdf"]["padding"]),
    )
    est = VisuoTactilePoseEstimator(
        sdf,
        mode=args.mode,
        config=SolverConfig(
            damping=cfg["estimator"]["damping"],
            max_iterations=cfg["estimator"]["max_iterations"],
            welsch_c=cfg["estimator"]["welsch_c"],
            weight_vis=cfg["estimator"]["weight_vis"],
            weight_tac=cfg["estimator"]["weight_tac"],
            weight_pen=cfg["estimator"]["weight_pen"],
            device=args.device,
        ),
    )
    vision = VisionPoseSimulator(
        translation_noise_std=cfg["vision"]["translation_noise_std"],
        rotation_noise_std=cfg["vision"]["rotation_noise_std"],
        occlusion_dropout_threshold=cfg["vision"]["occlusion_dropout_threshold"],
        seed=0,
    )
    model_pts = sample_model_points(entry["primitive"], n=300)

    print(
        f"Demo: object={args.object}, mode={args.mode}, steps={args.steps}, "
        f"backend={cfg['simulation']['backend']}"
    )
    if args.gui:
        print("GUI: 真值坐标轴 + 估计位姿坐标轴会叠加显示；关闭窗口或等待结束即可。")

    use_pybullet_debug = str(cfg["simulation"]["backend"]).lower() in (
        "pybullet", "bullet",
    )

    with create_panda_env(config=cfg, gui=args.gui) as env:
        obs = env.reset(object_name=args.object)
        if args.gui and use_pybullet_debug:
            _setup_camera()
            time.sleep(0.5)

        env.grasp_object()
        obs = env.get_observations()
        xi = obs["object_pose_gt"].copy()
        est.reset(xi)

        errors = []
        for i in range(args.steps):
            env.step_rotate_wrist(0.03)
            env.step(2)
            obs = env.get_observations()
            T_gt = obs["object_pose_gt"]
            tac = obs["tactile_stacked"]
            vobs = vision.observe(T_gt, obs["T_pad_left"], obs["T_pad_right"])

            result = est.solve(
                xi_init=xi,
                zeta=vobs.pose if vobs.valid else xi,
                contact_points=tac["points_world"],
                activations=tac["activations"],
                vision_valid=vobs.valid,
            )
            xi = result.pose
            m = compute_pose_error_metrics(
                T_gt, xi, model_pts, symmetric=entry.get("symmetric", False),
            )
            errors.append(m["metric"])
            n_contact = int(tac["mask"].sum())
            print(
                f"[{i:03d}] ADD-S={m['metric']*1000:.2f} mm | "
                f"occ={vobs.occlusion_ratio:.2f} valid={vobs.valid} | "
                f"contacts={n_contact} | backend={result.backend} cost={result.cost:.4f}",
                flush=True,
            )

            if args.gui and use_pybullet_debug:
                # 真值：较长坐标轴；估计：较短坐标轴（仅 PyBullet GUI）
                _draw_frame(T_gt, length=0.08, width=4.0, life=args.delay + 0.05)
                _draw_frame(xi, length=0.05, width=2.5, life=args.delay + 0.05)
                import pybullet as p
                p.addUserDebugLine(
                    T_gt[:3, 3].tolist(), xi[:3, 3].tolist(),
                    lineColorRGB=[1, 0, 1], lineWidth=2.0, lifeTime=args.delay + 0.05,
                )
                time.sleep(max(args.delay, 0.0))
            elif args.gui:
                time.sleep(max(args.delay, 0.0))

        if args.gui and args.hold > 0:
            print(f"保持窗口 {args.hold:.1f}s ...", flush=True)
            time.sleep(args.hold)

    print(f"平均 ADD-S: {np.mean(errors)*1000:.2f} mm | 最大: {np.max(errors)*1000:.2f} mm")


if __name__ == "__main__":
    main()
