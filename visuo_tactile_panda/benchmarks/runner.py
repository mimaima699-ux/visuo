"""
Grasp-and-Rotate 基准实验运行器。

对比：
  1. vis          — 纯视觉
  2. vis_pen      — 视觉 + 非穿透
  3. vis_tac_pen  — 完整视触觉因子图
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from benchmarks.metrics import (
    compute_pose_error_metrics,
    sample_model_points,
)
from configs.defaults import load_config
from env import create_panda_env
from estimator.graph_solver import SolverConfig, VisuoTactilePoseEstimator
from estimator.sdf_utils import load_or_create_sdf
from sensors.vision_sim import VisionPoseSimulator

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_catalog() -> dict:
    path = _PKG_ROOT / "assets" / "objects" / "ycb" / "object_catalog.yaml"
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)["objects"]
    except Exception:
        from assets.objects.ycb.catalog import OBJECTS
        return OBJECTS


@dataclass
class MethodTrace:
    name: str
    add_s: List[float] = field(default_factory=list)
    occlusion: List[float] = field(default_factory=list)
    vision_valid: List[bool] = field(default_factory=list)
    poses: List[np.ndarray] = field(default_factory=list)


@dataclass
class BenchmarkResult:
    object_name: str
    methods: Dict[str, MethodTrace]
    timestamps: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_name": self.object_name,
            "timestamps": self.timestamps,
            "methods": {
                k: {
                    "add_s": v.add_s,
                    "occlusion": v.occlusion,
                    "vision_valid": v.vision_valid,
                }
                for k, v in self.methods.items()
            },
        }


class BenchmarkRunner:
    """自动跑抓取-旋转轨迹并计算 ADD-S。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None, gui: bool = False) -> None:
        self.cfg = config if config is not None else load_config()
        self.gui = gui
        self.catalog = _load_catalog()

    def _make_estimator(self, object_name: str, mode: str) -> VisuoTactilePoseEstimator:
        entry = self.catalog[object_name]
        sdf = load_or_create_sdf(
            object_name=object_name,
            catalog_entry=entry,
            sdf_dir=_PKG_ROOT / "assets" / "objects" / "sdf",
            mesh_dir=_PKG_ROOT / "assets" / "objects" / "ycb" / "meshes",
            resolution=int(self.cfg["sdf"]["resolution"]),
            padding=float(self.cfg["sdf"]["padding"]),
        )
        est_cfg = self.cfg["estimator"]
        device = est_cfg.get("device", "cpu")
        if device == "cuda":
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        solver_cfg = SolverConfig(
            damping=float(est_cfg["damping"]),
            max_iterations=int(est_cfg["max_iterations"]),
            welsch_c=float(est_cfg["welsch_c"]),
            weight_vis=float(est_cfg["weight_vis"]),
            weight_tac=float(est_cfg["weight_tac"]),
            weight_pen=float(est_cfg["weight_pen"]),
            device=device,
        )
        return VisuoTactilePoseEstimator(sdf, mode=mode, config=solver_cfg)

    def run_object(
        self,
        object_name: str,
        num_steps: Optional[int] = None,
        methods: Optional[List[str]] = None,
    ) -> BenchmarkResult:
        num_steps = num_steps or int(self.cfg["benchmark"]["num_steps"])
        methods = methods or list(self.cfg["benchmark"]["methods"])
        # 配置里的 vis+pen 命名兼容
        method_map = {
            "vis": "vis",
            "vis_pen": "vis_pen",
            "vis+pen": "vis_pen",
            "vis_tac_pen": "vis_tac_pen",
            "vis+tac+pen": "vis_tac_pen",
        }
        methods = [method_map.get(m, m) for m in methods]

        vision = VisionPoseSimulator(
            translation_noise_std=float(self.cfg["vision"]["translation_noise_std"]),
            rotation_noise_std=float(self.cfg["vision"]["rotation_noise_std"]),
            occlusion_dropout_threshold=float(self.cfg["vision"]["occlusion_dropout_threshold"]),
            seed=42,
        )

        model_pts = sample_model_points(self.catalog[object_name]["primitive"], n=400)
        estimators = {m: self._make_estimator(object_name, m) for m in methods}
        traces = {m: MethodTrace(name=m) for m in methods}
        timestamps: List[float] = []

        # Isaac 不可用时回退 PyBullet（仍加载官方 URDF）
        backend = self.cfg.get("simulation", {}).get("backend", "isaac")
        if backend in ("isaac", "isaac_sim", "isaacsim"):
            import importlib.util
            if (
                importlib.util.find_spec("isaacsim") is None
                and importlib.util.find_spec("omni.isaac.kit") is None
            ):
                self.cfg.setdefault("simulation", {})["backend"] = "pybullet"

        with create_panda_env(config=self.cfg, gui=self.gui) as env:
            obs = env.reset(object_name=object_name)
            env.grasp_object()
            obs = env.get_observations()

            # 初值 = 带轻微噪声的真值
            T_gt = obs["object_pose_gt"]
            for est in estimators.values():
                est.reset(T_gt)

            xi_prev = {m: T_gt.copy() for m in methods}
            dt = float(self.cfg["simulation"]["timestep"])

            for step in range(num_steps):
                env.step_rotate_wrist(dtheta=0.025)
                # 额外稳定几步
                env.step(2)
                obs = env.get_observations()
                T_gt = obs["object_pose_gt"]
                tac = obs["tactile_stacked"]

                vobs = vision.observe(
                    object_pose_gt=T_gt,
                    T_pad_left=obs["T_pad_left"],
                    T_pad_right=obs["T_pad_right"],
                )

                for m, est in estimators.items():
                    result = est.solve(
                        xi_init=xi_prev[m],
                        zeta=vobs.pose if vobs.valid else xi_prev[m],
                        contact_points=tac["points_world"],
                        activations=tac["activations"],
                        vision_valid=vobs.valid,
                    )
                    xi_prev[m] = result.pose
                    metrics = compute_pose_error_metrics(
                        T_gt, result.pose, model_pts,
                        symmetric=bool(self.catalog[object_name].get("symmetric", False)),
                    )
                    traces[m].add_s.append(metrics["metric"])
                    traces[m].occlusion.append(vobs.occlusion_ratio)
                    traces[m].vision_valid.append(vobs.valid)
                    traces[m].poses.append(result.pose.copy())

                timestamps.append(step * dt * 3)  # 约等于仿真时间

        return BenchmarkResult(object_name=object_name, methods=traces, timestamps=timestamps)

    def run_all(
        self,
        objects: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
    ) -> List[BenchmarkResult]:
        objects = objects or list(self.cfg["benchmark"]["objects"])
        output_dir = Path(output_dir or self.cfg["benchmark"]["output_dir"])
        if not output_dir.is_absolute():
            output_dir = _PKG_ROOT / output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for obj in objects:
            if obj not in self.catalog:
                print(f"[跳过] 未知物体 {obj}")
                continue
            print(f"[基准] 运行物体: {obj}")
            res = self.run_object(obj)
            results.append(res)
            # 保存曲线数据
            np.savez(
                output_dir / f"{obj}_curves.npz",
                timestamps=np.asarray(res.timestamps),
                **{
                    f"{m}_add_s": np.asarray(tr.add_s)
                    for m, tr in res.methods.items()
                },
                **{
                    f"{m}_occlusion": np.asarray(tr.occlusion)
                    for m, tr in res.methods.items()
                },
            )
            self.plot_result(res, output_dir / f"{obj}_adds.png")
        return results

    @staticmethod
    def plot_result(result: BenchmarkResult, save_path: Path) -> None:
        """绘制 ADD-S vs 时间，以及遮挡比例。"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        t = result.timestamps
        # 遮挡取任一方法（相同）
        any_m = next(iter(result.methods.values()))
        axes[0].plot(t, any_m.occlusion, color="0.4", label="occlusion ratio")
        axes[0].axhline(0.6, color="r", ls="--", lw=1, label="dropout thresh")
        axes[0].set_ylabel("Occlusion")
        axes[0].legend(loc="upper right")
        axes[0].set_title(f"ADD-S Benchmark — {result.object_name}")

        for name, tr in result.methods.items():
            axes[1].plot(t, tr.add_s, label=name)
        axes[1].set_xlabel("Time (s)")
        axes[1].set_ylabel("ADD-S (m)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"[保存] {save_path}")
