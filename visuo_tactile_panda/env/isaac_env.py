"""
Isaac Sim 后端：使用官方 Franka URDF（fer + franka_hand + Paxini）。

依赖：
  - pip 安装的 isaacsim[all,extscache]==5.1.x（Python 3.11）
  - 先运行: python -m scripts.prepare_franka_assets

典型启动::

    # conda activate E:\\envs\\env_isaacsim
    from env import create_panda_env
    env = create_panda_env(backend="isaac", gui=True)
    env.reset()
    env.grasp_object()
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# EULA 必须在 import isaacsim 之前
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

import numpy as np

from .base_env import BasePandaEnv
from .isaac_bootstrap import bootstrap_simulation_app, close_simulation_app
from .tactile_sensor import (
    PaxiniPX6AXSensor,
    build_dual_paxini_sensors,
    stack_readings,
)

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _quat_wxyz_to_mat(q: Sequence[float]) -> np.ndarray:
    """四元数 (w,x,y,z) → 3x3。"""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_quat_wxyz(R: np.ndarray) -> List[float]:
    t = float(np.trace(R))
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def _T_from_pos_quat(pos, quat_wxyz) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_wxyz_to_mat(quat_wxyz)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


class IsaacPandaEnv(BasePandaEnv):
    """
    Isaac Sim 实现。

    优先将官方生成的 URDF 转为 USD 缓存后加载；PhysX 接触用于触觉。
    """

    PAD_LINKS = {"left": "paxini_left_pad", "right": "paxini_right_pad"}
    # URDF 中垫盒厚 4mm、原点在盒中心；传感面取朝向物体的内表面
    PAD_FACE_OFFSET = 0.002

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        gui: Optional[bool] = None,
        headless: Optional[bool] = None,
    ) -> None:
        if config is None:
            from configs.defaults import load_config
            config = load_config()
        self.cfg = config
        self.gui = bool(config["simulation"].get("gui", True) if gui is None else gui)
        if headless is None:
            headless = not self.gui
        self.headless = bool(headless)
        self.timestep = float(config["simulation"].get("timestep", 1.0 / 60.0))

        robot_cfg = config.get("robot", {})
        self.prefix = str(robot_cfg.get("joint_prefix", "fer_"))
        self.arm_joint_names = [f"{self.prefix}joint{i}" for i in range(1, 8)]
        self.finger_joint_names = [
            f"{self.prefix}finger_joint1",
            f"{self.prefix}finger_joint2",
        ]

        tactile_cfg = config["tactile"]
        self.sensors: Dict[str, PaxiniPX6AXSensor] = build_dual_paxini_sensors(
            pad_size=tactile_cfg["pad_size"],
            thickness=tactile_cfg["pad_thickness"],
            taxel_spacing=tactile_cfg["taxel_spacing"],
            force_threshold=tactile_cfg["contact_force_threshold"],
            binary=True,
        )
        from benchmarks.runner import _load_catalog
        self._catalog = _load_catalog()

        self._simulation_app = None
        self._world = None
        self._robot = None
        self._object = None
        self._object_name: Optional[str] = None
        self._object_symmetric = False
        self._scene_asset = None  # 场景型物体（线夹 + 障碍物）的几何与 SDF
        self._contact_sensor = None
        self._pad_sensors: Dict[str, Any] = {}
        self._usd_path = self._resolve_usd_path()
        self._step_hooks: List[Any] = []
        self._q_arm_cmd: Optional[np.ndarray] = None
        self._w_cmd: Optional[float] = None
        # 录制离屏相机时 headless 也需要渲染
        self.render_offscreen = False

        self._simulation_app = bootstrap_simulation_app(headless=self.headless)
        self._build_stage()

    # ------------------------------------------------------------------
    # Isaac 启动 / 资产
    # ------------------------------------------------------------------
    def _resolve_urdf_path(self) -> Path:
        urdf_rel = self.cfg["robot"].get(
            "urdf",
            "assets/franka_panda/generated/fer_franka_hand_with_paxini.urdf",
        )
        path = _PKG_ROOT / urdf_rel
        if not path.exists():
            # 尝试自动生成
            from scripts.prepare_franka_assets import generate_urdf
            path = generate_urdf(robot="fer", ee="franka_hand")
        return path.resolve()

    def _resolve_usd_path(self) -> Path:
        out = _PKG_ROOT / "assets" / "franka_panda" / "generated" / "fer_franka_hand_with_paxini.usd"
        return out

    def _isaac_urdf_path(self) -> Path:
        """优先使用无空格路径（C:/vt_assets，兼容旧 D:/vt_assets），避免 USD 引用解析失败。"""
        for preferred in (
            Path("C:/vt_assets/franka/fer_franka_hand_with_paxini.urdf"),
            Path("D:/vt_assets/franka/fer_franka_hand_with_paxini.urdf"),
        ):
            if preferred.exists():
                return preferred
        return self._resolve_urdf_path()

    def _import_urdf_to_stage(self, dest_prim: str = "/World/Franka") -> str:
        """
        将官方 URDF 直接导入当前 stage，返回 ArticulationRoot prim 路径。
        """
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.asset.importer.urdf")

        from isaacsim.asset.importer.urdf import _urdf
        import omni.kit.commands
        import omni.usd
        from pxr import UsdPhysics

        urdf_path = self._isaac_urdf_path()
        print(f"[Isaac] 导入 URDF → stage {dest_prim}\n  {urdf_path}")

        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        import_config.merge_fixed_joints = False
        import_config.convex_decomp = False
        import_config.import_inertia_tensor = True
        import_config.fix_base = True
        import_config.distance_scale = 1.0
        import_config.make_default_prim = True
        import_config.create_physics_scene = False
        try:
            import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
        except Exception:
            pass
        import_config.default_drive_strength = 1e4
        import_config.default_position_drive_damping = 1e3

        status, robot_model = omni.kit.commands.execute(
            "URDFParseFile",
            urdf_path=str(urdf_path),
            import_config=import_config,
        )
        if not status:
            raise RuntimeError(f"URDF 解析失败: {urdf_path}")

        status, prim_path = omni.kit.commands.execute(
            "URDFImportRobot",
            urdf_path=str(urdf_path),
            urdf_robot=robot_model,
            import_config=import_config,
            dest_path="",
        )
        # dest_path="" 导入到当前 stage；优先选最短 ArticulationRoot（通常 /fer）
        stage = omni.usd.get_context().get_stage()
        candidates: List[str] = []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                continue
            p = str(prim.GetPath())
            if "Ground" in p or "ground" in p:
                continue
            candidates.append(p)
        art_path = None
        if candidates:
            # 优先非 *joint* 路径；否则取路径最短者
            non_joint = [p for p in candidates if "joint" not in p.lower()]
            pool = non_joint or candidates
            art_path = sorted(pool, key=lambda s: (s.count("/"), len(s)))[0]
        if art_path is None:
            art_path = prim_path if isinstance(prim_path, str) and prim_path else "/fer"
            print(f"[Isaac][警告] 未找到 ArticulationRootAPI，使用 {art_path}")
        else:
            print(f"[Isaac] ArticulationRoot = {art_path}  (candidates={candidates})")
        return art_path

    def _build_stage(self) -> None:
        try:
            from isaacsim.core.api import World
            from isaacsim.core.prims import SingleArticulation as Articulation
            from isaacsim.core.api.objects import (
                DynamicCuboid,
                DynamicCylinder,
                VisualCuboid,
                VisualCylinder,
            )
        except ImportError:
            from omni.isaac.core import World
            from omni.isaac.core.articulations import Articulation
            from omni.isaac.core.objects import (
                DynamicCuboid,
                DynamicCylinder,
                VisualCuboid,
                VisualCylinder,
            )

        self._World = World
        self._Articulation = Articulation
        self._DynamicCuboid = DynamicCuboid
        self._DynamicCylinder = DynamicCylinder
        self._VisualCuboid = VisualCuboid
        self._VisualCylinder = VisualCylinder

        self._world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.timestep,
            rendering_dt=self.timestep,
        )
        self._world.scene.add_default_ground_plane()

        # 必须先导入机器人，再 reset（否则会 invalidate physx view）
        art_path = self._import_urdf_to_stage("/World/Franka")
        base = np.array(self.cfg["robot"].get("base_position", [0, 0, 0]), dtype=np.float64)

        # 将机器人根平移到 base（若导入根不是 /World/Franka）
        try:
            import omni.usd
            from pxr import Gf, UsdGeom
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(art_path)
            xform = UsdGeom.Xformable(prim)
            # 清除旧 translate，写入 base
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*base.tolist()))
        except Exception as e:
            print(f"[Isaac][警告] 设置 base 位姿失败: {e}")

        self._robot = self._Articulation(prim_path=art_path, name="franka")
        self._world.scene.add(self._robot)
        self._world.reset()
        # reset 后重新 initialize
        self._robot.initialize()
        self._make_kinematic()

        self._dof_names = list(self._robot.dof_names)
        self._arm_dof_idx = [self._dof_names.index(n) for n in self.arm_joint_names if n in self._dof_names]
        self._finger_dof_idx = [
            self._dof_names.index(n) for n in self.finger_joint_names if n in self._dof_names
        ]
        # mimic 从动指：只把主动指写入 ArticulationAction，避免双驱打架
        self._finger_drive_idx = (
            [self._finger_dof_idx[0]] if self._finger_dof_idx else []
        )
        if len(self._arm_dof_idx) < 7:
            print(f"[Isaac][警告] 仅匹配 {len(self._arm_dof_idx)} 臂关节；dof={self._dof_names}")
            self._arm_dof_idx = list(range(min(7, len(self._dof_names))))
        print(f"[Isaac] DOFs: {self._dof_names}")

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._world is not None:
            try:
                self._world.stop()
            except Exception:
                pass
            self._world = None
        self._simulation_app = None
        close_simulation_app()

    def reset(
        self,
        object_name: str = "005_tomato_soup_can",
        object_pose: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        assert self._world is not None and self._robot is not None
        # 移除旧物体
        if self._object is not None:
            try:
                self._world.scene.remove_object(self._object.name)
            except Exception:
                pass
            try:
                import omni.usd

                stage = omni.usd.get_context().get_stage()
                if self._object_name:
                    stage.RemovePrim(f"/World/Object_{self._object_name}")
            except Exception:
                pass
            self._object = None
            self._scene_asset = None

        self._world.reset()
        # world.reset 会使 PhysX view 失效，必须重新 initialize
        try:
            self._robot.initialize()
            self._make_kinematic()
        except Exception as e:
            print(f"[Isaac][警告] robot.initialize 失败（继续）: {e}")
        home = np.asarray(self.cfg["robot"]["home_joints"], dtype=np.float64)
        self._set_arm_joints(home)
        self._set_gripper(0.08)

        if object_pose is None:
            object_pose = np.eye(4)
            pos = self.cfg["robot"].get("grasp_object_position", [0.50, 0.0, 0.10])
            object_pose[:3, 3] = np.asarray(pos, dtype=np.float64)
        self._spawn_object(object_name, object_pose)

        for _ in range(30):
            self._step_world()
        return self.get_observations()

    @staticmethod
    def _define_usd_mesh(stage, path: str, mesh, color, collide: bool) -> None:
        """三角网格 → UsdGeom.Mesh；collide=True 时挂静态三角网格碰撞体（无刚体）。"""
        from pxr import Gf, UsdGeom, UsdPhysics, Vt

        geom = UsdGeom.Mesh.Define(stage, path)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        geom.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts))
        geom.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        geom.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.reshape(-1)))
        geom.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        lo, hi = mesh.bounds
        geom.GetExtentAttr().Set([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
        UsdGeom.Gprim(geom.GetPrim()).CreateDisplayColorAttr([Gf.Vec3f(*map(float, color[:3]))])
        if collide:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("none")

    def _spawn_scene(self, name: str, pose: np.ndarray, scene: str):
        """多零件场景：线夹仅可视（触觉走精确 SDF），其余零件为静态碰撞障碍物。"""
        from pxr import UsdGeom

        try:
            from isaacsim.core.prims import SingleXFormPrim as XFormPrim
        except ImportError:
            from omni.isaac.core.prims import XFormPrim
        import omni.usd

        from sensors.scene_sdf import load_scene_asset

        asset = load_scene_asset(scene)
        stage = omni.usd.get_context().get_stage()
        path = f"/World/Object_{name}"
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        UsdGeom.Xform.Define(stage, path)
        for part in asset.parts:
            self._define_usd_mesh(stage, f"{path}/{part.key}", part.mesh, part.color,
                                  collide=part.collide and part.role == "obstacle")
        obj = XFormPrim(prim_path=path, name=f"obj_{name}")
        obj.set_world_pose(pose[:3, 3], _mat_to_quat_wxyz(pose[:3, :3]))
        try:
            self._world.scene.add(obj)
        except Exception:
            pass
        n_obs = len(asset.obstacles)
        print(f"[Isaac] 场景 {scene}: 目标 {len(asset.targets)} 个零件，障碍物 {n_obs} 个（静态碰撞）")
        self._scene_asset = asset
        return obj

    def _spawn_object(self, name: str, pose: np.ndarray) -> None:
        if name not in self._catalog:
            raise KeyError(f"未知物体: {name}")
        meta = self._catalog[name]
        prim = meta["primitive"]
        pos = pose[:3, 3]
        quat = _mat_to_quat_wxyz(pose[:3, :3])
        color = np.array([0.85, 0.55, 0.18])
        path = f"/World/Object_{name}"
        # 静态模式：无刚体的可视几何，位姿只存在于 USD，渲染与几何触觉读到的是同一个位姿
        self._object_static = bool(self.cfg["simulation"].get("static_object", False))
        self._scene_asset = None

        if prim["type"] == "scene":
            self._object = self._spawn_scene(name, pose, prim["scene"])
            self._object_static = True
        elif self._object_static:
            if prim["type"] == "cylinder":
                self._object = self._VisualCylinder(
                    prim_path=path,
                    name=f"obj_{name}",
                    position=pos,
                    orientation=quat,
                    radius=float(prim["radius"]),
                    height=float(prim["height"]),
                    color=color,
                )
            else:
                self._object = self._VisualCuboid(
                    prim_path=path,
                    name=f"obj_{name}",
                    position=pos,
                    orientation=quat,
                    scale=np.asarray(prim["size"], dtype=np.float64),
                    color=color,
                )
            self._world.scene.add(self._object)
        elif prim["type"] == "cylinder":
            self._object = self._DynamicCylinder(
                prim_path=path,
                name=f"obj_{name}",
                position=pos,
                orientation=quat,
                radius=float(prim["radius"]),
                height=float(prim["height"]),
                color=color,
                mass=float(meta.get("mass", 0.2)),
            )
            self._world.scene.add(self._object)
        else:
            size = np.asarray(prim["size"], dtype=np.float64)
            self._object = self._DynamicCuboid(
                prim_path=path,
                name=f"obj_{name}",
                position=pos,
                orientation=quat,
                scale=size,
                color=color,
                mass=float(meta.get("mass", 0.2)),
            )
            self._world.scene.add(self._object)
        self._object_name = name
        self._object_symmetric = bool(meta.get("symmetric", False))

    def _apply_position_targets(self, targets: np.ndarray, joint_indices=None) -> None:
        """Isaac 5.x SingleArticulation 用 apply_action，无 set_joint_position_targets。"""
        assert self._robot is not None
        try:
            from isaacsim.core.utils.types import ArticulationAction
        except ImportError:
            from omni.isaac.core.utils.types import ArticulationAction
        action = ArticulationAction(
            joint_positions=np.asarray(targets, dtype=np.float64),
            joint_indices=joint_indices,
        )
        if hasattr(self._robot, "apply_action"):
            self._robot.apply_action(action)
        elif hasattr(self._robot, "set_joint_position_targets"):
            self._robot.set_joint_position_targets(targets, joint_indices=joint_indices)
        else:
            self._robot.get_articulation_controller().apply_action(action)

    def _step_world(self) -> None:
        assert self._world is not None
        self._world.step(render=self.gui or self.render_offscreen)
        for hook in list(self._step_hooks):
            hook()

    def add_step_hook(self, fn) -> None:
        self._step_hooks.append(fn)

    def remove_step_hook(self, fn) -> None:
        if fn in self._step_hooks:
            self._step_hooks.remove(fn)

    def _set_arm_joints(self, q: Sequence[float]) -> None:
        assert self._robot is not None
        self._q_arm_cmd = np.asarray(q, dtype=np.float64)[:7].copy()
        positions = np.asarray(self._robot.get_joint_positions(), dtype=np.float64).copy()
        for i, qi in zip(self._arm_dof_idx, q):
            positions[i] = float(qi)
        self._robot.set_joint_positions(positions)
        self._robot.set_joint_velocities(np.zeros_like(positions))
        self._apply_position_targets(positions)

    def _make_kinematic(self) -> None:
        """关节由脚本逐步设定：关掉臂的重力，避免 PD 下垂让 pad 偏离规划位姿。"""
        try:
            self._robot.disable_gravity()
        except Exception as e:
            print(f"[Isaac][警告] disable_gravity 失败: {e}")

    def _set_gripper(self, width: float) -> None:
        """瞬移双指到目标开口（几何建图用，不依赖 PhysX 跟踪）。"""
        assert self._robot is not None
        half = float(np.clip(width * 0.5, 0.0, 0.04))
        self._w_cmd = 2.0 * half
        positions = np.asarray(self._robot.get_joint_positions(), dtype=np.float64).copy()
        # 同时重写臂关节为最近指令，避免夹爪动作期间臂缓慢漂移
        if self._q_arm_cmd is not None:
            for i, qi in zip(self._arm_dof_idx, self._q_arm_cmd):
                positions[i] = float(qi)
        for i in self._finger_dof_idx:
            positions[i] = half
        self._robot.set_joint_positions(positions)
        self._robot.set_joint_velocities(np.zeros_like(positions))
        self._apply_gripper_targets(half)

    def gripper_width(self) -> float:
        q = self.get_joint_positions()
        return float(q[-2] + q[-1])

    def move_arm_smooth(
        self,
        q_target: Sequence[float],
        steps: int = 60,
        width: Optional[float] = None,
    ) -> None:
        """关节空间平滑插值（smoothstep），每步运动学设定，视频中轨迹连续。"""
        q0 = (
            self._q_arm_cmd.copy()
            if self._q_arm_cmd is not None
            else self.get_joint_positions()[:7].copy()
        )
        q1 = np.asarray(q_target, dtype=np.float64)[:7]
        w = self.gripper_width() if width is None else float(width)
        n = max(int(steps), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3.0 - 2.0 * s)
            self._set_arm_joints((1.0 - s) * q0 + s * q1)
            self._set_gripper(w)
            self._step_world()

    def move_gripper_smooth(self, width: float, steps: int = 25) -> None:
        w0 = self.gripper_width()
        n = max(int(steps), 1)
        for i in range(1, n + 1):
            s = i / n
            self._set_gripper((1.0 - s) * w0 + s * float(width))
            self._step_world()

    def squeeze_to_contact(
        self,
        touch_tol: float = 2e-4,
        step: float = 4e-4,
        min_width: float = 0.0,
        steps_per: int = 2,
    ) -> Tuple[float, Dict[str, float]]:
        """
        匀速闭合，任一指垫传感面首次触到物体表面（min φ ≤ touch_tol）即停。

        Returns:
            (开口宽度, 各垫 min φ)
        """
        w = self.gripper_width()
        d: Dict[str, float] = {}
        while w > min_width:
            w = max(w - step, min_width)
            for _ in range(max(steps_per, 1)):
                self._set_gripper(w)
                self._step_world()
            d = {k: float(v.min()) for k, v in self.pad_taxel_sdf().items()}
            # 双垫都触到即停；先触的一侧压入不超过 1.5mm
            if max(d.values()) <= touch_tol or min(d.values()) < -0.0015:
                break
        return w, d

    def center_tcp_on_object(self, steps: int = 20) -> float:
        """沿双垫连线横移 TCP，使两侧垫-面间隙相等（对中抓取）。返回横移量 [m]。"""
        from .franka_kin import offset_tcp

        if self._q_arm_cmd is None:
            return 0.0
        d = {k: float(v.min()) for k, v in self.pad_taxel_sdf().items()}
        pads = self.get_pad_poses()
        u = pads["left"][:3, 3] - pads["right"][:3, 3]
        u /= np.linalg.norm(u) + 1e-12
        shift = 0.5 * (d["right"] - d["left"])
        q = offset_tcp(self._q_arm_cmd, shift * u)
        if q is not None:
            self.move_arm_smooth(q, steps=steps)
        return shift

    def _apply_gripper_targets(self, half: float) -> None:
        """只驱动主动指关节目标，避免 mimic 从动指双驱冲突。"""
        assert self._robot is not None
        if not self._finger_drive_idx:
            return
        try:
            from isaacsim.core.utils.types import ArticulationAction
        except ImportError:
            from omni.isaac.core.utils.types import ArticulationAction
        action = ArticulationAction(
            joint_positions=np.asarray([half], dtype=np.float64),
            joint_indices=np.asarray(self._finger_drive_idx, dtype=np.int32),
        )
        if hasattr(self._robot, "apply_action"):
            self._robot.apply_action(action)
        else:
            self._robot.get_articulation_controller().apply_action(action)

    def set_arm_position_control(self, q: Sequence[float]) -> None:
        assert self._robot is not None
        targets = np.asarray(q, dtype=np.float64)[:len(self._arm_dof_idx)]
        indices = np.asarray(self._arm_dof_idx[:len(targets)], dtype=np.int32)
        self._apply_position_targets(targets, joint_indices=indices)

    def set_gripper_control(self, width: float) -> None:
        half = float(np.clip(width * 0.5, 0.0, 0.04))
        self._apply_gripper_targets(half)

    def get_joint_positions(self) -> np.ndarray:
        assert self._robot is not None
        q = self._robot.get_joint_positions()
        arm = [q[i] for i in self._arm_dof_idx]
        fingers = [q[i] for i in self._finger_dof_idx] if self._finger_dof_idx else [0.04, 0.04]
        return np.asarray(arm + fingers, dtype=np.float64)

    def get_link_pose(self, link_name: str) -> np.ndarray:
        """从 USD Xform 读取 link 世界位姿（SingleArticulation 不支持按 link 查询）。"""
        assert self._robot is not None
        from pxr import UsdGeom
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        root = str(self._robot.prim_path)
        # root_joint 时 link 常在 /fer/<link>，不在 /fer/root_joint/<link>
        parent = root.rsplit("/", 1)[0] if root.endswith("root_joint") else root
        candidates = [
            f"{parent}/{link_name}",
            f"{root}/{link_name}",
            f"/fer/{link_name}",
            f"/World/Franka/{link_name}",
        ]
        prim = None
        for path in candidates:
            p = stage.GetPrimAtPath(path)
            if p.IsValid():
                prim = p
                break
        if prim is None:
            for p in stage.Traverse():
                if p.GetName() == link_name and p.IsA(UsdGeom.Xformable):
                    prim = p
                    break
        if prim is None or not prim.IsValid():
            raise KeyError(f"找不到 link: {link_name}")
        xform = UsdGeom.Xformable(prim)
        # USD Matrix4d → numpy 后转置，得到列向量齐次矩阵
        mat = np.array(xform.ComputeLocalToWorldTransform(0.0), dtype=np.float64).T
        return mat

    def get_pad_poses(self) -> Dict[str, np.ndarray]:
        """传感面位姿：pad link 原点沿局部 -y（朝向对侧手指）平移到蓝垫内表面。"""
        out = {}
        for side, link in self.PAD_LINKS.items():
            T = self.get_link_pose(link)
            T[:3, 3] = T[:3, 3] - self.PAD_FACE_OFFSET * T[:3, 1]
            out[side] = T
        return out

    def get_object_pose(self) -> np.ndarray:
        assert self._object is not None
        pos, quat = self._object.get_world_pose()
        return _T_from_pos_quat(pos, quat)

    def grasp_object(self, close_width: float = 0.02, lift_dz: float = 0.12) -> None:
        """Approach a dynamic object, close under PhysX, and lift with the grip held."""
        from .franka_kin import fk_tcp, ik_tcp, offset_tcp

        assert self._world is not None
        if self._object_static:
            raise ValueError("抓取抬升需要可运动的刚体物体。")
        self.step(150)
        object_start = self.get_object_pose()[:3, 3].copy()
        q_start = self.get_joint_positions()[:7].copy()
        primitive = self._catalog[self._object_name]["primitive"]
        # Grip the upper half so the lower finger edges clear the floor.
        object_height = float(primitive["height"] if primitive["type"] == "cylinder" else primitive["size"][2])
        target = fk_tcp(q_start)
        target[:3, 3] = object_start - np.asarray(self.cfg["robot"].get("base_position", [0, 0, 0]))
        target[2, 3] += 0.22 * object_height
        q_grasp = ik_tcp(target, q_start)
        if q_grasp is None:
            raise RuntimeError("无法求解物体抓取位姿。")
        q_pre = offset_tcp(q_grasp, [0.0, 0.0, 0.12])
        q_lift = offset_tcp(q_grasp, [0.0, 0.0, lift_dz])
        if q_pre is None or q_lift is None:
            raise RuntimeError("无法求解物体上方的预抓取或抬升位姿。")

        self.move_arm_smooth(q_pre, steps=75, width=0.08)
        self.move_arm_smooth(q_grasp, steps=100, width=0.08)
        self._q_arm_cmd = None
        self._w_cmd = None
        controller = self._robot.get_articulation_controller()
        stiffness, damping = controller.get_gains()
        # Dampen the imported acceleration drives and keep a closing preload.
        damping[self._arm_dof_idx] = 50.0
        stiffness[self._finger_drive_idx] = 6000.0
        damping[self._finger_drive_idx] = 150.0
        controller.set_gains(kps=stiffness, kds=damping)
        self.set_arm_position_control(q_grasp)
        self.set_gripper_control(close_width)
        for _ in range(160):
            self._step_world()

        q_closed = self.get_joint_positions()[:7].copy()
        for fraction in np.linspace(0.0, 1.0, 300)[1:]:
            progress = fraction**2 * (3.0 - 2.0 * fraction)
            self.set_arm_position_control(q_closed + progress * (q_lift - q_closed))
            self._step_world()
        self.step(75)
        lift = self.get_object_pose()[2, 3] - object_start[2]
        print(f"[Isaac] 物体实际抬升 {lift * 100:.1f} cm", flush=True)
        if lift < 0.5 * lift_dz:
            raise RuntimeError("物体没有随夹爪完成抬升。")

    def step_rotate_wrist(self, dtheta: float = 0.03) -> None:
        assert self._world is not None
        q = self.get_joint_positions()[:7].copy()
        q[6] += dtheta
        self.set_arm_position_control(q)
        self._step_world()

    def step(self, n: int = 1) -> None:
        """步进仿真；已有运动学指令时每步重设臂/夹爪，避免关节驱动扛不住重力而下垂。"""
        assert self._world is not None
        for _ in range(n):
            if self._q_arm_cmd is not None and self._w_cmd is not None:
                self._set_gripper(self._w_cmd)
            self._step_world()

    def _read_contacts_for_pad(self, pad_name: str) -> Tuple[List[np.ndarray], List[float]]:
        """
        从 PhysX 接触报告读取垫上接触。
        若 ContactSensor 不可用，回退为空（可用 SDF 合成触觉）。
        """
        positions: List[np.ndarray] = []
        forces: List[float] = []
        try:
            from isaacsim.sensors.physics import ContactSensor
        except ImportError:
            try:
                from omni.isaac.sensor import ContactSensor
            except ImportError:
                return positions, forces

        # 懒创建
        if not hasattr(self, "_pad_sensors"):
            self._pad_sensors = {}
        if pad_name not in self._pad_sensors:
            try:
                path = f"{self._robot.prim_path}/{pad_name}"
                sensor = ContactSensor(
                    prim_path=f"{path}/Contact_Sensor",
                    name=f"cs_{pad_name}",
                    min_threshold=0.0,
                    max_threshold=100000.0,
                    radius=-1,
                    translation=np.zeros(3),
                )
                self._world.scene.add(sensor)
                self._pad_sensors[pad_name] = sensor
            except Exception:
                self._pad_sensors[pad_name] = None

        sensor = self._pad_sensors.get(pad_name)
        if sensor is None:
            return positions, forces
        try:
            frame = sensor.get_current_frame()
            force = float(frame.get("force", 0.0)) if isinstance(frame, dict) else 0.0
            if force > 0:
                # 用垫中心近似接触点
                T = self.get_link_pose(pad_name)
                positions.append(T[:3, 3].copy())
                forces.append(force)
        except Exception:
            pass
        return positions, forces

    def read_tactile(self):
        poses = self.get_pad_poses()
        out = {}
        for side, sensor in self.sensors.items():
            link = self.PAD_LINKS[side]
            positions, forces = self._read_contacts_for_pad(link)
            out[side] = sensor.map_contacts_to_taxels(
                T_world_pad=poses[side],
                contact_positions_world=positions,
                contact_forces=forces,
            )
        return out

    def get_observations(self) -> Dict[str, Any]:
        tactile = self.read_tactile()
        stacked = stack_readings([tactile["left"], tactile["right"]])
        return {
            "q": self.get_joint_positions(),
            "T_pad_left": self.get_pad_poses()["left"],
            "T_pad_right": self.get_pad_poses()["right"],
            "object_pose_gt": self.get_object_pose(),
            "object_name": self._object_name,
            "object_symmetric": self._object_symmetric,
            "tactile": tactile,
            "tactile_stacked": stacked,
            "backend": "isaac",
        }

    # ------------------------------------------------------------------
    # 多方位抓取 / 几何触觉 / Debug 可视化
    # ------------------------------------------------------------------
    def fix_object(self) -> None:
        """固定物体位姿（质量置 0 + 运动学刚体，避免被夹爪撞飞）。"""
        if self._object is None or getattr(self, "_object_static", False):
            return
        try:
            pos, quat = self._object.get_world_pose()
            if hasattr(self._object, "set_mass"):
                self._object.set_mass(0.0)
            # 设为 kinematic，彻底锁死位姿
            try:
                import omni.usd
                from pxr import UsdPhysics
                prim = omni.usd.get_context().get_stage().GetPrimAtPath(self._object.prim_path)
                if prim.IsValid():
                    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI.Apply(prim)
                    rb = UsdPhysics.RigidBodyAPI(prim)
                    rb.CreateKinematicEnabledAttr(True)
                    rb.CreateRigidBodyEnabledAttr(True)
            except Exception as e:
                print(f"[Isaac][警告] kinematic 设置失败: {e}")
            self._object.set_world_pose(pos, quat)
            # 几何触觉建图：关掉物体碰撞，否则垫厚会把指距顶在 ~2r+厚度，肉眼总有缝
            self.disable_object_collision()
            if hasattr(self._object, "set_linear_velocity"):
                try:
                    self._object.set_linear_velocity(np.zeros(3))
                except Exception:
                    pass
            if hasattr(self._object, "set_angular_velocity"):
                try:
                    self._object.set_angular_velocity(np.zeros(3))
                except Exception:
                    pass
        except Exception as e:
            print(f"[Isaac][警告] fix_object: {e}")

    def disable_object_collision(self) -> None:
        """仅保留物体可视，关闭碰撞，便于指垫几何贴到圆柱表面。"""
        if self._object is None:
            return
        try:
            import omni.usd
            from pxr import Usd, UsdGeom, UsdPhysics

            stage = omni.usd.get_context().get_stage()
            root = stage.GetPrimAtPath(self._object.prim_path)
            if not root.IsValid():
                return
            n = 0
            for prim in Usd.PrimRange(root):
                is_shape = bool(
                    UsdGeom.Mesh(prim)
                    or UsdGeom.Cylinder(prim)
                    or UsdGeom.Cube(prim)
                    or UsdGeom.Capsule(prim)
                    or UsdGeom.Sphere(prim)
                )
                if not (prim.HasAPI(UsdPhysics.CollisionAPI) or is_shape):
                    continue
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    try:
                        UsdPhysics.CollisionAPI.Apply(prim)
                    except Exception:
                        continue
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                n += 1
            print(f"[Isaac] 已关闭物体碰撞 ({n} prims)，指垫可几何贴合")
        except Exception as e:
            print(f"[Isaac][警告] disable_object_collision: {e}")

    def set_object_pose(self, pos: Sequence[float], quat_wxyz: Optional[Sequence[float]] = None) -> None:
        """设置并保持物体位姿。"""
        if self._object is None:
            return
        q = [1.0, 0.0, 0.0, 0.0] if quat_wxyz is None else list(quat_wxyz)
        self._object.set_world_pose(np.asarray(pos, dtype=np.float64), q)
        self.fix_object()
        for _ in range(5):
            self._step_world()

    def open_gripper(self, width: float = 0.08, steps: int = 40) -> None:
        for _ in range(max(steps, 1)):
            self._set_gripper(width)
            self._step_world()
        self._set_gripper(width)

    def close_gripper(self, width: float = 0.02, steps: int = 80) -> None:
        for _ in range(max(steps, 1)):
            self._set_gripper(width)
            self._step_world()
        self._set_gripper(width)

    def squeeze_to_cylinder(
        self,
        radius: float = 0.033,
        open_width: float = 0.08,
        min_width: float = 0.012,
        n_steps: int = 36,
        steps_per: int = 8,
    ) -> Tuple[float, float]:
        """
        每步瞬移指关节闭合，直到双垫中心距 ≈ 2*radius（贴上圆柱侧壁）。

        Returns:
            (最终开口宽度, 双垫中心距)
        """
        widths = np.linspace(open_width, min_width, n_steps)
        # 目标：垫心距略小于直径，蓝垫切入圆柱表面 ~1mm，肉眼可见贴合
        diameter = 2.0 * float(radius)
        target = diameter - 0.001
        best_w, best_gap = float(open_width), 1e9
        for w in widths:
            self.close_gripper(float(w), steps=steps_per)
            pads = self.get_pad_poses()
            gap = float(np.linalg.norm(pads["left"][:3, 3] - pads["right"][:3, 3]))
            if abs(gap - target) < abs(best_gap - target):
                best_w, best_gap = float(w), gap
            if gap <= target + 0.0005:
                if gap < target - 0.002:
                    self.close_gripper(best_w, steps=max(steps_per, 10))
                    pads = self.get_pad_poses()
                    gap = float(np.linalg.norm(pads["left"][:3, 3] - pads["right"][:3, 3]))
                    w = best_w
                print(
                    f"[Isaac] 夹紧到位: width={w:.4f} pad_gap={gap:.4f} "
                    f"(目标={target:.4f}, 2r={diameter:.4f})"
                )
                return float(w), gap
        self.close_gripper(best_w, steps=max(steps_per, 10))
        pads = self.get_pad_poses()
        best_gap = float(np.linalg.norm(pads["left"][:3, 3] - pads["right"][:3, 3]))
        print(
            f"[Isaac] 夹紧最佳: width={best_w:.4f} pad_gap={best_gap:.4f} "
            f"(目标={target:.4f}, 2r={diameter:.4f})"
        )
        return best_w, best_gap

    def move_ee_pose(
        self,
        target_pos: Sequence[float],
        target_orn_xyzw: Sequence[float],
        steps: int = 80,
        max_force: float = 200.0,
        teleport: bool = False,
    ) -> bool:
        """
        将臂移向目标 EE 位姿。

        Isaac 优先用关节空间启发式（base yaw + 预置抓取构型）；
        无可靠解析 IK 时以可视化可达性为主。
        """
        del max_force  # Isaac 用 PD 目标，不直接暴露 force
        pos = np.asarray(target_pos, dtype=np.float64)
        # 由目标 XY 推一个 base 转角，叠加到抓取预备关节
        yaw = float(math.atan2(pos[1], max(pos[0], 1e-6)))
        home = np.asarray(self.cfg["robot"]["home_joints"], dtype=np.float64).copy()
        # 抓取构型：略微前伸，腕部朝向工作区
        grasp_q = home.copy()
        grasp_q[0] = np.clip(yaw, -1.5, 1.5)
        grasp_q[1] = -0.45
        grasp_q[2] = 0.0
        grasp_q[3] = -2.05
        grasp_q[4] = 0.0
        grasp_q[5] = 1.55
        grasp_q[6] = 0.785 + 0.3 * yaw

        if teleport:
            self._set_arm_joints(grasp_q)
            for _ in range(15):
                self._step_world()
            return True

        q0 = self.get_joint_positions()[:7].copy()
        for i in range(max(steps, 1)):
            a = (i + 1) / float(steps)
            q = (1 - a) * q0 + a * grasp_q
            self.set_arm_position_control(q)
            self._step_world()
        self._set_arm_joints(grasp_q)
        for _ in range(10):
            self._step_world()
        return True

    def pad_taxel_sdf(self) -> Dict[str, np.ndarray]:
        """各垫触元到物体表面的有符号距离（外正内负）。"""
        from sensors.rigid_contact import primitive_sdf

        assert self._object is not None and self._object_name is not None
        prim = self._catalog[self._object_name]["primitive"]
        T_ow = np.linalg.inv(self.get_object_pose())
        poses = self.get_pad_poses()
        out: Dict[str, np.ndarray] = {}
        for side, sensor in self.sensors.items():
            pts_w = sensor.taxel_points_world(poses[side])
            pts_o = (T_ow @ np.c_[pts_w, np.ones(len(pts_w))].T).T[:, :3]
            if self._scene_asset is not None:
                out[side] = self._scene_asset.target_sdf(pts_o)
            else:
                out[side] = primitive_sdf(pts_o, prim)
        return out

    def follow_joint_path(self, path: Sequence[np.ndarray], steps_per_seg: int = 10,
                          width: Optional[float] = None) -> None:
        """依次经过关节路点（每段线性插值），用于笛卡尔直线接近/退出。"""
        w = self.gripper_width() if width is None else float(width)
        q0 = self._q_arm_cmd.copy() if self._q_arm_cmd is not None else self.get_joint_positions()[:7]
        for q1 in path:
            q1 = np.asarray(q1, dtype=np.float64)[:7]
            for i in range(1, max(int(steps_per_seg), 1) + 1):
                s = i / steps_per_seg
                self._set_arm_joints((1.0 - s) * q0 + s * q1)
                self._set_gripper(w)
                self._step_world()
            q0 = q1

    def read_tactile_geometric(
        self,
        contact_threshold: float = 3e-4,
        band: float = 1e-4,
    ) -> Dict[str, Any]:
        """
        刚性接触模型生成二值触觉（仿真信号）；建图算法不读 CAD。

        contact_threshold: 垫最深点距表面 ≤ 该值才算接触
        band: 只激活距最深点 band 以内的触元（曲面上为线接触带）
        """
        from sensors.rigid_contact import rigid_contact_activation
        from .tactile_sensor import PaxiniReading

        poses = self.get_pad_poses()
        sdf = self.pad_taxel_sdf()
        out: Dict[str, PaxiniReading] = {}
        d_min: Dict[str, float] = {}

        for side, sensor in self.sensors.items():
            pts_w = sensor.taxel_points_world(poses[side])
            mask, d_min[side] = rigid_contact_activation(
                sdf[side], touch_tol=contact_threshold, band=band
            )
            act = mask.astype(np.float64)
            out[side] = PaxiniReading(
                activations=act,
                forces=act * 1.0,
                contact_points_world=pts_w,
                contact_mask=act > 0,
                pad_name=sensor.pad_name,
            )
        stacked = stack_readings([out["left"], out["right"]])
        return {
            "tactile": out,
            "tactile_stacked": stacked,
            "T_pad_left": poses["left"],
            "T_pad_right": poses["right"],
            "d_min": d_min,
        }

    def draw_debug_points(
        self,
        points: np.ndarray,
        color: Sequence[float] = (0.2, 0.9, 1.0),
        size: float = 8.0,
        clear: bool = True,
    ) -> None:
        """在 Isaac 视口画点云（debug draw）。"""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
        except Exception:
            try:
                from omni.isaac.debug_draw import _debug_draw
                draw = _debug_draw.acquire_debug_draw_interface()
            except Exception as e:
                print(f"[Isaac][警告] debug_draw 不可用: {e}")
                return
        if clear:
            try:
                draw.clear_points()
            except Exception:
                pass
        if pts.size == 0:
            return
        cols = [(float(color[0]), float(color[1]), float(color[2]), 1.0)] * len(pts)
        sizes = [float(size)] * len(pts)
        draw.draw_points(pts.tolist(), cols, sizes)

    def draw_debug_frame(self, T: np.ndarray, length: float = 0.08, clear_lines: bool = False) -> None:
        """画局部坐标系三轴。"""
        try:
            from isaacsim.util.debug_draw import _debug_draw
            draw = _debug_draw.acquire_debug_draw_interface()
        except Exception:
            try:
                from omni.isaac.debug_draw import _debug_draw
                draw = _debug_draw.acquire_debug_draw_interface()
            except Exception:
                return
        if clear_lines:
            try:
                draw.clear_lines()
            except Exception:
                pass
        o = T[:3, 3]
        axes = [
            (T[:3, 0], (1.0, 0.2, 0.2, 1.0)),
            (T[:3, 1], (0.2, 1.0, 0.2, 1.0)),
            (T[:3, 2], (0.2, 0.4, 1.0, 1.0)),
        ]
        starts, ends, colors, widths = [], [], [], []
        for axis, col in axes:
            starts.append(o.tolist())
            ends.append((o + length * axis).tolist())
            colors.append(col)
            widths.append(3.0)
        draw.draw_lines(starts, ends, colors, widths)
